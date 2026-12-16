# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Temporary slip events: one foot keeps a low friction for several seconds (a patch of ice or loose dust under it).

The user, 2026-12-01: a slip of one touchdown (~0.1 s) was too short to react to; a slip now lasts U(4, 20) s on one
foot, whatever the foot does meanwhile.

The friction write follows ``a2_velocity``'s ``randomize_foot_friction`` (copied, not imported): Newton (MuJoCo-Warp)
uses :math:`\\max(\\mu_{foot}, \\mu_{ground})`, so the base tasks keep the ground at 0.05 and set the friction per
foot. The end of a slip restores the foot's nominal value, the one the ``foot_friction`` event drew at the reset.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp

from isaaclab.managers import ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import EventTermCfg


def _t(x):
    return getattr(x, "torch", x)


class random_slip(ManagerTermBase):
    """Interval event, every policy step: at most one slip per episode.

    At every reset, with probability ``p_slip``: a random foot, an onset ``U(onset_time_s)`` and a duration
    ``U(duration_s)``. From the onset on the foot's friction is :math:`\\mu \\sim U(\\text{mu\\_range})` (one draw per
    slip) until the duration ends, then the nominal friction is written back. :attr:`active` (N, F) is in
    ``asset_cfg`` foot order and is the ground truth of the slip.

    With ``patch_radius`` > 0 [m] the slip is a patch fixed in the world (ahead of that foot at the onset): every foot
    inside it has the low friction, feet outside the nominal one, for the same duration.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        robot = env.scene[asset_cfg.name]
        root_view = getattr(robot, "_root_view", None)
        if root_view is None or not hasattr(root_view, "body_shapes"):
            raise RuntimeError("'random_slip' requires the Newton physics backend.")
        self._newton = env.sim.backend_manager
        self._binding = root_view.get_attribute("shape_material_mu", self._newton.get_model())[:, 0]
        backend_ids = robot.map_body_ids_to_backend(asset_cfg.body_ids)
        self._shapes = [torch.tensor(root_view.body_shapes[i], dtype=torch.long) for i in backend_ids]
        n, f, dev = env.num_envs, len(self._shapes), env.device
        self.active = torch.zeros(n, f, dtype=torch.bool, device=dev)
        """Feet slipping now (the ground truth)."""
        self.foot = torch.zeros(n, dtype=torch.long, device=dev)
        self.start_step = torch.full((n,), -1, dtype=torch.long, device=dev)
        """Episode step of the slip's onset; -1: no slip this episode."""
        self.end_step = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.mu = torch.zeros(n, device=dev)
        """Friction of the episode's slip."""
        self.placed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.centre = torch.zeros(n, 2, device=dev)
        """[m] World xy of the slip patch's centre (``patch_radius`` only), ahead of the drawn foot at the onset."""
        self.safe = torch.zeros(n, 2, device=dev)
        """[m] World xy the robot came from (``patch_radius`` only): ``retreat_m`` behind the base at the onset."""

    def _write(self, env: ManagerBasedRLEnv, env_ids: torch.Tensor, mu: torch.Tensor) -> None:
        from newton import ModelFlags  # noqa: PLC0415

        view = wp.to_torch(self._binding)
        rows = env_ids[:, None]
        for foot, shapes in enumerate(self._shapes):
            view[rows, shapes.to(view.device)] = mu[:, foot : foot + 1].expand(-1, len(shapes))
        self._newton.add_model_change(ModelFlags.SHAPE_PROPERTIES)

    def _nominal(self, env: ManagerBasedRLEnv, nominal_event: str, nominal_mu: float) -> torch.Tensor:
        try:
            return env.event_manager.get_term_cfg(nominal_event).func.foot_friction
        except (KeyError, ValueError, AttributeError):
            return torch.full_like(self.active, nominal_mu, dtype=torch.float)

    def reset(self, env_ids=None):
        # the reset's foot_friction event writes every foot's nominal friction again
        ids = torch.arange(self.num_envs, device=self.device)[env_ids if env_ids is not None else slice(None)]
        p = self.cfg.params
        dt, k = self._env.step_dt, len(ids)
        has = torch.rand(k, device=self.device) < p.get("p_slip", 0.4)
        self.foot[ids] = torch.randint(len(self._shapes), (k,), device=self.device)
        lo, hi = p.get("onset_time_s", (1.0, 12.0))
        onset = ((lo + (hi - lo) * torch.rand(k, device=self.device)) / dt).round().long()
        lo, hi = p.get("duration_s", (4.0, 20.0))
        length = ((lo + (hi - lo) * torch.rand(k, device=self.device)) / dt).round().long().clamp(min=1)
        self.start_step[ids] = torch.where(has, onset, -1)
        self.end_step[ids] = torch.where(has, onset + length, -1)
        lo, hi = p.get("mu_range", (0.05, 0.15))
        self.mu[ids] = lo + (hi - lo) * torch.rand(k, device=self.device)
        self.active[ids] = False
        self.placed[ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids,
        asset_cfg: SceneEntityCfg,
        p_slip: float = 0.4,
        onset_time_s: tuple[float, float] = (1.0, 12.0),
        duration_s: tuple[float, float] = (4.0, 20.0),
        mu_range: tuple[float, float] = (0.05, 0.15),
        nominal_event: str = "foot_friction",
        nominal_mu: float = 0.8,
        patch_radius: float = 0.0,
        retreat_m: float = 1.0,
    ) -> None:
        step = env.episode_length_buf
        on = (self.start_step >= 0) & (step >= self.start_step) & (step < self.end_step)
        active = torch.zeros_like(self.active)
        active[self.rows, self.foot] = on
        if patch_radius > 0.0:
            # a patch fixed in the world instead of a slippery foot: every foot inside it slips, and the robot can
            # leave it. The patch lies ahead: its edge is 0.1 m behind the drawn foot at the onset, its centre along the
            # base velocity (a patch centred on the foot was crossed in 0.5 s by the default walker, hz_a2_default_retreat).
            # Safe point: retreat_m back along the base velocity.
            data = env.scene[asset_cfg.name].data
            feet = _t(data.body_link_pos_w)[:, asset_cfg.body_ids, :2]
            new = on & ~self.placed
            if new.any():
                vel = _t(data.root_lin_vel_w)[new, :2]
                ahead = vel / vel.norm(dim=1, keepdim=True).clamp(min=1e-3)
                self.centre[new] = feet[new, self.foot[new]] + (patch_radius - 0.1) * ahead
                self.safe[new] = _t(data.root_pos_w)[new, :2] - retreat_m * ahead
                self.placed |= new
            active = on[:, None] & ((feet - self.centre[:, None]).norm(dim=-1) < patch_radius)
        changed = (active != self.active).any(dim=1).nonzero().squeeze(-1)
        self.active = active
        if len(changed) == 0:
            return
        mu = torch.where(active, self.mu.unsqueeze(1), self._nominal(env, nominal_event, nominal_mu))
        self._write(env, changed, mu[changed])

    @property
    def rows(self) -> torch.Tensor:
        return torch.arange(self.num_envs, device=self.device)
