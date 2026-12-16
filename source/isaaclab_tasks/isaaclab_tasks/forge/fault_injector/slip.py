# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Slip injector: a foot touches down on a slippery spot and keeps a low friction until it lifts off.

Copied from ``velocity/recovery/mdp/slip.py`` (``random_slip``, 2026-12-01) and given a schedule for data collection:
an episode with an event has no slip before its onset, slips at the first touchdown at or after the onset (the event's
start, :attr:`SlipInjector.slip_step`), and then at the rate ``p_touchdown`` per touchdown. Episodes without an event
never slip (fault-free twins).

The friction write follows ``a2_velocity``'s ``randomize_foot_friction``: Newton (MuJoCo-Warp) uses
:math:`\\max(\\mu_{foot}, \\mu_{ground})`, so the base tasks keep the ground at 0.05 and set the friction per foot. A
slip ends at lift-off or after ``max_duration_s`` and restores the foot's nominal value (the ``foot_friction`` event's
draw at the reset).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp

from isaaclab.managers import EventTermCfg, ManagerTermBase
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _t(x):
    return getattr(x, "torch", x)


@configclass
class SlipInjectorCfg:
    """Per-episode slip schedule (sampled at every reset)."""

    feet: list[str] = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
    """Foot bodies (robot and contact sensor); :attr:`SlipInjector.active` columns follow this order."""
    p_event: float = 1.0
    """Probability that an episode gets slips; the others never slip."""
    onset_time_s: tuple[float, float] = (2.0, 8.0)
    """No slip before the onset, uniform [s]; the first touchdown at or after it slips."""
    p_touchdown: float = 0.0125
    """After the first slip, per touchdown: 8 touchdowns/s of a trotting robot give one slip per ~10 s."""
    mu_range: tuple[float, float] = (0.05, 0.15)
    """Friction of a slipping foot, uniform."""
    max_duration_s: float = 1.0
    """A slip ends at lift-off or after this [s]."""
    contact_threshold: float = 1.0
    """[N] Net contact force of a foot in contact."""
    nominal_event: str = "foot_friction"
    """Event term holding each foot's nominal friction (``foot_friction``); ``nominal_mu`` if absent."""
    nominal_mu: float = 0.8
    seed: int | None = None
    """Seed of the schedule; None uses the env seed."""


class SlipInjector(ManagerTermBase):
    """Interval event, every policy step (see the module doc). :attr:`active` (N, F) marks the slipping feet."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        c: SlipInjectorCfg = cfg.params["cfg"]
        self.slip_cfg = c
        robot = env.scene["robot"]
        root_view = getattr(robot, "_root_view", None)
        if root_view is None or not hasattr(root_view, "body_shapes"):
            raise RuntimeError("'SlipInjector' requires the Newton physics backend.")
        self._newton = env.sim.backend_manager
        self._binding = root_view.get_attribute("shape_material_mu", self._newton.get_model())[:, 0]
        body_ids = robot.find_bodies(c.feet, preserve_order=True)[0]
        self._shapes = [
            torch.tensor(root_view.body_shapes[i], dtype=torch.long) for i in robot.map_body_ids_to_backend(body_ids)
        ]
        self.sensor = env.scene.sensors[cfg.params.get("sensor_name", "contact_forces")]
        self.sensor_ids = self.sensor.find_bodies(c.feet, preserve_order=True)[0]
        seed = c.seed if c.seed is not None else (env.cfg.seed or 0)
        self.generator = torch.Generator(device=env.device).manual_seed(seed)
        n, f = env.num_envs, len(self._shapes)
        self.enabled = torch.zeros(n, dtype=torch.bool, device=env.device)
        self.onset_step = torch.full((n,), -1, dtype=torch.long, device=env.device)
        self.slip_step = torch.full((n,), -1, dtype=torch.long, device=env.device)
        """Episode step of the first observation that saw the first slip (-1: none yet)."""
        self.first_foot = torch.full((n,), -1, dtype=torch.long, device=env.device)
        self.active = torch.zeros(n, f, dtype=torch.bool, device=env.device)
        self.steps = torch.zeros(n, f, dtype=torch.long, device=env.device)
        self.mu = torch.zeros(n, f, device=env.device)
        self.count = torch.zeros(n, dtype=torch.long, device=env.device)
        """Slips started this episode."""

    def _write(self, env_ids: torch.Tensor, mu: torch.Tensor) -> None:
        from newton import ModelFlags  # noqa: PLC0415

        view = wp.to_torch(self._binding)
        rows = env_ids[:, None]
        for foot, shapes in enumerate(self._shapes):
            view[rows, shapes.to(view.device)] = mu[:, foot : foot + 1].expand(-1, len(shapes))
        self._newton.add_model_change(ModelFlags.SHAPE_PROPERTIES)

    def _nominal(self) -> torch.Tensor:
        c = self.slip_cfg
        try:
            return self._env.event_manager.get_term_cfg(c.nominal_event).func.foot_friction
        except (KeyError, ValueError, AttributeError):
            return torch.full_like(self.active, c.nominal_mu, dtype=torch.float)

    def reset(self, env_ids=None):
        # the reset's foot_friction event writes every foot's nominal friction again
        ids = torch.arange(self.num_envs, device=self.device)[env_ids if env_ids is not None else slice(None)]
        c, g, k = self.slip_cfg, self.generator, len(ids)
        self.enabled[ids] = torch.rand(k, device=self.device, generator=g) < c.p_event
        lo, hi = (round(t / self._env.step_dt) for t in c.onset_time_s)
        self.onset_step[ids] = torch.randint(lo, hi + 1, (k,), device=self.device, generator=g)
        self.slip_step[ids] = -1
        self.first_foot[ids] = -1
        self.active[ids] = False
        self.steps[ids] = 0
        self.count[ids] = 0

    def __call__(self, env: ManagerBasedRLEnv, env_ids, cfg, sensor_name: str = "contact_forces") -> None:
        c = self.slip_cfg
        touchdown = _t(self.sensor.compute_first_contact(env.step_dt))[:, self.sensor_ids].bool()
        contact = _t(self.sensor.data.net_forces_w)[:, self.sensor_ids].norm(dim=-1) > c.contact_threshold
        self.steps += self.active.long()
        end = self.active & (~contact | (self.steps * env.step_dt >= c.max_duration_s))
        # the first touchdown at or after the onset always slips, later ones with p_touchdown
        armed = self.enabled & (env.episode_length_buf >= self.onset_step)
        first = armed & (self.slip_step < 0)
        p = torch.where(first, 1.0, c.p_touchdown).unsqueeze(1)
        start = touchdown & ~self.active & armed.unsqueeze(1) & (torch.rand_like(self.mu) < p)
        new = first & start.any(dim=1)
        if new.any():
            # one foot for the first slip if several touch down at once
            pick = torch.argmax(start[new].float() + torch.rand_like(start[new].float()) * 0.5, dim=1)
            start[new] = False
            start[new.nonzero().squeeze(1), pick] = True
            self.first_foot[new] = pick
            self.slip_step[new] = env.episode_length_buf[new] + 1
        changed = (end | start).any(dim=1).nonzero().squeeze(-1)
        if len(changed) == 0:
            return
        # in place: buffers made here in inference mode could not be written by the next reset
        self.active.copy_((self.active & ~end) | start)
        self.steps[end | start] = 0
        self.count += start.sum(dim=1)
        lo, hi = c.mu_range
        self.mu.copy_(torch.where(start, lo + (hi - lo) * torch.rand_like(self.mu), self.mu))
        mu = torch.where(self.active, self.mu, self._nominal())
        self._write(changed, mu[changed])


def add_slip(env_cfg, cfg: SlipInjectorCfg, event_name: str = "slip", sensor_name: str = "contact_forces") -> None:
    """Add the injector to ``env_cfg`` in place, as an interval event run every policy step."""
    setattr(
        env_cfg.events,
        event_name,
        EventTermCfg(
            func=SlipInjector,
            mode="interval",
            interval_range_s=(0.0, 0.0),
            is_global_time=True,
            params={"cfg": cfg, "sensor_name": sensor_name},
        ),
    )
