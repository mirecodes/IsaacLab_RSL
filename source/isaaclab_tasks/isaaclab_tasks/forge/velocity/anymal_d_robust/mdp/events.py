# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Event terms for the Miki et al. 2022 teacher (copied from ``forge/velocity/go2_velocity/mdp/events.py``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp

from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.utils import math as math_utils

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv


class randomize_foot_friction(ManagerTermBase):
    """Sample one friction coefficient per foot, occasionally from a low range to induce slippage.

    Each foot draws from ``low_friction_range`` with probability ``low_friction_prob`` and otherwise from a normal
    distribution N(``friction_mean``, ``friction_std``) clipped to [``friction_min``, ``friction_max``]
    (Lee et al. 2020, Table S2: N(0.7, 0.2), clipped at 0.1). The sampled values are kept in :attr:`foot_friction`
    for the privileged observation.

    Newton (MuJoCo-Warp) only: the contact friction is ``max(mu_foot, mu_ground)``, so the ground
    friction must be set below ``low_friction_range`` for the foot value to take effect.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        asset: Articulation = env.scene[asset_cfg.name]
        root_view = getattr(asset, "_root_view", None)
        if root_view is None or not hasattr(root_view, "body_shapes"):
            raise RuntimeError("'randomize_foot_friction' requires the Newton physics backend.")

        self._newton_manager = env.sim.backend_manager
        self._friction_binding = root_view.get_attribute("shape_material_mu", self._newton_manager.get_model())[:, 0]
        # shape indices of each selected foot, in asset_cfg.body_ids order
        backend_body_ids = asset.map_body_ids_to_backend(asset_cfg.body_ids)
        self._foot_shapes = [torch.tensor(root_view.body_shapes[i], dtype=torch.long) for i in backend_body_ids]
        self.foot_friction = torch.zeros(env.num_envs, len(self._foot_shapes), device=env.device)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | slice | None,
        friction_mean: float,
        friction_std: float,
        friction_min: float,
        low_friction_range: tuple[float, float],
        low_friction_prob: float,
        asset_cfg: SceneEntityCfg,
        friction_max: float = float("inf"),
    ) -> None:
        from newton import ModelFlags  # noqa: PLC0415

        if env_ids is None:
            env_ids = slice(None)
        num_envs = len(range(env.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
        size = (num_envs, len(self._foot_shapes))
        nominal = (friction_mean + friction_std * torch.randn(size, device=env.device)).clamp(
            friction_min, friction_max
        )
        low = math_utils.sample_uniform(*low_friction_range, size, env.device)
        samples = torch.where(torch.rand(size, device=env.device) < low_friction_prob, low, nominal)
        self.foot_friction[env_ids] = samples

        friction_view = wp.to_torch(self._friction_binding)
        env_rows = env_ids if isinstance(env_ids, slice) else env_ids[:, None]
        for foot, shapes in enumerate(self._foot_shapes):
            shapes = shapes.to(env.device)
            friction_view[env_rows, shapes] = samples[:, foot : foot + 1].expand(-1, len(shapes))
        self._newton_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)


def follow_camera(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    env_index: int = 0,
    offset: tuple[float, float, float] = (2.5, -2.5, 1.5),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Interval event (every step): point the visualizer cameras (e.g. the ``--video`` recorder) at one robot.

    The terrain spans hundreds of meters and robots change tiles at every reset, so a fixed camera mostly shows
    empty tiles. Without a visualizer (training without ``--video``) this does nothing.
    """
    visualizers = getattr(env.sim, "_visualizers", [])
    if not visualizers:
        return
    asset: Articulation = env.scene[asset_cfg.name]
    target = asset.data.root_pos_w.torch[env_index].tolist()
    eye = [t + o for t, o in zip(target, offset)]
    for visualizer in visualizers:
        visualizer.set_camera_view(eye, target)


def _random_directions(n: int, device: str) -> torch.Tensor:
    """``n`` unit vectors, uniform on the sphere."""
    v = torch.randn(n, 3, device=device)
    return v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6)


class random_push_pulses(ManagerTermBase):
    """Short external pushes on a body: off for a random gap, then on for a random duration, in a random direction.

    Interval event called every step (``interval_range_s=(0.0, 0.0)``). Each push draws a force direction and a
    torque direction uniformly on the sphere, and magnitudes uniformly from [0, ``force_max``] and
    [0, ``torque_max``]; both stay constant for the push and are zero between pushes. Written to the permanent
    wrench composer, so ``external_wrench_b`` observes them. An episode starts with a gap.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._time_left = torch.zeros(env.num_envs, device=env.device)

    def _sample(self, low_high: tuple[float, float], n: int) -> torch.Tensor:
        return math_utils.sample_uniform(*low_high, (n,), self._env.device)

    def _write(self, env_ids: torch.Tensor, forces: torch.Tensor, torques: torch.Tensor) -> None:
        asset_cfg: SceneEntityCfg = self.cfg.params["asset_cfg"]
        asset: Articulation = self._env.scene[asset_cfg.name]
        asset.permanent_wrench_composer.set_forces_and_torques_index(
            forces=forces[:, None], torques=torques[:, None], body_ids=asset_cfg.body_ids, env_ids=env_ids
        )

    def reset(self, env_ids=None) -> None:
        all_ids = torch.arange(self._env.num_envs, device=self._env.device)
        env_ids = all_ids[env_ids] if isinstance(env_ids, slice) else all_ids if env_ids is None else env_ids
        env_ids = torch.as_tensor(env_ids, device=self._env.device)
        if len(env_ids) == 0:
            return
        zeros = torch.zeros(len(env_ids), 3, device=self._env.device)
        self._write(env_ids, zeros, zeros)
        self._active[env_ids] = False
        self._time_left[env_ids] = self._sample(self.cfg.params["gap_range_s"], len(env_ids))

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        force_max: float,
        torque_max: float,
        duration_range_s: tuple[float, float],
        gap_range_s: tuple[float, float],
        asset_cfg: SceneEntityCfg,
    ) -> None:
        self._time_left -= env.step_dt
        due = self._time_left <= 0.0
        ending = (due & self._active).nonzero().flatten()
        starting = (due & ~self._active).nonzero().flatten()
        if len(ending) > 0:
            zeros = torch.zeros(len(ending), 3, device=env.device)
            self._write(ending, zeros, zeros)
            self._active[ending] = False
            self._time_left[ending] = self._sample(gap_range_s, len(ending))
        if len(starting) > 0:
            n = len(starting)
            forces = _random_directions(n, env.device) * self._sample((0.0, force_max), n)[:, None]
            torques = _random_directions(n, env.device) * self._sample((0.0, torque_max), n)[:, None]
            self._write(starting, forces, torques)
            self._active[starting] = True
            self._time_left[starting] = self._sample(duration_range_s, n)


class joint_range_logger(ManagerTermBase):
    """Log the range of motion of joint groups to the episode log (wandb ``Gait/range_<group>``) at each reset.

    Interval event called every step (``interval_range_s=(0.0, 0.0)``); changes nothing in the simulation. Per
    episode and joint, range = max - min of the joint angle [rad]; the logged value is its mean over the group's
    joints and over the episodes ending at that reset that lasted at least ``min_episode_s`` (shorter ones, mostly
    early falls, would pull the range down).

    ``joint_groups`` maps a group name to a joint-name regex, e.g. ``{"calf": ".*_calf_joint"}``.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        asset: Articulation = env.scene[cfg.params.get("asset_cfg", SceneEntityCfg("robot")).name]
        self._asset = asset
        self._groups = {name: asset.find_joints(regex)[0] for name, regex in cfg.params["joint_groups"].items()}
        shape = (env.num_envs, asset.num_joints)
        self._min = torch.full(shape, torch.inf, device=env.device)
        self._max = torch.full(shape, -torch.inf, device=env.device)
        self._steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids=None) -> None:
        env_ids = slice(None) if env_ids is None else env_ids
        long_enough = self._steps[env_ids] * self._env.step_dt >= self.cfg.params.get("min_episode_s", 2.0)
        if long_enough.any():
            span = (self._max[env_ids] - self._min[env_ids])[long_enough]
            log = self._env.extras.setdefault("log", {})
            for name, ids in self._groups.items():
                log[f"Gait/range_{name}"] = span[:, ids].mean().item()
        self._min[env_ids] = torch.inf
        self._max[env_ids] = -torch.inf
        self._steps[env_ids] = 0

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        joint_groups: dict[str, str],
        min_episode_s: float = 2.0,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> None:
        q = self._asset.data.joint_pos.torch
        torch.minimum(self._min, q, out=self._min)
        torch.maximum(self._max, q, out=self._max)
        self._steps += 1
