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
    distribution N(``friction_mean``, ``friction_std``) clipped below at ``friction_min`` (Lee et al. 2020,
    Table S2: N(0.7, 0.2), clipped at 0.1). The sampled values are kept in :attr:`foot_friction` for the privileged
    observation.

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
    ) -> None:
        from newton import ModelFlags  # noqa: PLC0415

        if env_ids is None:
            env_ids = slice(None)
        num_envs = len(range(env.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
        size = (num_envs, len(self._foot_shapes))
        nominal = (friction_mean + friction_std * torch.randn(size, device=env.device)).clamp(min=friction_min)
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
