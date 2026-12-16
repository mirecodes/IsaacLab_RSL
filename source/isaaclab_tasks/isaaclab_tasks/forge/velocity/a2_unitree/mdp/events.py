# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Domain-randomization events of Unitree's A2 velocity task (``dr.geom_friction`` and ``dr.encoder_bias`` of
mjlab v1.6.0)."""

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
    """Set the friction coefficient of all feet of an environment to one value drawn uniformly from
    ``friction_range``.

    Copied from ``a2_velocity/mdp/events.py`` and cut to the shared uniform draw. Newton (MuJoCo-Warp) only: the
    contact friction is ``max(mu_foot, mu_ground)``, so the ground friction must lie below ``friction_range`` for
    the foot value to take effect.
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
        backend_body_ids = asset.map_body_ids_to_backend(asset_cfg.body_ids)
        shapes = [shape for body_id in backend_body_ids for shape in root_view.body_shapes[body_id]]
        self._foot_shapes = torch.tensor(shapes, dtype=torch.long, device=env.device)
        self.foot_friction = torch.zeros(env.num_envs, device=env.device)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | slice | None,
        friction_range: tuple[float, float],
        asset_cfg: SceneEntityCfg,
    ) -> None:
        from newton import ModelFlags  # noqa: PLC0415

        if env_ids is None:
            env_ids = slice(None)
        num_envs = len(range(env.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
        samples = math_utils.sample_uniform(*friction_range, (num_envs,), env.device)
        self.foot_friction[env_ids] = samples

        friction_view = wp.to_torch(self._friction_binding)
        env_rows = env_ids if isinstance(env_ids, slice) else env_ids[:, None]
        friction_view[env_rows, self._foot_shapes] = samples[:, None].expand(-1, len(self._foot_shapes))
        self._newton_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)


class randomize_encoder_bias(ManagerTermBase):
    """Draw one constant encoder offset [rad] per joint from ``bias_range``; the simulation is not changed.

    The offsets are kept in :attr:`bias` and added by :func:`~.observations.joint_pos_rel_biased`.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        asset: Articulation = env.scene[cfg.params["asset_cfg"].name]
        self.bias = torch.zeros(env.num_envs, asset.num_joints, device=env.device)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | slice | None,
        bias_range: tuple[float, float],
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self.bias[env_ids] = math_utils.sample_uniform(*bias_range, self.bias[env_ids].shape, env.device)
