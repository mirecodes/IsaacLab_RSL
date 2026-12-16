# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Curriculum terms of Unitree's A2 velocity task (``src/tasks/velocity/mdp/curriculums.py`` of unitree_rl_mjlab,
commit 9a8e131)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.terrains import TerrainImporter


def terrain_levels_vel(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Move a robot one terrain level up when it walked more than half a tile, and one down when it walked less
    than half of ``|v_xy^cmd| x episode length``.

    Isaac Lab's ``terrain_levels_vel`` plus Unitree's freeze at the first reset, where the walked distance is
    meaningless and the levels must stay within ``max_init_terrain_level``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain
    command = env.command_manager.get_command(command_name)
    distance = torch.linalg.norm(asset.data.root_pos_w.torch[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
    move_up = distance > terrain.cfg.terrain_generator.size[0] / 2
    move_down = distance < torch.linalg.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
    move_down *= ~move_up
    if env.common_step_counter == 0:
        move_up = torch.zeros_like(move_up)
        move_down = torch.zeros_like(move_down)
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


def commands_vel(
    env: ManagerBasedRLEnv, env_ids: Sequence[int], command_name: str, velocity_stages: list[dict]
) -> torch.Tensor:
    """Set the command ranges to those of the latest stage whose ``step`` (environment steps since the start of
    training) has been reached.

    Each stage is ``{"step": int, "lin_vel_x": (lo, hi), "lin_vel_y": (lo, hi), "ang_vel_z": (lo, hi)}``; a range
    left out keeps its current value. Returns the upper end of the forward range for logging.
    """
    ranges = env.command_manager.get_term(command_name).cfg.ranges
    for stage in velocity_stages:
        if env.common_step_counter >= stage["step"]:
            for key in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
                if stage.get(key) is not None:
                    setattr(ranges, key, stage[key])
    return torch.tensor(ranges.lin_vel_x[1], device=env.device)
