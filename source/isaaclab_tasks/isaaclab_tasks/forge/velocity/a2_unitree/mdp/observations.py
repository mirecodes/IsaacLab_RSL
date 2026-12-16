# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation terms of Unitree's A2 velocity task.

Ported from ``src/tasks/velocity/mdp/observations.py`` of https://github.com/unitreerobotics/unitree_rl_mjlab
(Apache-2.0, commit 9a8e131).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor, RayCaster

    from .events import randomize_encoder_bias


def phase(env: ManagerBasedRLEnv, period: float, command_name: str, command_threshold: float = 0.1) -> torch.Tensor:
    """Gait clock ``(sin, cos)(2 pi t / period)`` with ``t`` the time since the episode start; ``(0, 0)`` at a
    command of ``command_threshold`` or less (``|v_xy^cmd| + |w_z^cmd|``)."""
    angle = (env.episode_length_buf * env.step_dt) % period / period * 2.0 * torch.pi
    clock = torch.stack((torch.sin(angle), torch.cos(angle)), dim=1)
    command = env.command_manager.get_command(command_name)
    moving = torch.linalg.norm(command[:, :2], dim=1) + torch.abs(command[:, 2]) > command_threshold
    return clock * moving.unsqueeze(1)


def joint_pos_rel_biased(
    env: ManagerBasedEnv, event_name: str = "encoder_bias", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """``q - q^0 + b`` [rad]: joint positions as the encoders report them, with the constant offset ``b`` drawn by
    :class:`~.events.randomize_encoder_bias`."""
    asset: Articulation = env.scene[asset_cfg.name]
    term: randomize_encoder_bias = env.event_manager.get_term_cfg(event_name).func
    return asset.data.joint_pos.torch - asset.data.default_joint_pos.torch + term.bias


def foot_height(env: ManagerBasedEnv, sensor_names: list[str], miss_value: float = 1.0) -> torch.Tensor:
    """Height [m] of each foot centre above the highest terrain point under its ray ring (one value per sensor).

    Unitree's ``TerrainHeightSensor`` with its default ``min`` reduction; a ray without a hit counts as
    ``miss_value`` (its ``max_distance``).
    """
    heights = []
    for name in sensor_names:
        sensor: RayCaster = env.scene.sensors[name]
        clearance = sensor.data.pos_w.torch[:, 2:3] - sensor.data.ray_hits_w.torch[..., 2]
        clearance = torch.where(torch.isfinite(clearance), clearance, miss_value)
        heights.append(clearance.min(dim=-1).values)
    return torch.stack(heights, dim=1)


def foot_air_time(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Time [s] since each foot left the ground (zero while in contact)."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    return sensor.data.current_air_time.torch[:, sensor_cfg.body_ids]


def foot_contact(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg, threshold: float = 1.0) -> torch.Tensor:
    """1 for each foot whose net contact force exceeds ``threshold`` [N], else 0."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    return (sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids].norm(dim=-1) > threshold).float()


def foot_contact_forces(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """``sign(F) log(1 + |F|)`` of the net contact force [N] on each foot, world frame, flattened."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids].flatten(start_dim=1)
    return torch.sign(forces) * torch.log1p(torch.abs(forces))
