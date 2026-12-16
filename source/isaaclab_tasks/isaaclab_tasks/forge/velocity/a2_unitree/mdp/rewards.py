# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward terms of Unitree's A2 velocity task.

Ported from ``src/tasks/velocity/mdp/rewards.py`` of https://github.com/unitreerobotics/unitree_rl_mjlab
(Apache-2.0, commit 9a8e131). Penalties return non-negative magnitudes; the sign lives in the reward weight.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.utils.math import matrix_from_quat
from isaaclab.utils.string import resolve_matching_names_values

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor

from .observations import foot_height


def command_speed(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """``|v_xy^cmd| + |w_z^cmd|``: the command size that Unitree's terms compare with their thresholds."""
    command = env.command_manager.get_command(command_name)
    return torch.linalg.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])


def track_linear_velocity(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """``exp(-(|v_xy^cmd - v_xy|^2 + 2 v_z^2) / std^2)`` in the base frame (the commanded ``v_z`` is zero)."""
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    actual = asset.data.root_lin_vel_b.torch
    error = torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1) + 2.0 * torch.square(actual[:, 2])
    return torch.exp(-error / std**2)


def track_angular_velocity(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """``exp(-((w_z^cmd - w_z)^2 + 0.05 (w_x^2 + w_y^2)) / std^2)`` in the base frame."""
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    actual = asset.data.root_ang_vel_b.torch
    error = torch.square(command[:, 2] - actual[:, 2]) + 0.05 * torch.sum(torch.square(actual[:, :2]), dim=1)
    return torch.exp(-error / std**2)


def base_ang_vel_xy_w_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """``w_x^2 + w_y^2`` of the base in the world frame (Unitree's ``body_angular_velocity_penalty`` on
    ``base_link``; Isaac Lab's ``ang_vel_xy_l2`` uses the base frame)."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_w.torch[:, :2]), dim=1)


def angular_momentum_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """``|L|^2`` of the whole robot about its centre of mass, world frame [kg^2 m^4 / s^2].

    Unitree reads MuJoCo's ``subtreeangmom`` sensor on ``base_link``. There is no such sensor here, so the same
    quantity is summed over the links: ``L = sum_i m_i (r_i - r_c) x v_i + R_i I_i R_i^T w_i``, with the link
    inertia ``I_i`` taken in the link's centre-of-mass frame.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    data = asset.data
    mass = data.body_mass.torch.unsqueeze(-1)  # [N, B, 1]
    pos = data.body_com_pos_w.torch  # [N, B, 3]
    com = (mass * pos).sum(dim=1, keepdim=True) / mass.sum(dim=1, keepdim=True)
    orbital = torch.cross(pos - com, mass * data.body_com_lin_vel_w.torch, dim=-1)
    rot = matrix_from_quat(data.body_com_quat_w.torch)  # [N, B, 3, 3]
    inertia_w = rot @ data.body_inertia.torch.unflatten(-1, (3, 3)) @ rot.transpose(-1, -2)
    spin = (inertia_w @ data.body_com_ang_vel_w.torch.unsqueeze(-1)).squeeze(-1)
    return torch.sum(torch.square((orbital + spin).sum(dim=1)), dim=1)


class variable_posture(ManagerTermBase):
    """``exp(-mean_j((q_j - q_j^0)^2 / std_j^2))`` with a per-joint ``std`` chosen by the command size.

    ``std_standing`` below ``walking_threshold``, ``std_walking`` up to ``running_threshold``, ``std_running``
    above; each maps joint-name patterns to a tolerance [rad]. The command size is :func:`command_speed`.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset: Articulation = env.scene[cfg.params.get("asset_cfg", SceneEntityCfg("robot")).name]
        self._std = []
        for key in ("std_standing", "std_walking", "std_running"):
            _, _, values = resolve_matching_names_values(cfg.params[key], asset.joint_names)
            self._std.append(torch.tensor(values, device=env.device, dtype=torch.float32))

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        std_standing: dict[str, float],
        std_walking: dict[str, float],
        std_running: dict[str, float],
        command_name: str,
        walking_threshold: float,
        running_threshold: float,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        asset: Articulation = env.scene[asset_cfg.name]
        speed = command_speed(env, command_name).unsqueeze(1)
        standing, walking, running = self._std
        std = torch.where(speed < walking_threshold, standing, torch.where(speed < running_threshold, walking, running))
        error = torch.square(asset.data.joint_pos.torch - asset.data.default_joint_pos.torch)
        return torch.exp(-torch.mean(error / std**2, dim=1))


def feet_gait(
    env: ManagerBasedRLEnv,
    period: float,
    offset: list[float],
    threshold: float,
    command_threshold: float,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Share of the feet whose contact state matches the gait clock; zero at a command of ``command_threshold``
    or less.

    Foot ``i`` should stand while ``(t / period + offset_i) mod 1 < threshold``, with ``t`` the time since the
    episode start. ``offset`` follows the body order of ``sensor_cfg``.
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0
    global_phase = (env.episode_length_buf * env.step_dt / period).unsqueeze(1)
    leg_phase = (global_phase + torch.as_tensor(offset, device=env.device).view(1, -1)) % 1.0
    reward = ((leg_phase < threshold) == is_contact).float().mean(dim=1)
    return reward * (command_speed(env, command_name) > command_threshold)


def feet_clearance(
    env: ManagerBasedRLEnv,
    target_height: float,
    command_name: str,
    command_threshold: float,
    sensor_names: list[str],
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """``sum_feet |h_foot - target_height| |v_foot,xy|``; zero at a command of ``command_threshold`` or less.

    ``h_foot`` is :func:`~.observations.foot_height`; ``sensor_names`` and the bodies of ``asset_cfg`` name the
    feet in the same order.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    speed = torch.linalg.norm(asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2], dim=-1)
    cost = torch.sum(torch.abs(foot_height(env, sensor_names) - target_height) * speed, dim=1)
    return cost * (command_speed(env, command_name) > command_threshold)


def feet_slip(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    contact_threshold: float = 1.0,
) -> torch.Tensor:
    """``sum |v_foot,xy|^2`` over the feet in contact; zero at a command of ``command_threshold`` or less."""
    asset: Articulation = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    in_contact = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids].norm(dim=-1) > contact_threshold
    speed_sq = torch.sum(torch.square(asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2]), dim=-1)
    return torch.sum(speed_sq * in_contact, dim=1) * (command_speed(env, command_name) > command_threshold)


def soft_landing(
    env: ManagerBasedRLEnv, command_name: str, command_threshold: float, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """``sum |F_foot|`` [N] over the feet that touched down in this step; zero at a command of
    ``command_threshold`` or less."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    force = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids].norm(dim=-1)
    first_contact = sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids]
    return torch.sum(force * first_contact, dim=1) * (command_speed(env, command_name) > command_threshold)


def stand_still(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """``sum_j (q_j - q_j^0)^2`` at a command of ``command_threshold`` or less, zero above."""
    asset: Articulation = env.scene[asset_cfg.name]
    deviation = asset.data.joint_pos.torch - asset.data.default_joint_pos.torch
    return torch.sum(torch.square(deviation), dim=1) * (command_speed(env, command_name) <= command_threshold)
