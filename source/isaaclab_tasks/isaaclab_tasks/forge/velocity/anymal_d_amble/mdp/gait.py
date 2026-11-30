# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Walk These Ways gait clock, clock observation and gait rewards (Margolis & Agrawal 2022), for a fixed gait.

Copied from ``velocity/a2_amble/mdp/gait_rewards.py`` and changed (``REPORT.md`` §3): the phase comes from a clock
in time instead of a CPG action, as in Walk These Ways (``_step_contact_targets``),

    u_l = frac(f t - t_l),   t = episode time,  t_l = lift-off time of leg l as a share of the cycle,

so the leg swings for ``u_l < 1 - beta`` and stands for the rest. The warped phase maps stance onto ``p in [0, 0.5)``
(touchdown at 0) and swing onto ``[0.5, 1)``; the desired contact is the smoothed stance indicator
``d = Phi(p)(1 - Phi(p - 0.5)) + Phi(p - 1)(1 - Phi(p - 1.5))``, ``Phi`` the CDF of ``N(0, kappa)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _t(x):
    return getattr(x, "torch", x)


def warped_phase(env: ManagerBasedRLEnv, frequency: float, liftoff: tuple[float, ...], duty: float) -> torch.Tensor:
    """Walk These Ways' warped foot phase per leg: stance in ``[0, 0.5)``, swing in ``[0.5, 1)``. (num_envs, legs)."""
    t = (env.episode_length_buf.float() * env.step_dt).unsqueeze(1)
    u = torch.remainder(frequency * t - torch.tensor(liftoff, device=env.device), 1.0)
    swing = u < 1.0 - duty
    return torch.where(swing, 0.5 + u / (1.0 - duty) * 0.5, (u - (1.0 - duty)) / duty * 0.5)


def desired_contact(env: ManagerBasedRLEnv, frequency: float, liftoff: tuple[float, ...], duty: float, kappa: float):
    """Smoothed desired contact state ``d`` in ``[0, 1]`` per leg."""
    p = warped_phase(env, frequency, liftoff, duty)
    cdf = torch.distributions.Normal(0.0, kappa).cdf
    return cdf(p) * (1.0 - cdf(p - 0.5)) + cdf(p - 1.0) * (1.0 - cdf(p - 1.5))


def clock_inputs(env: ManagerBasedRLEnv, frequency: float, liftoff: tuple[float, ...], duty: float) -> torch.Tensor:
    """Walk These Ways' ``clock_inputs``: ``sin(2 pi p_l)`` of the warped phase, one per leg."""
    return torch.sin(2.0 * torch.pi * warped_phase(env, frequency, liftoff, duty))


def tracking_contacts_shaped_force(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    sigma: float,
    kappa: float,
    frequency: float,
    liftoff: tuple[float, ...],
    duty: float,
) -> torch.Tensor:
    """``(1/4) sum_l -(1 - d_l)(1 - exp(-|F_l|^2 / sigma))``: force on feet that should swing (non-positive)."""
    force = _t(env.scene.sensors[sensor_cfg.name].data.net_forces_w)[:, sensor_cfg.body_ids].norm(dim=-1)
    d = desired_contact(env, frequency, liftoff, duty, kappa)
    return -((1.0 - d) * (1.0 - torch.exp(-torch.square(force) / sigma))).mean(dim=-1)


def tracking_contacts_shaped_vel(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sigma: float,
    kappa: float,
    frequency: float,
    liftoff: tuple[float, ...],
    duty: float,
) -> torch.Tensor:
    """``(1/4) sum_l -d_l(1 - exp(-|v_l|^2 / sigma))``: motion of feet that should stand (non-positive)."""
    vel = _t(env.scene[asset_cfg.name].data.body_lin_vel_w)[:, asset_cfg.body_ids].norm(dim=-1)
    d = desired_contact(env, frequency, liftoff, duty, kappa)
    return -(d * (1.0 - torch.exp(-torch.square(vel) / sigma))).mean(dim=-1)


def raibert_heuristic(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    stance_width: float,
    stance_length: float,
    frequency: float,
    liftoff: tuple[float, ...],
    duty: float,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """Squared foothold error [m^2] against Raibert targets in the base yaw frame (Walk These Ways).

    Nominal footholds ``(+-L/2, +-W/2)`` for (front left, front right, hind left, hind right), shifted by
    ``s v_x T_st`` along x and ``s (omega L / 2) T_st`` along y (sign flipped for the hind legs), with
    ``s = |1 - 2p| - 0.5`` and ``T_st = duty / f`` the stance time (Walk These Ways' ``0.5 / f`` at duty 0.5).
    """
    asset = env.scene[asset_cfg.name]
    rel = _t(asset.data.body_pos_w)[:, asset_cfg.body_ids] - _t(asset.data.root_pos_w).unsqueeze(1)
    n, legs = rel.shape[:2]
    yaw = yaw_quat(_t(asset.data.root_quat_w)).repeat_interleave(legs, 0)
    feet = quat_apply_inverse(yaw, rel.reshape(-1, 3)).view(n, legs, 3)[..., :2]
    command = env.command_manager.get_command(command_name)
    stance_time = duty / frequency
    s = torch.abs(1.0 - 2.0 * warped_phase(env, frequency, liftoff, duty)) - 0.5
    x_nom = torch.tensor([0.5, 0.5, -0.5, -0.5], device=env.device) * stance_length
    y_nom = torch.tensor([0.5, -0.5, 0.5, -0.5], device=env.device) * stance_width
    hind_sign = torch.tensor([1.0, 1.0, -1.0, -1.0], device=env.device)
    x_des = x_nom + s * command[:, :1] * stance_time
    y_des = y_nom + s * (command[:, 2:3] * stance_length / 2.0) * stance_time * hind_sign
    return torch.square(feet[..., 0] - x_des).sum(-1) + torch.square(feet[..., 1] - y_des).sum(-1)
