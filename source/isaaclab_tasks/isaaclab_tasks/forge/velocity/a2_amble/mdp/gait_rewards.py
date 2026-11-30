# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gait rewards of Walk These Ways (Margolis & Agrawal 2022, ``go1_gym/envs/rewards/corl_rewards.py``), driven by
this task's CPG clock instead of a commanded gait (``REPORT.md`` §3.5).

The clock phase ``phi`` of :class:`~.amble.AmbleCPGAction` (swing ``phi < 2 pi (1 - beta)``, then stance) is warped
as in Walk These Ways' ``_step_contact_targets``: stance onto ``p in [0, 0.5)``, swing onto ``[0.5, 1)``. The desired
contact state is the smoothed stance indicator

    d = Phi(p) (1 - Phi(p - 0.5)) + Phi(p - 1) (1 - Phi(p - 1.5)),   Phi = CDF of N(0, kappa).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .amble import AmbleCPGAction


def _t(x):
    return getattr(x, "torch", x)


def warped_phase(term: AmbleCPGAction) -> torch.Tensor:
    """Walk These Ways' warped foot phase: stance in ``[0, 0.5)`` (touchdown at 0), swing in ``[0.5, 1)``."""
    beta = term.cfg.duty_factor
    u = term.phase / (2.0 * math.pi)  # swing [0, 1 - beta), stance [1 - beta, 1)
    swing = u < 1.0 - beta
    stance_p = (u - (1.0 - beta)) / beta * 0.5
    swing_p = 0.5 + u / (1.0 - beta) * 0.5
    return torch.where(swing, swing_p, stance_p)


def desired_contact(env: ManagerBasedRLEnv, kappa: float, action_name: str = "joint_pos") -> torch.Tensor:
    """Smoothed desired contact state ``d`` in ``[0, 1]`` per leg (Walk These Ways, ``kappa_gait_probs`` = 0.07)."""
    p = warped_phase(env.action_manager.get_term(action_name))
    cdf = torch.distributions.Normal(0.0, kappa).cdf
    return cdf(p) * (1.0 - cdf(p - 0.5)) + cdf(p - 1.0) * (1.0 - cdf(p - 1.5))


def tracking_contacts_shaped_force(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, sigma: float, kappa: float
) -> torch.Tensor:
    """``(1/4) sum_l -(1 - d_l) (1 - exp(-|F_l|^2 / sigma))``: force on feet that should swing (non-positive)."""
    force = _t(env.scene.sensors[sensor_cfg.name].data.net_forces_w)[:, sensor_cfg.body_ids].norm(dim=-1)
    d = desired_contact(env, kappa)
    return -((1.0 - d) * (1.0 - torch.exp(-torch.square(force) / sigma))).mean(dim=-1)


def tracking_contacts_shaped_vel(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, sigma: float, kappa: float
) -> torch.Tensor:
    """``(1/4) sum_l -d_l (1 - exp(-|v_l|^2 / sigma))``: motion of feet that should stand (non-positive)."""
    vel = _t(env.scene[asset_cfg.name].data.body_lin_vel_w)[:, asset_cfg.body_ids].norm(dim=-1)
    d = desired_contact(env, kappa)
    return -(d * (1.0 - torch.exp(-torch.square(vel) / sigma))).mean(dim=-1)


def raibert_heuristic(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    stance_width: float,
    stance_length: float,
    command_name: str = "base_velocity",
    action_name: str = "joint_pos",
) -> torch.Tensor:
    """Squared foothold error [m^2] against Raibert targets in the base yaw frame (Walk These Ways).

    Nominal footholds ``(+-L/2, +-W/2)`` for (FL, FR, RL, RR), shifted by ``s * v * beta / f`` along x and
    ``s * (omega L / 2) * beta / f`` along y (sign flipped for the hind legs), with ``s = |1 - 2p| - 0.5`` from the
    warped phase. ``beta / f`` is the stance time; Walk These Ways' ``0.5 / f`` is the case ``beta`` = 0.5. The
    frequency ``f`` is the clock's current one, including the shared phase action.
    """
    asset = env.scene[asset_cfg.name]
    term: AmbleCPGAction = env.action_manager.get_term(action_name)
    rel = _t(asset.data.body_pos_w)[:, asset_cfg.body_ids] - _t(asset.data.root_pos_w).unsqueeze(1)
    n, legs = rel.shape[:2]
    yaw = yaw_quat(_t(asset.data.root_quat_w)).repeat_interleave(legs, 0)
    feet = quat_apply_inverse(yaw, rel.reshape(-1, 3)).view(n, legs, 3)[..., :2]

    command = env.command_manager.get_command(command_name)
    frequency = term.base_frequency + term.delta_phase[:, :1] / (2.0 * math.pi * env.step_dt)
    stance_time = term.cfg.duty_factor / frequency.clamp(min=1e-3)
    s = torch.abs(1.0 - 2.0 * warped_phase(term)) - 0.5
    x_nom = torch.tensor([0.5, 0.5, -0.5, -0.5], device=env.device) * stance_length
    y_nom = torch.tensor([0.5, -0.5, 0.5, -0.5], device=env.device) * stance_width
    hind_sign = torch.tensor([1.0, 1.0, -1.0, -1.0], device=env.device)
    x_des = x_nom + s * command[:, :1] * stance_time
    y_des = y_nom + s * (command[:, 2:3] * stance_length / 2.0) * stance_time * hind_sign
    return torch.square(feet[..., 0] - x_des).sum(-1) + torch.square(feet[..., 1] - y_des).sum(-1)
