# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward terms from Miki et al. 2022 (Sec. S7).

Penalties return non-negative magnitudes; the sign lives in the reward weight, as elsewhere in Isaac Lab.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor, RayCaster

    from .actions import CPGJointPositionAction


def _saturated_tracking(projected: torch.Tensor, desired: torch.Tensor, std: float) -> torch.Tensor:
    """1 once ``projected`` reaches ``desired`` (>= 0), otherwise ``exp(-((projected - desired) / std)^2)``."""
    return torch.where(projected > desired, 1.0, torch.exp(-torch.square((projected - desired) / std)))


def track_lin_vel_saturated(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float = 1.0,
    zero_command_threshold: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """r_lv: reward the base velocity projected on the commanded direction, saturating at the commanded speed.

    For a zero command the reward is ``exp(-|v / std|^2)``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    v = asset.data.root_lin_vel_b.torch[:, :2]
    v_des = env.command_manager.get_command(command_name)[:, :2]
    speed_des = v_des.norm(dim=-1)
    direction = v_des / speed_des.clamp(min=1e-6).unsqueeze(-1)
    moving = _saturated_tracking((v * direction).sum(dim=-1), speed_des, std)
    standing = torch.exp(-torch.square(v / std).sum(dim=-1))
    return torch.where(speed_des > zero_command_threshold, moving, standing)


def track_ang_vel_saturated(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float = 1.0,
    zero_command_threshold: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """r_av: same form as :func:`track_lin_vel_saturated` for the yaw rate."""
    asset: Articulation = env.scene[asset_cfg.name]
    w = asset.data.root_ang_vel_b.torch[:, 2]
    w_des = env.command_manager.get_command(command_name)[:, 2]
    moving = _saturated_tracking(w * torch.sign(w_des), w_des.abs(), std)
    standing = torch.exp(-torch.square(w / std))
    return torch.where(w_des.abs() > zero_command_threshold, moving, standing)


def lin_vel_orthogonal_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """r_lvo: ``exp(-3 |v_o / std|^2)`` for the planar velocity orthogonal to the commanded direction."""
    asset: Articulation = env.scene[asset_cfg.name]
    v = asset.data.root_lin_vel_b.torch[:, :2]
    v_des = env.command_manager.get_command(command_name)[:, :2]
    direction = v_des / v_des.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    v_orthogonal = v - (v * direction).sum(dim=-1, keepdim=True) * direction
    return torch.exp(-3.0 * torch.square(v_orthogonal / std).sum(dim=-1))


def body_motion(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """r_b magnitude: ``1.25 v_z^2 + 0.4 |w_x| + 0.4 |w_y|``."""
    asset: Articulation = env.scene[asset_cfg.name]
    v_z = asset.data.root_lin_vel_b.torch[:, 2]
    w_xy = asset.data.root_ang_vel_b.torch[:, :2]
    return 1.25 * torch.square(v_z) + 0.4 * w_xy.abs().sum(dim=-1)


def foot_clearance(env: ManagerBasedRLEnv, sensor_names: list[str], threshold: float) -> torch.Tensor:
    """r_fc magnitude: number of feet whose highest surrounding terrain sample lies more than ``threshold`` below."""
    count = torch.zeros(env.num_envs, device=env.device)
    for name in sensor_names:
        sensor: RayCaster = env.scene.sensors[name]
        heights = sensor.data.ray_hits_w.torch[..., 2] - sensor.data.pos_w.torch[:, 2:3]
        heights = torch.nan_to_num(heights, nan=0.0, posinf=0.0, neginf=-1.0e3)
        count += (heights.max(dim=-1).values < -threshold).float()
    return count


def joint_upper_threshold_l2(
    env: ManagerBasedRLEnv, threshold: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """r_jc magnitude: ``sum (q - q_th)^2`` over the selected joints where ``q > q_th``."""
    asset: Articulation = env.scene[asset_cfg.name]
    excess = (asset.data.joint_pos.torch[:, asset_cfg.joint_ids] - threshold).clamp(min=0.0)
    return torch.square(excess).sum(dim=-1)


class action_second_difference_l2(ManagerTermBase):
    """Second-order part of r_s for any action: ``sum (a_t - 2 a_{t-1} + a_{t-2})^2``.

    Copied from ``forge/velocity/anymal_d_robust/mdp/rewards.py``. High-frequency jitter, where the action flips sign
    every step, scores four times its first difference. Before the first actions of an episode the history is zero,
    as in the action manager's ``prev_action``.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._prev_prev = torch.zeros_like(env.action_manager.action)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self._prev_prev[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        manager = env.action_manager
        second = manager.action - 2.0 * manager.prev_action + self._prev_prev
        # in place: a new tensor made under torch.inference_mode() could not be reset outside it
        self._prev_prev.copy_(manager.prev_action)
        return torch.square(second).sum(dim=1)


class leg_load_balance(ManagerTermBase):
    """Imbalance of the legs' share of the vertical foot load, averaged over about ``time_constant`` seconds.

    Each step the share of foot ``l`` is ``s_l = F_z,l / sum_k F_z,k`` (kept while no foot touches); ``bar s_l`` is its
    exponential moving average, reset to 1/4. Feet ordered (FL, FR, RL, RR) by ``sensor_cfg``.

    * ``mode="lateral"``: ``(bar s_FL - bar s_FR)^2 + (bar s_RL - bar s_RR)^2``, left against right.
    * ``mode="overall"``: ``sum_l (bar s_l - 1/4)^2``, every leg against an even split (front and back may differ
      when this term is weighted far below the lateral one).
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._alpha = env.step_dt / cfg.params["time_constant"]
        self._share = torch.full((env.num_envs, 4), 0.25, device=env.device)
        self._last = self._share.clone()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._share[ids] = 0.25
        self._last[ids] = 0.25

    def __call__(
        self, env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, mode: str, time_constant: float
    ) -> torch.Tensor:
        sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
        fz = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, 2].clamp(min=0.0)
        total = fz.sum(dim=1, keepdim=True)
        # in place: tensors made under torch.inference_mode() could not be reset outside it
        self._last.copy_(torch.where(total > 1.0, fz / total.clamp(min=1e-6), self._last))
        self._share.add_(self._alpha * (self._last - self._share))
        s = self._share
        if mode == "lateral":
            return torch.square(s[:, 0] - s[:, 1]) + torch.square(s[:, 2] - s[:, 3])
        return torch.square(s - 0.25).sum(dim=1)


def cpg_phase_advance(env: ManagerBasedRLEnv, action_name: str = "joint_pos") -> torch.Tensor:
    """Mean over legs of the positive part of the clipped phase action, ``mean_l max(0, dphi_l / s)`` in [0, 1].

    0 at or below the base frequency, 1 when every leg runs at the upper frequency bound.
    """
    term: CPGJointPositionAction = env.action_manager.get_term(action_name)
    return (term.delta_phase / term.cfg.phase_offset_scale).clamp(min=0.0).mean(dim=-1)


def joint_target_smoothness(env: ManagerBasedRLEnv, action_name: str = "joint_pos") -> torch.Tensor:
    """r_s magnitude: squared first and second differences of the joint position targets [rad^2]."""
    term: CPGJointPositionAction = env.action_manager.get_term(action_name)
    first = term.processed_actions - term.prev_joint_targets
    second = term.processed_actions - 2.0 * term.prev_joint_targets + term.prev_prev_joint_targets
    return torch.square(first).sum(dim=-1) + torch.square(second).sum(dim=-1)


def feet_slip_l2(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 1.0,
) -> torch.Tensor:
    """r_slip magnitude: ``sum |v_foot|^2`` over feet in contact."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    in_contact = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids].norm(dim=-1) > threshold
    foot_vel = asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids]
    return (torch.square(foot_vel).sum(dim=-1) * in_contact).sum(dim=-1)


"""
Fu et al. 2021 energy reward.
"""


def lin_vel_x_error_l1(
    env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """``|v_x - v_x^target|`` [m/s]: forward speed error in the base frame."""
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    return torch.abs(asset.data.root_lin_vel_b.torch[:, 0] - command[:, 0])


def lin_vel_y_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """``v_y^2`` [m^2/s^2]: squared lateral velocity in the base frame."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_lin_vel_b.torch[:, 1])


def ang_vel_z_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """``w_yaw^2`` [rad^2/s^2]: squared yaw rate in the base frame."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_ang_vel_b.torch[:, 2])


def joint_deviation_l1_slow(
    env: ManagerBasedRLEnv,
    command_name: str,
    speed_scale: float = 1.0,
    deadband: float = 0.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """``sum max(|q - q_0| - deadband, 0) * clip(1 - |v_cmd_xy| / speed_scale, 0, 1)`` [rad]: the joint-pose pull,
    full at a zero command and fading linearly to nothing at ``speed_scale`` [m/s] and above (user's design,
    2026-11-27). Within ``deadband`` [rad] of the default a joint is free (2026-11-29: room for balancing steps)."""
    asset: Articulation = env.scene[asset_cfg.name]
    deviation = (
        asset.data.joint_pos.torch[:, asset_cfg.joint_ids] - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    )
    speed = torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    excess = (torch.abs(deviation) - deadband).clamp(min=0.0)
    return excess.sum(dim=1) * (1.0 - speed / speed_scale).clamp(0.0, 1.0)


def flat_orientation_l2_slow(
    env: ManagerBasedRLEnv,
    command_name: str,
    speed_scale: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """``(g_x^2 + g_y^2) * clip(1 - |v_cmd_xy| / speed_scale, 0, 1)``: the base tilt (gravity direction in the base
    frame, unit vector), full at a zero command and fading linearly to nothing at ``speed_scale`` [m/s] and above
    (user's design, 2026-12-15: the walker leaned forward over its front feet while standing, and no term saw a
    constant tilt)."""
    asset: Articulation = env.scene[asset_cfg.name]
    tilt = torch.sum(torch.square(asset.data.projected_gravity_b.torch[:, :2]), dim=1)
    speed = torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
    return tilt * (1.0 - speed / speed_scale).clamp(0.0, 1.0)


def feet_air_time_always(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """The stock ``feet_air_time`` without its zero below a 0.1 m/s command (user, 2026-12-15: keep the term on while
    standing, no explicit stepping reward).

    At a touch-down, per foot: ``t_air - threshold`` [s] above a 0.1 m/s command (stock); ``min(t_air, threshold)``
    at or below it, because the stock form is negative for every swing shorter than ``threshold`` and would pay the
    standing robot for keeping its feet down."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time.torch[:, sensor_cfg.body_ids]
    walking = torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1, keepdim=True) > 0.1
    per_foot = torch.where(walking, last_air_time - threshold, last_air_time.clamp(max=threshold))
    return torch.sum(per_foot * first_contact, dim=1)


class exp_kernel(ManagerTermBase):
    """``exp(-x / sigma)`` of a non-negative penalty term ``x = term_func(env, **term_params)``: 1 at ``x = 0``,
    0.37 at ``x = sigma``, so the weighted term lies in ``[0, weight]`` (user, 2026-12-15: bounded rewards).

    ``term_func`` is a reward function or a :class:`ManagerTermBase` class. The reward manager does not resolve
    :class:`SceneEntityCfg` values nested in ``term_params``; they are resolved here.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        func, params = cfg.params["term_func"], cfg.params["term_params"]
        for value in params.values():
            # a second resolve of a name pattern raises; skip a cfg that already holds its ids
            if isinstance(value, SceneEntityCfg) and value.body_ids == slice(None) and value.joint_ids == slice(None):
                value.resolve(env.scene)
        self._term = None
        if isinstance(func, type) and issubclass(func, ManagerTermBase):
            self._term = func(RewardTermCfg(func=func, weight=1.0, params=params), env)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if self._term is not None:
            self._term.reset(env_ids)

    def __call__(self, env: ManagerBasedRLEnv, term_func, term_params: dict, sigma: float) -> torch.Tensor:
        value = (self._term or term_func)(env, **term_params)
        return torch.exp(-value / sigma)


def mechanical_power(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """``tau^T q_dot`` [W]: summed joint mechanical power, signed as in Fu et al. 2021 (Eq. 5)."""
    asset: Articulation = env.scene[asset_cfg.name]
    torque = asset.data.applied_torque.torch[:, asset_cfg.joint_ids]
    return torch.sum(torque * asset.data.joint_vel.torch[:, asset_cfg.joint_ids], dim=1)
