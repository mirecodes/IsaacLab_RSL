# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Danger- and fault-dependent rewards of the recovery policy, and the fall termination.

``danger_scaled``, ``steady_base_rate``, ``still_base``, ``terminated_by`` and ``fall_tilt_contact`` are copied from
``fault_signal/mdp/signal.py`` (2026-11-30), with the signal :math:`s` replaced by the danger :math:`d`.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from isaaclab_tasks.core.velocity.mdp.rewards import feet_air_time

from .signals import EVENT, FAULT_TYPES, MOTOR, SLIP, STUCK_TYPE, _signals, danger, leg_of

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg


def _t(x):
    return getattr(x, "torch", x)


# -- danger (risk) terms


def danger_scaled(
    env: ManagerBasedRLEnv,
    term_func,
    term_params: dict,
    gain: float,
    bias: float = 1.0,
    power: float = 1.0,
    event_name: str = EVENT,
) -> torch.Tensor:
    """``term_func(env, **term_params)`` times :math:`b + g\\, d^p`. Nested :class:`SceneEntityCfg` values in
    ``term_params`` are not resolved by the reward manager; the wrapped terms take none."""
    return term_func(env, **term_params) * (bias + gain * danger(env, event_name) ** power)


def feet_air_time_scaled(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, threshold: float, event_name: str = EVENT
) -> torch.Tensor:
    """The stock ``feet_air_time`` (gated by the reduced command) times :math:`1 - d`: no reward, and no penalty for
    short steps, once the robot is told to keep its feet down."""
    return feet_air_time(env, command_name, sensor_cfg, threshold) * (1.0 - danger(env, event_name))


def steady_base_rate(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    """:math:`\\exp(-(\\omega_x^2 + \\omega_y^2) / \\sigma^2)`: 1 when the base does not roll or pitch (whatever its
    tilt, so a slope is fine)."""
    ang = _t(env.scene["robot"].data.root_ang_vel_b)
    return torch.exp(-(ang[:, :2] ** 2).sum(dim=1) / std**2)


def still_base(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    """:math:`\\exp(-(v_x^2 + v_y^2) / \\sigma^2)` of the base velocity in the base frame: 1 when standing still."""
    vel = _t(env.scene["robot"].data.root_lin_vel_b)
    return torch.exp(-(vel[:, :2] ** 2).sum(dim=1) / std**2)


class nominal_pose(ManagerTermBase):
    """:math:`d^p \\exp(-\\sum_j w_j (q_j - q_{0,j})^2 / (\\sigma^2 \\sum_j w_j))`, :math:`w_j = 1 - \\max_k
    g_{leg(j),k}`: back to the default joint pose, except on legs with a real fault."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        legs = _signals(env, cfg.params.get("event_name", EVENT)).legs
        names = [leg_of(j) for j in env.scene["robot"].joint_names]
        assert set(names) <= set(legs), f"joint legs {set(names)} not in {legs}"
        self.joint_leg = torch.tensor([legs.index(x) for x in names], device=env.device)

    def __call__(self, env: ManagerBasedRLEnv, std: float, power: float = 1.0, event_name: str = EVENT):
        robot = env.scene["robot"]
        signals = _signals(env, event_name)
        w = 1.0 - signals.flagged()[:, self.joint_leg]
        err = (_t(robot.data.joint_pos) - _t(robot.data.default_joint_pos)) ** 2
        mean = (w * err).sum(dim=1) / w.sum(dim=1).clamp(min=1e-3)
        return signals.danger() ** power * torch.exp(-mean / std**2)


def stance_unflagged(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
    power: float = 1.0,
    event_name: str = EVENT,
) -> torch.Tensor:
    """:math:`d^p \\sum_i (1 - f_i) c_i / \\sum_i (1 - f_i)`, :math:`f_i = \\max_k g_{i,k}`: share of the feet without
    a fault signal that are in contact (fewer flight phases), ``sensor_cfg`` feet in the signal's leg order."""
    signals = _signals(env, event_name)
    forces = _t(env.scene.sensors[sensor_cfg.name].data.net_forces_w)[:, sensor_cfg.body_ids]
    contact = (forces.norm(dim=-1) > threshold).float()
    w = 1.0 - signals.flagged()
    return signals.danger() ** power * (w * contact).sum(dim=1) / w.sum(dim=1).clamp(min=1e-3)


# -- leg-fault terms


class unload_flagged(ManagerTermBase):
    """:math:`\\sum_i \\max(g_{i,motor}, g_{i,slip}) \\lVert F_i \\rVert / (m g)`, a penalty (negative weight): the
    load on a foot whose motor is weak or which slips, as a share of the robot's weight. A stuck foot is left out: it
    has to push against the trap to come free (:class:`stuck_pull`)."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        signals = _signals(env, cfg.params.get("event_name", EVENT))
        sensor_cfg: SceneEntityCfg = cfg.params["sensor_cfg"]
        sensor = env.scene.sensors[sensor_cfg.name]
        feet = [leg_of(sensor.body_names[i]) for i in sensor_cfg.body_ids]
        assert feet == signals.legs, f"sensor feet {feet} differ from the signal legs {signals.legs}"
        # env 0's total mass (the base-mass randomization changes it by a few percent)
        self.weight = float(_t(env.scene["robot"].data.body_mass)[0].sum()) * 9.81

    def __call__(self, env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, event_name: str = EVENT) -> torch.Tensor:
        signals = _signals(env, event_name)
        load = _t(env.scene.sensors[sensor_cfg.name].data.net_forces_w)[:, sensor_cfg.body_ids].norm(dim=-1)
        fault = signals.fault()
        flag = torch.maximum(fault[:, :, MOTOR], fault[:, :, SLIP])
        return (flag * load).sum(dim=1) / self.weight


def hazard_free(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    types: list[str],
    in_contact: bool = False,
    threshold: float = 1.0,
    event_name: str = EVENT,
) -> torch.Tensor:
    """:math:`1 - \\max_i e_i`, :math:`e_i = \\max_{k \\in types} g_{i,k}`, times the foot's contact :math:`c_i` with
    ``in_contact``: 1 on every step without a fault of ``types`` (or with the faulty foot off the ground), 0 else
    (``sensor_cfg`` feet in the signal's leg order). A reward, not a penalty on the hazard: the same gradient, but a
    penalty per second would pay for falling early to end it."""
    signals = _signals(env, event_name)
    exposed = signals.fault()[:, :, [FAULT_TYPES.index(t) for t in types]].amax(dim=2)
    if in_contact:
        forces = _t(env.scene.sensors[sensor_cfg.name].data.net_forces_w)[:, sensor_cfg.body_ids]
        exposed = exposed * (forces.norm(dim=-1) > threshold).float()
    return 1.0 - exposed.amax(dim=1)


def retreat(
    env: ManagerBasedRLEnv, slip_event: str = "slip", speed: float = 0.5, by_exposure: bool = False
) -> torch.Tensor:
    """:math:`\\mathbb 1[\\exists i: g_{i,slip}]\\, \\mathrm{clip}(v \\cdot \\hat u / v_0, 0, 1)`: while a foot is in
    the slip patch, the base speed towards the point the robot came from (:attr:`random_slip.safe`, world frame),
    full at ``speed`` :math:`v_0` [m/s]. Back to where it was safe, whatever direction that is, not "walk backwards".
    ``by_exposure``: times the accumulated exposure :math:`e` (:attr:`recovery_signals.exposure`), so one short slip
    pays little and many slipping feet for long pay fully."""
    slip = env.event_manager.get_term_cfg(slip_event).func
    data = env.scene["robot"].data
    to_safe = slip.safe - _t(data.root_pos_w)[:, :2]
    along = (_t(data.root_lin_vel_w)[:, :2] * to_safe).sum(dim=1) / to_safe.norm(dim=1).clamp(min=1e-3)
    out = slip.active.any(dim=1).float() * (along / speed).clamp(0.0, 1.0)
    return out * _signals(env).exposure if by_exposure else out


def slip_speed(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
    event_name: str = EVENT,
) -> torch.Tensor:
    """:math:`\\sum_i g_{i,slip} c_i \\lVert v_{i,xy} \\rVert` [m/s]: the slipping foot's horizontal speed while it
    touches the ground (``asset_cfg`` / ``sensor_cfg`` feet in the signal's leg order), a penalty: do not let it slide.
    Only in contact: a slip now lasts seconds, and the foot's swing speed is not a slide."""
    signals = _signals(env, event_name)
    vel = _t(env.scene[asset_cfg.name].data.body_link_lin_vel_w)[:, asset_cfg.body_ids, :2].norm(dim=-1)
    forces = _t(env.scene.sensors[sensor_cfg.name].data.net_forces_w)[:, sensor_cfg.body_ids]
    contact = (forces.norm(dim=-1) > threshold).float()
    return (signals.fault()[:, :, SLIP] * contact * vel).sum(dim=1)


def stuck_pull(
    env: ManagerBasedRLEnv, stuck_event: str = "foot_stuck", angle_deg: float = 20.0, event_name: str = EVENT
) -> torch.Tensor:
    """:math:`g_{i,stuck} \\min(f_a / F_{esc}, 1) \\exp(-\\theta^2 / \\theta_0^2)`: the robot's force on the trap
    :math:`f = -F` pulls along the escape axis :math:`\\hat c` (the calf at the onset), :math:`f_a = f \\cdot \\hat c`,
    :math:`\\theta` the angle between :math:`f` and :math:`\\hat c`, :math:`\\theta_0` = ``angle_deg``. Shapes the pull
    that frees the foot (the injector frees it only when the pull stays inside its cone above :math:`F_{esc}`)."""
    signals = _signals(env, event_name)
    if signals._stuck_leg is None:
        return torch.zeros(env.num_envs, device=env.device)
    stuck = env.event_manager.get_term_cfg(stuck_event).func
    pull = -stuck.force
    along = (pull * stuck.cone_axis).sum(dim=-1)
    cos = along / pull.norm(dim=-1).clamp(min=1e-6)
    angle = torch.acos(cos.clamp(-1.0, 1.0))
    shaped = (along / stuck.escape_force.clamp(min=1.0)).clamp(0.0, 1.0) * torch.exp(
        -(angle**2) / math.radians(angle_deg) ** 2
    )
    flag = signals.fault()[stuck.rows, signals._stuck_leg[stuck.foot], STUCK_TYPE]
    return flag * shaped


def fault_recovered(
    env: ManagerBasedRLEnv,
    bonus: tuple[float, float, float],
    term_name: str = "fall",
    event_name: str = EVENT,
    stuck_decay_s: float | None = None,
    stuck_event: str = "foot_stuck",
) -> torch.Tensor:
    """One-time bonus on the step a real fault ends without a fall: :math:`\\sum_{i,k} e_{i,k} b_k`, :math:`b` per
    type (motor healthy again, foot pulled free, slip over). With a weight of :math:`1 / \\Delta t` the bonus is
    paid as :math:`b_k` in total. ``stuck_decay_s`` :math:`\\tau`: the stuck bonus times :math:`e^{-t / \\tau}`,
    :math:`t` the time the foot was held [s], so a fast release pays more."""
    signals = _signals(env, event_name)
    per_type = torch.tensor(bonus, device=env.device).expand(env.num_envs, 1, -1).clone()
    if stuck_decay_s is not None and signals._stuck_leg is not None:
        held = env.episode_length_buf - env.event_manager.get_term_cfg(stuck_event).func.stuck_step
        per_type[:, 0, STUCK_TYPE] *= torch.exp(-held.clamp(min=0).float() * env.step_dt / stuck_decay_s)
    paid = (signals.ended.float() * per_type).sum(dim=(1, 2))
    return paid * (~env.termination_manager.get_term(term_name)).float()


# -- crouch (ablation)


class crouch_height(ManagerTermBase):
    """:math:`d^p \\exp(-((h - \\kappa \\bar h) / (0.1 \\bar h))^2)`: the base lowered to ``ratio`` :math:`\\kappa`
    of its walking height. :math:`h` is the base height above the mean foot height (not an absolute height, which
    is wrong on slopes); :math:`\\bar h` is a running mean of :math:`h` over robots with :math:`d < 0.05`, so no
    robot-specific value is needed."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.feet = env.scene["robot"].find_bodies(cfg.params["feet"], preserve_order=True)[0]
        self.walk_height = None

    def __call__(
        self, env: ManagerBasedRLEnv, feet: list[str], ratio: float = 0.85, power: float = 1.0, event_name: str = EVENT
    ):
        data = env.scene["robot"].data
        h = _t(data.root_pos_w)[:, 2] - _t(data.body_pos_w)[:, self.feet, 2].mean(dim=1)
        d = danger(env, event_name)
        calm = d < 0.05
        if calm.any():
            mean = h[calm].mean()
            self.walk_height = mean if self.walk_height is None else 0.99 * self.walk_height + 0.01 * mean
        if self.walk_height is None:
            return torch.zeros_like(h)
        ref = self.walk_height
        return d**power * torch.exp(-(((h - ratio * ref) / (0.1 * ref)) ** 2))


# -- termination


def terminated_by(env: ManagerBasedRLEnv, term_name: str) -> torch.Tensor:
    """1 on the step the termination term ``term_name`` fired, else 0."""
    return env.termination_manager.get_term(term_name).float()


def fall_tilt_contact(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float = 1.0, tilt_deg: float = 45.0
) -> torch.Tensor:
    """Fall: base tilt above ``tilt_deg`` while the bodies of ``sensor_cfg`` touch the terrain."""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = _t(sensor.data.net_forces_w_history)
    contact = (forces[:, :, sensor_cfg.body_ids].norm(dim=-1).amax(dim=1) > threshold).any(dim=1)
    gravity = _t(env.scene["robot"].data.projected_gravity_b)
    return contact & (-gravity[:, 2] < math.cos(math.radians(tilt_deg)))
