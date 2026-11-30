# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fault-signal teachers: the fast A2 and ANYmal D tasks plus a random fault signal that trades tracking for
survival (the user, 2026-11-30). See ``REPORT.md``."""

import dataclasses

import isaaclab.envs.mdp as mdp
from isaaclab.envs.mdp import UniformVelocityCommandCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from isaaclab_tasks.forge.fault_injector.foot_stuck import FootStuckInjectorCfg, add_foot_stuck
from isaaclab_tasks.forge.fault_injector.injector import MotorFaultInjectorCfg, add_motor_faults
from isaaclab_tasks.forge.velocity.a2_velocity.robust_stock_env_cfg import A2RobustStockFootRayFastPrivilegedEnvCfg
from isaaclab_tasks.forge.velocity.anymal_d_robust.stock_env_cfg import (
    AnymalDRobustStockFootRayFastPrivilegedEnvCfg,
)

from . import mdp as task_mdp

LIN_VEL_X = (0.5, 2.0)
"""[m/s] Forward command, one per episode (the user, 2026-11-30: deploy commands are forward and turn only)."""
LIN_VEL_Y = (-0.2, 0.2)
"""[m/s] Lateral command: no harsh sideways commands."""
ANG_VEL_Z = (-1.0, 1.0)
"""[rad/s] Yaw-rate command."""

TRACKING_GAIN = -1.0
"""Tracking rewards times :math:`1 - s`: full at :math:`s = 0`, off at :math:`s = 1` (the user: in proportion)."""
SURVIVAL_GAIN = 3.0
"""Survival rewards times :math:`1 + 3 s`: x4 at :math:`s = 1`, the factor the user gave for an imminent failure."""
ALIVE_WEIGHT = 0.5
"""Alive bonus per second at :math:`s = 0`; not in the base tasks. Half the forward-tracking weight (1.0), so at
:math:`s = 1` (x4, 2.0 per second) standing safely pays more than tracking perfectly did at :math:`s = 0`."""
FALL_WEIGHT = -200.0
"""Fall penalty, once (times the 0.02 s step: -4 at :math:`s = 0`, -16 at :math:`s = 1`); not in the base tasks."""


@configclass
class FaultSignalObsCfg(ObsGroup):
    """The fault signal, uncorrupted, as its own group (appended last to the actor and critic inputs, so that a
    checkpoint of the base task loads with zero weights on it)."""

    signal = ObsTerm(func=task_mdp.fault_signal, params={"event_name": "fault_signal"})

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


def apply_fault_signal(cfg) -> None:
    """In place: fixed commands, the signal event and observation, signal-scaled rewards, the tilt fall."""
    # one plain uniform command per episode (the fast tasks' terrain cap and speed curriculum are dropped)
    old = cfg.commands.base_velocity
    names = [f.name for f in dataclasses.fields(UniformVelocityCommandCfg) if f.name != "class_type"]
    kept = {name: getattr(old, name) for name in names}
    cfg.commands.base_velocity = UniformVelocityCommandCfg(**kept)
    cmd = cfg.commands.base_velocity
    cmd.ranges.lin_vel_x, cmd.ranges.lin_vel_y, cmd.ranges.ang_vel_z = LIN_VEL_X, LIN_VEL_Y, ANG_VEL_Z
    cmd.heading_command = False
    cmd.rel_heading_envs = 0.0
    cmd.rel_standing_envs = 0.0
    cmd.resampling_time_range = (1.0e6, 1.0e6)
    cfg.curriculum.lin_vel_x = None
    # the signal: a new target every 2-6 s, 0 half of the time, else U(0, 1); 0.25 s smoothing
    cfg.events.fault_signal = EventTerm(
        func=task_mdp.random_fault_signal,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        is_global_time=True,
        params={"p_zero": 0.5, "hold_s": (2.0, 6.0), "tau_s": 0.25, "fixed": None},
    )
    cfg.observations.fault = FaultSignalObsCfg()
    # tracking x (1 - s); survival x (1 + 3 s)
    for name in ("track_lin_vel_xy_exp", "track_ang_vel_z_exp"):
        term = getattr(cfg.rewards, name)
        setattr(
            cfg.rewards,
            name,
            RewTerm(
                func=task_mdp.signal_scaled,
                weight=term.weight,
                params={"term_func": term.func, "term_params": dict(term.params), "gain": TRACKING_GAIN},
            ),
        )
    cfg.rewards.alive = RewTerm(
        func=task_mdp.signal_scaled,
        weight=ALIVE_WEIGHT,
        params={"term_func": mdp.is_alive, "term_params": {}, "gain": SURVIVAL_GAIN},
    )
    cfg.rewards.fall = RewTerm(
        func=task_mdp.signal_scaled,
        weight=FALL_WEIGHT,
        params={"term_func": task_mdp.terminated_by, "term_params": {"term_name": "fall"}, "gain": SURVIVAL_GAIN},
    )
    # fall (the user's definition, unchanged): tilt above 45 deg while the base touches the terrain; replaces the
    # stock termination on any base contact
    contact = cfg.terminations.base_contact.params
    cfg.terminations.base_contact = None
    cfg.terminations.fall = DoneTerm(
        func=task_mdp.fall_tilt_contact,
        params={"sensor_cfg": contact["sensor_cfg"], "threshold": contact["threshold"], "tilt_deg": 45.0},
    )


CALM_TERMS = ("ang_vel_xy_l2", "lin_vel_z_l2", "action_rate_l2")
"""``-Calm``: base penalties scaled by :math:`1 + 3 s` (base roll-pitch rate, vertical speed, action rate)."""
CALM_WEIGHT = 1.0
"""``-Calm``: weight of each steadiness reward (base roll-pitch rate, base level), times :math:`s`. Together up to 2.0
per second at :math:`s = 1`, more than the tracking they replace (1.0 + 0.5); v1's penalties alone were too small
to change the gait (v1 at 1000 iterations still walked at 0.65 (ANYmal D) / 0.82 (A2) of the command at s = 1)."""
CALM_RATE_STD = 0.5
"""[rad/s] Roll-pitch rate at which ``calm_rate`` is :math:`e^{-1}` (v1 walks at 0.6-0.9 rms)."""
CALM_LEVEL_STD = 0.1
"""Projected-gravity xy norm at which ``calm_level`` is :math:`e^{-1}` (about 6 deg of tilt)."""


def apply_calm(cfg) -> None:
    """In place, after :func:`apply_fault_signal`: balance penalties that grow with :math:`s` (2026-11-30, the
    user's "the higher the signal, the better it should balance"; v1 still walked at 0.6 of the command at s = 1)."""
    for name in CALM_TERMS:
        term = getattr(cfg.rewards, name, None)
        if term is None or term.weight == 0.0:
            continue
        setattr(
            cfg.rewards,
            name,
            RewTerm(
                func=task_mdp.signal_scaled,
                weight=term.weight,
                params={"term_func": term.func, "term_params": dict(term.params), "gain": SURVIVAL_GAIN},
            ),
        )
    for name, func, std in (
        ("calm_rate", task_mdp.steady_base_rate, CALM_RATE_STD),
        ("calm_level", task_mdp.level_base, CALM_LEVEL_STD),
    ):
        setattr(
            cfg.rewards,
            name,
            RewTerm(
                func=task_mdp.signal_scaled,
                weight=CALM_WEIGHT,
                params={"term_func": func, "term_params": {"std": std}, "gain": 1.0, "bias": 0.0},
            ),
        )


STILL_WEIGHT = 1.0
"""``-Still``: weight of ``calm_still`` (times :math:`s`), the forward-tracking weight it replaces at :math:`s = 1`."""
STILL_STD = 0.25
"""[m/s] Horizontal base speed at which ``calm_still`` is :math:`e^{-1}`."""


def apply_still(cfg) -> None:
    """In place, after :func:`apply_calm`: a reward for a still base, times :math:`s` (2026-11-30: A2 ``-Calm``, even
    with the steadiness weights x3, still walked at 0.8 of the command at s = 1, while ANYmal D ``-Calm`` stopped)."""
    cfg.rewards.calm_still = RewTerm(
        func=task_mdp.signal_scaled,
        weight=STILL_WEIGHT,
        params={"term_func": task_mdp.still_base, "term_params": {"std": STILL_STD}, "gain": 1.0, "bias": 0.0},
    )


P_FAULT = 0.4
"""``-Real``: share of episodes with a permanent motor fault (power out or power loss, one joint, onset 2-8 s)."""
P_STUCK = 0.4
"""``-Real``: share of episodes with a stuck foot (onset 2-8 s, until pulled free); drawn apart from the motor fault."""


def apply_real_faults(cfg, actuator: str, stuck: FootStuckInjectorCfg | None) -> None:
    """In place, after :func:`apply_fault_signal`: real faults drive the signal (2026-11-30, after the random-signal
    policies learned to stop at a high :math:`s`): the motor-fault and stuck-foot injectors (``stuck`` None: motor
    only), and ``from_faults`` on the signal event (:func:`task_mdp.real_fault_level`)."""
    add_motor_faults(cfg, MotorFaultInjectorCfg(p_fault=P_FAULT), actuator=actuator)
    if stuck is not None:
        stuck.p_stuck = P_STUCK
        add_foot_stuck(cfg, stuck)
    # add_motor_faults puts its labels under the group name ``fault``; the policy's ``fault`` group is the signal
    cfg.observations.fault = FaultSignalObsCfg()
    cfg.events.fault_signal.params["from_faults"] = True


@configclass
class A2FaultSignalEnvCfg(A2RobustStockFootRayFastPrivilegedEnvCfg):
    """A2 fast privileged task (``a2_footray_fast_s0``) with the fault signal."""

    def __post_init__(self):
        super().__post_init__()
        apply_fault_signal(self)


@configclass
class AnymalDFaultSignalEnvCfg(AnymalDRobustStockFootRayFastPrivilegedEnvCfg):
    """ANYmal D fast privileged task (``anymal_d_footray_fast_s0``) with the fault signal."""

    def __post_init__(self):
        super().__post_init__()
        apply_fault_signal(self)


@configclass
class A2FaultSignalCalmEnvCfg(A2FaultSignalEnvCfg):
    """:class:`A2FaultSignalEnvCfg` with balance penalties that grow with the signal (:func:`apply_calm`)."""

    def __post_init__(self):
        super().__post_init__()
        apply_calm(self)


@configclass
class AnymalDFaultSignalCalmEnvCfg(AnymalDFaultSignalEnvCfg):
    """:class:`AnymalDFaultSignalEnvCfg` with balance penalties that grow with the signal (:func:`apply_calm`)."""

    def __post_init__(self):
        super().__post_init__()
        apply_calm(self)


@configclass
class A2FaultSignalStillEnvCfg(A2FaultSignalCalmEnvCfg):
    """:class:`A2FaultSignalCalmEnvCfg` plus a reward for a still base (:func:`apply_still`)."""

    def __post_init__(self):
        super().__post_init__()
        apply_still(self)


@configclass
class A2FaultSignalStillRealEnvCfg(A2FaultSignalStillEnvCfg):
    """:class:`A2FaultSignalStillEnvCfg` with the signal driven by real faults (:func:`apply_real_faults`)."""

    def __post_init__(self):
        super().__post_init__()
        apply_real_faults(self, "base_legs", FootStuckInjectorCfg())


@configclass
class AnymalDFaultSignalCalmRealEnvCfg(AnymalDFaultSignalCalmEnvCfg):
    """:class:`AnymalDFaultSignalCalmEnvCfg` with the signal driven by real motor faults (:func:`apply_real_faults`).

    No stuck foot: on ANYmal D the stuck-foot anchor shakes the joints (rms joint acceleration 875 vs 186 rad/s^2
    without a fault, 201 with a motor fault; 2026-11-30), and the first fine-tune with it collapsed (action std
    0.4 -> 1.2, joint-acceleration penalty x15, NaN at iteration 12540)."""

    def __post_init__(self):
        super().__post_init__()
        apply_real_faults(self, "legs", None)
