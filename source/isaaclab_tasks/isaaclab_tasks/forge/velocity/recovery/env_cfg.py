# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Recovery policy: the fast privileged A2 and ANYmal D tasks with temporary faults, risk and leg-fault signals,
danger-dependent rewards, and mid-walk start states (the user, 2026-11-30). See ``REPORT.md``."""

import dataclasses

import isaaclab.envs.mdp as mdp
from isaaclab.envs.mdp import UniformVelocityCommandCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from isaaclab_tasks.forge.fault_injector.foot_stuck import FootStuckInjectorCfg, add_foot_stuck
from isaaclab_tasks.forge.fault_injector.injector import MotorFaultInjectorCfg, add_motor_faults
from isaaclab_tasks.forge.velocity.a2_velocity.robust_stock_env_cfg import (
    A2RobustStockFootRayFastBlindHipEnvCfg,
    A2RobustStockFootRayFastPrivilegedEnvCfg,
)
from isaaclab_tasks.forge.velocity.anymal_d_robust.stock_env_cfg import (
    AnymalDRobustStockFootRayFastBlindPoseEnvCfg,
    AnymalDRobustStockFootRayFastPrivilegedEnvCfg,
)

from . import mdp as task_mdp


@dataclasses.dataclass(frozen=True)
class RobotSpec:
    """Robot-specific names, kept apart from the method (Weekly #7)."""

    feet: tuple[str, ...]
    """Foot bodies; their order is the leg order of every per-leg signal and reward."""
    calves: tuple[str, ...] | None
    """Calf bodies of the stuck-foot injector (same order); None: no stuck foot."""
    actuator: str
    """Actuator group of the motor-fault injector."""
    bank: str
    """Start-state bank (``scripts/forge/recovery/record_states.py``), relative to the working directory."""


A2 = RobotSpec(
    feet=("FL_foot", "FR_foot", "RL_foot", "RR_foot"),
    calves=("FL_calf", "FR_calf", "RL_calf", "RR_calf"),
    actuator="base_legs",
    bank="logs/recovery/start_states/a2.pt",
)
ANYMAL_D = RobotSpec(
    feet=("LF_FOOT", "RF_FOOT", "LH_FOOT", "RH_FOOT"),
    # no stuck foot on ANYmal D: its anchor shook the joints (rms joint acceleration x4.7) and a fault_signal
    # fine-tune with it collapsed (fault_signal REPORT.md, 2026-11-30)
    calves=None,
    actuator="legs",
    bank="logs/recovery/start_states/anymal_d.pt",
)

# -- commands
LIN_VEL_X = (1.0, 1.5)
"""[m/s] Forward command: 1 m/s and above (the user, 2026-12-01; until v11 U(0, 1.5)), up to 1.5 m/s, which both fast
teachers track (A2 1.36, ANYmal D ``fast_s0`` 0.94-1.5)."""
LIN_VEL_Y = (0.0, 0.0)
"""[m/s] Lateral command: none (the user, 2026-12-01; until v11 U(-0.3, 0.3))."""
ANG_VEL_Z = (-0.2, 0.2)
"""[rad/s] Yaw-rate command: weak turns only (the user, 2026-12-01; until v11 U(-1, 1))."""

# -- terminations
FALL_TILT_DEG = 45.0
"""[deg] Fall: tilt above 45 deg while the base touches the terrain (fault_signal's). The only failure of this task
(the user, 2026-12-01): a stall labels failures of the default locomotion (``state_est/collect.py``), not here; v12-v13
ended stalls here too and lost the risk response."""

# -- faults (all temporary; the user, 2026-11-30)
ONSET_S = (1.0, 12.0)
"""[s] Fault onset after the reset. With 4-20 s faults many last until the 20 s time-out."""
FAULT_DURATION_S = (4.0, 20.0)
"""[s] Motor fault and slip duration (the user, 2026-12-01; 1-4 s motor and one-touchdown slips until v11: a slip of
~0.1 s was too short to react to, the slipping foot kept 0.52-0.56 of its load)."""
MOTOR_FAULT = MotorFaultInjectorCfg(p_fault=0.4, onset_time_s=ONSET_S, duration_s=FAULT_DURATION_S)
"""Power out or power loss (h ~ U[0.1, 0.6]) on one joint for 4-20 s, 40 % of episodes."""
STUCK = dict(p_stuck=0.3, onset_time_s=ONSET_S, duration_s=None, escape_cone_angle_deg=20.0, escape_force=(50.0, 150.0))
"""Stuck foot (3 modes), 30 % of episodes, held until pulled free along the leg (the user: no release by time). Cone
20 deg instead of 5 (with 5 deg the base policy never escaped and a 1500 N pull freed 41 / 190 feet; the cone sweep,
fault_injector report 20261102_cone_sweep, freed 1-10 % at 20-30 deg without trying) and F_esc U(50, 150) N instead
of U(100, 300) N: with 15 deg and the old force the A2 policies freed only 7-20 % of the stuck feet in 15 s."""
SLIP = dict(p_slip=0.4, onset_time_s=ONSET_S, duration_s=FAULT_DURATION_S, mu_range=(0.05, 0.15))
"""One foot at friction U(0.05, 0.15) for 4-20 s, 40 % of episodes (as the motor fault's share; my choice)."""

# -- signals
SIGNALS = dict(
    # d = 1 - exp(-0.5 sum_h w_h lambda_h), lambda_h = -ln(1 - p_h) / h: importance 10 : 4 : 1 for small p
    horizon_weights=(1.0, 0.8, 0.4),
    # per horizon, about 1.5 risk events per 20 s episode, 1-4 s long, level U(0.4, 1): rare but clear risk. v4
    # (0.15 /s, level U(0.1, 1)) walked slowly whatever the risk, partly through the slip-bonus exploit; v9 / v10
    # (0.1 /s) stopped at d = 1 but walked at 0.2-0.45 of the command at d = 0; v11 (0.075 /s with a signal history)
    # walked at 0.74-0.78 at d = 0 and stood (0.03-0.05) at d = 1
    risk_rate=0.075,
    risk_hold_s=(1.0, 4.0),
    risk_level=(0.4, 1.0),
    risk_tau_s=0.2,
    # observed noise (sigma_s, tau_s, sigma_l, tau_l, white std): a fast OU (0.05 s) and a slow OU (1 s) of equal std
    # plus white noise (the user: short and long periods). At full scale the risk noise has a total std of 0.2, so a
    # risk at 0 is seen in about [0, 0.4] and at 1 in about [0.6, 1] (the user: width ~0.4 at both ends; a single OU
    # with std 0.2 gave 5-95 % bands of [0.01, 0.40] and [0.60, 0.99])
    risk_noise=(0.14, 0.05, 0.14, 1.0, 0.05),
    # leg faults: an active fault shows U(0.6, 1.0) (a detector's confidence, ~0.8); about one plateau per 10 s, a
    # random (leg, type) hovering at U(0.3, 0.6) for 0.5-2 s whatever the truth (the user: "noise that hovers in the
    # middle"); noise amplitude ~0.3 at full scale (total std 0.15: fast and slow OU 0.1 each + white 0.04), so an
    # inactive signal reaches ~0.3, and ~0.5+ during a plateau
    active_level=(0.6, 1.0),
    plateau_rate=0.1,
    plateau_level=(0.3, 0.6),
    plateau_s=(0.5, 2.0),
    leg_tau_s=0.1,
    leg_noise=(0.1, 0.05, 0.1, 1.0, 0.04),
)
NOISE_CURRICULUM = dict(start=0.3, end=1.0, ramp_steps=4800)
"""Noise scale from 0.3 to 1.0 over 4800 policy steps of the process (200 iterations of 24 steps; the user: the noise
grows with training). For a long run, raise ``ramp_steps``
(Hydra: ``env.curriculum.signal_noise.params.ramp_steps``)."""

# -- rewards (per second; times the 0.02 s step)
PENALTY_GAIN = 3.0
"""Base penalties (vertical speed, roll-pitch rate, action rate) and the survival terms times 1 + 3 d (fault_signal)."""
ALIVE_WEIGHT = 0.5
FALL_WEIGHT = -200.0
BALANCE_POWER = 2.0
"""Still, rate, pose and stance grow with d^2: at d = 0.5 walking slower must still pay more than standing."""
STILL_WEIGHT, STILL_STD, STILL_POWER = 3.0, 0.25, 4.0
"""d^4 exp(-|v_xy|^2 / 0.25^2) [m/s]: standing still replaces the tracking reward (1.0 + 0.5) that fades with d. d^4
(not d^2): with d^2 standing already beat walking at v_eff at d = 0.5 (2.51 vs 2.27 per second, REPORT.md). Weight
3.0 (1.5 until v7: the robots still walked at half speed at d = 1)."""
RATE_WEIGHT, RATE_STD = 1.0, 0.5
"""d^2 exp(-|w_xy|^2 / 0.5^2) [rad/s]: no roll or pitch rate; the tilt itself is free (slopes)."""
POSE_WEIGHT, POSE_STD = 0.3, 0.3
"""d^2 exp(-mean_w (q - q0)^2 / 0.3^2) [rad]: back to the default pose, flagged legs excluded (the user: lower)."""
STANCE_WEIGHT = 0.5
"""d^2 x share of the unflagged feet in contact."""
UNLOAD_WEIGHT = -8.0
"""sum_i max(g_motor, g_slip) |F_i| / (m g): a faulty foot carrying a quarter of the weight costs 2.0 per second
(the user, 2026-11-30: stronger; -2.0 in v3-v5 and -4.0 in v6-v9 left the faulty motor leg at ~0.21-0.26 of the
weight, as the teachers' 0.22-0.25)."""
SLIP_SPEED_WEIGHT = -1.0
"""sum_i l_slip |v_foot,xy| [m/s]: a foot sliding at 0.5 m/s costs 0.5 per second."""
STUCK_PULL_WEIGHT, STUCK_PULL_ANGLE = 2.0, 20.0
"""g_stuck min(f_along / F_esc, 1) exp(-theta^2 / 20 deg^2): pulling along the leg, up to 2.0 per second (1.0 in v4:
the A2 policies freed no more feet than the teacher, 14 % vs 20 %)."""
RECOVERED_BONUS = (0.0, 5.0, 0.0)
"""Bonus per fault that ends without a fall (motor, stuck, slip), in total, paid with weight 1 / dt (dt = 0.02 s).
Only the freed stuck foot is paid (the user, 2026-11-30): a motor fault ends by time whatever the policy does (96-98 %
ended in every evaluation), so its bonus was a survival bonus only. No slip bonus: a slip starts at a touchdown
(2 %) and ends at lift-off, so a bonus per slip paid for stepping in place. long_a2_v4 farmed it: `recovered`
grew from 0.9 to 1.25 per second while forward tracking fell from 0.60 to 0.28 and the short-step penalty
(`feet_air_time`) grew (iterations 10300-11500). Surviving a slip is paid by the fall penalty."""
RECOVERED_WEIGHT = 50.0
SIGNAL_HISTORY = 10
"""Policy steps of signal history in the policy input (15 values each, 150 in all)."""
CROUCH_WEIGHT, CROUCH_RATIO = 1.0, 0.85
"""``-Crouch``: d exp(-((h - 0.85 h_walk) / 0.1 h_walk)^2), replacing the pose reward."""

# -- blind variant (``-Blind``, 2026-12-04)
BLIND_TRACK_SCALE = 0.25
"""Both tracking weights times 0.25 (lin 1.0 -> 0.25, yaw 0.5 -> 0.125): the user, 2026-12-04, "cut the speed reward
a lot" so that the risk response, not speed, dominates. Candidate 0.5 by Hydra."""
BLIND_FALL_WEIGHT = -50.0
"""v15f50 (2026-12-01): with -200 one fall cost ~10 per second of episode against ~1 of tracking, and v14 stood still
at every risk (ANYmal D quick, A2 long); -50 kept a graded response on both robots (d = 0 / 0.5 / 1: A2 0.75 / 0.37 /
0.01, ANYmal D 0.65 / 0.30 / 0.01 of the command). With the smaller tracking weight this matters more."""
A2_BLIND = dataclasses.replace(A2, bank="logs/recovery/start_states/a2_blind.pt")
ANYMAL_D_BLIND = dataclasses.replace(ANYMAL_D, bank="logs/recovery/start_states/anymal_d_blind.pt")
"""Start states recorded from the blind defaults (``a2_blind_hip01_long``, ``anymal_d_blind_pose_long``)."""

# -- clean and GP-risk variants (``-Blind-Clean``, ``-Blind-GP``; the user, 2026-12-07 after Weekly #9: "train with
# ground truth and little or no noise first", then the risk from the snapshot GP)
CLEAN_SIGNALS = dict(
    risk_noise=(0.0, 0.05, 0.0, 1.0, 0.0),
    leg_noise=(0.0, 0.05, 0.0, 1.0, 0.0),
    noise_scale=0.0,
    # leg signal = the ground truth smoothed by the 0.1 s lag (leg_tau_s): no detector confidence, no plateaus
    active_level=(1.0, 1.0),
    plateau_rate=0.0,
)
BLIND_TRACK = {"a2": (0.75, 0.375), "anymal_d": (1.0, 0.5)}
"""(lin, yaw) tracking weights of the chosen blind recovery runs: A2 ``long_a2_blind_t075_e001``, ANYmal D
``long_anymal_d_blind_t1`` (20261204_blind_recovery)."""
GP_PATH = "logs/state_est/v4/{robot}/gp_fall/model.pt"
"""Fall-only GP (``gp.py --fall_only``): with stalls labelled, a robot standing still with a command read risk
0.43 / 0.85 / 0.97 (A2) and the risk would latch on a stopped recovery robot."""


def apply_clean(cfg, robot: str) -> None:
    """In place, after :func:`apply_blind`: no signal noise, leg signals = smoothed ground truth, chosen tracking."""
    cfg.curriculum.signal_noise = None
    cfg.events.recovery_signals.params.update(CLEAN_SIGNALS)
    lin, yaw = BLIND_TRACK[robot]
    cfg.rewards.track_lin_vel_xy_exp.weight = lin
    cfg.rewards.track_ang_vel_z_exp.weight = yaw
    cfg.curriculum.danger_share = CurrTerm(func=task_mdp.danger_share, params={"threshold": 0.5})


def apply_gp(cfg, robot: str) -> None:
    """In place, after :func:`apply_clean`: risk = GP probability mean of the live state, its std as an input after
    the leg signals (zero-padded warm start from the clean run)."""
    cfg.events.recovery_signals.params["gp_path"] = GP_PATH.format(robot=robot)
    cfg.observations.risk.risk_std = ObsTerm(func=task_mdp.risk_std_obs)


@configclass
class RiskObsCfg(ObsGroup):
    """The signals as their own group, appended last to the actor and critic inputs (zero-padded warm start)."""

    # the noise is made in the signal event (coloured, folded into [0, 1]); none added here
    risk = ObsTerm(func=task_mdp.risk_obs)
    legs = ObsTerm(func=task_mdp.leg_obs)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True
        # the last 10 policy steps (0.2 s) of every signal: an MLP that sees one noisy sample cannot average the noise
        # and hedged (v10: 0.21-0.41 of the command at d = 0); with the history v11 walked at 0.74-0.78
        self.history_length = SIGNAL_HISTORY


@configclass
class LegObsCfg(ObsGroup):
    """``-Blind-Hidden``: the leg-fault signals alone (12 values, same history), for the actor and the critic."""

    legs = ObsTerm(func=task_mdp.leg_obs)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True
        self.history_length = SIGNAL_HISTORY


@configclass
class CriticRiskObsCfg(ObsGroup):
    """``-Blind-Hidden``: the clean risk the rewards read, for the critic only (the actor never sees it)."""

    risk = ObsTerm(func=task_mdp.risk_clean_obs)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


def apply_hidden_risk(cfg) -> None:
    """In place, after :func:`apply_clean`: the risk leaves the actor input (the user, 2026-12-10; w10 Q3). The actor
    gets the leg-fault signals (``legs``); the critic gets them and the clean risk (``risk``), because the rewards
    depend on a risk the actor's inputs do not determine (asymmetric actor-critic)."""
    cfg.observations.legs = LegObsCfg()
    cfg.observations.risk = CriticRiskObsCfg()


# -- hazard variant (``-Blind-Hidden``; the user, 2026-12-10)
RISK_UP_S, RISK_DOWN_S = 0.3, 1.0
"""[s] d rises to 1 within about 1 s of a fault's injection (0.63 at 0.3 s) and falls within 2-3 s after it, so the
robot walks again (my choice; w10 Q3: an exponential filter on the injected event)."""
HAZARD_FALL_WEIGHT = -50.0
"""Fall penalty without the (1 + 3 d) factor (the user: strong, whatever the risk): -1 per fall. With -100 and the
hazard-free pay at 6.0/s the policy stood still everywhere (hz_a2_r1, 2026-12-10), as v14 did with -200."""
HAZARD_PULL_WEIGHT = 1.0
"""``stuck_pull`` in the hazard variants (2.0 elsewhere)."""
HAZARD_PULL_ANGLE = 45.0
"""[deg] Width of the ``stuck_pull`` shaping (the injector's cone stays 20 deg): with 20 the term gave almost no
gradient away from the leg axis (0.022/s in hz_a2_b1, 37 % freed against 33 % for the default, which does not try)."""
RELEASE_DECAY_S = 3.0
"""[s] The release bonus (5) decays with the time the foot was held: 3.6 after 1 s, 0.9 after 5 s (the user,
2026-12-10: free the foot fast)."""
ESCAPE_WEIGHT = 0.5
"""Per second without a stuck foot. 2.0 (hz_a2_r1) made a fall forfeit too much future pay: the policy never walked."""
FOOT_OFF_WEIGHT = 1.0
"""Per second without a weak-motor or slipping foot on the ground (the user: a large penalty for touching down with
it): about the value of full tracking (~1.1). 4.0 (hz_a2_r1) stopped all walking; 1.0 still unloads the foot (0.24 ->
0.04-0.06 of the weight, hz_a2_r2a). Replaces ``unload`` (-8 x load share), which left the faulty leg loaded."""


def apply_hazard(cfg, robot: RobotSpec) -> None:
    """In place, after :func:`apply_hidden_risk`: the risk follows the injected faults instead of random events; the
    fall, alive and balance terms no longer depend on d; staying out of the hazard is paid per second."""
    cfg.events.recovery_signals.params.update(fault_risk=True, risk_tau_s=RISK_UP_S, risk_decay_s=RISK_DOWN_S)
    # balance and fall: constant, at the strength they had at d = 1 (fall: its own weight). Action rate: constant at
    # its base value (smooth actions are no safer in a fault, and lifting a foot needs a fast action)
    for name in ("lin_vel_z_l2", "ang_vel_xy_l2", "alive", "fall", "action_rate_l2"):
        term = getattr(cfg.rewards, name, None)
        if term is not None and term.func is task_mdp.danger_scaled:
            term.params.update(gain=0.0, bias=1.0 + PENALTY_GAIN if name.endswith("vel_z_l2") or "xy" in name else 1.0)
    cfg.rewards.fall.weight = HAZARD_FALL_WEIGHT
    # tracking at a constant weight towards v_eff = (1 - d) v_cmd: walking at d = 0 and standing at d = 1 pay the
    # same, so no term pays more inside a hazard than healthy walking does (the user, 2026-12-10). With still (3.0),
    # stance and nominal_pose a stuck robot earned ~5.3/s standing against ~3.2/s walking, and hz_a2_p3 freed 4 % of
    # the stuck feet; without them hz_a2_b1 freed 37 %. Stuck pull halved: pulling without freeing must not beat walking.
    for name in ("track_lin_vel_xy_exp", "track_ang_vel_z_exp"):
        getattr(cfg.rewards, name).params.update(gain=0.0)
    cfg.rewards.still = cfg.rewards.nominal_pose = None
    cfg.rewards.stance.weight = 0.0  # kept at weight 0: eval_recovery.py and render_recovery.py read its foot sensor
    if getattr(cfg.rewards, "stuck_pull", None) is not None:
        cfg.rewards.stuck_pull.weight = HAZARD_PULL_WEIGHT
        cfg.rewards.stuck_pull.params["angle_deg"] = HAZARD_PULL_ANGLE
        cfg.rewards.recovered.params["stuck_decay_s"] = RELEASE_DECAY_S
    # d^2 x "no roll-pitch rate" duplicates the constant ang_vel_xy_l2 x 4 (balance no longer depends on d)
    cfg.rewards.balance_rate = None
    feet_contact = SceneEntityCfg("contact_forces", body_names=list(robot.feet), preserve_order=True)
    if robot.calves is not None:
        cfg.rewards.escape = RewTerm(
            func=task_mdp.hazard_free, weight=ESCAPE_WEIGHT, params={"sensor_cfg": feet_contact, "types": ["stuck"]}
        )
    cfg.rewards.unload = None
    cfg.rewards.foot_off = RewTerm(
        func=task_mdp.hazard_free,
        weight=FOOT_OFF_WEIGHT,
        params={"sensor_cfg": feet_contact, "types": ["motor", "slip"], "in_contact": True},
    )


def _wrap(cfg, name: str, gain: float, bias: float = 1.0) -> None:
    """Replace reward ``name`` by itself times ``bias + gain d`` (no-op if the base task lacks it)."""
    term = getattr(cfg.rewards, name, None)
    if term is None or term.weight == 0.0:
        return
    setattr(
        cfg.rewards,
        name,
        RewTerm(
            func=task_mdp.danger_scaled,
            weight=term.weight,
            params={"term_func": term.func, "term_params": dict(term.params), "gain": gain, "bias": bias},
        ),
    )


def apply_recovery(cfg, robot: RobotSpec) -> None:
    """In place: command, faults, signals, start states, rewards and the fall termination."""
    feet = list(robot.feet)
    feet_contact = SceneEntityCfg("contact_forces", body_names=feet, preserve_order=True)
    feet_body = SceneEntityCfg("robot", body_names=feet, preserve_order=True)

    # command: v_eff = (1 - d) v_cmd for every term reading get_command; the policy observes v_cmd
    old = cfg.commands.base_velocity
    names = [f.name for f in dataclasses.fields(UniformVelocityCommandCfg) if f.name != "class_type"]
    cfg.commands.base_velocity = task_mdp.RiskScaledVelocityCommandCfg(**{n: getattr(old, n) for n in names})
    cmd = cfg.commands.base_velocity
    cmd.ranges.lin_vel_x, cmd.ranges.lin_vel_y, cmd.ranges.ang_vel_z = LIN_VEL_X, LIN_VEL_Y, ANG_VEL_Z
    cmd.heading_command = False
    cmd.rel_heading_envs = 0.0
    cfg.curriculum.lin_vel_x = None
    # the particle filter's warm start (easiest tiles only for the first 1000 iterations) restarts with every process,
    # so a fine-tune of the walking teacher would sit on the easiest tiles; quick_a2_v3 (300 iterations) logged level
    # 0 on every terrain type. The teachers already walk the whole map: no warm start.
    cfg.curriculum.terrain_particle_filter.params["warmup_iterations"] = 0
    cfg.curriculum.signal_noise = CurrTerm(func=task_mdp.signal_noise, params=dict(NOISE_CURRICULUM))
    cfg.observations.policy.velocity_commands.func = task_mdp.raw_command

    # faults, in event order: motor, stuck foot, slip; then the signals that read them
    add_motor_faults(cfg, MOTOR_FAULT, actuator=robot.actuator)
    stuck_event = None
    if robot.calves is not None:
        add_foot_stuck(cfg, FootStuckInjectorCfg(feet=feet, calves=list(robot.calves), **STUCK))
        stuck_event = "foot_stuck"
    cfg.events.slip = EventTerm(
        func=task_mdp.random_slip,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        is_global_time=True,
        params={"asset_cfg": feet_body, **SLIP},
    )
    cfg.events.recovery_signals = EventTerm(
        func=task_mdp.recovery_signals,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        is_global_time=True,
        params={"feet": feet, "stuck_event": stuck_event, **SIGNALS},
    )
    # mid-walk start states, after the stock root and joint resets
    cfg.events.start_state = EventTerm(
        func=task_mdp.reset_from_state_bank, mode="reset", params={"bank_path": robot.bank}
    )
    # the motor injector names its label group "fault"; labels are not a policy input here
    cfg.observations.fault = None
    if stuck_event is not None:
        cfg.observations.foot_stuck = None
    cfg.observations.risk = RiskObsCfg()

    # rewards: tracking reads v_eff and is weighted by (1 - d) (the user: lower the tracking weights with the risk);
    # air time x (1 - d); penalties and survival x (1 + 3 d). Leg-fault signals do not change these terms.
    for name in ("track_lin_vel_xy_exp", "track_ang_vel_z_exp"):
        _wrap(cfg, name, gain=-1.0)
    air = cfg.rewards.feet_air_time
    if air is not None:
        cfg.rewards.feet_air_time = RewTerm(
            func=task_mdp.feet_air_time_scaled, weight=air.weight, params=dict(air.params)
        )
    for name in ("lin_vel_z_l2", "ang_vel_xy_l2", "action_rate_l2"):
        _wrap(cfg, name, PENALTY_GAIN)
    # A2's joint-pose pull (faded by the command) only in nominal walking; nominal_pose takes over with d
    _wrap(cfg, "joint_deviation_l1", gain=-1.0)
    cfg.rewards.alive = RewTerm(
        func=task_mdp.danger_scaled,
        weight=ALIVE_WEIGHT,
        params={"term_func": mdp.is_alive, "term_params": {}, "gain": PENALTY_GAIN},
    )
    cfg.rewards.fall = RewTerm(
        func=task_mdp.danger_scaled,
        weight=FALL_WEIGHT,
        params={"term_func": task_mdp.terminated_by, "term_params": {"term_name": "fall"}, "gain": PENALTY_GAIN},
    )
    # balance: still and no roll-pitch rate; no level-base term (the user: a slope cannot be stood on level)
    for name, func, std, weight, power in (
        ("still", task_mdp.still_base, STILL_STD, STILL_WEIGHT, STILL_POWER),
        ("balance_rate", task_mdp.steady_base_rate, RATE_STD, RATE_WEIGHT, BALANCE_POWER),
    ):
        setattr(
            cfg.rewards,
            name,
            RewTerm(
                func=task_mdp.danger_scaled,
                weight=weight,
                params={
                    "term_func": func,
                    "term_params": {"std": std},
                    "gain": 1.0,
                    "bias": 0.0,
                    "power": power,
                },
            ),
        )
    cfg.rewards.nominal_pose = RewTerm(
        func=task_mdp.nominal_pose, weight=POSE_WEIGHT, params={"std": POSE_STD, "power": BALANCE_POWER}
    )
    cfg.rewards.stance = RewTerm(
        func=task_mdp.stance_unflagged,
        weight=STANCE_WEIGHT,
        params={"sensor_cfg": feet_contact, "power": BALANCE_POWER},
    )
    # per fault type: weak motor and slip -> unload that foot; slip -> stop the slide; stuck -> pull along the leg;
    # every fault that ends without a fall -> a bonus
    cfg.rewards.unload = RewTerm(
        func=task_mdp.unload_flagged, weight=UNLOAD_WEIGHT, params={"sensor_cfg": feet_contact}
    )
    cfg.rewards.slip_speed = RewTerm(
        func=task_mdp.slip_speed,
        weight=SLIP_SPEED_WEIGHT,
        params={"asset_cfg": feet_body, "sensor_cfg": feet_contact},
    )
    if stuck_event is not None:
        cfg.rewards.stuck_pull = RewTerm(
            func=task_mdp.stuck_pull,
            weight=STUCK_PULL_WEIGHT,
            params={"stuck_event": stuck_event, "angle_deg": STUCK_PULL_ANGLE},
        )
    cfg.rewards.recovered = RewTerm(
        func=task_mdp.fault_recovered, weight=RECOVERED_WEIGHT, params={"bonus": RECOVERED_BONUS}
    )

    # fall: tilt above 45 deg with base contact (fault_signal's), instead of any base contact
    contact = cfg.terminations.base_contact.params
    cfg.terminations.base_contact = None
    cfg.terminations.fall = DoneTerm(
        func=task_mdp.fall_tilt_contact,
        params={"sensor_cfg": contact["sensor_cfg"], "threshold": contact["threshold"], "tilt_deg": FALL_TILT_DEG},
    )


def apply_crouch(cfg, robot: RobotSpec) -> None:
    """In place, after :func:`apply_recovery`: a lowered base instead of the default pose (the user: crouch if it
    helps; an ablation)."""
    cfg.rewards.nominal_pose = None
    cfg.rewards.crouch = RewTerm(
        func=task_mdp.crouch_height,
        weight=CROUCH_WEIGHT,
        params={"feet": list(robot.feet), "ratio": CROUCH_RATIO, "power": BALANCE_POWER},
    )


@configclass
class A2RecoveryEnvCfg(A2RobustStockFootRayFastPrivilegedEnvCfg):
    """A2 fast privileged task (``a2_footray_fast_s0``) as the recovery policy's task."""

    def __post_init__(self):
        super().__post_init__()
        apply_recovery(self, A2)


@configclass
class AnymalDRecoveryEnvCfg(AnymalDRobustStockFootRayFastPrivilegedEnvCfg):
    """ANYmal D fast privileged task (``anymal_d_footray_fast_s1``) as the recovery policy's task."""

    def __post_init__(self):
        super().__post_init__()
        apply_recovery(self, ANYMAL_D)


def apply_blind(cfg) -> None:
    """In place, after :func:`apply_recovery`: tracking weights x ``BLIND_TRACK_SCALE``, fall ``BLIND_FALL_WEIGHT``."""
    for name in ("track_lin_vel_xy_exp", "track_ang_vel_z_exp"):
        getattr(cfg.rewards, name).weight *= BLIND_TRACK_SCALE
    cfg.rewards.fall.weight = BLIND_FALL_WEIGHT


@configclass
class A2RecoveryBlindEnvCfg(A2RobustStockFootRayFastBlindHipEnvCfg):
    """A2 blind default (``a2_blind_hip01_long``: blind actor, hip pull -0.1) as the recovery policy's task."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.joint_deviation_hip.weight = -0.1
        apply_recovery(self, A2_BLIND)
        apply_blind(self)


@configclass
class AnymalDRecoveryBlindEnvCfg(AnymalDRobustStockFootRayFastBlindPoseEnvCfg):
    """ANYmal D blind default (``anymal_d_blind_pose_long``) as the recovery policy's task."""

    def __post_init__(self):
        super().__post_init__()
        apply_recovery(self, ANYMAL_D_BLIND)
        apply_blind(self)


@configclass
class A2RecoveryBlindCleanEnvCfg(A2RecoveryBlindEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_clean(self, "a2")


@configclass
class AnymalDRecoveryBlindCleanEnvCfg(AnymalDRecoveryBlindEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_clean(self, "anymal_d")


@configclass
class A2RecoveryBlindHiddenEnvCfg(A2RecoveryBlindCleanEnvCfg):
    """Ledger #3: clean leg-fault signals to the actor; the risk, tied to the injected faults, to the rewards and the
    critic only; staying out of the hazard (stuck foot freed, faulty foot off the ground) paid per second."""

    def __post_init__(self):
        super().__post_init__()
        apply_hidden_risk(self)
        apply_hazard(self, A2_BLIND)


PATCH_RADIUS = 1.5
"""[m] ``-Blind-Retreat``: slip patch ahead of the foot that triggers it, 3 m to cross and 0.1 m to back out of
(my choice). 0.5 m centred on the foot (hz_a2_p2) was no hazard: the default walker left it in 0.5 s and fell 0.049
against 0.023 without a fault."""
RETREAT_WEIGHT = 1.25
"""Per second at 0.5 m/s towards the point the robot came from, while a foot is in the patch, times the accumulated
exposure e (the user, 2026-12-10: step back where the slipping is too much). 2.0 until hz_a2_b1; 1.25 keeps the A2
retreat pay (tracking 0.28 + 0.375, alive 0.5, escape 0.5, retreat 1.25 = 2.9/s) below healthy walking (3.125/s) and
above standing in the patch (2.125/s) once e > 0.4."""


def apply_retreat(cfg) -> None:
    """In place, after :func:`apply_hazard`: the slip is a patch fixed in the world, and moving back to where the
    robot came from is paid while a foot is in it (the user, 2026-12-10; w10 Q4-Q5: step back to where the risk
    began)."""
    cfg.events.slip.params["patch_radius"] = PATCH_RADIUS
    cfg.rewards.retreat = RewTerm(func=task_mdp.retreat, weight=RETREAT_WEIGHT, params={"by_exposure": True})
    cfg.observations.risk.exposure = ObsTerm(func=task_mdp.exposure_obs)  # critic only


@configclass
class A2RecoveryBlindRetreatEnvCfg(A2RecoveryBlindHiddenEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_retreat(self)


@configclass
class AnymalDRecoveryBlindHiddenEnvCfg(AnymalDRecoveryBlindCleanEnvCfg):
    """As :class:`A2RecoveryBlindHiddenEnvCfg` (no stuck foot on ANYmal D)."""

    def __post_init__(self):
        super().__post_init__()
        apply_hidden_risk(self)
        apply_hazard(self, ANYMAL_D_BLIND)


@configclass
class AnymalDRecoveryBlindRetreatEnvCfg(AnymalDRecoveryBlindHiddenEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_retreat(self)


# -- anchor variant (``-Blind-Retreat-Anchor``; the user, 2026-12-16)
ANCHOR_CHECKPOINT = {
    "a2": "logs/rsl_rl/a2_blind/2026-12-03_14-04-55_a2_blind_hip01_long/model_29998.pt",
    "anymal_d": "logs/rsl_rl/anymal_d_blind/2026-12-03_14-05-04_anymal_d_blind_pose_long/model_23700.pt",
}
"""The blind default walkers the fine-tune starts from, relative to the working directory (Hydra:
``env.rewards.action_anchor.params.checkpoint``)."""
ANCHOR_WEIGHT, ANCHOR_SIGMA = 0.5, 0.25
"""(1 - d) exp(-mean (a - a_base)^2 / 0.25), 0.5 per second: about the alive reward, below A2's tracking (0.75 +
0.375). sigma 0.25: a mean deviation of 0.5 action units (0.125 rad of joint target on A2) leaves 0.37; the
exploration noise alone (std ~0.3) costs about 0.3 of the term (my choices)."""
REHEARSAL_SHARE = 0.25
"""Share of the robots that walk the base task without faults, on top of the 25 % of the other robots that draw no
fault (my choice)."""


def apply_anchor(cfg, robot: RobotSpec, name: str) -> None:
    """In place, after :func:`apply_retreat`: the action anchor and the rehearsal robots (the user, 2026-12-16: keep
    the base walker's style and its rough-terrain ability while fine-tuning). ``hz_a2_b1`` / ``c1`` fell 4 times as
    often as the walker on the hardest tiles without a fault (20261211_paired_eval); they were trained on the easiest
    tiles (a launch-script override, not this task) and on forward commands of 1-1.5 m/s only."""
    cfg.rewards.action_anchor = RewTerm(
        func=task_mdp.action_anchor,
        weight=ANCHOR_WEIGHT,
        params={"checkpoint": ANCHOR_CHECKPOINT[name], "sigma": ANCHOR_SIGMA},
    )
    cfg.commands.base_velocity.rehearsal_share = REHEARSAL_SHARE
    cfg.events.rehearsal = EventTerm(
        func=task_mdp.no_faults_in_rehearsal,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        is_global_time=True,
        params={"stuck_event": "foot_stuck" if robot.calves is not None else None},
    )


@configclass
class A2RecoveryBlindRetreatAnchorEnvCfg(A2RecoveryBlindRetreatEnvCfg):
    """``-Blind-Retreat`` with the action anchor and rehearsal robots; train on the whole terrain curriculum (the
    task's own ``warmup_iterations`` 0, no easiest-tile override)."""

    def __post_init__(self):
        super().__post_init__()
        apply_anchor(self, A2_BLIND, "a2")


@configclass
class AnymalDRecoveryBlindRetreatAnchorEnvCfg(AnymalDRecoveryBlindRetreatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_anchor(self, ANYMAL_D_BLIND, "anymal_d")


@configclass
class A2RecoveryBlindRetreatKickstartEnvCfg(A2RecoveryBlindRetreatAnchorEnvCfg):
    """``-Blind-Retreat-Anchor`` without the action-anchor reward: the kickstarting loss of the runner's
    ``AnchoredPPO`` replaces it (the rehearsal robots stay)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.action_anchor = None


@configclass
class AnymalDRecoveryBlindRetreatKickstartEnvCfg(AnymalDRecoveryBlindRetreatAnchorEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.action_anchor = None


@configclass
class A2RecoveryBlindGPEnvCfg(A2RecoveryBlindCleanEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_gp(self, "a2")


@configclass
class AnymalDRecoveryBlindGPEnvCfg(AnymalDRecoveryBlindCleanEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_gp(self, "anymal_d")


@configclass
class A2RecoveryBlindGPEventsEnvCfg(A2RecoveryBlindGPEnvCfg):
    """GP risk and the random risk events, the larger of the two (the user, 2026-12-07)."""

    def __post_init__(self):
        super().__post_init__()
        self.events.recovery_signals.params["gp_events"] = True


@configclass
class AnymalDRecoveryBlindGPEventsEnvCfg(AnymalDRecoveryBlindGPEnvCfg):
    """GP risk and the random risk events, the larger of the two (the user, 2026-12-07)."""

    def __post_init__(self):
        super().__post_init__()
        self.events.recovery_signals.params["gp_events"] = True


@configclass
class A2RecoveryCrouchEnvCfg(A2RecoveryEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_crouch(self, A2)


@configclass
class AnymalDRecoveryCrouchEnvCfg(AnymalDRecoveryEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        apply_crouch(self, ANYMAL_D)
