# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A2 amble: the robust teacher's task with the CPG locked to a lateral-sequence amble (``REPORT.md``)."""

import math

import isaaclab.envs.mdp as base_mdp
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.forge.velocity.a2_velocity.base_env_cfg import A2_SCALE, A2_STANDING_HEIGHT
from isaaclab_tasks.forge.velocity.a2_velocity.lattice_env_cfg import (
    LatticeCurriculumCfg,
    LatticeEventsCfg,
    LatticeRewardsCfg,
    lattice_terrain_generator,
)
from isaaclab_tasks.forge.velocity.a2_velocity.robust_env_cfg import FEET, LEG_JOINTS, A2RobustTeacherEnvCfg

from . import mdp

CRAWL_DUTY_FACTOR = 0.75
"""Stance share of the crawl (user's choice): one leg in the air at a time, three feet always down."""
CRAWL_FREQUENCY_SCALE = 0.5
"""Crawl frequency / teacher's f_0: keeps the teacher's swing time, 0.5 / f_0 = 0.25 / (0.5 f_0) = 0.37 s."""
CRAWL_SPEED = 0.3
"""Forward command range [m/s]: the stance stroke v beta / f = 1.12 s x v stays within 0.34 m (crawl_margin.py was
run up to L = 0.3 m)."""


@configclass
class A2AmbleEnvCfg(A2RobustTeacherEnvCfg):
    """Robust teacher with the amble CPG: one shared phase offset (1) + residual joint targets (12)."""

    def __post_init__(self):
        super().__post_init__()
        # -- actions: the teacher's CPG geometry, frequency, swing height and ranges; only the phase pattern and the
        # shared phase offset differ
        teacher = self.actions.joint_pos
        self.actions.joint_pos = mdp.AmbleCPGActionCfg(
            asset_name="robot",
            joint_names=LEG_JOINTS,
            thigh_length=teacher.thigh_length,
            calf_length=teacher.calf_length,
            base_frequency=teacher.base_frequency,
            swing_height=teacher.swing_height,
            initial_phase=mdp.AMBLE_PHASE,
            # as the teacher: a unit action spans [0.5 f_0, 1.5 f_0], now for all legs together
            phase_offset_scale=teacher.phase_offset_scale,
            residual_scale=teacher.residual_scale,
        )


@configclass
class A2AmbleCrawlEnvCfg(A2AmbleEnvCfg):
    """The amble task as a regular crawl: duty factor 0.75 in the same lift-off order (REPORT.md §3.4)."""

    def __post_init__(self):
        super().__post_init__()
        # -- actions: same lift-off order and quarter-cycle spacing (McGhee & Frank 1968: the fore foot lifts
        # 1 - beta after the same-side hind foot, here 0.25); stance share 0.75 at half the frequency
        action = self.actions.joint_pos
        action.duty_factor = CRAWL_DUTY_FACTOR
        action.base_frequency *= CRAWL_FREQUENCY_SCALE
        # a unit phase action still spans [0.5 f, 1.5 f] of the new frequency
        action.phase_offset_scale *= CRAWL_FREQUENCY_SCALE
        # -- commands: slower, matching the crawl's stroke (as a2_soft_step scales its ranges)
        ranges = self.commands.base_velocity.ranges
        ranges.lin_vel_x = (-CRAWL_SPEED, CRAWL_SPEED)
        ranges.lin_vel_y = (-0.5 * CRAWL_SPEED, 0.5 * CRAWL_SPEED)
        # chosen here: twice the linear scale, as a2_soft_step
        ranges.ang_vel_z = (-2.0 * CRAWL_SPEED, 2.0 * CRAWL_SPEED)
        # tracking std scaled with the command range, else standing still earns most of the moving reward
        lin_std = (A2_SCALE**0.5) * CRAWL_SPEED
        self.rewards.track_lin_vel.params["std"] = lin_std
        self.rewards.lin_vel_orthogonal.params["std"] = lin_std
        self.rewards.track_ang_vel.params["std"] = (A2_SCALE**0.5) * 2.0 * CRAWL_SPEED


WTW_FEET_ASSET = SceneEntityCfg("robot", body_names=FEET, preserve_order=True)
WTW_FEET_SENSOR = SceneEntityCfg("contact_forces", body_names=FEET, preserve_order=True)
STANCE_WIDTH = 2 * 0.203
"""Nominal stance width [m]: A2's feet under the thigh joints, hip y + thigh y = 0.075 + 0.128 m (URDF)."""
STANCE_LENGTH = 2 * 0.259
"""Nominal stance length [m]: A2's hip joints at x = +-0.259 m (URDF)."""


def add_wtw_gait_rewards(cfg: A2AmbleEnvCfg) -> None:
    """Walk These Ways' gait rewards (``scripts/train.py`` of Margolis & Agrawal 2022), on this task's clock."""
    # kappa_gait_probs, gait_force_sigma, gait_vel_sigma: Walk These Ways' values
    kappa = 0.07
    # tracking_contacts_shaped_force: scale 4.0 (Walk These Ways); the term is <= 0, so it is a penalty
    cfg.rewards.gait_contact_force = RewTerm(
        func=mdp.tracking_contacts_shaped_force,
        weight=4.0,
        params={"sensor_cfg": WTW_FEET_SENSOR, "sigma": 100.0, "kappa": kappa},
    )
    # tracking_contacts_shaped_vel: scale 4.0 (Walk These Ways)
    cfg.rewards.gait_contact_vel = RewTerm(
        func=mdp.tracking_contacts_shaped_vel,
        weight=4.0,
        params={"asset_cfg": WTW_FEET_ASSET, "sigma": 10.0, "kappa": kappa},
    )
    # raibert_heuristic: scale -10.0 (Walk These Ways); nominal footholds from A2's URDF instead of Go1's 0.3 x 0.45 m
    cfg.rewards.raibert_heuristic = RewTerm(
        func=mdp.raibert_heuristic,
        weight=-10.0,
        params={"asset_cfg": WTW_FEET_ASSET, "stance_width": STANCE_WIDTH, "stance_length": STANCE_LENGTH},
    )


@configclass
class A2AmbleWTWEnvCfg(A2AmbleEnvCfg):
    """:class:`A2AmbleEnvCfg` plus Walk These Ways' gait rewards (REPORT.md §3.5)."""

    def __post_init__(self):
        super().__post_init__()
        add_wtw_gait_rewards(self)


@configclass
class A2AmbleCrawlWTWEnvCfg(A2AmbleCrawlEnvCfg):
    """:class:`A2AmbleCrawlEnvCfg` plus Walk These Ways' gait rewards (REPORT.md §3.5)."""

    def __post_init__(self):
        super().__post_init__()
        add_wtw_gait_rewards(self)


WRENCH_SCALE = 2.0
"""External wrench on the base / the teacher's (user's choice): 2 x (0.2 x A2's weight) force and its torque."""


def scale_base_wrench(cfg: A2AmbleEnvCfg, scale: float) -> None:
    """Scale the teacher's external wrench ranges; the curriculum factor still ramps them from 0.3 to 1."""
    params = cfg.events.base_external_force_torque.params
    for key in ("force_range", "torque_range"):
        low, high = params[key]
        params[key] = (scale * low, scale * high)


@configclass
class A2AmbleStrongWrenchEnvCfg(A2AmbleEnvCfg):
    """:class:`A2AmbleEnvCfg` with twice the external wrench on the base (REPORT.md §3.6)."""

    def __post_init__(self):
        super().__post_init__()
        scale_base_wrench(self, WRENCH_SCALE)


@configclass
class A2AmbleCrawlStrongWrenchEnvCfg(A2AmbleCrawlEnvCfg):
    """:class:`A2AmbleCrawlEnvCfg` with twice the external wrench on the base (REPORT.md §3.6)."""

    def __post_init__(self):
        super().__post_init__()
        scale_base_wrench(self, WRENCH_SCALE)


CROUCH_THIGH = 1.07
CROUCH_CALF = -2.14
"""Crouched nominal pose [rad] (user's request: a low, slow, safe walk): thigh 0.9 -> 1.07, calf -1.8 -> -2.14 lowers
the feet's height below the thigh joints from 0.342 m to 0.264 m (thigh and calf 0.275 m), the base from 0.385 m to
0.307 m (0.8 x standing)."""
CROUCH_HEIGHT = A2_STANDING_HEIGHT - 0.275 * 2 * (math.cos(0.9) - math.cos(CROUCH_THIGH))
"""Base height [m] above the terrain in the crouched pose (0.307 m)."""
CROUCH_SWING_HEIGHT = 0.12
"""Foot lift [m] (teacher 0.173 m): from the crouched pose a 0.173 m lift needs the calf at -2.81 rad, past its soft
limit (-2.66 rad, 0.9 of the URDF range [-2.77, -0.54]); 0.12 m needs -2.61 rad."""
CROUCH_SPEED = 0.5
"""Forward command range [m/s], half the teacher's (user's request: slow but safe)."""


@configclass
class A2AmbleCrouchEnvCfg(A2AmbleWTWEnvCfg):
    """Crouched, slow amble with Walk These Ways' gait rewards on the ANYmal D task's lattice terrains and
    particle-filter curriculum (REPORT.md §3.7)."""

    events: LatticeEventsCfg = LatticeEventsCfg()
    rewards: LatticeRewardsCfg = LatticeRewardsCfg()
    curriculum: LatticeCurriculumCfg = LatticeCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        # -- terrain and curriculum: the ANYmal D task's lattices (A2 heights) and particle filter, as the A2 lattice
        # task
        self.scene.terrain.terrain_generator = lattice_terrain_generator()
        # as the A2 lattice task: weak penalties on speeding up the CPG and on joints past their soft limits
        self.rewards.cpg_phase_advance.weight = -0.1
        self.rewards.dof_pos_limits = RewTerm(func=base_mdp.joint_pos_limits, weight=-10.0)
        self.sim.visualizer_cfgs = VisualizerCfg(visible_env_indices=[0])
        # traversability thresholds halved with the command range (A2 lattice task: 0.2 m/s along a command >= 0.3 m/s)
        speed = {"speed_threshold": 0.1, "min_command_speed": 0.15}
        self.events.terrain_traversability.params.update(speed)
        self.curriculum.terrain_particle_filter.params.update(speed)
        # -- crouch: nominal pose, spawn height, base height target, foot lift
        # a new init state, not an in-place edit: the robot cfg is a shallow copy of the shared UNITREE_A2_CFG
        init = self.scene.robot.init_state
        joint_pos = {**init.joint_pos, ".*_thigh_joint": CROUCH_THIGH, ".*_calf_joint": CROUCH_CALF}
        self.scene.robot.init_state = replace(init, joint_pos=joint_pos, pos=(0.0, 0.0, CROUCH_HEIGHT + 0.015))
        self.rewards.base_height_l2.params["target_height"] = CROUCH_HEIGHT
        self.actions.joint_pos.swing_height = CROUCH_SWING_HEIGHT
        # -- commands: half the teacher's range; tracking std scaled with it (as a2_soft_step)
        ranges = self.commands.base_velocity.ranges
        ranges.lin_vel_x = (-CROUCH_SPEED, CROUCH_SPEED)
        ranges.lin_vel_y = (-0.5 * CROUCH_SPEED, 0.5 * CROUCH_SPEED)
        ranges.ang_vel_z = (-CROUCH_SPEED, CROUCH_SPEED)
        std = (A2_SCALE**0.5) * CROUCH_SPEED
        self.rewards.track_lin_vel.params["std"] = std
        self.rewards.lin_vel_orthogonal.params["std"] = std
        self.rewards.track_ang_vel.params["std"] = std

    def play_mode(self):
        super().play_mode()
        # as the A2 lattice task: play mode removes the wrench the curriculum factor scales; keep every lattice tile
        self.curriculum.curriculum_factor = None
        self.scene.terrain.terrain_generator = lattice_terrain_generator()


@configclass
class A2AmbleWrench4EnvCfg(A2AmbleEnvCfg):
    """Diagnostic: :class:`A2AmbleEnvCfg` with four times the external wrench, to make the rare non-finite simulation
    state of the twice-the-wrench runs happen often enough to record (REPORT.md §3.6)."""

    def __post_init__(self):
        super().__post_init__()
        scale_base_wrench(self, 4.0)
