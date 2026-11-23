# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Robust ANYmal D policy: the teacher stage of Miki et al. 2022, "Learning robust perceptive locomotion
for quadrupedal robots in the wild" (Science Robotics), at the paper's own scale.

The paper trained ANYmal C, which shares ANYmal D's size and ANYdrive actuators, so lengths, heights and
torques take the paper's values. Ported from ``forge/velocity/go2_velocity/robust_env_cfg.py``; the
deviations from the paper are listed in this task's REPORT.md.
"""

import math

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import RayCasterCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.config.anymal_d.rough_env_cfg import AnymalDRoughEnvCfg
from isaaclab_tasks.core.velocity.velocity_env_cfg import (
    CurriculumCfg,
    EventsCfg,
    MySceneCfg,
    RewardsCfg,
    TerminationsCfg,
)

from . import mdp as task_mdp

LEG_NAMES = ("LF", "RF", "LH", "RH")
FEET = [f"{leg}_FOOT" for leg in LEG_NAMES]
LEGS = [f"{leg}_THIGH" for leg in LEG_NAMES] + [f"{leg}_SHANK" for leg in LEG_NAMES]
LEG_JOINTS = [f"{leg}_{joint}" for leg in LEG_NAMES for joint in ("HAA", "HFE", "KFE")]
FOOT_SCANNERS = [f"foot_scanner_{leg}" for leg in LEG_NAMES]

STEP_DT = 0.02
"""Policy step [s] (sim dt 0.005 s x decimation 4), the paper's 50 Hz."""

PER_STEP = 1.0 / STEP_DT
"""Isaac Lab multiplies reward weights by the step; this factor makes each weight the paper's per-step coefficient."""

BASE_FREQUENCY = 1.25
"""CPG base frequency f_0 [Hz] (Lee et al. 2020, ANYmal; Miki et al. 2022 Sec. S5)."""

FEET_CFG = SceneEntityCfg("contact_forces", body_names=FEET, preserve_order=True)
LEGS_CFG = SceneEntityCfg("contact_forces", body_names=LEGS, preserve_order=True)


def foot_scanner(foot: str) -> RayCasterCfg:
    """Sec. S5: 52 height samples around one foot on 5 circles of radii {0.08, 0.16, 0.26, 0.36, 0.48} m."""
    return RayCasterCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{foot}",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.5)),
        ray_alignment="yaw",
        pattern_cfg=task_mdp.ConcentricCirclesPatternCfg(
            radii=(0.08, 0.16, 0.26, 0.36, 0.48), num_points=(6, 8, 10, 12, 16)
        ),
        max_distance=2.0,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )


def cpg_action() -> task_mdp.CPGJointPositionActionCfg:
    """Sec. S5: CPG phase offsets (4) + residual joint targets (12) for ANYmal D."""
    return task_mdp.CPGJointPositionActionCfg(
        asset_name="robot",
        joint_names=LEG_JOINTS,
        # HFE -> KFE and KFE -> foot center [m] in the sagittal plane, measured from the ANYmal D USD with
        # scripts/forge/anymal_d_robust/check_stance.py (all four legs agree to 1e-5 m)
        thigh_length=0.337,
        calf_length=0.393,
        # front knees bend backward, hind knees forward
        knee_sign=(-1.0, -1.0, 1.0, 1.0),
        base_frequency=BASE_FREQUENCY,
        # Sec. S5: the swing raises the foot by 0.2 m
        swing_height=0.2,
        # trot for (LF, RF, LH, RH)
        initial_phase=(0.0, math.pi, math.pi, 0.0),
        # a unit action spans leg frequencies [0.5 * f_0, 1.5 * f_0], as in the Go2 study: with [0, 2 * f_0]
        # the Go2 policy froze its legs and stood still
        phase_offset_scale=0.5 * 2.0 * math.pi * BASE_FREQUENCY * STEP_DT,
        residual_scale=0.25,
    )


def teacher_terrain_generator() -> task_mdp.LatticeTerrainGeneratorCfg:
    """Sec. S4 terrain types, one tile per point of each type's parameter lattice (values ordered easy to hard).

    The particle filter (:class:`TeacherCurriculumCfg`) picks the tiles. Ranges from the papers: rough terrain
    (Lee et al. 2020 Table S2, "Hills"), large steps, grid steps and stairs (Miki et al. 2022 S4). The others are
    not stated: rough-discrete amplitude, frequency and step; large-step frequency; box count and height.
    """
    lattice = task_mdp.LatticeSubTerrainCfg
    stairs = {
        # S4: h in [0.01, 0.22] m, d in [0.25, 1.0] m; direction 0 climbs away from the platform, 1 descends
        "height": (0.01, 0.04, 0.07, 0.10, 0.13, 0.16, 0.19, 0.22),
        "depth": (1.0, 0.75, 0.5, 0.25),
        "direction": (0, 1),
    }
    return task_mdp.lattice_terrain_generator(
        {
            # Lee et al. 2020 "Hills": Perlin(f, A) + U(-r, r) on a 0.2 m grid
            "rough": lattice(
                function=task_mdp.rough_terrain,
                horizontal_scale=0.2,
                lattice={
                    "roughness": (0.0, 0.025, 0.05),
                    "frequency": (0.2, 0.4, 0.6, 0.8, 1.0),
                    "amplitude": (0.2, 0.5, 0.9, 1.4, 2.0, 3.0),
                },
            ),
            # S4: rough terrain quantized, any number of levels
            "rough_discrete": lattice(
                function=task_mdp.rough_discrete_terrain,
                lattice={
                    "amplitude": (0.3, 0.6, 1.0),
                    "frequency": (0.5,),
                    "step": (0.02, 0.05, 0.08, 0.11, 0.14, 0.17, 0.2),
                },
            ),
            # S4: rough terrain quantized to two levels, h in [0, 0.4] m
            "large_steps": lattice(
                function=task_mdp.large_steps_terrain,
                lattice={"frequency": (0.2, 0.4), "height": tuple(0.05 * i for i in range(9))},
            ),
            # S4: boxes up to 0.25 m with random position and yaw
            "boxes": lattice(
                function=task_mdp.boxes_terrain,
                lattice={"count": (10, 20, 40), "height": (0.05, 0.1, 0.15, 0.2, 0.25)},
            ),
            # S4: mean step height h in [0.05, 0.4] m, step width d in [0.2, 0.7] m
            "grid_steps": lattice(
                function=task_mdp.grid_steps_terrain,
                lattice={"width": (0.7, 0.6, 0.5, 0.4, 0.3, 0.2), "height": tuple(0.05 * i for i in range(1, 9))},
            ),
            # S4: four kinds of stairs built from boxes; Lee et al. 2020: start on the middle platform (2 m)
            **{
                name: lattice(function=task_mdp.stairs_terrain, stair_kind=kind, lattice=stairs, spawn_half_width=0.6)
                for name, kind in (
                    ("stairs", "standard"),
                    ("open_stairs", "open"),
                    ("ledged_stairs", "ledged"),
                    ("random_stairs", "random"),
                )
            },
        },
        size=(8.0, 8.0),
        border_width=20.0,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
    )


@configclass
class TeacherSceneCfg(MySceneCfg):
    """Stock velocity scene plus one height scanner per foot."""

    foot_scanner_LF = foot_scanner("LF_FOOT")
    foot_scanner_RF = foot_scanner("RF_FOOT")
    foot_scanner_LH = foot_scanner("LH_FOOT")
    foot_scanner_RH = foot_scanner("RH_FOOT")


@configclass
class TeacherObservationsCfg:
    """Teacher observations (Table S3), noiseless, in three groups for the actor's encoders."""

    @configclass
    class ProprioCfg(ObsGroup):
        """Proprioception (133)."""

        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_pos_error = ObsTerm(func=task_mdp.joint_pos_error, history_length=3)
        # current joint velocity plus a 2-step history
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, history_length=3)
        joint_target = ObsTerm(func=task_mdp.joint_target_rel, history_length=2)
        cpg_phase = ObsTerm(func=task_mdp.cpg_phase)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class HeightCfg(ObsGroup):
        """Exteroception: 4 feet x 52 height samples (208), foot by foot in LF, RF, LH, RH order."""

        foot_height_scan = ObsTerm(
            func=task_mdp.foot_height_scan, params={"sensor_names": FOOT_SCANNERS}, clip=(-1.0, 1.0)
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class PrivilegedCfg(ObsGroup):
        """Privileged information (50)."""

        foot_contact = ObsTerm(func=task_mdp.contact_states, params={"sensor_cfg": FEET_CFG})
        foot_contact_forces = ObsTerm(func=task_mdp.contact_forces, params={"sensor_cfg": FEET_CFG}, scale=0.01)
        foot_contact_normals = ObsTerm(func=task_mdp.contact_normals, params={"sensor_cfg": FEET_CFG})
        foot_friction = ObsTerm(func=task_mdp.foot_friction, params={"event_name": "foot_friction"})
        leg_contact = ObsTerm(func=task_mdp.contact_states, params={"sensor_cfg": LEGS_CFG})
        external_wrench = ObsTerm(
            func=task_mdp.external_wrench_b,
            params={"asset_cfg": SceneEntityCfg("robot", body_names="base")},
            scale=0.05,
        )
        foot_air_time = ObsTerm(func=task_mdp.air_time, params={"sensor_cfg": FEET_CFG})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    proprio: ProprioCfg = ProprioCfg()
    height: HeightCfg = HeightCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class TeacherEventsCfg(EventsCfg):
    """Sec. 4 "Domain randomization": stock mass, reset and wrench events, plus per-foot friction, leg mass, and
    the per-step traversability labels of the terrain curriculum. Stock events the paper does not list are removed
    in :class:`AnymalDRobustTeacherEnvCfg`."""

    terrain_traversability = EventTerm(
        func=task_mdp.terrain_traversability_step,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        params={"curriculum_term": "terrain_particle_filter"},
    )

    # videos (--video): the camera follows env 0's robot; a no-op without a visualizer
    video_camera = EventTerm(func=task_mdp.follow_camera, mode="interval", interval_range_s=(0.0, 0.0))

    foot_friction = EventTerm(
        func=task_mdp.randomize_foot_friction,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=FEET, preserve_order=True),
            # Lee et al. 2020 Table S2: mu ~ N(0.7, 0.2), clipped at 0.1
            "friction_mean": 0.7,
            "friction_std": 0.2,
            "friction_min": 0.1,
            # Sec. 4: "occasionally set to a low value" (range and probability not stated)
            "low_friction_range": (0.05, 0.2),
            "low_friction_prob": 0.1,
        },
    )

    add_leg_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_(HIP|THIGH|SHANK)"),
            # not stated in the paper
            "mass_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )


@configclass
class TeacherRewardsCfg(RewardsCfg):
    """Miki et al. 2022 Sec. S7 reward. Weights are set in :class:`AnymalDRobustTeacherEnvCfg`."""

    track_lin_vel = RewTerm(func=task_mdp.track_lin_vel_saturated, weight=0.0, params={"command_name": "base_velocity"})
    track_ang_vel = RewTerm(func=task_mdp.track_ang_vel_saturated, weight=0.0, params={"command_name": "base_velocity"})
    lin_vel_orthogonal = RewTerm(
        func=task_mdp.lin_vel_orthogonal_exp, weight=0.0, params={"command_name": "base_velocity"}
    )
    body_motion = RewTerm(func=task_mdp.body_motion, weight=0.0)
    foot_clearance = RewTerm(
        func=task_mdp.foot_clearance, weight=0.0, params={"sensor_names": FOOT_SCANNERS, "threshold": 0.2}
    )
    leg_collision = RewTerm(func=task_mdp.any_contact, weight=0.0, params={"sensor_cfg": LEGS_CFG, "threshold": 1.0})
    joint_vel_l2 = RewTerm(func=mdp.joint_vel_l2, weight=0.0)
    joint_acc_l2 = RewTerm(func=task_mdp.joint_acc_policy_rate, weight=0.0)
    # q_th not stated in the paper: front knees bend backward (KFE < 0) and flip past -0.2 rad,
    # hind knees bend forward (KFE > 0) and flip past +0.2 rad; the default stance is -/+0.8 rad
    knee_front = RewTerm(
        func=task_mdp.joint_upper_threshold_l2,
        weight=0.0,
        params={"threshold": -0.2, "asset_cfg": SceneEntityCfg("robot", joint_names="[LR]F_KFE")},
    )
    knee_hind = RewTerm(
        func=task_mdp.joint_lower_threshold_l2,
        weight=0.0,
        params={"threshold": 0.2, "asset_cfg": SceneEntityCfg("robot", joint_names="[LR]H_KFE")},
    )
    target_smoothness = RewTerm(func=task_mdp.joint_target_smoothness, weight=0.0)
    # from the A2 lattice task (not in the paper)
    cpg_phase_advance = RewTerm(func=task_mdp.cpg_phase_advance, weight=0.0)
    joint_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=0.0)
    foot_slip = RewTerm(
        func=task_mdp.feet_slip_l2,
        weight=0.0,
        params={"sensor_cfg": FEET_CFG, "asset_cfg": SceneEntityCfg("robot", body_names=FEET, preserve_order=True)},
    )


@configclass
class TeacherTerminationsCfg(TerminationsCfg):
    """Sec. 4 "Termination": body contact with the ground and large tilt.

    The paper's third condition, torque above the actuator limit, is left out with the simulator PD: its demanded
    torque Kp x error passes 80 N*m at a 0.53 rad error (2085 terminations of 256 robots in 5 s with zero actions),
    while the applied torque is clipped at 80 N*m and so never exceeds it. The clip enforces the limit instead.
    """

    # threshold not stated in the paper
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.0})


@configclass
class TeacherCurriculumCfg(CurriculumCfg):
    """Sec. 4 "Curriculum": the particle-filter terrain curriculum and the exponential curriculum factor."""

    # replaced by the particle filter
    terrain_levels = None

    # Lee et al. 2020 Table S3: 10 particles per terrain type, p_transition 0.8, p_replay 0.05, update every
    # N_evaluate = 10 iterations; desirable traversability in [0.5, 0.9], measured at 0.2 m/s along the command
    terrain_particle_filter = CurrTerm(
        func=task_mdp.terrain_particle_filter,
        params={
            "num_particles": 10,
            "p_transition": 0.8,
            "p_replay": 0.05,
            "band": (0.5, 0.9),
            # episodes with fewer counted steps (1 s) are not measured (not stated)
            "min_counted_steps": 50,
            # policy steps per iteration of the runner (AnymalDRobustTeacherPPORunnerCfg.num_steps_per_env)
            "num_steps_per_env": 61,
            "update_every": 10,
            "command_name": "base_velocity",
            "speed_threshold": 0.2,
            "min_command_speed": 0.3,
            # warm start from the A2 lattice task (not in the papers): the easiest tile of every type until the
            # policy walks. A2 uses 1000 iterations of 4096 x 24 steps (9.8e7 samples); the same samples here
            "warmup_iterations": 400,
        },
    )

    curriculum_factor = CurrTerm(
        func=task_mdp.exponential_curriculum_factor,
        params={
            # c_0 not stated in the paper; d = 0.98 (Sec. S3)
            "initial_factor": 0.3,
            "decay": 0.98,
            # Sec. S7: the terms multiplied by c_k
            "reward_terms": [
                "leg_collision",
                "joint_vel_l2",
                "joint_acc_l2",
                "target_smoothness",
                "dof_torques_l2",
                "foot_slip",
            ],
            "event_ranges": {"base_external_force_torque": ["force_range", "torque_range"]},
        },
    )


@configclass
class AnymalDRobustTeacherEnvCfg(AnymalDRoughEnvCfg):
    """ANYmal D teacher policy after Miki et al. 2022."""

    scene: TeacherSceneCfg = TeacherSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: TeacherObservationsCfg = TeacherObservationsCfg()
    events: TeacherEventsCfg = TeacherEventsCfg()
    rewards: TeacherRewardsCfg = TeacherRewardsCfg()
    terminations: TeacherTerminationsCfg = TeacherTerminationsCfg()
    curriculum: TeacherCurriculumCfg = TeacherCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()

        # -- actuators: the simulator's PD (implicit), not the ANYmal C LSTM actuator net of the paper. The net
        # behaves like a PD of Kp ~80 in Newton: in the CPG's in-place trot the knees lag up to 0.47 rad and the base
        # sinks to 0.34 m, so the 0.2 m swing is mostly lost. Steady state (check_stance.py, 2026-11-22): Kp 150 /
        # Kd 4 holds 0.44 m (knee lag 0.27 rad), 250 / 6 0.51 m (0.15 rad), 400 / 8 0.54 m (0.09 rad, nominal
        # 0.55 m) with the lowest knee torque (21 N*m). Torque 80 N*m and speed 7.5 rad/s are the ANYdrive limits.
        self.scene.robot.actuators = {
            "legs": ImplicitActuatorCfg(
                joint_names_expr=[".*HAA", ".*HFE", ".*KFE"],
                stiffness=400.0,
                damping=8.0,
                joint_effort_limit=80.0,
                joint_velocity_limit=7.5,
            )
        }

        # -- sensors: the base height scanner of the stock task is unused
        self.scene.height_scanner = None
        for name in FOOT_SCANNERS:
            getattr(self.scene, name).update_period = self.decimation * self.sim.dt

        # -- actions: CPG phase offsets (4) + residual joint targets (12), Sec. S5
        self.actions.joint_pos = cpg_action()

        # -- terrain: the paper's types on parameter lattices, tiles chosen by the particle filter
        self.scene.terrain.terrain_generator = teacher_terrain_generator()

        # -- videos (--video): the recorder's visualizer takes this template and draws only env 0, which the
        # camera follows (events.video_camera); dozens of robots share each particle's tile. Without a backend
        # it creates no visualizer when training without --video.
        self.sim.visualizer_cfgs = VisualizerCfg(visible_env_indices=[0])

        # -- commands: Sec. 4, v_des = (v_x, v_y, w) in the body frame; the yaw rate is sampled directly
        # (no heading controller); ranges not stated, stock +-1 kept
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.rel_heading_envs = 0.0

        # -- domain randomization: only what Sec. 4 lists
        self.events.base_com = None
        self.events.push_robot = None
        # foot friction has its own event
        self.events.physics_material = None
        # MuJoCo-Warp uses max(mu_foot, mu_ground); a low ground value lets foot_friction set the contact friction
        self.scene.terrain.physics_material.static_friction = 0.05
        self.scene.terrain.physics_material.dynamic_friction = 0.05
        self.sim.physics_material = self.scene.terrain.physics_material
        # Sec. 4: initial body orientation and joint states are randomized (ranges not stated)
        self.events.reset_base.params["pose_range"].update({"roll": (-0.3, 0.3), "pitch": (-0.3, 0.3)})
        self.events.reset_robot_joints = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={"position_range": (-0.25, 0.25), "velocity_range": (-1.0, 1.0)},
        )
        # external wrench on the base, resampled during the episode and scaled by the curriculum factor;
        # magnitudes not stated: 100 N is about 0.2 x ANYmal D's weight, torque = force x 0.15 m
        self.events.base_external_force_torque.mode = "interval"
        self.events.base_external_force_torque.interval_range_s = (2.0, 6.0)
        self.events.base_external_force_torque.params["force_range"] = (-100.0, 100.0)
        self.events.base_external_force_torque.params["torque_range"] = (-15.0, 15.0)

        # -- rewards: Miki et al. 2022 Sec. S7 (ANYmal C), weight = PER_STEP x <paper coefficient>, so the per-step
        # reward equals the paper's. Terms marked [curriculum] are further multiplied by c_k (TeacherCurriculumCfg).
        rewards = self.rewards
        # r_lv, r_av, r_lvo: 0.75 each, std 1 as in the paper
        for name in ("track_lin_vel", "track_ang_vel", "lin_vel_orthogonal"):
            getattr(rewards, name).weight = PER_STEP * 0.75
        # r_b: 1.25 v_z^2 + 0.4 |w_x| + 0.4 |w_y|, coefficient 1.0
        rewards.body_motion.weight = -PER_STEP * 1.0
        # r_fc: swing feet above a drop of more than 0.2 m, 0.003
        rewards.foot_clearance.weight = -PER_STEP * 0.003
        # r_co [curriculum]: any thigh or shank contact, 0.1
        rewards.leg_collision.weight = -PER_STEP * 0.1
        # r_j joint-velocity part [curriculum]: 0.001 on 0.01 |q_dot|^2
        rewards.joint_vel_l2.weight = -PER_STEP * 0.001 * 0.01
        # r_j joint-acceleration part [curriculum], q_ddot over one 50 Hz policy step: NOT the paper's 0.001. With
        # zero actions the CPG's own trot gives -80 per step at that weight (c_k = 1) against +2 for tracking
        # (check_stance.py, 2026-11-21), so the best policy would stop moving. Isaac Lab's stock ratio instead:
        # -2.5e-7 at its tracking weight 1.0, rescaled to this task's tracking weight 0.75 per step
        rewards.joint_acc_l2.weight = -PER_STEP * 2.5e-7 * 0.75
        # r_jc: knee past q_th, 0.08
        rewards.knee_front.weight = -PER_STEP * 0.08
        rewards.knee_hind.weight = -PER_STEP * 0.08
        # r_s [curriculum]: first and second differences of the joint targets, 0.003
        rewards.target_smoothness.weight = -PER_STEP * 0.003
        # r_tau [curriculum]: |tau|^2, 1e-6 (same ANYdrive torques as the paper)
        rewards.dof_torques_l2.weight = -PER_STEP * 1.0e-6
        # r_slip [curriculum]: |v_foot|^2 of feet in contact, 0.003
        rewards.foot_slip.weight = -PER_STEP * 0.003
        # replaced by the terms above
        rewards.track_lin_vel_xy_exp = None
        rewards.track_ang_vel_z_exp = None
        rewards.lin_vel_z_l2 = None
        rewards.ang_vel_xy_l2 = None
        rewards.action_rate_l2 = None
        rewards.feet_air_time = None
        rewards.undesired_contacts = None
        rewards.flat_orientation_l2 = None
        rewards.dof_pos_limits = None
        rewards.dof_acc_l2 = None
        # -- rewards from the A2 lattice task (forge/velocity/a2_velocity/lattice_env_cfg.py, 2026-11-22; not in the
        # papers). Its weights are relative to its tracking weight 1.5 per term; here that is 0.75 x PER_STEP = 37.5.
        # mean_l max(0, a_phi,l): A2 -0.1 = tracking / 15 -> -2.5 (a leg at 1.5 f_0 costs 1/60 of a tracking term)
        rewards.cpg_phase_advance.weight = -37.5 / 15.0
        # sum over joints of |q - soft limit| past the soft limits (ANYmal: 0.95 of the URDF range), linear; A2 -10 =
        # tracking x 6.7 -> -250: 0.1 rad past a soft limit costs two thirds of one tracking term, as on A2
        rewards.joint_pos_limits.weight = -37.5 * 10.0 / 1.5

    def play_mode(self):
        super().play_mode()
        # play mode removes the external wrench event that the curriculum factor scales
        self.curriculum.curriculum_factor = None
        # the particle filter needs every lattice tile; undo the stock 5 x 5 play grid
        self.scene.terrain.terrain_generator = teacher_terrain_generator()
