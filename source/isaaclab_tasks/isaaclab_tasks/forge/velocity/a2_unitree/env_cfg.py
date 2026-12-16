# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree's own A2 rough-terrain velocity task (``Unitree-A2-Rough``), ported one-to-one, and its blind student.

Source: https://github.com/unitreerobotics/unitree_rl_mjlab (Apache-2.0), commit 9a8e131 of 2026-12-10, files
``src/tasks/velocity/velocity_env_cfg.py`` (shared task), ``src/tasks/velocity/config/a2/env_cfgs.py`` (A2
overrides) and ``src/tasks/velocity/mdp``; terrain from ``ROUGH_TERRAINS_CFG`` of mjlab v1.6.0. Asked by the user on
2026-12-15 as the standard A2 walking policy to compare against: nothing here is tuned by us.

Every value below is Unitree's unless marked ``Deviation``; the deviations and their reasons are listed in
``REPORT.md``. The scene, physics preset and step sizes (0.005 s x 4) come from Isaac Lab's velocity task, which
already matches Unitree's.
"""

import math

import isaaclab.terrains as terrain_gen
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import RayCasterCfg
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg, MySceneCfg

from isaaclab_assets.robots.unitree import UNITREE_A2_CFG

from . import mdp as task_mdp

BASE = "base_link"
"""Base body name in the imported A2 asset."""

FEET = ["FR_foot", "FL_foot", "RR_foot", "RL_foot"]
"""Foot bodies in Unitree's order (``foot_names`` of ``env_cfgs.py``); the gait offsets follow it."""

NON_FOOT_BODIES = [BASE, ".*_hip", ".*_thigh", ".*_calf"]
"""Bodies whose ground contact ends the episode (Unitree: every collision geom except the feet)."""

FOOT_SCANNERS = [f"foot_scanner_{foot[:2]}" for foot in FEET]
"""Foot-height sensors, in the order of :data:`FEET`."""

COMMAND = "base_velocity"
"""Name of the velocity command (Unitree: ``twist``)."""

GAIT_PERIOD = 0.6
"""[s] Period of the gait clock."""

COMMAND_THRESHOLD = 0.1
"""``|v_xy^cmd| + |w_z^cmd|`` at or below which the robot is to stand: gait terms off, ``stand_still`` on."""

STUDENT_HISTORY = 10
"""Policy steps (0.2 s) of proprioception in the blind student's input. Deviation (ours): Unitree has no student."""


def feet_contact_cfg() -> SceneEntityCfg:
    """The feet on the contact sensor, in the order of :data:`FEET`."""
    return SceneEntityCfg("contact_forces", body_names=FEET, preserve_order=True)


def feet_body_cfg() -> SceneEntityCfg:
    """The feet on the robot, in the order of :data:`FEET`."""
    return SceneEntityCfg("robot", body_names=FEET, preserve_order=True)


def foot_scanner(foot: str) -> RayCasterCfg:
    """Unitree's ``foot_height_scan``: 6 rays on a 0.03 m ring around the foot centre, yaw-aligned, 1 m range.

    The rays start 0.5 m above the foot, so that a foot below the surrounding terrain still gets a hit.
    """
    leg = foot[:2]
    return RayCasterCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/Geometry/{BASE}/{leg}_hip/{leg}_thigh/{leg}_calf/{foot}",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.5)),
        ray_alignment="yaw",
        pattern_cfg=task_mdp.RingPatternCfg(radius=0.03, num_points=6),
        max_distance=1.5,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )


def unitree_rough_terrains() -> TerrainGeneratorCfg:
    """mjlab v1.6.0 ``ROUGH_TERRAINS_CFG`` with Isaac Lab's terrain classes.

    mjlab gives each terrain type one column and spawns robots on it by ``proportion``; Isaac Lab splits the 20
    columns by ``proportion``, which puts the same share of robots on each type.
    """
    return TerrainGeneratorCfg(
        size=(8.0, 8.0),
        border_width=20.0,
        num_rows=10,
        num_cols=20,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        # mjlab's height fields keep their slopes; Isaac Lab's default 0.75 would turn the slopes above it (they
        # reach 1.0) into vertical walls
        slope_threshold=None,
        use_cache=False,
        sub_terrains={
            "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.2),
            # Deviation: step height from 0.01 m instead of 0.0 m, to keep zero-height boxes out of the mesh
            "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
                proportion=0.2, step_height_range=(0.01, 0.1), step_width=0.3, platform_width=3.0, border_width=1.0
            ),
            "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                proportion=0.2, step_height_range=(0.01, 0.1), step_width=0.3, platform_width=3.0, border_width=1.0
            ),
            # slope = rise / run, so up to 45 deg
            "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
                proportion=0.1, slope_range=(0.0, 1.0), platform_width=2.0, border_width=0.25
            ),
            "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
                proportion=0.1, slope_range=(0.0, 1.0), platform_width=2.0, border_width=0.25
            ),
            "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=0.1, noise_range=(0.02, 0.10), noise_step=0.02, border_width=0.25
            ),
            "wave_terrain": terrain_gen.HfWaveTerrainCfg(
                proportion=0.1, amplitude_range=(0.0, 0.2), num_waves=4, border_width=0.25
            ),
        },
    )


@configclass
class SceneCfg(MySceneCfg):
    """Isaac Lab's velocity scene (terrain, 1.6 x 1.0 m base height scan at 0.1 m, contact sensor) plus Unitree's
    foot-height sensors."""

    foot_scanner_FR = foot_scanner("FR_foot")
    foot_scanner_FL = foot_scanner("FL_foot")
    foot_scanner_RR = foot_scanner("RR_foot")
    foot_scanner_RL = foot_scanner("RL_foot")


@configclass
class CommandsCfg:
    """Unitree's ``twist`` command."""

    base_velocity = task_mdp.DeadbandVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(3.0, 8.0),
        rel_standing_envs=0.05,
        rel_heading_envs=1.0,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=True,
        deadband=COMMAND_THRESHOLD,
        # final ranges; the ``command_vel`` curriculum starts from half of the linear ones
        ranges=task_mdp.DeadbandVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 2.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
        ),
    )


@configclass
class ActionsCfg:
    """Joint position targets: ``q^target = q^0 + 0.25 a`` for the 12 joints."""

    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True)


def height_scan_term(noise: Unoise | None) -> ObsTerm:
    """Height of the base above the terrain at the 17 x 11 scan points, x 1/5 (Unitree: ``1 / max_distance``).

    The clip stands in for Unitree's 5 m ray range.
    """
    return ObsTerm(
        func=mdp.height_scan,
        params={"sensor_cfg": SceneEntityCfg("height_scanner"), "offset": 0.0},
        noise=noise,
        clip=(-5.0, 5.0),
        scale=1.0 / 5.0,
    )


@configclass
class ProprioceptionCfg(ObsGroup):
    """Unitree's actor terms without the height scan, with their noise: what the hardware measures (47 values)."""

    # gyro at the base origin, base frame [rad/s]
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
    projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
    velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": COMMAND})
    phase = ObsTerm(func=task_mdp.phase, params={"period": GAIT_PERIOD, "command_name": COMMAND})
    # with the constant encoder offset of the ``encoder_bias`` event (Unitree: ``biased=True``)
    joint_pos = ObsTerm(func=task_mdp.joint_pos_rel_biased, noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
    actions = ObsTerm(func=mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class ObservationsCfg:
    """Unitree's ``actor`` (here ``policy``) and ``critic`` groups, one step each."""

    @configclass
    class PolicyCfg(ProprioceptionCfg):
        """Unitree's actor: proprioception plus the base height scan (47 + 187 values)."""

        height_scan = height_scan_term(Unoise(n_min=-0.1, n_max=0.1))

    @configclass
    class CriticCfg(ObsGroup):
        """Unitree's critic: the actor terms without noise, the base velocity and the foot states."""

        # velocimeter at the base origin, base frame [m/s]
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": COMMAND})
        phase = ObsTerm(func=task_mdp.phase, params={"period": GAIT_PERIOD, "command_name": COMMAND})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)
        height_scan = height_scan_term(None)
        foot_height = ObsTerm(func=task_mdp.foot_height, params={"sensor_names": FOOT_SCANNERS})
        foot_air_time = ObsTerm(func=task_mdp.foot_air_time, params={"sensor_cfg": feet_contact_cfg()})
        foot_contact = ObsTerm(func=task_mdp.foot_contact, params={"sensor_cfg": feet_contact_cfg()})
        foot_contact_forces = ObsTerm(func=task_mdp.foot_contact_forces, params={"sensor_cfg": feet_contact_cfg()})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventsCfg:
    """Unitree's events."""

    # startup
    # one friction coefficient for all feet of a robot; the ground is set below the range in the env cfg
    foot_friction = EventTerm(
        func=task_mdp.randomize_foot_friction,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=FEET), "friction_range": (0.3, 1.6)},
    )
    # constant encoder offset per joint [rad], seen by the actor only
    encoder_bias = EventTerm(
        func=task_mdp.randomize_encoder_bias,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": (-0.015, 0.015)},
    )
    # base centre of mass shifted by up to 5 cm on each axis
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=BASE),
            "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )

    # reset: default pose at rest, anywhere within +-0.5 m of the tile centre, any heading
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)}, "velocity_range": {}},
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)},
    )

    # interval: a velocity kick on the base every 5-6 s [m/s, rad/s]
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 6.0),
        params={
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.4, 0.4),
                "roll": (-0.52, 0.52),
                "pitch": (-0.52, 0.52),
                "yaw": (-0.78, 0.78),
            }
        },
    )


@configclass
class RewardsCfg:
    """Unitree's rewards. Isaac Lab and mjlab both multiply every weight by the 0.02 s step."""

    # exp(-(|v_xy^cmd - v_xy|^2 + 2 v_z^2) / 0.25)
    track_linear_velocity = RewTerm(
        func=task_mdp.track_linear_velocity, weight=1.0, params={"command_name": COMMAND, "std": math.sqrt(0.25)}
    )
    # exp(-((w_z^cmd - w_z)^2 + 0.05 (w_x^2 + w_y^2)) / 0.5)
    track_angular_velocity = RewTerm(
        func=task_mdp.track_angular_velocity, weight=1.0, params={"command_name": COMMAND, "std": math.sqrt(0.5)}
    )
    # g_x^2 + g_y^2 of the base (Unitree's ``body_orientation_l2`` on ``base_link``)
    body_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    # exp(-mean_j((q_j - q_j^0)^2 / std_j^2)); std [rad] per joint, tight while standing
    pose = RewTerm(
        func=task_mdp.variable_posture,
        weight=1.0,
        params={
            "command_name": COMMAND,
            "std_standing": {".*_hip_joint": 0.05, ".*_thigh_joint": 0.1, ".*_calf_joint": 0.15},
            "std_walking": {".*_hip_joint": 0.15, ".*_thigh_joint": 0.35, ".*_calf_joint": 0.5},
            "std_running": {".*_hip_joint": 0.15, ".*_thigh_joint": 0.35, ".*_calf_joint": 0.5},
            "walking_threshold": COMMAND_THRESHOLD,
            "running_threshold": 1.5,
        },
    )
    # w_x^2 + w_y^2 of the base, world frame
    body_ang_vel = RewTerm(func=task_mdp.base_ang_vel_xy_w_l2, weight=-0.05)
    # |L|^2 of the whole robot about its centre of mass
    angular_momentum = RewTerm(func=task_mdp.angular_momentum_l2, weight=-0.025)
    # 1 at a fall or a non-foot contact (not at a time-out); -200 x 0.02 s = -4 per fall
    is_terminated = RewTerm(func=mdp.is_terminated, weight=-200.0)
    # sum q_ddot^2
    joint_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    # sum of the joint positions beyond 0.9 x the joint range [rad]
    joint_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-10.0)
    # sum (a_t - a_{t-1})^2
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.05)
    # share of the feet in step with the gait clock: stance for the first 0.56 of each 0.6 s cycle, FR + RL
    # half a cycle after FL + RR (trot)
    foot_gait = RewTerm(
        func=task_mdp.feet_gait,
        weight=0.5,
        params={
            "period": GAIT_PERIOD,
            "offset": [0.0, 0.5, 0.5, 0.0],
            "threshold": 0.56,
            "command_threshold": COMMAND_THRESHOLD,
            "command_name": COMMAND,
            "sensor_cfg": feet_contact_cfg(),
        },
    )
    # sum |h_foot - 0.10 m| |v_foot,xy|
    foot_clearance = RewTerm(
        func=task_mdp.feet_clearance,
        weight=-1.0,
        params={
            "target_height": 0.10,
            "command_name": COMMAND,
            "command_threshold": COMMAND_THRESHOLD,
            "sensor_names": FOOT_SCANNERS,
            "asset_cfg": feet_body_cfg(),
        },
    )
    # sum |v_foot,xy|^2 over the feet in contact
    foot_slip = RewTerm(
        func=task_mdp.feet_slip,
        weight=-0.25,
        params={
            "command_name": COMMAND,
            "command_threshold": COMMAND_THRESHOLD,
            "sensor_cfg": feet_contact_cfg(),
            "asset_cfg": feet_body_cfg(),
        },
    )
    # sum |F_foot| [N] at touch-down
    soft_landing = RewTerm(
        func=task_mdp.soft_landing,
        weight=-1e-3,
        params={"command_name": COMMAND, "command_threshold": COMMAND_THRESHOLD, "sensor_cfg": feet_contact_cfg()},
    )
    # sum (q - q^0)^2 at a command of 0.1 or less
    stand_still = RewTerm(
        func=task_mdp.stand_still,
        weight=-1.0,
        params={"command_name": COMMAND, "command_threshold": COMMAND_THRESHOLD},
    )


@configclass
class TerminationsCfg:
    """Unitree's terminations."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # base tilted more than 70 deg from upright
    fell_over = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": math.radians(70.0)})
    # more than 10 N on the base, a hip, a thigh or a calf in any of the last 4 physics steps
    illegal_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=NON_FOOT_BODIES), "threshold": 10.0},
    )


@configclass
class CurriculumCfg:
    """Unitree's curricula."""

    terrain_levels = CurrTerm(func=task_mdp.terrain_levels_vel, params={"command_name": COMMAND})
    # half the linear ranges for the first 5000 iterations (x 24 steps), the full ones after
    command_vel = CurrTerm(
        func=task_mdp.commands_vel,
        params={
            "command_name": COMMAND,
            "velocity_stages": [
                {"step": 0, "lin_vel_x": (-0.5, 1.0), "lin_vel_y": (-0.5, 0.5), "ang_vel_z": (-1.0, 1.0)},
                {"step": 5000 * 24, "lin_vel_x": (-1.0, 2.0), "lin_vel_y": (-1.0, 1.0)},
            ],
        },
    )


@configclass
class A2UnitreeRoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    """``Unitree-A2-Rough``: Unitree's perceptive A2 walker, the teacher of the blind student."""

    scene: SceneCfg = SceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        # -- robot. Deviation: our DC-motor model (same gains and torque limits, plus the URDF speed limits)
        # through Newton's native actuators, as in every A2 task here; Unitree uses an ideal PD with a torque clip
        self.sim.use_newton_actuators = True
        self.scene.robot = replace(UNITREE_A2_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = f"{{ENV_REGEX_NS}}/Robot/Geometry/{BASE}"
        # body-level sensing only matches rigid bodies, so this skips the collision and visual prims
        self.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/Geometry/.*"
        # Unitree's non-foot contact sensor keeps 4 physics steps
        self.scene.contact_forces.history_length = 4
        for name in FOOT_SCANNERS:
            getattr(self.scene, name).update_period = self.decimation * self.sim.dt

        # -- terrain
        self.scene.terrain.terrain_generator = unitree_rough_terrains()
        self.scene.terrain.terrain_generator.curriculum = True
        self.scene.terrain.max_init_terrain_level = 5
        # MuJoCo-Warp takes max(mu_foot, mu_ground): a low ground value lets ``foot_friction`` set the contact
        # friction, as Unitree's foot geoms do through their contact priority
        self.scene.terrain.physics_material.static_friction = 0.05
        self.scene.terrain.physics_material.dynamic_friction = 0.05
        self.sim.physics_material = self.scene.terrain.physics_material

    def play_mode(self):
        """Unitree's play overrides: no observation noise, no pushes, no curriculum, 5 x 5 tiles."""
        super().play_mode()
        self.observations.policy.enable_corruption = False
        self.curriculum.terrain_levels = None
        self.curriculum.command_vel = None


@configclass
class WideCurriculumCfg(CurriculumCfg):
    """Warm-start runs restart ``common_step_counter`` at 0, so the wide command stage is the only stage."""

    command_vel = CurrTerm(
        func=task_mdp.commands_vel,
        params={
            "command_name": COMMAND,
            "velocity_stages": [
                {"step": 0, "lin_vel_x": (-1.0, 2.0), "lin_vel_y": (-1.0, 1.0), "ang_vel_z": (-1.0, 1.0)},
            ],
        },
    )


@configclass
class A2UnitreeRoughWideEnvCfg(A2UnitreeRoughEnvCfg):
    """Same task, wide command range from the first step (for resuming a run that trained on the half range)."""

    curriculum: WideCurriculumCfg = WideCurriculumCfg()


@configclass
class StudentObservationsCfg(ObservationsCfg):
    """Teacher groups plus the blind student's input."""

    @configclass
    class StudentCfg(ProprioceptionCfg):
        """The last :data:`STUDENT_HISTORY` steps of the teacher's proprioception, oldest first, flattened."""

        def __post_init__(self):
            super().__post_init__()
            self.history_length = STUDENT_HISTORY
            self.flatten_history_dim = True

    student: StudentCfg = StudentCfg()


@configclass
class A2UnitreeRoughStudentEnvCfg(A2UnitreeRoughEnvCfg):
    """:class:`A2UnitreeRoughEnvCfg` for distilling the teacher into a blind student (ours, 2026-12-15).

    The task is unchanged; the ``student`` group gives the student the proprioception history, without the height
    scan. The teacher keeps reading ``policy``.
    """

    observations: StudentObservationsCfg = StudentObservationsCfg()

    def play_mode(self):
        super().play_mode()
        self.observations.student.enable_corruption = False


@configclass
class StepStudentObservationsCfg(ObservationsCfg):
    """Teacher groups plus a single-step proprioception group for a recurrent student."""

    @configclass
    class StudentCfg(ProprioceptionCfg):
        """The current step of the teacher's proprioception (47 values), no history."""

    student: StudentCfg = StudentCfg()


@configclass
class A2UnitreeRoughStudentLeeEnvCfg(A2UnitreeRoughEnvCfg):
    """:class:`A2UnitreeRoughEnvCfg` with the ``student`` group of one step, for the GRU student (Lee et al. 2020)."""

    observations: StepStudentObservationsCfg = StepStudentObservationsCfg()

    def play_mode(self):
        super().play_mode()
        self.observations.student.enable_corruption = False
