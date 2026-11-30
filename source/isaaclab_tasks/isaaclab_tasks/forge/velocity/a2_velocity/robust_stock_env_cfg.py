# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A2 on the ANYmal D stock lattice task: ``forge/velocity/anymal_d_robust/stock_env_cfg.py``
(``IsaacContrib-Velocity-AnymalDRobust-Stock``) with only the robot swapped. Asked by the user on 2026-11-25.

Unlike :class:`~.base_lattice_env_cfg.A2StudyBaseLatticeEnvCfg` (Go2-study reward weights), everything that does not
depend on the robot is Isaac Lab's stock velocity task, as on ANYmal D: rewards and weights, observations, commands,
events, joint-position actions (no CPG), and the stock ANYmal D runner. Terrain and curriculum are the A2 lattice
tiles (ANYmal D's x :data:`~.base_env_cfg.A2_SCALE`) and the particle filter. The terrain border is tessellated
into <= 2 m triangles by ``TerrainGenerator`` (Newton NaN fix, 2026-11-23).

Robot-dependent values:

* A2 asset, DC motors through Newton's native actuators, A2 prim paths and body names (``base_link``,
  ``.*_foot``, ``.*_thigh``);
* action scale 0.25 (Isaac Lab's value for its Unitree robots; ANYmal D's 0.5 is for its series-elastic drives).

Crash guards from the ``a2_base_lattice`` runs (no effect on a healthy run): the ``physics_blowup`` termination, the
clamped log-std and the action clip in the runner.
"""

import dataclasses

from isaaclab.envs.mdp import UniformVelocityCommandCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.velocity_env_cfg import (
    LocomotionVelocityRoughEnvCfg,
    MySceneCfg,
    ObservationsCfg,
    RewardsCfg,
)

from isaaclab_assets.robots.unitree import UNITREE_A2_CFG

from . import mdp as task_mdp
from .base_env_cfg import A2_MASS, A2_SCALE, BASE, GO2_TO_A2, BaseRewardsCfg
from .base_lattice_env_cfg import BaseLatticeCurriculumCfg, BaseLatticeEventsCfg, BaseLatticeTerminationsCfg
from .lattice_env_cfg import lattice_terrain_generator
from .robust_env_cfg import FEET, FEET_CFG, FOOT_PATHS, FOOT_SCANNERS, LEGS_CFG


@configclass
class A2RobustStockEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Stock velocity task (ANYmal D's settings) on A2, lattice terrain, particle-filter curriculum."""

    events: BaseLatticeEventsCfg = BaseLatticeEventsCfg()
    terminations: BaseLatticeTerminationsCfg = BaseLatticeTerminationsCfg()
    curriculum: BaseLatticeCurriculumCfg = BaseLatticeCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        # -- robot: DC motors through the backend-native path (as every A2 task)
        self.sim.use_newton_actuators = True
        self.scene.robot = replace(UNITREE_A2_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = f"{{ENV_REGEX_NS}}/Robot/Geometry/{BASE}"
        # body-level sensing only matches rigid bodies, so this skips the collision and visual prims
        self.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/Geometry/.*"
        # Isaac Lab's Unitree tasks (Go1, Go2, A1) use 0.25; stock (ANYmal) 0.5
        self.actions.joint_pos.scale = 0.25

        # -- stock terms on A2 body names
        for event in ("add_base_mass", "base_com", "base_external_force_torque"):
            getattr(self.events, event).params["asset_cfg"] = SceneEntityCfg("robot", body_names=BASE)
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = ".*_foot"
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = ".*_thigh"
        self.terminations.base_contact.params["sensor_cfg"].body_names = BASE

        # -- terrain: the ANYmal D lattice x A2_SCALE, tiles chosen by the particle filter
        self.scene.terrain.terrain_generator = lattice_terrain_generator()
        # videos (--video): the recorder's visualizer draws only env 0, which the camera follows (video_camera)
        self.sim.visualizer_cfgs = VisualizerCfg(visible_env_indices=[0])

    def play_mode(self):
        super().play_mode()
        # the particle filter needs every lattice tile; undo the stock 5 x 5 play grid
        self.scene.terrain.terrain_generator = lattice_terrain_generator()


@configclass
class A2RobustStockHeightEnvCfg(A2RobustStockEnvCfg):
    """:class:`A2RobustStockEnvCfg` plus the A2 base-height term (2026-11-26).

    Stock rewards have no posture term: by iteration 10000 the stock policy drove every calf to its extension limit
    (-0.55 rad target, joint limit -0.54 rad), standing at ~0.55 m with near-vertical calves instead of Unitree's
    0.385 m pose, since straight legs carry the weight with the least joint torque. The weight is the Go2-study value
    used on A2 before (``A2StudyBaseEnvCfg``).
    """

    rewards: BaseRewardsCfg = BaseRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.rewards.base_height_l2.weight = -30.0


FOOT_SCAN_RADIUS = 0.15
"""Lee et al. 2020: 9 height samples per foot on a 10 cm circle. On the stock 0.1 m grid the disk of radius 0.15 m
around the foot's grid point is the 3 x 3 block. Not scaled by A2_SCALE: a smaller disk on this grid is one point."""


def foot_scan_term() -> ObsTerm:
    """The policy's ``height_scan`` cut to the base-scan grid points around each foot (Lee et al. 2020).

    Asked by the user on 2026-11-26: points within a radius of each foot, taken from the existing base height scan
    instead of rays cast at the feet. 4 x 9 = 36 values instead of 187; the actor and the critic share the group.
    """
    return ObsTerm(
        func=task_mdp.foot_disk_height_scan,
        params={
            "sensor_cfg": SceneEntityCfg("height_scanner"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "radius": FOOT_SCAN_RADIUS,
        },
        # the stock height_scan noise and clip
        noise=Unoise(n_min=-0.1, n_max=0.1),
        clip=(-1.0, 1.0),
    )


@configclass
class A2RobustStockHeightFootScanEnvCfg(A2RobustStockHeightEnvCfg):
    """:class:`A2RobustStockHeightEnvCfg` with :func:`foot_scan_term` (2026-11-26).

    The full scan stays in the scene for ``base_height_l2``. Result (s0, 2026-11-27): the left legs were nearly
    unloaded at 1 m/s (contact share 0.03-0.09) and the body walked tilted with the legs of one side splayed.
    """

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.height_scan = foot_scan_term()


@configclass
class A2RobustStockFootScanEnvCfg(A2RobustStockEnvCfg):
    """:class:`A2RobustStockEnvCfg` with :func:`foot_scan_term` and no posture term (2026-11-27).

    Isolates the foot scan from the base-height term after the lopsided gait of
    :class:`A2RobustStockHeightFootScanEnvCfg`.
    """

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.height_scan = foot_scan_term()


@configclass
class PostureRewardsCfg(RewardsCfg):
    """Stock velocity rewards plus a pull towards the default joint pose.

    Replaces ``base_height_l2`` as the posture term: it is symmetric per joint, so a lopsided stance costs more than
    an even one. Weight: straight calves (s0, ~1.25 rad off per calf) cost 0.05 x 5 = 0.25 per step against the
    ~0.05 of torque penalty they save.
    """

    joint_deviation_l1 = RewTerm(func=mdp.joint_deviation_l1, weight=-0.05)


@configclass
class A2RobustStockFootScanPostureEnvCfg(A2RobustStockFootScanEnvCfg):
    """:class:`A2RobustStockFootScanEnvCfg` plus :class:`PostureRewardsCfg` (2026-11-27)."""

    rewards: PostureRewardsCfg = PostureRewardsCfg()


@configclass
class GaitRewardsCfg(RewardsCfg):
    """Stock velocity rewards plus :func:`~.mdp.joint_deviation_l1_slow`: the joint-pose pull of
    :class:`PostureRewardsCfg` (same -0.05 at a zero command), faded linearly to 0 at a 1 m/s command so it does not
    fight the bent swing legs and uneven stances that stairs need."""

    # -0.05: the PostureRewardsCfg weight; speed_scale 1 m/s: the stock command range is +-1 m/s per axis
    joint_deviation_l1 = RewTerm(
        func=task_mdp.joint_deviation_l1_slow,
        weight=-0.05,
        params={"command_name": "base_velocity", "speed_scale": 1.0},
    )


@configclass
class A2RobustStockFootScanGaitEnvCfg(A2RobustStockFootScanEnvCfg):
    """:class:`A2RobustStockFootScanEnvCfg` with :class:`GaitRewardsCfg` and a slower, smoother gait (2026-11-27).

    The posture run stepped at 3.4-3.6 lift-offs/s per leg; the user asked for an ANYmal-like rate (A2's legs are
    ~0.7x ANYmal D's, so ~1.2x its rate, about 2-2.5 Hz).
    """

    rewards: GaitRewardsCfg = GaitRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        # stock 0.125 x 4: the term was negative (-0.017, swings shorter than its 0.5 s threshold) and too weak to
        # lengthen them
        self.rewards.feet_air_time.weight = 0.5
        # stock -0.01 x 1.5: a slight push towards smoother joint targets (user: "very slightly")
        self.rewards.action_rate_l2.weight = -0.015


@configclass
class PrivilegedObservationsCfg(ObservationsCfg):
    """Stock observations plus a ``privileged`` group: Lee et al. 2020's privileged information as chosen by the user
    on 2026-11-27 (foot contact, contact forces, contact normals, friction, thigh/calf contact, external wrench; no
    air time or gait phase). Kept apart from ``policy`` so that a student can later drop it; noiseless (46 values)."""

    @configclass
    class PrivilegedCfg(ObsGroup):
        # 4 x {0, 1}, threshold 1 N
        foot_contact = ObsTerm(func=task_mdp.contact_states, params={"sensor_cfg": FEET_CFG})
        # 4 x 3 [N] world frame; x 0.01 as the A2 robust teacher (a foot carries ~100 N standing)
        # clipped to +-1500 N first: rare contact blow-ups gave forces large enough to blow up the ANYmal D run
        # (anymal_d_robust_stock_footscan_privileged_s0 collapsed at iteration ~7000)
        foot_contact_forces = ObsTerm(
            func=task_mdp.contact_forces, params={"sensor_cfg": FEET_CFG}, clip=(-1500.0, 1500.0), scale=0.01
        )
        # 4 x 3 unit direction of the normal contact force (zero without contact)
        foot_contact_normals = ObsTerm(func=task_mdp.contact_normals, params={"sensor_cfg": FEET_CFG})
        # 4 friction coefficients sampled by the foot_friction event
        foot_friction = ObsTerm(func=task_mdp.foot_friction, params={"event_name": "foot_friction"})
        # 8 x {0, 1}: 4 thighs, 4 calves
        leg_contact = ObsTerm(func=task_mdp.contact_states, params={"sensor_cfg": LEGS_CFG})
        # force [N] and torque [N*m] on the base, base frame; x 0.05 as the A2 robust teacher
        external_wrench = ObsTerm(
            func=task_mdp.external_wrench_b, params={"asset_cfg": SceneEntityCfg("robot", body_names=BASE)}, scale=0.05
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class PrivilegedEventsCfg(BaseLatticeEventsCfg):
    """Lattice events plus per-foot friction, so that the friction observation varies."""

    # the A2 robust teacher's ranges (Lee et al. 2020's N(0.7, 0.2) is ANYmal's; this event samples uniformly)
    foot_friction = EventTerm(
        func=task_mdp.randomize_foot_friction,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=FEET, preserve_order=True),
            "friction_range": (0.4, 1.0),
            "low_friction_range": (0.05, 0.2),
            "low_friction_prob": 0.1,
        },
    )


EXTERNAL_FORCE = 0.1 * A2_MASS * 9.81
"""Half the A2 robust teacher's 0.2 x weight: that teacher reached it through a curriculum factor, this run has none."""


@configclass
class A2RobustStockFootScanGaitPrivilegedEnvCfg(A2RobustStockFootScanGaitEnvCfg):
    """:class:`A2RobustStockFootScanGaitEnvCfg` plus the Lee et al. 2020 privileged group (2026-11-27).

    The actor and the critic both see ``policy`` and ``privileged`` (:class:`~.agents.rsl_rl_ppo_cfg.
    A2RobustStockPrivilegedPPORunnerCfg`). Friction and the external wrench are randomized so that their
    observations carry information.
    """

    observations: PrivilegedObservationsCfg = PrivilegedObservationsCfg()
    events: PrivilegedEventsCfg = PrivilegedEventsCfg()

    def __post_init__(self):
        super().__post_init__()
        # foot friction has its own event; MuJoCo-Warp uses max(mu_foot, mu_ground), so a low ground value lets
        # foot_friction set the contact friction (as the A2 robust teacher)
        self.events.physics_material = None
        self.scene.terrain.physics_material.static_friction = 0.05
        self.scene.terrain.physics_material.dynamic_friction = 0.05
        self.sim.physics_material = self.scene.terrain.physics_material
        # external wrench on the base, resampled every 2-6 s (stock: zero at reset); torque with the A2 robust
        # teacher's lever arm (Go2 study's 0.1 m scaled to A2)
        wrench = self.events.base_external_force_torque
        wrench.mode = "interval"
        wrench.interval_range_s = (2.0, 6.0)
        wrench.params["force_range"] = (-EXTERNAL_FORCE, EXTERNAL_FORCE)
        wrench.params["torque_range"] = (-0.1 * GO2_TO_A2 * EXTERNAL_FORCE, 0.1 * GO2_TO_A2 * EXTERNAL_FORCE)


PUSH_DURATION_S = (0.2, 1.0)
"""[s] Duration of one push (the user, 2026-11-28: short pushes at random times)."""

PUSH_GAP_S = (1.0, 4.0)
"""[s] Time without a push between two pushes, and from the episode start to the first."""

FOOT_RAY_RADIUS = 0.1 * A2_SCALE
"""Lee et al. 2020's 10 cm circle around each foot, scaled to A2's legs."""


def foot_ray_scanner(foot_path: str) -> RayCasterCfg:
    """Lee et al. 2020's foot scan cast at the foot: one ray under the foot and 8 on a circle of
    :data:`FOOT_RAY_RADIUS`, yaw-aligned, starting 0.5 m above the foot."""
    return RayCasterCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{foot_path}",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.5)),
        ray_alignment="yaw",
        pattern_cfg=task_mdp.ConcentricCirclesPatternCfg(radii=(0.0, FOOT_RAY_RADIUS), num_points=(1, 8)),
        max_distance=2.0,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )


@configclass
class FootRaySceneCfg(MySceneCfg):
    """Stock velocity scene plus a 9-ray scanner at each foot."""

    foot_scanner_FL = foot_ray_scanner(FOOT_PATHS["FL_foot"])
    foot_scanner_FR = foot_ray_scanner(FOOT_PATHS["FR_foot"])
    foot_scanner_RL = foot_ray_scanner(FOOT_PATHS["RL_foot"])
    foot_scanner_RR = foot_ray_scanner(FOOT_PATHS["RR_foot"])


@configclass
class A2RobustStockFootRayPrivilegedEnvCfg(A2RobustStockFootScanGaitPrivilegedEnvCfg):
    """:class:`A2RobustStockFootScanGaitPrivilegedEnvCfg` with rays cast at the feet, the smoothness penalty and a
    narrower friction range (2026-11-28).

    Asked by the user on 2026-11-28:

    * The grid-cut foot scan takes the base-scan points nearest the foot, up to ~7 cm off, so the terrain right under
      the foot may be missed: 9 rays per foot instead (under the foot + 8 on Lee's circle), 36 values as before.
    * The legs jitter: ``action_second_difference_l2`` at -0.01 (the ANYmal D ``anymal_d_smooth_s0`` term).
    * No sudden low friction: per-foot friction from N(0.8, 0.1) clipped to [0.6, 1.0], slippery feet off.
    * Pushes: short (:data:`PUSH_DURATION_S`) at random times (:data:`PUSH_GAP_S`), random direction, force up to
      0.1 x weight (~39 N: Lee's 50 N test push on the ~50 kg ANYmal, scaled by mass), instead of a wrench that
      never stops.
    * The joint range of motion is logged per episode (wandb ``Gait/range_*``).
    """

    scene: FootRaySceneCfg = FootRaySceneCfg(num_envs=4096, env_spacing=2.5)

    def __post_init__(self):
        super().__post_init__()
        # height_scan keeps its slot in the policy group; foot-relative heights (negative: terrain below the foot)
        self.observations.policy.height_scan = ObsTerm(
            func=task_mdp.foot_height_scan,
            params={"sensor_names": FOOT_SCANNERS},
            # the stock height_scan noise and clip
            noise=Unoise(n_min=-0.1, n_max=0.1),
            clip=(-1.0, 1.0),
        )
        self.rewards.action_second_difference_l2 = RewTerm(func=task_mdp.action_second_difference_l2, weight=-0.01)
        friction = self.events.foot_friction.params
        friction["friction_range"] = (0.6, 1.0)
        friction["friction_std"] = 0.1
        friction["low_friction_prob"] = 0.0
        # short pushes in random directions instead of the permanent wrench, same maximum force and torque
        wrench = self.events.base_external_force_torque.params
        self.events.base_external_force_torque = EventTerm(
            func=task_mdp.random_push_pulses,
            mode="interval",
            interval_range_s=(0.0, 0.0),
            params={
                "force_max": wrench["force_range"][1],
                "torque_max": wrench["torque_range"][1],
                "duration_range_s": PUSH_DURATION_S,
                "gap_range_s": PUSH_GAP_S,
                "asset_cfg": SceneEntityCfg("robot", body_names=BASE),
            },
        )
        # wandb Gait/range_{hip,thigh,calf}: range of motion per episode [rad]
        self.events.joint_range = EventTerm(
            func=task_mdp.joint_range_logger,
            mode="interval",
            interval_range_s=(0.0, 0.0),
            params={"joint_groups": {"hip": ".*_hip_joint", "thigh": ".*_thigh_joint", "calf": ".*_calf_joint"}},
        )


MAX_LIN_VEL_X = 2.5
"""[m/s] Upper end of the forward-speed command range at the end of its curriculum, the cap on the easiest tiles
(the user, 2026-11-29: Unitree lists 0-3.7 m/s; the URDF speed limits with the DC motor model leave the thighs too
little torque above ~3 m/s)."""

MAX_LIN_VEL_X_HARD = 1.5
"""[m/s] Forward-speed cap on the hardest tiles (the user, 2026-11-29)."""


def terrain_capped_command(cmd: UniformVelocityCommandCfg) -> task_mdp.TerrainCappedVelocityCommandCfg:
    """``cmd`` as a :class:`~.mdp.TerrainCappedVelocityCommandCfg` capped from :data:`MAX_LIN_VEL_X` (easiest tiles)
    to :data:`MAX_LIN_VEL_X_HARD` (hardest)."""
    kept = {f.name: getattr(cmd, f.name) for f in dataclasses.fields(cmd) if f.name != "class_type"}
    return task_mdp.TerrainCappedVelocityCommandCfg(
        **kept, max_lin_vel_x_easy=MAX_LIN_VEL_X, max_lin_vel_x_hard=MAX_LIN_VEL_X_HARD
    )


@configclass
class A2RobustStockFootRayFastPrivilegedEnvCfg(A2RobustStockFootRayPrivilegedEnvCfg):
    """:class:`A2RobustStockFootRayPrivilegedEnvCfg` with a wider forward-speed range and a looser joint-pose pull
    (2026-11-29).

    Asked by the user on 2026-11-29, after the foot-ray run stood on a fully straight rear leg (calf at its joint
    limit), to balance dynamically rather than brace:

    * The joint-pose pull keeps its fade (full at a zero command, gone at 1 m/s) but leaves each joint free within
      0.3 rad of the default, so balancing steps are not penalized; its weight goes from -0.05 to -0.2, so leaving the
      band (a straight leg: ~0.95 rad beyond it) costs ~0.2 per step.
    * ``feet_air_time`` stays gated by the command speed (stock).
    * 5 % of the robots get a zero command (stock 2 %).
    * Forward speed from -1 m/s up to :data:`MAX_LIN_VEL_X`, grown from the stock 1 m/s in 0.5 m/s steps while the
      tracking of the commands near the top (>= 0.8 x the upper end, easy tiles) stays above 0.7 (gate fixed
      2026-11-30); on each robot's tile the upper end is further capped from
      2.5 m/s (easiest) to :data:`MAX_LIN_VEL_X_HARD` (hardest), linearly in the tile's difficulty. Lateral speed
      stays +-1 m/s.
    """

    def __post_init__(self):
        super().__post_init__()
        pose = self.rewards.joint_deviation_l1
        pose.weight = -0.2
        pose.params["deadband"] = 0.3
        self.commands.base_velocity = terrain_capped_command(self.commands.base_velocity)
        self.commands.base_velocity.rel_standing_envs = 0.05
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
        # 0.7: the foot-ray run tracked 0.71-0.75 of the weight at +-1 m/s on its terrain curriculum
        self.curriculum.lin_vel_x = CurrTerm(
            func=task_mdp.lin_vel_x_curriculum,
            params={
                "command_name": "base_velocity",
                "max_lin_vel_x": MAX_LIN_VEL_X,
                "step": 0.5,
                "threshold": 0.7,
            },
        )
