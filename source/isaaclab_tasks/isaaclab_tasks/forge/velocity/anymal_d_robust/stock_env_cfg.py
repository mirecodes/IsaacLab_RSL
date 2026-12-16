# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Lab's stock ANYmal D rough task on the Miki et al. 2022 terrain and terrain curriculum.

Both variants keep the stock ``Isaac-Velocity-Rough-AnymalD`` (``AnymalDRoughEnvCfg``) robot and ANYdrive LSTM
actuator net, observations, events, commands, terminations and runner (``AnymalDRoughPPORunnerCfg``). Asked by the
user on 2026-11-22.

* :class:`AnymalDRobustStockEnvCfg` (trained): the stock task with only the terrain (the Sec. S4 lattice tiles) and the
  terrain curriculum (the particle filter) replaced. Rewards and actions are the stock ones: the gait comes from the
  rewards, as in Isaac Lab's demos (Rudin et al. 2022), with no CPG.
* :class:`AnymalDRobustStockSmoothEnvCfg`: the trained variant plus the second-order smoothness penalty of Sec. S7,
  fine-tuned from it against leg jitter (asked by the user on 2026-11-22).
* :class:`AnymalDRobustStockCpgEnvCfg` (recorded, not trained): the same plus the Miki et al. 2022 CPG action, the
  Sec. S7 reward and the exponential curriculum factor.
"""

import dataclasses

from isaaclab.envs.mdp import UniformVelocityCommandCfg, joint_deviation_l1
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.core.velocity import mdp as core_mdp
from isaaclab_tasks.core.velocity.config.anymal_d.rough_env_cfg import AnymalDRoughEnvCfg
from isaaclab_tasks.core.velocity.velocity_env_cfg import (
    CurriculumCfg,
    EventsCfg,
    MySceneCfg,
    ObservationsCfg,
    RewardsCfg,
)

from . import mdp as task_mdp
from .env_cfg import (
    FEET,
    FEET_CFG,
    FOOT_SCANNERS,
    LEGS_CFG,
    TeacherRewardsCfg,
    TeacherSceneCfg,
    cpg_action,
    teacher_terrain_generator,
)


def particle_filter(warmup_iterations: int) -> CurrTerm:
    """Lee et al. 2020 Table S3: 10 particles per terrain type, p_transition 0.8, p_replay 0.05, update every
    N_evaluate = 10 iterations; desirable traversability in [0.5, 0.9], measured at 0.2 m/s along the command."""
    return CurrTerm(
        func=task_mdp.terrain_particle_filter,
        params={
            "num_particles": 10,
            "p_transition": 0.8,
            "p_replay": 0.05,
            "band": (0.5, 0.9),
            # episodes with fewer counted steps (1 s) are not measured (not stated)
            "min_counted_steps": 50,
            # policy steps per iteration of the stock runner (AnymalDRoughPPORunnerCfg.num_steps_per_env)
            "num_steps_per_env": 24,
            "update_every": 10,
            "command_name": "base_velocity",
            "speed_threshold": 0.2,
            "min_command_speed": 0.3,
            # warm start (A2 lattice task, not in the papers): the easiest tile of every type for this many iterations
            "warmup_iterations": warmup_iterations,
        },
    )


@configclass
class StockEventsCfg(EventsCfg):
    """Stock events plus the per-step traversability labels of the terrain curriculum and the video camera."""

    terrain_traversability = EventTerm(
        func=task_mdp.terrain_traversability_step,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        params={"curriculum_term": "terrain_particle_filter"},
    )

    # videos (--video): the camera follows env 0's robot; a no-op without a visualizer
    video_camera = EventTerm(func=task_mdp.follow_camera, mode="interval", interval_range_s=(0.0, 0.0))


@configclass
class StockCurriculumCfg(CurriculumCfg):
    """The particle-filter terrain curriculum instead of the stock terrain levels."""

    terrain_levels = None

    # the A2 lattice task's warm start (same 24 steps per iteration)
    terrain_particle_filter = particle_filter(warmup_iterations=1000)


@configclass
class AnymalDRobustStockEnvCfg(AnymalDRoughEnvCfg):
    """Stock ANYmal D rough task on the Sec. S4 lattice terrain with the particle-filter curriculum."""

    events: StockEventsCfg = StockEventsCfg()
    curriculum: StockCurriculumCfg = StockCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        # the Sec. S4 types on parameter lattices, tiles chosen by the particle filter
        self.scene.terrain.terrain_generator = teacher_terrain_generator()
        # videos (--video): the recorder's visualizer draws only env 0, which the camera follows (video_camera)
        self.sim.visualizer_cfgs = VisualizerCfg(visible_env_indices=[0])

    def play_mode(self):
        super().play_mode()
        # the particle filter needs every lattice tile; undo the stock 5 x 5 play grid
        self.scene.terrain.terrain_generator = teacher_terrain_generator()


FOOT_SCAN_RADIUS = 0.15
"""Lee et al. 2020: 9 height samples per foot on a 10 cm circle. On the stock 0.1 m grid the disk of radius 0.15 m
around the foot's grid point is the 3 x 3 block, 9 points that cover that circle."""


@configclass
class AnymalDRobustStockFootScanEnvCfg(AnymalDRobustStockEnvCfg):
    """The stock variant with the height scan cut to the grid points around each foot (2026-11-26).

    Asked by the user on 2026-11-26: terrain input as in Lee et al. 2020, points within a radius of each foot, taken
    from the existing base height scan instead of rays cast at the feet. 4 x 9 = 36 values instead of 187; the
    actor and the critic share the group, so both see only these.
    """

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.height_scan = ObsTerm(
            func=task_mdp.foot_disk_height_scan,
            params={
                "sensor_cfg": SceneEntityCfg("height_scanner"),
                "asset_cfg": SceneEntityCfg("robot", body_names=".*FOOT"),
                "radius": FOOT_SCAN_RADIUS,
            },
            # the stock height_scan noise and clip
            noise=Unoise(n_min=-0.1, n_max=0.1),
            clip=(-1.0, 1.0),
        )


@configclass
class PrivilegedObservationsCfg(ObservationsCfg):
    """Stock observations plus a ``privileged`` group: Lee et al. 2020's privileged information as chosen by the user
    on 2026-11-27 (foot contact, contact forces, contact normals, friction, thigh/shank contact, external wrench; no
    air time or gait phase). Kept apart from ``policy`` so that a student can later drop it; noiseless (46 values)."""

    @configclass
    class PrivilegedCfg(ObsGroup):
        # 4 x {0, 1}, threshold 1 N
        foot_contact = ObsTerm(func=task_mdp.contact_states, params={"sensor_cfg": FEET_CFG})
        # 4 x 3 [N] world frame; x 0.01 as the Miki teacher (a foot carries ~120 N standing)
        # clipped to +-1500 N first: rare contact blow-ups gave forces large enough to blow up the ANYmal D run
        # (anymal_d_robust_stock_footscan_privileged_s0 collapsed at iteration ~7000)
        foot_contact_forces = ObsTerm(
            func=task_mdp.contact_forces, params={"sensor_cfg": FEET_CFG}, clip=(-1500.0, 1500.0), scale=0.01
        )
        # 4 x 3 unit direction of the normal contact force (zero without contact)
        foot_contact_normals = ObsTerm(func=task_mdp.contact_normals, params={"sensor_cfg": FEET_CFG})
        # 4 friction coefficients sampled by the foot_friction event
        foot_friction = ObsTerm(func=task_mdp.foot_friction, params={"event_name": "foot_friction"})
        # 8 x {0, 1}: 4 thighs, 4 shanks
        leg_contact = ObsTerm(func=task_mdp.contact_states, params={"sensor_cfg": LEGS_CFG})
        # force [N] and torque [N*m] on the base, base frame; x 0.05 as the Miki teacher
        external_wrench = ObsTerm(
            func=task_mdp.external_wrench_b,
            params={"asset_cfg": SceneEntityCfg("robot", body_names="base")},
            scale=0.05,
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class StockPrivilegedEventsCfg(StockEventsCfg):
    """Stock events plus per-foot friction, so that the friction observation varies."""

    foot_friction = EventTerm(
        func=task_mdp.randomize_foot_friction,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=FEET, preserve_order=True),
            # Lee et al. 2020 Table S2: mu ~ N(0.7, 0.2), clipped at 0.1 (as the Miki teacher)
            "friction_mean": 0.7,
            "friction_std": 0.2,
            "friction_min": 0.1,
            # occasional slippery feet (as the Miki teacher; not stated in the paper)
            "low_friction_range": (0.05, 0.2),
            "low_friction_prob": 0.1,
        },
    )


EXTERNAL_FORCE = 50.0
"""[N] Half the Miki teacher's 100 N (~0.2 x ANYmal D's weight): that teacher reached it through a curriculum factor,
this run has none."""


@configclass
class AnymalDRobustStockFootScanPrivilegedEnvCfg(AnymalDRobustStockFootScanEnvCfg):
    """:class:`AnymalDRobustStockFootScanEnvCfg` plus the Lee et al. 2020 privileged group (2026-11-27).

    The actor and the critic both see ``policy`` and ``privileged``
    (:class:`~.agents.rsl_rl_ppo_cfg.AnymalDRobustStockPrivilegedPPORunnerCfg`). Friction and the external wrench
    are randomized so that their observations carry information.
    """

    observations: PrivilegedObservationsCfg = PrivilegedObservationsCfg()
    events: StockPrivilegedEventsCfg = StockPrivilegedEventsCfg()

    def __post_init__(self):
        super().__post_init__()
        # foot friction has its own event; MuJoCo-Warp uses max(mu_foot, mu_ground), so a low ground value lets
        # foot_friction set the contact friction (as the Miki teacher)
        self.events.physics_material = None
        self.scene.terrain.physics_material.static_friction = 0.05
        self.scene.terrain.physics_material.dynamic_friction = 0.05
        self.sim.physics_material = self.scene.terrain.physics_material
        # external wrench on the base, resampled every 2-6 s (stock: zero at reset); torque = force x 0.15 m as the
        # Miki teacher
        wrench = self.events.base_external_force_torque
        wrench.mode = "interval"
        wrench.interval_range_s = (2.0, 6.0)
        wrench.params["force_range"] = (-EXTERNAL_FORCE, EXTERNAL_FORCE)
        wrench.params["torque_range"] = (-0.15 * EXTERNAL_FORCE, 0.15 * EXTERNAL_FORCE)


@configclass
class StockSmoothRewardsCfg(RewardsCfg):
    """Stock rewards plus the second-order half of the Sec. S7 smoothness term r_s (against leg jitter)."""

    # r_s weighs the first and second differences of the joint targets equally; the stock first difference is
    # action_rate_l2 at -0.01, so the second difference gets the same weight
    action_second_difference_l2 = RewTerm(func=task_mdp.action_second_difference_l2, weight=-0.01)


@configclass
class StockSmoothCurriculumCfg(StockCurriculumCfg):
    """No warm start: this variant is fine-tuned from a walking stock policy."""

    terrain_particle_filter = particle_filter(warmup_iterations=0)


@configclass
class AnymalDRobustStockSmoothEnvCfg(AnymalDRobustStockEnvCfg):
    """The stock variant with the second-order smoothness penalty, fine-tuned from a trained stock policy."""

    rewards: StockSmoothRewardsCfg = StockSmoothRewardsCfg()
    curriculum: StockSmoothCurriculumCfg = StockSmoothCurriculumCfg()


PUSH_DURATION_S = (0.2, 1.0)
"""[s] Duration of one push (the user, 2026-11-28: short pushes at random times)."""

PUSH_GAP_S = (1.0, 4.0)
"""[s] Time without a push between two pushes, and from the episode start to the first."""

FOOT_RAY_RADIUS = 0.1
"""[m] Lee et al. 2020: 9 scan points around each foot on a 10 cm circle."""


def foot_ray_scanner(foot: str) -> RayCasterCfg:
    """Lee et al. 2020's foot scan cast at the foot: one ray under the foot and 8 on a circle of
    :data:`FOOT_RAY_RADIUS`, yaw-aligned, starting 0.5 m above the foot."""
    return RayCasterCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{foot}",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.5)),
        ray_alignment="yaw",
        pattern_cfg=task_mdp.ConcentricCirclesPatternCfg(radii=(0.0, FOOT_RAY_RADIUS), num_points=(1, 8)),
        max_distance=2.0,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )


@configclass
class FootRaySceneCfg(MySceneCfg):
    """Stock velocity scene plus a 9-ray scanner at each foot (names as :data:`~.env_cfg.FOOT_SCANNERS`)."""

    foot_scanner_LF = foot_ray_scanner("LF_FOOT")
    foot_scanner_RF = foot_ray_scanner("RF_FOOT")
    foot_scanner_LH = foot_ray_scanner("LH_FOOT")
    foot_scanner_RH = foot_ray_scanner("RH_FOOT")


@configclass
class AnymalDRobustStockFootRayPrivilegedEnvCfg(AnymalDRobustStockFootScanPrivilegedEnvCfg):
    """:class:`AnymalDRobustStockFootScanPrivilegedEnvCfg` with rays cast at the feet, the smoothness penalty and a
    narrower friction range (2026-11-28).

    Asked by the user on 2026-11-28:

    * The grid-cut foot scan takes the base-scan points nearest the foot, up to ~7 cm off, so the terrain right under
      the foot may be missed: 9 rays per foot instead (under the foot + 8 on Lee's circle), 36 values as before.
    * The legs look stiff next to ``anymal_d_smooth_s0``, whose only reward difference is
      ``action_second_difference_l2`` (-0.01): added.
    * No sudden low friction: per-foot friction from N(0.8, 0.1) clipped to [0.6, 1.0], slippery feet off.
    * Pushes: short (:data:`PUSH_DURATION_S`) at random times (:data:`PUSH_GAP_S`), random direction, force up to
      50 N (Lee's test push) and torque up to 7.5 N*m, instead of a wrench that never stops.
    * The joint range of motion is logged per episode (wandb ``Gait/range_*``).
    """

    scene: FootRaySceneCfg = FootRaySceneCfg(num_envs=4096, env_spacing=2.5)
    rewards: StockSmoothRewardsCfg = StockSmoothRewardsCfg()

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
        friction = self.events.foot_friction.params
        friction["friction_mean"] = 0.8
        friction["friction_std"] = 0.1
        friction["friction_min"] = 0.6
        friction["friction_max"] = 1.0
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
                "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            },
        )
        # wandb Gait/range_{haa,hfe,kfe}: range of motion per episode [rad]
        self.events.joint_range = EventTerm(
            func=task_mdp.joint_range_logger,
            mode="interval",
            interval_range_s=(0.0, 0.0),
            params={"joint_groups": {"haa": ".*_HAA", "hfe": ".*_HFE", "kfe": ".*_KFE"}},
        )


MAX_LIN_VEL_X = 2.5
"""[m/s] Upper end of the forward-speed command range at the end of its curriculum, the cap on the easiest tiles
(the user, 2026-11-29, as for A2)."""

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
class AnymalDRobustStockFootRayFastPrivilegedEnvCfg(AnymalDRobustStockFootRayPrivilegedEnvCfg):
    """:class:`AnymalDRobustStockFootRayPrivilegedEnvCfg` with A2's forward-speed range (2026-11-29).

    Asked by the user on 2026-11-29, as for A2 (``a2_velocity``'s ``A2RobustStockFootRayFastPrivilegedEnvCfg``):
    forward speed from -1 m/s up to :data:`MAX_LIN_VEL_X`, grown from the stock 1 m/s in 0.5 m/s steps while the
    tracking of the commands near the top (>= 0.8 x the upper end, easy tiles) stays above 0.7 (gate fixed
    2026-11-30); on each robot's tile the upper end is further capped from
    2.5 m/s (easiest) to :data:`MAX_LIN_VEL_X_HARD` (hardest), linearly in the tile's difficulty. Lateral speed
    stays +-1 m/s. A2's pose term and 5 % standing are not applied (ANYmal D has no joint-pose pull).
    """

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity = terrain_capped_command(self.commands.base_velocity)
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
        self.curriculum.lin_vel_x = CurrTerm(
            func=task_mdp.lin_vel_x_curriculum,
            params={
                "command_name": "base_velocity",
                "max_lin_vel_x": MAX_LIN_VEL_X,
                "step": 0.5,
                "threshold": 0.7,
            },
        )


@configclass
class TerrainCriticObsCfg(ObsGroup):
    """The foot rays of :class:`AnymalDRobustStockFootRayPrivilegedEnvCfg` for the critic only (noiseless)."""

    foot_heights = ObsTerm(func=task_mdp.foot_height_scan, params={"sensor_names": FOOT_SCANNERS}, clip=(-1.0, 1.0))

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class BlindObservationsCfg(PrivilegedObservationsCfg):
    """:class:`PrivilegedObservationsCfg` plus the critic-only ``terrain`` group."""

    terrain: TerrainCriticObsCfg = TerrainCriticObsCfg()


@configclass
class AnymalDRobustStockFootRayFastBlindEnvCfg(AnymalDRobustStockFootRayFastPrivilegedEnvCfg):
    """:class:`AnymalDRobustStockFootRayFastPrivilegedEnvCfg` with the foot rays taken out of the actor (2026-12-01).

    Asked by the user on 2026-12-01 after Weekly #8 (supervisors: no perceptive teacher for a blind student). The
    actor keeps ``policy`` (proprioception, base velocity, command) and ``privileged``; the 36 foot-ray heights move
    to the critic-only ``terrain`` group (:class:`~.agents.rsl_rl_ppo_cfg.AnymalDBlindPPORunnerCfg`). Everything
    else, rewards included, is unchanged, so the run compares one-to-one with ``anymal_d_footray_fast_s1``. Still a
    teacher: base velocity and the privileged group are not measured on the hardware.
    """

    observations: BlindObservationsCfg = BlindObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.height_scan = None


@configclass
class AnymalDRobustStockFootRayFastBlindPoseEnvCfg(AnymalDRobustStockFootRayFastBlindEnvCfg):
    """:class:`AnymalDRobustStockFootRayFastBlindEnvCfg` plus a pull towards the default joint pose (2026-12-01).

    First reward candidate for a natural gait. Since the foot-ray task the hind feet sit 0.1-0.24 m forward under the
    body, the front feet 0.3-0.5 m ahead, the base is low (0.35-0.47 m above the front feet vs 0.64 m in
    ``anymal_d_smooth_s0``) and the LF knee folds the other way (KFE up to +3.58 rad); the stock rewards have no
    posture term. Term: sum over the 12 joints of |q - q_default|, the A2 posture term that fixed A2's lopsided stance
    (``PostureRewardsCfg``, -0.05).
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.joint_deviation_l1 = RewTerm(func=joint_deviation_l1, weight=-0.05)


@configclass
class AnymalDRobustStockFootRayFastBlindPoseStillEnvCfg(AnymalDRobustStockFootRayFastBlindPoseEnvCfg):
    """:class:`AnymalDRobustStockFootRayFastBlindPoseEnvCfg` that stands still at a zero command (2026-12-02).

    The pose run kept stepping at a zero command (up to 5 lift-offs/s per foot); the ANYmal D tasks never sample a
    zero command. Adds 5 % standing robots (as A2) and Isaac Lab's ``stand_still_joint_deviation_l1`` (sum over the
    12 joints of |q - q_default| while the commanded planar speed is below 0.06 m/s), weight -0.5.
    """

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.rel_standing_envs = 0.05
        self.rewards.stand_still = RewTerm(
            func=core_mdp.stand_still_joint_deviation_l1, weight=-0.5, params={"command_name": "base_velocity"}
        )


TRACKING = 0.75
"""The paper's tracking coefficient (S7), mapped to the stock tracking weight 1.0: weight = coefficient / 0.75."""


@configclass
class StockCpgCurriculumCfg(StockCurriculumCfg):
    """Particle filter plus the Sec. S3 exponential curriculum factor on the S7 penalties marked c_k."""

    # c_{k+1} = c_k^0.98 per episode; c_0 not stated. The stock events have no wrench for it to scale
    curriculum_factor = CurrTerm(
        func=task_mdp.exponential_curriculum_factor,
        params={
            "initial_factor": 0.3,
            "decay": 0.98,
            "reward_terms": [
                "leg_collision",
                "joint_vel_l2",
                "joint_acc_l2",
                "target_smoothness",
                "dof_torques_l2",
                "foot_slip",
            ],
            "event_ranges": {},
        },
    )


@configclass
class AnymalDRobustStockCpgEnvCfg(AnymalDRobustStockEnvCfg):
    """Recorded, not trained: the stock robot and actuator net with the Miki et al. 2022 CPG action and S7 reward."""

    scene: TeacherSceneCfg = TeacherSceneCfg(num_envs=4096, env_spacing=2.5)
    rewards: TeacherRewardsCfg = TeacherRewardsCfg()
    curriculum: StockCpgCurriculumCfg = StockCpgCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        # Sec. S5: CPG phase offsets (4) + residual joint targets (12); the policy sees the CPG phase (Table S3)
        self.actions.joint_pos = cpg_action()
        self.observations.policy.cpg_phase = ObsTerm(func=task_mdp.cpg_phase)
        # foot height scanners for the foot clearance reward (not observed here)
        for name in FOOT_SCANNERS:
            getattr(self.scene, name).update_period = self.decimation * self.sim.dt

        # -- rewards: Sec. S7 coefficient c_i / 0.75 (the stock tracking weight 1.0 is the paper's 0.75); Isaac Lab
        # multiplies weights by the step. [curriculum]: further x c_k (StockCpgCurriculumCfg)
        rewards = self.rewards
        for name in ("track_lin_vel", "track_ang_vel", "lin_vel_orthogonal"):
            getattr(rewards, name).weight = 0.75 / TRACKING
        rewards.body_motion.weight = -1.0 / TRACKING
        rewards.foot_clearance.weight = -0.003 / TRACKING
        # [curriculum]
        rewards.leg_collision.weight = -0.1 / TRACKING
        # [curriculum] 0.001 on 0.01 |q_dot|^2
        rewards.joint_vel_l2.weight = -0.001 * 0.01 / TRACKING
        # [curriculum] not the paper's 0.001 on |q_ddot|^2, which outweighs tracking 40-fold on a nominal trot (task
        # REPORT, Deviations); Isaac Lab's stock -2.5e-7 at its tracking weight 1.0
        rewards.joint_acc_l2.weight = -2.5e-7
        rewards.knee_front.weight = -0.08 / TRACKING
        rewards.knee_hind.weight = -0.08 / TRACKING
        # [curriculum]
        rewards.target_smoothness.weight = -0.003 / TRACKING
        # [curriculum]
        rewards.dof_torques_l2.weight = -1.0e-6 / TRACKING
        # [curriculum]
        rewards.foot_slip.weight = -0.003 / TRACKING
        # the A2 lattice task's additions, at its tracking weight 1.5 (not in the paper)
        rewards.cpg_phase_advance.weight = -0.1 / 1.5
        rewards.joint_pos_limits.weight = -10.0 / 1.5
        # the stock terms, replaced by the above
        rewards.track_lin_vel_xy_exp = None
        rewards.track_ang_vel_z_exp = None
        rewards.lin_vel_z_l2 = None
        rewards.ang_vel_xy_l2 = None
        rewards.dof_acc_l2 = None
        rewards.action_rate_l2 = None
        rewards.feet_air_time = None
        rewards.undesired_contacts = None
        rewards.flat_orientation_l2 = None
        rewards.dof_pos_limits = None
