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

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.core.velocity.config.anymal_d.rough_env_cfg import AnymalDRoughEnvCfg
from isaaclab_tasks.core.velocity.velocity_env_cfg import CurriculumCfg, EventsCfg, RewardsCfg

from . import mdp as task_mdp
from .env_cfg import FOOT_SCANNERS, TeacherRewardsCfg, TeacherSceneCfg, cpg_action, teacher_terrain_generator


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
