# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlSymmetryCfg

from isaaclab_tasks.core.velocity.config.anymal_d.agents.rsl_rl_ppo_cfg import AnymalDRoughPPORunnerCfg


@configclass
class A2StudyBasePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Same network, PPO hyperparameters and budgets as the Go2 study (the stock Go2 rough task's)."""

    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 100
    experiment_name = "a2_study_base"
    # used only with --logger wandb
    wandb_project = "a2_study"
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class A2StudyBaseLatticePPORunnerCfg(A2StudyBasePPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.experiment_name = "a2_study_base_lattice"
        # the ANYmal D stock lattice task's budget
        self.max_iterations = 10000
        # log-std, as in the ANYmal D task, clamped to [0.05, 1.5]: PPO's clip bounds each update, not the std, and
        # with the actions clipped (below) the entropy bonus grew a2_base_lattice_s2's mean std from 0.97 (iteration
        # 6000) to 28.8 (9999)
        self.actor.distribution_cfg = RslRlMLPModelCfg.GaussianDistributionCfg(
            init_std=1.0, std_type="log", std_range=(0.05, 1.5)
        )
        # a2_base_lattice_s0 / s1 diverged to NaN at iterations 2092 / 1803: from iteration ~1100 (after the terrain
        # warm start) a few robots sent ever larger actions (action_rate_l2 down to -2.9e5 per episode; the last
        # action is observed, so it feeds back), the value loss reached 2e14. Clipping bounds the action the env sees:
        # 5 x the 0.25 action scale = +-1.25 rad joint offset
        self.clip_actions = 5.0


@configclass
class A2SteeringPPORunnerCfg(A2StudyBasePPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.experiment_name = "a2_study_steering"


@configclass
class A2RobustTeacherPPORunnerCfg(A2StudyBasePPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.experiment_name = "a2_study_robust_teacher"
        # harder terrain and the CPG action space need longer training than the stock task
        self.max_iterations = 3000


@configclass
class A2RobustTeacherLatticePPORunnerCfg(A2RobustTeacherPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.experiment_name = "a2_study_robust_teacher_lattice"
        # Lee et al. 2020 Table S7: teacher trained for 10000 iterations (8e8 samples, "until convergence" in
        # Algorithm S1); Miki et al. 2022 states no count. 10000 x 4096 envs x 24 steps = 9.8e8 samples, the ANYmal D
        # teacher's budget (4000 x 250k)
        self.max_iterations = 10000


@configclass
class A2EnergyTeacherPPORunnerCfg(A2StudyBasePPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.experiment_name = "a2_study_energy_teacher"
        # same budget as the robust teacher; the paper trains 15000 iterations of ~100k transitions
        self.max_iterations = 3000


@configclass
class A2EnergyTeacherRoughPPORunnerCfg(A2EnergyTeacherPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.experiment_name = "a2_study_energy_teacher_rough"


@configclass
class A2RobustStockPPORunnerCfg(AnymalDRoughPPORunnerCfg):
    """Isaac Lab's stock ANYmal D rough runner (as ``AnymalDRobustStockPPORunnerCfg``), plus the a2_base_lattice crash
    guards."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "a2_study_robust_stock"
        self.wandb_project = "a2_study"
        # the ANYmal D stock lattice task's length: 1000 warm-start iterations, then the particle filter
        self.max_iterations = 10000
        self.save_interval = 100
        # a2_base_lattice_s0 / s1 diverged to NaN (std negative, then NaN; a few robots fed back ever larger actions):
        # log-std clamped to [0.05, 1.5] and actions clipped at 5 x the 0.25 scale = +-1.25 rad
        self.actor.distribution_cfg = RslRlMLPModelCfg.GaussianDistributionCfg(
            init_std=1.0, std_type="log", std_range=(0.05, 1.5)
        )
        self.clip_actions = 5.0


@configclass
class A2RobustStockPrivilegedPPORunnerCfg(A2RobustStockPPORunnerCfg):
    """:class:`A2RobustStockPPORunnerCfg` with the privileged group fed to the actor and the critic (2026-11-27)."""

    def __post_init__(self):
        super().__post_init__()
        self.obs_groups = {"actor": ["policy", "privileged"], "critic": ["policy", "privileged"]}


@configclass
class A2BlindPPORunnerCfg(A2RobustStockPrivilegedPPORunnerCfg):
    """:class:`A2RobustStockPrivilegedPPORunnerCfg` with the foot rays (``terrain``) fed to the critic only
    (2026-12-01)."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "a2_blind"
        self.obs_groups = {"actor": ["policy", "privileged"], "critic": ["policy", "privileged", "terrain"]}


@configclass
class A2BlindSymmetryPPORunnerCfg(A2BlindPPORunnerCfg):
    """:class:`A2BlindPPORunnerCfg` plus left-right mirror data augmentation (2026-12-16): every PPO mini-batch is
    doubled by its mirror image (:func:`~..mdp.symmetry.compute_symmetric_states`). Every other value is the parent's."""

    def __post_init__(self):
        super().__post_init__()
        from isaaclab_tasks.forge.velocity.a2_velocity.mdp.symmetry import compute_symmetric_states

        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True, data_augmentation_func=compute_symmetric_states
        )
