# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO runner for the ANYmal D teacher: network of Miki et al. 2022 Sec. S6, hyperparameters of Table S1."""

from dataclasses import MISSING

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from isaaclab_tasks.core.velocity.config.anymal_d.agents.rsl_rl_ppo_cfg import AnymalDRoughPPORunnerCfg


@configclass
class ExponentialDecayPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """Configuration for :class:`~.ppo.ExponentialDecayPPO`."""

    class_name: str = "isaaclab_tasks.forge.velocity.anymal_d_robust.agents.ppo:ExponentialDecayPPO"

    learning_rate_decay: float = MISSING
    """Factor applied to the learning rate after every iteration."""


@configclass
class ChunkEncoderMLPModelCfg(RslRlMLPModelCfg):
    """Configuration for :class:`~.models.ChunkEncoderMLPModel` (copied from ``contrib/keyboard``, plus chunks)."""

    class_name: str = "isaaclab_tasks.forge.velocity.anymal_d_robust.agents.models:ChunkEncoderMLPModel"

    @configclass
    class EncoderCfg:
        """MLP encoder of one observation group."""

        hidden_dims: list[int] = MISSING
        """Hidden dimensions of the encoder MLP."""

        latent_dim: int = MISSING
        """Output dimension per chunk."""

        activation: str = "elu"
        """Activation of the encoder MLP."""

        last_activation: str | None = "elu"
        """Activation applied to the encoder output. None for a linear output."""

        num_chunks: int = 1
        """Number of equal chunks the group is split into; one shared encoder is applied to each."""

    encoder_cfg: dict[str, EncoderCfg] = MISSING
    """Mapping from observation group name to its encoder."""


LEAKY_RELU = "lrelu"
"""Sec. S6: LeakyReLU in every MLP (rsl_rl's default negative slope 0.01; the paper states none)."""


@configclass
class AnymalDRobustTeacherPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    # Table S1: 1000 envs x 250 steps = 250k samples per iteration; here 4096 envs x 61 steps = 249,856
    num_steps_per_env = 61
    # not stated in the paper; about 1e9 samples
    max_iterations = 4000
    save_interval = 100
    experiment_name = "anymal_d_robust_teacher"
    # used only with --logger wandb
    wandb_project = "anymal_d_robust"
    obs_groups = {"actor": ["proprio", "height", "privileged"], "critic": ["proprio", "height", "privileged"]}
    # Sec. S6: main MLP {256, 160, 128} on proprioception + height latents (4 x 24) + privileged latent (24)
    actor = ChunkEncoderMLPModelCfg(
        hidden_dims=[256, 160, 128],
        activation=LEAKY_RELU,
        # Sec. S3: all observations normalized by running mean and std (each encoded group by its own)
        obs_normalization=True,
        # Sec. 4: Gaussian policy with a learned sigma per action; RSLGym learns log sigma and its ANYmal example
        # starts at 1 (the paper states neither)
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="log"),
        encoder_cfg={
            # Sec. S6: g_e {80, 60} -> 24, applied to each foot's 52 samples (sharing across feet not stated)
            "height": ChunkEncoderMLPModelCfg.EncoderCfg(
                hidden_dims=[80, 60], latent_dim=24, activation=LEAKY_RELU, last_activation=LEAKY_RELU, num_chunks=4
            ),
            # Sec. S6: g_p {64, 32} -> 24
            "privileged": ChunkEncoderMLPModelCfg.EncoderCfg(
                hidden_dims=[64, 32], latent_dim=24, activation=LEAKY_RELU, last_activation=LEAKY_RELU
            ),
        },
    )
    # critic not stated in the paper: the main MLP's shape on all observations
    critic = RslRlMLPModelCfg(hidden_dims=[256, 160, 128], activation=LEAKY_RELU, obs_normalization=True)
    algorithm = ExponentialDecayPpoAlgorithmCfg(
        # not stated in the paper: RSLGym's PPO defaults (its cited implementation, ref. [70])
        value_loss_coef=0.5,
        use_clipped_value_loss=True,
        max_grad_norm=0.5,
        # only used by the adaptive schedule, which this runner does not use
        desired_kl=0.01,
        # Table S1
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=2,
        # Table S1 batch size 8300: 249,856 / 30 = 8,329 samples per minibatch
        num_mini_batches=30,
        # Table S1: 5e-4 with exponential decay 0.9999 per iteration
        learning_rate=5.0e-4,
        learning_rate_decay=0.9999,
        schedule="fixed",
        gamma=0.996,
        lam=0.95,
    )


@configclass
class AnymalDRobustStockPPORunnerCfg(AnymalDRoughPPORunnerCfg):
    """Isaac Lab's stock ANYmal D rough runner; only the run length and names differ."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "anymal_d_robust_stock"
        self.wandb_project = "anymal_d_robust"
        # the A2 lattice task's length (same 4096 envs x 24 steps): 1000 warm-start iterations, then the particle
        # filter; about 9.8e8 samples, the CPG teacher's budget
        self.max_iterations = 10000
        self.save_interval = 100


@configclass
class AnymalDRobustStockPrivilegedPPORunnerCfg(AnymalDRobustStockPPORunnerCfg):
    """The stock runner with the privileged group fed to the actor and the critic (2026-11-27)."""

    def __post_init__(self):
        super().__post_init__()
        self.obs_groups = {"actor": ["policy", "privileged"], "critic": ["policy", "privileged"]}


@configclass
class AnymalDBlindPPORunnerCfg(AnymalDRobustStockPrivilegedPPORunnerCfg):
    """:class:`AnymalDRobustStockPrivilegedPPORunnerCfg` with the foot rays (``terrain``) fed to the critic only
    (2026-12-01)."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "anymal_d_blind"
        self.obs_groups = {"actor": ["policy", "privileged"], "critic": ["policy", "privileged", "terrain"]}
        # crash guard (no effect on a healthy run): the recovery run long_anymal_d_v14 died at iteration ~12800 with
        # a negative std; log-std clamped to [0.05, 1.5] as in A2RobustStockPPORunnerCfg
        self.actor.distribution_cfg = RslRlMLPModelCfg.GaussianDistributionCfg(
            init_std=1.0, std_type="log", std_range=(0.05, 1.5)
        )


@configclass
class AnymalDRobustStockSmoothPPORunnerCfg(AnymalDRobustStockPPORunnerCfg):
    """The stock runner for fine-tuning a stock policy with the smoothness penalty (``--checkpoint``)."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "anymal_d_robust_stock_smooth"
        # iterations after the checkpoint's (the runner counts on from it)
        self.max_iterations = 2000


@configclass
class AnymalDRobustStockCpgPPORunnerCfg(AnymalDRobustStockPPORunnerCfg):
    """The stock runner for the recorded CPG variant."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "anymal_d_robust_stock_cpg"
