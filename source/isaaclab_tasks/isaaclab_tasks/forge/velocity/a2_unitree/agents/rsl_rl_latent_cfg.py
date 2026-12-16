# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Runner cfgs of the Lee et al. 2020 scheme on the A2 Unitree task: a teacher with a height-scan encoder, a GRU
student distilled with an action and a latent loss, and the plain history student distilled from that teacher.
The classes are in ``networks.py`` and are named as ``module:Class`` (rsl_rl resolves such strings)."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlDistillationAlgorithmCfg,
    RslRlMLPModelCfg,
    RslRlRNNModelCfg,
    RslRlSymmetryCfg,
)

from .rsl_rl_distillation_cfg import A2UnitreeDistillationRunnerCfg
from .rsl_rl_ppo_cfg import A2UnitreePPORunnerCfg

_NETWORKS = f"{__package__}.networks"


@configclass
class EncoderModelCfg(RslRlMLPModelCfg):
    """:class:`~.networks.EncoderMLPModel`: 47 proprioception values + 187 scan values, scan -> [128, 64] -> 32."""

    class_name: str = f"{_NETWORKS}:EncoderMLPModel"
    proprio_dim: int = 47
    encoder_dims: list[int] = [128, 64]
    latent_dim: int = 32


@configclass
class GRUStudentModelCfg(RslRlRNNModelCfg):
    """:class:`~.networks.GRUStudentModel`: GRU(256) -> linear -> latent 32, then the teacher's head."""

    class_name: str = f"{_NETWORKS}:GRUStudentModel"
    latent_dim: int = 32


@configclass
class LeeDistillationAlgorithmCfg(RslRlDistillationAlgorithmCfg):
    class_name: str = f"{_NETWORKS}:LeeDistillation"


def _teacher_cfg() -> EncoderModelCfg:
    """The actor of :class:`A2UnitreeLatentPPORunnerCfg`, so that its checkpoint loads."""
    return EncoderModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="scalar"),
    )


@configclass
class A2UnitreeLatentPPORunnerCfg(A2UnitreePPORunnerCfg):
    """Unitree's PPO values; only the actor differs. 5000 iterations: the command curriculum widens at step
    5000 * 24, so ``model_4900.pt`` is the checkpoint to distill."""

    max_iterations = 5000
    experiment_name = "a2_unitree_latent"
    actor = _teacher_cfg()

    def __post_init__(self):
        super().__post_init__()
        # left-right mirror data augmentation of every PPO mini-batch (no mirror loss); imported here because the
        # task's mdp package is heavy
        from isaaclab_tasks.forge.velocity.a2_unitree.mdp.symmetry import compute_symmetric_states

        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True, data_augmentation_func=compute_symmetric_states
        )


@configclass
class A2UnitreeLatentWidePPORunnerCfg(A2UnitreeLatentPPORunnerCfg):
    """Warm start of the latent teacher on the wide command range: same experiment folder, 3000 iterations."""

    max_iterations = 3000


@configclass
class A2UnitreeStudentLeeRunnerCfg(A2UnitreeDistillationRunnerCfg):
    """GRU student on single-step proprioception (``student``), teacher on ``policy``.

    ``gradient_length`` = ``num_steps_per_env`` = 48 steps (0.96 s, about 1.6 gait cycles of 0.6 s): one backward
    per learning epoch over the whole rollout, the hidden state restarts at the rollout start in every epoch.
    """

    num_steps_per_env = 48
    experiment_name = "a2_unitree_student_lee"
    student = GRUStudentModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.1, std_type="scalar"),
        rnn_type="gru",
        rnn_hidden_dim=256,
        rnn_num_layers=1,
    )
    teacher = _teacher_cfg()
    algorithm = LeeDistillationAlgorithmCfg(num_learning_epochs=2, learning_rate=1.0e-3, gradient_length=48)


@configclass
class A2UnitreeStudentFromLatentRunnerCfg(A2UnitreeDistillationRunnerCfg):
    """The plain history student of :class:`A2UnitreeDistillationRunnerCfg` (action loss only), encoder teacher."""

    experiment_name = "a2_unitree_student_fromlatent"
    teacher = _teacher_cfg()
