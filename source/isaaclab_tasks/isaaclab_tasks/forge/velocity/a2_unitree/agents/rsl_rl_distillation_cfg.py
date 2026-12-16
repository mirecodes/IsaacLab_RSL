# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Distillation of Unitree's perceptive A2 walker into a blind student (ours; Unitree has no student)."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlDistillationAlgorithmCfg, RslRlDistillationRunnerCfg, RslRlMLPModelCfg


@configclass
class A2UnitreeDistillationRunnerCfg(RslRlDistillationRunnerCfg):
    """Student on ``student`` (proprioception history), teacher on ``policy`` (proprioception + height scan).

    The teacher repeats the actor of :class:`~.rsl_rl_ppo_cfg.A2UnitreePPORunnerCfg`, so that its checkpoint
    loads. The student has the same layers; the values of the algorithm are Isaac Lab's ANYmal D distillation
    example, with the rollout and the gradient step shortened for a student without memory.
    """

    # 24: the teacher's rollout length; one gradient step per 4 policy steps (the student is a plain MLP, so the
    # example's 15-step gradient window for recurrent students is not needed)
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    experiment_name = "a2_unitree_student"
    wandb_project = "a2_unitree"
    obs_groups = {"student": ["student"], "teacher": ["policy"]}
    student = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.1, std_type="scalar"),
    )
    teacher = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="scalar"),
    )
    algorithm = RslRlDistillationAlgorithmCfg(num_learning_epochs=2, learning_rate=1.0e-3, gradient_length=4)
