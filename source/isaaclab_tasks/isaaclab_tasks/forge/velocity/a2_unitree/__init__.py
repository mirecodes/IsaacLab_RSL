# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree's own A2 rough-terrain velocity task (unitree_rl_mjlab ``Unitree-A2-Rough``) and its blind student."""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="IsaacContrib-Velocity-A2Unitree-Rough",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:A2UnitreeRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2UnitreePPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Velocity-A2Unitree-Rough-Latent",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:A2UnitreeRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_latent_cfg:A2UnitreeLatentPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Velocity-A2Unitree-Rough-Latent-Wide",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:A2UnitreeRoughWideEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_latent_cfg:A2UnitreeLatentWidePPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Velocity-A2Unitree-Rough-Student-Lee",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:A2UnitreeRoughStudentLeeEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_latent_cfg:A2UnitreeStudentLeeRunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Velocity-A2Unitree-Rough-Student-FromLatent",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:A2UnitreeRoughStudentEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_latent_cfg:A2UnitreeStudentFromLatentRunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Velocity-A2Unitree-Rough-Student",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:A2UnitreeRoughStudentEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_distillation_cfg:A2UnitreeDistillationRunnerCfg",
    },
)
