# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A2 robust teacher walking a lateral-sequence amble: ``IsaacContrib-Velocity-A2Amble``. See ``REPORT.md``."""

import gymnasium as gym

from . import agents

gym.register(
    id="IsaacContrib-Velocity-A2Amble",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:A2AmbleEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2AmblePPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Velocity-A2Amble-Crawl",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:A2AmbleCrawlEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2AmbleCrawlPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Velocity-A2Amble-WTW",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:A2AmbleWTWEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2AmbleWTWPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Velocity-A2Amble-CrawlWTW",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:A2AmbleCrawlWTWEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2AmbleCrawlWTWPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Velocity-A2Amble-Wrench2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:A2AmbleStrongWrenchEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2AmbleStrongWrenchPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Velocity-A2Amble-CrawlWrench2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:A2AmbleCrawlStrongWrenchEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2AmbleCrawlStrongWrenchPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Velocity-A2Amble-Crouch",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:A2AmbleCrouchEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2AmbleCrouchPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Velocity-A2Amble-Wrench4",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:A2AmbleWrench4EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2AmbleWrench4PPORunnerCfg",
    },
)
