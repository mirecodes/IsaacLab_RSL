# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""ANYmal D teacher policy after Miki et al. 2022 (see REPORT.md)."""

import gymnasium as gym

from . import agents

gym.register(
    id="IsaacContrib-Velocity-AnymalDRobust-Teacher",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:AnymalDRobustTeacherEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AnymalDRobustTeacherPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Velocity-AnymalDRobust-Stock",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stock_env_cfg:AnymalDRobustStockEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AnymalDRobustStockPPORunnerCfg",
    },
)

# fine-tuned from a Stock checkpoint (REPORT.md section 6)
gym.register(
    id="IsaacContrib-Velocity-AnymalDRobust-StockSmooth",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stock_env_cfg:AnymalDRobustStockSmoothEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AnymalDRobustStockSmoothPPORunnerCfg",
    },
)

# recorded, not trained (REPORT.md section 6)
gym.register(
    id="IsaacContrib-Velocity-AnymalDRobust-StockCpg",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stock_env_cfg:AnymalDRobustStockCpgEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AnymalDRobustStockCpgPPORunnerCfg",
    },
)
