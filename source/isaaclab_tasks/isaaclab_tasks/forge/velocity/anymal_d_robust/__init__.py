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

# terrain input cut to the grid points around each foot (Lee et al. 2020; REPORT.md changelog 2026-11-26)
gym.register(
    id="IsaacContrib-Velocity-AnymalDRobust-StockFootScan",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stock_env_cfg:AnymalDRobustStockFootScanEnvCfg",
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

# 2026-11-27: the foot-scan variant plus Lee et al. 2020's privileged information (actor and critic)
gym.register(
    id="IsaacContrib-Velocity-AnymalDRobust-StockFootScan-Privileged",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stock_env_cfg:AnymalDRobustStockFootScanPrivilegedEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AnymalDRobustStockPrivilegedPPORunnerCfg",
    },
)

# 2026-11-28: rays cast at the feet, smoothness penalty, friction N(0.8, 0.1) in [0.6, 1.0], short random pushes
gym.register(
    id="IsaacContrib-Velocity-AnymalDRobust-StockFootRay-Privileged",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stock_env_cfg:AnymalDRobustStockFootRayPrivilegedEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AnymalDRobustStockPrivilegedPPORunnerCfg",
    },
)

# 2026-11-29: the foot-ray task with forward speed up to 2.5 m/s (curriculum), capped to 1.5 m/s on the hardest tiles
gym.register(
    id="IsaacContrib-Velocity-AnymalDRobust-StockFootRay-Fast-Privileged",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stock_env_cfg:AnymalDRobustStockFootRayFastPrivilegedEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AnymalDRobustStockPrivilegedPPORunnerCfg",
    },
)

# 2026-12-01: blind teacher, the fast foot-ray task with the foot rays moved from the actor to the critic
gym.register(
    id="IsaacContrib-Velocity-AnymalDRobust-StockFootRay-Fast-Blind",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stock_env_cfg:AnymalDRobustStockFootRayFastBlindEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AnymalDBlindPPORunnerCfg",
    },
)

# 2026-12-01: the blind task plus a pull towards the default joint pose (feet gathered fore-aft, low base)
gym.register(
    id="IsaacContrib-Velocity-AnymalDRobust-StockFootRay-Fast-Blind-Pose",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stock_env_cfg:AnymalDRobustStockFootRayFastBlindPoseEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AnymalDBlindPPORunnerCfg",
    },
)

# 2026-12-02: the pose task plus 5 % standing robots and a stand-still pull at a zero command
gym.register(
    id="IsaacContrib-Velocity-AnymalDRobust-StockFootRay-Fast-Blind-Pose-Still",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stock_env_cfg:AnymalDRobustStockFootRayFastBlindPoseStillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AnymalDBlindPPORunnerCfg",
    },
)
