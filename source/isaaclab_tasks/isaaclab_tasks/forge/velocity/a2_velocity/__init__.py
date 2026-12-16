# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree A2 counterpart of the Go2 study: the base, robust, and energy-efficient tasks rescaled to A2."""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="IsaacContrib-Velocity-A2Study-Base",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.base_env_cfg:A2StudyBaseEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2StudyBasePPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Velocity-A2Study-BaseLattice",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.base_lattice_env_cfg:A2StudyBaseLatticeEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2StudyBaseLatticePPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Velocity-A2Study-Steering",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.steering_env_cfg:A2SteeringEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2SteeringPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Velocity-A2Study-RobustTeacher",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robust_env_cfg:A2RobustTeacherEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2RobustTeacherPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Velocity-A2Study-RobustTeacherLattice",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.lattice_env_cfg:A2RobustTeacherLatticeEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2RobustTeacherLatticePPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Velocity-A2Study-RobustStock",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robust_stock_env_cfg:A2RobustStockEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2RobustStockPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Velocity-A2Study-RobustStock-Height",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robust_stock_env_cfg:A2RobustStockHeightEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2RobustStockPPORunnerCfg",
    },
)

# terrain input cut to the grid points around each foot (Lee et al. 2020), asked by the user on 2026-11-26
gym.register(
    id="IsaacContrib-Velocity-A2Study-RobustStock-Height-FootScan",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robust_stock_env_cfg:A2RobustStockHeightFootScanEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2RobustStockPPORunnerCfg",
    },
)

# 2026-11-27, after the lopsided Height-FootScan gait: the foot scan alone, and with a joint-pose term instead
for _id, _cfg in (
    ("FootScan", "A2RobustStockFootScanEnvCfg"),
    ("FootScan-Posture", "A2RobustStockFootScanPostureEnvCfg"),
    # 2026-11-27: posture term faded with the command speed, longer swings, slightly smoother actions
    ("FootScan-Gait", "A2RobustStockFootScanGaitEnvCfg"),
):
    gym.register(
        id=f"IsaacContrib-Velocity-A2Study-RobustStock-{_id}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.robust_stock_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2RobustStockPPORunnerCfg",
        },
    )

# diagnostics: the lattice task on flat tiles, or with only one group of types shaped
for _variant in ("Flat", "Perlin", "Boxes", "Stairs"):
    gym.register(
        id=f"IsaacContrib-Velocity-A2Study-RobustTeacherLattice{_variant}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.lattice_env_cfg:A2RobustTeacherLattice{_variant}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2RobustTeacherLatticePPORunnerCfg",
        },
    )

gym.register(
    id="IsaacContrib-Velocity-A2Study-EnergyTeacher",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.energy_env_cfg:A2EnergyTeacherEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2EnergyTeacherPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Velocity-A2Study-EnergyTeacherRough",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.energy_env_cfg:A2EnergyTeacherRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2EnergyTeacherRoughPPORunnerCfg",
    },
)

# 2026-11-27: the gait task plus Lee et al. 2020's privileged information (actor and critic)
gym.register(
    id="IsaacContrib-Velocity-A2Study-RobustStock-FootScan-Gait-Privileged",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robust_stock_env_cfg:A2RobustStockFootScanGaitPrivilegedEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2RobustStockPrivilegedPPORunnerCfg",
    },
)

# 2026-11-28: rays cast at the feet, smoothness penalty, friction N(0.8, 0.1) in [0.6, 1.0], short random pushes
gym.register(
    id="IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Privileged",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robust_stock_env_cfg:A2RobustStockFootRayPrivilegedEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2RobustStockPrivilegedPPORunnerCfg",
    },
)

# 2026-11-29: the foot-ray task with forward speed up to 2.5 m/s (curriculum; 1.5 m/s on the hardest tiles), a looser
# joint-pose pull, 5 % standing
gym.register(
    id="IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Fast-Privileged",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robust_stock_env_cfg:A2RobustStockFootRayFastPrivilegedEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2RobustStockPrivilegedPPORunnerCfg",
    },
)

# 2026-12-01: blind teacher, the fast foot-ray task with the foot rays moved from the actor to the critic
gym.register(
    id="IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Fast-Blind",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robust_stock_env_cfg:A2RobustStockFootRayFastBlindEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2BlindPPORunnerCfg",
    },
)

# 2026-12-01: the blind task plus a hip-abduction pull at every speed (narrowing hind feet)
gym.register(
    id="IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Fast-Blind-Hip",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robust_stock_env_cfg:A2RobustStockFootRayFastBlindHipEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2BlindPPORunnerCfg",
    },
)

# 2026-12-15: the default walker made to stand safely: tilt penalty at small commands, commands every 4-8 s, up to 2 m/s
gym.register(
    id="IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Fast-Blind-Hip-Stand",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robust_stock_env_cfg:A2RobustStockFootRayFastBlindHipStandEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2BlindPPORunnerCfg",
    },
)

# 2026-12-15: the stand task with every penalty as a bounded exponential kernel w exp(-x / sigma)
gym.register(
    id="IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Fast-Blind-Hip-Stand-Exp",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robust_stock_env_cfg:A2RobustStockFootRayFastBlindHipStandExpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2BlindPPORunnerCfg",
    },
)

# 2026-12-16: -Stand-Exp with the tilt kernel at every command, 20 % slow-walk commands and two more critic inputs
gym.register(
    id="IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Fast-Blind-Hip-Stand-Exp-Mix",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robust_stock_env_cfg:A2RobustStockFootRayFastBlindHipStandExpMixEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2BlindPPORunnerCfg",
    },
)

# 2026-12-16: the -Mix task with kernels on the posture terms only, regularisers unbounded again
gym.register(
    id="IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Fast-Blind-Hip-Stand-Mix-Hybrid",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robust_stock_env_cfg:A2RobustStockFootRayFastBlindHipStandMixHybridEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2BlindPPORunnerCfg",
    },
)

# 2026-12-16: the -Mix task trained with left-right mirror data augmentation (same env, runner + symmetry)
gym.register(
    id="IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Fast-Blind-Hip-Stand-Exp-Mix-Sym",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robust_stock_env_cfg:A2RobustStockFootRayFastBlindHipStandExpMixEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2BlindSymmetryPPORunnerCfg",
    },
)
