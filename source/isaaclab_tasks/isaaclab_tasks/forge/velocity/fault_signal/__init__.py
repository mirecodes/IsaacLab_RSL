# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fault-signal teachers for A2 and ANYmal D (see ``REPORT.md``)."""

import gymnasium as gym

from . import agents

# 2026-11-30: the fast privileged tasks plus a random fault signal s; tracking x (1 - s), survival x (1 + 3 s)
gym.register(
    id="IsaacContrib-Velocity-FaultSignal-A2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:A2FaultSignalEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2FaultSignalPPORunnerCfg",
    },
)

for robot, cfg in (("A2", "A2"), ("AnymalD", "AnymalD")):
    # 2026-11-30: plus balance penalties (base rate, vertical speed, action rate) x (1 + 3 s), base tilt x s
    gym.register(
        id=f"IsaacContrib-Velocity-FaultSignal-{robot}-Calm",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:{cfg}FaultSignalCalmEnvCfg",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{cfg}FaultSignalCalmPPORunnerCfg",
        },
    )

gym.register(
    id="IsaacContrib-Velocity-FaultSignal-AnymalD",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:AnymalDFaultSignalEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AnymalDFaultSignalPPORunnerCfg",
    },
)

# 2026-11-30: A2 -Calm plus a reward for a still base x s (A2 -Calm kept walking at s = 1)
gym.register(
    id="IsaacContrib-Velocity-FaultSignal-A2-Still",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:A2FaultSignalStillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:A2FaultSignalStillPPORunnerCfg",
    },
)

# 2026-11-30: the signal driven by real faults (motor fault, stuck foot) for the two policies that stop at a high s
for name, cfg in (("A2-Still", "A2FaultSignalStill"), ("AnymalD-Calm", "AnymalDFaultSignalCalm")):
    gym.register(
        id=f"IsaacContrib-Velocity-FaultSignal-{name}-Real",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:{cfg}RealEnvCfg",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{cfg}RealPPORunnerCfg",
        },
    )
