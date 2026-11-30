# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""ANYmal D walking a lateral-sequence amble with Walk These Ways' gait clock and rewards:
``IsaacContrib-Velocity-AnymalDAmble``. See ``REPORT.md``."""

import gymnasium as gym

from . import agents

gym.register(
    id="IsaacContrib-Velocity-AnymalDAmble",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:AnymalDAmbleEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AnymalDAmblePPORunnerCfg",
    },
)
