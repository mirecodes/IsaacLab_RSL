# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_tasks.forge.velocity.anymal_d_robust.agents.rsl_rl_ppo_cfg import AnymalDRobustStockPPORunnerCfg


@configclass
class AnymalDAmblePPORunnerCfg(AnymalDRobustStockPPORunnerCfg):
    """The trained stock ANYmal D runner (network, PPO, 10000 iterations), from scratch: the observation is new."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "anymal_d_amble"
