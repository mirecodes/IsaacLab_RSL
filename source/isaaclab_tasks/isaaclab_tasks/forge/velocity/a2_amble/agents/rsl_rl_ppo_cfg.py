# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_tasks.forge.velocity.a2_velocity.agents.rsl_rl_ppo_cfg import A2RobustTeacherPPORunnerCfg


@configclass
class A2AmblePPORunnerCfg(A2RobustTeacherPPORunnerCfg):
    """The teacher's network, PPO settings and budget, from scratch: the action space is new (13 instead of 16)."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "a2_amble"


@configclass
class A2AmbleCrawlPPORunnerCfg(A2AmblePPORunnerCfg):
    """As :class:`A2AmblePPORunnerCfg`, for the crawl (duty factor 0.75)."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "a2_amble_crawl"


@configclass
class A2AmbleWTWPPORunnerCfg(A2AmblePPORunnerCfg):
    """As :class:`A2AmblePPORunnerCfg`, with Walk These Ways' gait rewards."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "a2_amble_wtw"


@configclass
class A2AmbleCrawlWTWPPORunnerCfg(A2AmblePPORunnerCfg):
    """As :class:`A2AmblePPORunnerCfg`, for the crawl with Walk These Ways' gait rewards."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "a2_amble_crawl_wtw"


@configclass
class A2AmbleStrongWrenchPPORunnerCfg(A2AmblePPORunnerCfg):
    """As :class:`A2AmblePPORunnerCfg`, with twice the external wrench."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "a2_amble_wrench2"


@configclass
class A2AmbleCrawlStrongWrenchPPORunnerCfg(A2AmblePPORunnerCfg):
    """As :class:`A2AmblePPORunnerCfg`, for the crawl with twice the external wrench."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "a2_amble_crawl_wrench2"


@configclass
class A2AmbleCrouchPPORunnerCfg(A2AmblePPORunnerCfg):
    """As :class:`A2AmblePPORunnerCfg`, for the crouched amble on the lattice terrains; the A2 lattice task's budget."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "a2_amble_crouch"
        # as A2RobustTeacherLatticePPORunnerCfg: 10000 iterations (Lee et al. 2020's teacher budget)
        self.max_iterations = 10000


@configclass
class A2AmbleWrench4PPORunnerCfg(A2AmblePPORunnerCfg):
    """As :class:`A2AmblePPORunnerCfg`, for the four-times-wrench diagnostic."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "a2_amble_wrench4"
