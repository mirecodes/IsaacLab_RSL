# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Runners of the fault-signal teachers: the fast tasks' privileged runners with the ``fault`` group appended."""

from isaaclab.utils import configclass

from isaaclab_tasks.forge.velocity.a2_velocity.agents.rsl_rl_ppo_cfg import A2RobustStockPrivilegedPPORunnerCfg
from isaaclab_tasks.forge.velocity.anymal_d_robust.agents.rsl_rl_ppo_cfg import (
    AnymalDRobustStockPrivilegedPPORunnerCfg,
)

OBS_GROUPS = {"actor": ["policy", "privileged", "fault"], "critic": ["policy", "privileged", "fault"]}
"""``fault`` last: the warm start (``scripts/forge/fault_signal/train.py``) zero-pads the inputs at the end."""

FINE_TUNE_ITERATIONS = 2000
"""Iterations after the fast checkpoint (the runner counts on from its 9999)."""


@configclass
class A2FaultSignalPPORunnerCfg(A2RobustStockPrivilegedPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.obs_groups = OBS_GROUPS
        self.experiment_name = "fault_signal_a2"
        self.wandb_project = "fault_signal"
        self.max_iterations = FINE_TUNE_ITERATIONS


@configclass
class AnymalDFaultSignalPPORunnerCfg(AnymalDRobustStockPrivilegedPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.obs_groups = OBS_GROUPS
        self.experiment_name = "fault_signal_anymal_d"
        self.wandb_project = "fault_signal"
        self.max_iterations = FINE_TUNE_ITERATIONS


@configclass
class A2FaultSignalCalmPPORunnerCfg(A2FaultSignalPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "fault_signal_a2_calm"


@configclass
class AnymalDFaultSignalCalmPPORunnerCfg(AnymalDFaultSignalPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "fault_signal_anymal_d_calm"


@configclass
class A2FaultSignalStillPPORunnerCfg(A2FaultSignalPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "fault_signal_a2_still"


@configclass
class A2FaultSignalStillRealPPORunnerCfg(A2FaultSignalPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "fault_signal_a2_still_real"


@configclass
class AnymalDFaultSignalCalmRealPPORunnerCfg(AnymalDFaultSignalPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "fault_signal_anymal_d_calm_real"
