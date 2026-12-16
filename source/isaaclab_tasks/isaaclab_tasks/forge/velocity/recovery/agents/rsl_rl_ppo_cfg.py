# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Runners of the recovery policy: the fast tasks' privileged runners with the ``risk`` group appended."""

import dataclasses
from dataclasses import MISSING

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlPpoAlgorithmCfg

from isaaclab_tasks.forge.velocity.a2_velocity.agents.rsl_rl_ppo_cfg import (
    A2BlindPPORunnerCfg,
    A2RobustStockPrivilegedPPORunnerCfg,
)
from isaaclab_tasks.forge.velocity.anymal_d_robust.agents.rsl_rl_ppo_cfg import (
    AnymalDBlindPPORunnerCfg,
    AnymalDRobustStockPrivilegedPPORunnerCfg,
)

OBS_GROUPS = {"actor": ["policy", "privileged", "risk"], "critic": ["policy", "privileged", "risk"]}
"""``risk`` last: the warm start (``scripts/forge/train_widen.py``) zero-pads the inputs at the end. One large
policy, the base [512, 256, 128] MLP (the user, 2026-11-30: no mixture of experts)."""

FINE_TUNE_ITERATIONS = 3000
"""Iterations after the fast checkpoint (the runner counts on from it)."""


@configclass
class A2RecoveryPPORunnerCfg(A2RobustStockPrivilegedPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.obs_groups = OBS_GROUPS
        self.experiment_name = "recovery_a2"
        self.wandb_project = "recovery"
        self.max_iterations = FINE_TUNE_ITERATIONS


@configclass
class AnymalDRecoveryPPORunnerCfg(AnymalDRobustStockPrivilegedPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.obs_groups = OBS_GROUPS
        self.experiment_name = "recovery_anymal_d"
        self.wandb_project = "recovery"
        self.max_iterations = FINE_TUNE_ITERATIONS


BLIND_OBS_GROUPS = {"actor": ["policy", "privileged", "risk"], "critic": ["policy", "privileged", "terrain", "risk"]}
"""Blind defaults: the foot rays (``terrain``) stay critic-only; ``risk`` last in both (zero-padded warm start)."""


@configclass
class A2RecoveryBlindPPORunnerCfg(A2BlindPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.obs_groups = BLIND_OBS_GROUPS
        self.experiment_name = "recovery_a2_blind"
        self.wandb_project = "recovery"
        self.max_iterations = FINE_TUNE_ITERATIONS


@configclass
class AnymalDRecoveryBlindPPORunnerCfg(AnymalDBlindPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.obs_groups = BLIND_OBS_GROUPS
        self.experiment_name = "recovery_anymal_d_blind"
        self.wandb_project = "recovery"
        self.max_iterations = FINE_TUNE_ITERATIONS
        # the ANYmal D teachers have no action clip (A2's is 5): quick_anymal_d_blind_t025 / t05 died on a few robots
        # sending ever larger actions (action_rate_l2 -3961 per episode, then std < 0), as anymal_d_blind_pose_long
        # did at 23,732; 5 x the 0.5 action scale = +-2.5 rad joint offset, far beyond normal walking
        self.clip_actions = 5.0


@configclass
class A2RecoveryBlindCleanPPORunnerCfg(A2RecoveryBlindPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "recovery_a2_blind_clean"
        # A2 recovery fine-tunes diverge at 0.005 (action std to the 1.5 cap; 20261204_blind_recovery)
        self.algorithm.entropy_coef = 0.001


@configclass
class AnymalDRecoveryBlindCleanPPORunnerCfg(AnymalDRecoveryBlindPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "recovery_anymal_d_blind_clean"


HIDDEN_OBS_GROUPS = {
    "actor": ["policy", "privileged", "legs"],
    "critic": ["policy", "privileged", "terrain", "legs", "risk"],
}
"""``-Blind-Hidden``: the actor sees the leg-fault signals but not the risk; the critic sees both. New groups last in
both, so the zero-padded warm start from the blind defaults holds (not from a recovery checkpoint: its actor tail is
150 wide, this one 120)."""


@configclass
class A2RecoveryBlindHiddenPPORunnerCfg(A2RecoveryBlindCleanPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.obs_groups = HIDDEN_OBS_GROUPS
        self.experiment_name = "recovery_a2_blind_hidden"


@configclass
class AnymalDRecoveryBlindHiddenPPORunnerCfg(AnymalDRecoveryBlindCleanPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.obs_groups = HIDDEN_OBS_GROUPS
        self.experiment_name = "recovery_anymal_d_blind_hidden"


@configclass
class A2RecoveryBlindRetreatPPORunnerCfg(A2RecoveryBlindHiddenPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "recovery_a2_blind_retreat"


@configclass
class AnymalDRecoveryBlindRetreatPPORunnerCfg(AnymalDRecoveryBlindHiddenPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "recovery_anymal_d_blind_retreat"


@configclass
class A2RecoveryBlindRetreatAnchorPPORunnerCfg(A2RecoveryBlindRetreatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "recovery_a2_blind_anchor"


@configclass
class AnymalDRecoveryBlindRetreatAnchorPPORunnerCfg(AnymalDRecoveryBlindRetreatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "recovery_anymal_d_blind_anchor"


KICKSTART_BASE_CHECKPOINT = {
    # mirror env_cfg.ANCHOR_CHECKPOINT (this module must not import the env cfg)
    "a2": "logs/rsl_rl/a2_blind/2026-12-03_14-04-55_a2_blind_hip01_long/model_29998.pt",
    "anymal_d": "logs/rsl_rl/anymal_d_blind/2026-12-03_14-05-04_anymal_d_blind_pose_long/model_23700.pt",
}


@configclass
class AnchoredPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """PPO with the retention losses of :class:`~.anchored_ppo.AnchoredPPO` (the extra fields reach its constructor:
    rsl_rl passes every key of the config dict except ``class_name`` as a keyword argument)."""

    class_name: str = "isaaclab_tasks.forge.velocity.recovery.agents.anchored_ppo:AnchoredPPO"

    base_checkpoint: str = MISSING
    """Frozen base walker, relative to the working directory."""

    kickstart_coef: float = 0.1
    """Weight of the (1 - risk)-weighted KL from the base walker's action distribution."""

    bc_coef: float = 0.0
    """Weight of the replay loss on ``bc_dataset``; 0 switches it off."""

    bc_dataset: str | None = None
    """``scripts/forge/recovery/collect_bc.py`` output."""

    bc_batch_size: int = 4096
    """Replay states per mini-batch."""


def kickstart_algorithm(algorithm: RslRlPpoAlgorithmCfg, robot: str, bc_coef: float, bc_dataset: str | None):
    """The runner's algorithm config as an :class:`AnchoredPpoAlgorithmCfg` with every tuned value kept."""
    values = {f.name: getattr(algorithm, f.name) for f in dataclasses.fields(algorithm) if f.name != "class_name"}
    return AnchoredPpoAlgorithmCfg(
        **values, base_checkpoint=KICKSTART_BASE_CHECKPOINT[robot], bc_coef=bc_coef, bc_dataset=bc_dataset
    )


@configclass
class A2RecoveryBlindRetreatKickstartPPORunnerCfg(A2RecoveryBlindRetreatAnchorPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "recovery_a2_blind_kickstart"
        # no BC dataset for ANYmal D yet; the A2 one comes from collect_bc.py
        self.algorithm = kickstart_algorithm(self.algorithm, "a2", 0.1, "logs/recovery/bc/a2_blind.pt")


@configclass
class AnymalDRecoveryBlindRetreatKickstartPPORunnerCfg(AnymalDRecoveryBlindRetreatAnchorPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "recovery_anymal_d_blind_kickstart"
        self.algorithm = kickstart_algorithm(self.algorithm, "anymal_d", 0.0, None)


@configclass
class A2RecoveryBlindGPPPORunnerCfg(A2RecoveryBlindCleanPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "recovery_a2_blind_gp"


@configclass
class AnymalDRecoveryBlindGPPPORunnerCfg(AnymalDRecoveryBlindCleanPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "recovery_anymal_d_blind_gp"


@configclass
class A2RecoveryBlindGPEventsPPORunnerCfg(A2RecoveryBlindGPPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "recovery_a2_blind_gpevents"


@configclass
class AnymalDRecoveryBlindGPEventsPPORunnerCfg(AnymalDRecoveryBlindGPPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "recovery_anymal_d_blind_gpevents"


@configclass
class A2RecoveryCrouchPPORunnerCfg(A2RecoveryPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "recovery_a2_crouch"


@configclass
class AnymalDRecoveryCrouchPPORunnerCfg(AnymalDRecoveryPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "recovery_anymal_d_crouch"
