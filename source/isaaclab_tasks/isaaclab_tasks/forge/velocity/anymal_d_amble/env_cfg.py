# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""ANYmal D amble: the trained stock ANYmal D task (lattice terrains, particle filter) with a Walk These Ways gait
clock and gait rewards for a lateral-sequence amble (``REPORT.md``)."""

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.forge.velocity.anymal_d_robust.stock_env_cfg import AnymalDRobustStockEnvCfg

from . import mdp

FEET = ["LF_FOOT", "RF_FOOT", "LH_FOOT", "RH_FOOT"]
"""Feet in the gait terms' leg order (front left, front right, hind left, hind right)."""

FREQUENCY = 1.25
"""Gait frequency [Hz]: the CPG base frequency of Lee et al. 2020 and Miki et al. 2022 for ANYmal."""
DUTY = 0.5
"""Stance share: Walk These Ways' fixed duration 0.5 (``gait_duration_cmd_range``), as the A2 amble."""
LIFTOFF = (0.25, 0.75, 0.0, 0.5)
"""Lift-off times as shares of the cycle for (LF, RF, LH, RH): LH, LF, RH, RF a quarter cycle apart (lateral-sequence
amble, Hildebrand 1965; the A2 amble's pattern)."""
KAPPA = 0.07
"""Walk These Ways' ``kappa_gait_probs``."""

STANCE_WIDTH = 2 * 0.327
"""Nominal stance width [m]: twice the mean |y| of the feet (0.328 front, 0.325 hind) relative to the base at the
default pose, first sample of ``check_stance.py --stand --no_reset_noise`` (Euler job ``anymal_footholds``,
2026-11-23)."""
STANCE_LENGTH = 0.523 + 0.526
"""Nominal stance length [m]: front foot x (+0.523) minus hind foot x (-0.526) at the default pose, same source."""

GAIT = {"frequency": FREQUENCY, "liftoff": LIFTOFF, "duty": DUTY}
FEET_ASSET = SceneEntityCfg("robot", body_names=FEET, preserve_order=True)
FEET_SENSOR = SceneEntityCfg("contact_forces", body_names=FEET, preserve_order=True)


@configclass
class AnymalDAmbleEnvCfg(AnymalDRobustStockEnvCfg):
    """Stock ANYmal D on the lattice terrains, walking a Walk These Ways amble (REPORT.md §3)."""

    def __post_init__(self):
        super().__post_init__()
        # -- observation: Walk These Ways' clock_inputs, sin(2 pi p_l) per leg (observe_clock_inputs = True)
        self.observations.policy.clock_inputs = ObsTerm(func=mdp.clock_inputs, params=GAIT)
        # -- rewards: Walk These Ways' gait terms at its scales (scripts/train.py); the stock tracking weights (1.0,
        # 0.5) are Walk These Ways' too (legged_gym defaults), so its scales carry over unchanged
        self.rewards.gait_contact_force = RewTerm(
            func=mdp.tracking_contacts_shaped_force,
            weight=4.0,
            params={"sensor_cfg": FEET_SENSOR, "sigma": 100.0, "kappa": KAPPA, **GAIT},
        )
        self.rewards.gait_contact_vel = RewTerm(
            func=mdp.tracking_contacts_shaped_vel,
            weight=4.0,
            params={"asset_cfg": FEET_ASSET, "sigma": 10.0, "kappa": KAPPA, **GAIT},
        )
        self.rewards.raibert_heuristic = RewTerm(
            func=mdp.raibert_heuristic,
            weight=-10.0,
            params={"asset_cfg": FEET_ASSET, "stance_width": STANCE_WIDTH, "stance_length": STANCE_LENGTH, **GAIT},
        )
        # Walk These Ways sets feet_air_time to 0: it rewards swings longer than 0.5 s, against the clock's 0.4 s
        self.rewards.feet_air_time = None
