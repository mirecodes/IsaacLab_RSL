# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP terms of the amble task. Each task owns its terms; copy them from another task rather than importing them."""

from .amble import AMBLE_PHASE, AmbleCPGAction, AmbleCPGActionCfg  # noqa: F401
from .gait_rewards import (  # noqa: F401
    desired_contact,
    raibert_heuristic,
    tracking_contacts_shaped_force,
    tracking_contacts_shaped_vel,
    warped_phase,
)
