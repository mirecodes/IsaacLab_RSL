# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP terms of Unitree's A2 velocity task, ported from https://github.com/unitreerobotics/unitree_rl_mjlab."""

from .commands import DeadbandVelocityCommand, DeadbandVelocityCommandCfg
from .curriculums import commands_vel, terrain_levels_vel
from .events import randomize_encoder_bias, randomize_foot_friction
from .observations import (
    foot_air_time,
    foot_contact,
    foot_contact_forces,
    foot_height,
    joint_pos_rel_biased,
    phase,
)
from .patterns import RingPatternCfg, ring_pattern
from .rewards import (
    angular_momentum_l2,
    base_ang_vel_xy_w_l2,
    command_speed,
    feet_clearance,
    feet_gait,
    feet_slip,
    soft_landing,
    stand_still,
    track_angular_velocity,
    track_linear_velocity,
    variable_posture,
)
