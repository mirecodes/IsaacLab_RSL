# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP terms for the ANYmal D robust teacher (Miki et al. 2022)."""

from .actions import CPGJointPositionAction, CPGJointPositionActionCfg
from .commands import TerrainCappedVelocityCommand, TerrainCappedVelocityCommandCfg
from .curriculums import exponential_curriculum_factor, lin_vel_x_curriculum
from .events import follow_camera, joint_range_logger, random_push_pulses, randomize_foot_friction
from .observations import (
    air_time,
    contact_forces,
    contact_normals,
    contact_states,
    cpg_phase,
    external_wrench_b,
    foot_disk_height_scan,
    foot_friction,
    foot_height_scan,
    joint_pos_error,
    joint_target_rel,
)
from .patterns import ConcentricCirclesPatternCfg, concentric_circles_pattern
from .rewards import (
    action_second_difference_l2,
    any_contact,
    body_motion,
    cpg_phase_advance,
    feet_slip_l2,
    foot_clearance,
    joint_acc_policy_rate,
    joint_lower_threshold_l2,
    joint_target_smoothness,
    joint_upper_threshold_l2,
    lin_vel_orthogonal_exp,
    track_ang_vel_saturated,
    track_lin_vel_saturated,
)
from .terrain_curriculum import TerrainParticleFilter, terrain_particle_filter, terrain_traversability_step
from .terrains import (
    LatticeSubTerrainCfg,
    LatticeTerrainGenerator,
    LatticeTerrainGeneratorCfg,
    boxes_terrain,
    grid_steps_terrain,
    large_steps_terrain,
    lattice_terrain_generator,
    rough_discrete_terrain,
    rough_terrain,
    stairs_terrain,
)
