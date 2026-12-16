# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP terms for the A2 robust (Miki et al. 2022 teacher) and energy (Fu et al. 2021) environments.

A copy of the Go2 study's terms (``go2_velocity/mdp``), kept here so that ``a2_velocity`` runs on its own.
"""

from .actions import CPGJointPositionAction, CPGJointPositionActionCfg
from .commands import (
    SteeringVelocityCommand,
    SteeringVelocityCommandCfg,
    TerrainCappedVelocityCommand,
    TerrainCappedVelocityCommandCfg,
)
from .curriculums import exponential_curriculum_factor, lin_vel_x_curriculum
from .events import follow_camera, joint_range_logger, random_push_pulses, randomize_foot_friction, randomize_pd_gains
from .lattice_terrains import (
    LatticeSubTerrainCfg,
    LatticeTerrainGeneratorCfg,
    boxes_terrain,
    flat_terrain,
    grid_steps_terrain,
    large_steps_terrain,
    lattice_terrain_generator,
    rough_discrete_terrain,
    rough_terrain,
    stairs_terrain,
)
from .observations import (
    air_time,
    base_roll_pitch,
    contact_forces,
    contact_normals,
    contact_states,
    cpg_phase,
    external_wrench_b,
    foot_disk_height_scan,
    foot_friction,
    foot_height_scan,
    ground_friction,
    joint_pos_error,
    time_since_touchdown,
    joint_target_rel,
    motor_strength,
    payload_and_com,
    planar_base_velocity,
)
from .patterns import ConcentricCirclesPatternCfg, concentric_circles_pattern
from .rewards import (
    action_second_difference_l2,
    ang_vel_z_l2,
    body_motion,
    cpg_phase_advance,
    exp_kernel,
    feet_air_time_always,
    feet_slip_l2,
    flat_orientation_l2_slow,
    foot_clearance,
    joint_deviation_l1_slow,
    joint_target_smoothness,
    leg_load_balance,
    joint_upper_threshold_l2,
    lin_vel_orthogonal_exp,
    lin_vel_x_error_l1,
    lin_vel_y_l2,
    mechanical_power,
    track_ang_vel_saturated,
    track_lin_vel_saturated,
)
from .terminations import bad_roll_pitch, base_height_below_terrain, physics_blowup
from .terrain_curriculum import terrain_particle_filter, terrain_traversability_step
from .terrains import FractalTerrainCfg, fractal_terrain
