# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Single-point spring-damper contact kernel.

A simple penalty-contact alternative to the 3D-RFT model: instead of integrating a
resistive stress over the foot surface, it treats each foot as a single point (its
center) and applies a normal spring-damper force in the world ``+z`` direction based
on the foot's penetration depth and vertical velocity.

The contact force is ``F_z = k * depth - d * v_z``, clamped to be non-negative so the
contact can only push (it never pulls the foot down / sticks):

* ``k * depth`` — Hookean spring proportional to the penetration depth [m].
* ``-d * v_z`` — linear damper opposing the vertical velocity (``v_z < 0`` while sinking
  adds upward force; ``v_z > 0`` while rebounding reduces it).
"""

import warp as wp


@wp.kernel
def spring_damper_contact(
    depths: wp.array(dtype=wp.float32),
    z_velocities: wp.array(dtype=wp.float32),
    stiffness: wp.array(dtype=wp.float32),
    damping: wp.array(dtype=wp.float32),
    f_z: wp.array(dtype=wp.float32),
):
    """Per-foot push-only spring-damper normal force.

    Args:
        depths: Penetration depth of the foot center below the ground [m]; ``<= 0`` means no contact.
        z_velocities: Vertical (world ``z``) velocity of the foot center [m/s].
        stiffness: Spring stiffness ``k`` per foot [N/m].
        damping: Damping coefficient ``d`` per foot [N·s/m].
        f_z: Output normal force in world ``+z`` [N]; always ``>= 0``.
    """
    tid = wp.tid()
    depth = depths[tid]
    if depth <= 0.0:  # foot center above the ground: no contact
        f_z[tid] = 0.0
        return
    # spring (proportional to depth, pushes up) + damper (opposes vertical velocity)
    fz = stiffness[tid] * depth - damping[tid] * z_velocities[tid]
    f_z[tid] = wp.max(fz, 0.0)  # contact pushes only; never pulls the foot back down
