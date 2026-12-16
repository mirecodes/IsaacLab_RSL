# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""2D Resistive Force Theory (2D-RFT) Warp kernel, resolved per 3D surface element.

Implements the planar RFT approach of Treers et al. 2021 with the generic scaling
functions of Li et al. 2013: for each surface element the characteristic angles are
measured in the vertical plane spanned by the element velocity and the gravity/ground
normal, and the discrete-Fourier fits :func:`rft_function_paper_treers` yield two
scalar stress scalings — a **lift** scaling along the ground normal and a **drag** scaling
against the in-plane horizontal axis (the element's horizontal velocity, or the horizontal part
of its normal when it moves straight down or up). The out-of-plane (lateral) component is zero
by the planar-symmetry argument of the 3D-resolved RFT papers.

Unlike the static 3D-RFT model (:mod:`.rft_kernel_agarwal`), this kernel also emits a
**dynamic pressure** term ``f_dyn = 0.5 * rho * (n·v)^2`` [Pa] from the granular bulk
density ``rho``, applied against the element normal by the consumer.

Port of ``dev/collision_main`` ``soft_modeling/warp/rft_kernel.py`` with these deliberate
deviations:

* **beta convention fixed** (see :func:`plate_angles_treers`): the source measured the plate
  attack angle relative to the *velocity*; Treers/Li define it from the *horizontal*. The
  conventions coincide only for horizontal motion — the source underestimated face-on vertical
  lift several-fold (evaluating the fit at ``beta = pi/2`` instead of ``0``).
* the source assigned ``f_y = f_xy(0, 0) = 0.136`` — a constant lateral scaling
  perpendicular to every element's motion, contradicting its own "approx f_y as 0"
  comment and breaking mirror symmetry. Here ``f_y`` is 0.
* ``beta`` keeps its sign (which way the plate leans relative to the motion), and the drag
  axis falls back to the plate's horizontal normal for vertical motion: a tilted plate pushed
  straight down feels Li's horizontal stress, which the source dropped with the zero horizontal
  velocity.
* Li's ``B01`` is 0.358; the source had 0.385.
"""

import warp as wp

PI = 3.14159265359

# Minimum element speed [m/s] below which no resistive force is produced (the RFT scalings are
# functions of the velocity *direction*, which is ill-defined for a near-static element). Kept at
# the source kernel's guard value.
_MIN_SPEED = 1.0e-5


@wp.func
def rft_function_paper_treers(b: wp.float32, g: wp.float32):
    """Evaluate the 2D-RFT generic scaling functions (Li et al. 2013 coefficients).

    Args:
        b: ``beta`` — plate angle of attack in the resistive plane [rad].
        g: ``gamma`` — velocity attack angle (positive = into the material) [rad].

    Returns:
        The two scalar stress scalings ``(f_z, f_xy)``: lift (along the ground normal)
        and drag (against the in-plane horizontal axis).
    """
    fz = (
        0.206 + 0.169 * wp.cos(2.0 * b) + 0.212 * wp.sin(2.0 * b + g) + 0.358 * wp.sin(g) + 0.055 * wp.sin(-2.0 * b + g)
    )
    fxy = -0.124 * wp.cos(2.0 * b + g) + 0.253 * wp.cos(g) + 0.007 * wp.cos(-2.0 * b + g) + 0.088 * wp.sin(2.0 * b)
    return fz, fxy


@wp.func
def plate_angles_treers(n_g: wp.vec3, n_f: wp.vec3, u_vel: wp.vec3):
    """Compute the planar-RFT characteristic angles and in-plane axis for one surface element.

    The Treers et al. 2021 3D resolution: 2D RFT is applied in the vertical plane through the
    horizontal axis ``r`` (the element's horizontal velocity, or the horizontal part of its normal
    when it moves straight down or up). ``gamma`` is the velocity attack angle relative to the
    ground plane (positive = moving into the material). ``beta`` is Li's signed plate angle from
    the horizontal, from the normal's ``r`` and up components: a horizontal plate has ``beta = 0``,
    a vertical plate ``beta = pi/2`` (the fits are ``pi``-periodic in ``beta``).

    Args:
        n_g: Ground unit normal [-].
        n_f: Outward surface unit normal [-].
        u_vel: Element velocity direction (unit) [-].

    Returns:
        ``(beta, gamma, r)``: the angles [rad] and the in-plane horizontal unit axis ``r``.
    """
    gamma = wp.asin(wp.clamp(wp.dot(u_vel, -n_g), -1.0, 1.0))

    r = wp.vec3(1.0, 0.0, 0.0)
    v_h = u_vel - wp.dot(u_vel, n_g) * n_g
    n_h = n_f - wp.dot(n_f, n_g) * n_g
    if wp.length(v_h) > 1.0e-4:
        r = wp.normalize(v_h)
    elif wp.length(n_h) > 1.0e-6:
        r = wp.normalize(n_h)

    beta = wp.atan2(wp.dot(n_f, n_g), wp.dot(n_f, r)) + 0.5 * PI
    return beta, gamma, r


@wp.func
def planar_element_angles(n_g: wp.vec3, n_f: wp.vec3, vel: wp.vec3):
    """Gate one element and compute its planar-RFT angles.

    Near-static elements and trailing-edge elements (normal opposing the velocity) produce no
    resistance; for the rest, :func:`plate_angles_treers` gives the attack angles.

    Args:
        n_g: Ground unit normal [-].
        n_f: Outward surface unit normal [-].
        vel: Element velocity in the world frame [m/s].

    Returns:
        ``(active, beta, gamma, r)``: whether the element resists, its angles [rad] and in-plane
        horizontal axis (zero when not).
    """
    speed = wp.length(vel)
    if speed < _MIN_SPEED:
        return False, float(0.0), float(0.0), wp.vec3(0.0)
    u_vel = vel / speed
    if wp.dot(u_vel, n_f) < 0.0:
        return False, float(0.0), float(0.0), wp.vec3(0.0)
    beta, gamma, r = plate_angles_treers(n_g, n_f, u_vel)
    return True, beta, gamma, r


@wp.kernel
def rft_from_3d_vecs_treers(
    ground_normals: wp.array(dtype=wp.vec3),
    foot_normals: wp.array(dtype=wp.vec3),
    velocity_vecs: wp.array(dtype=wp.vec3),
    rho: wp.array(dtype=wp.float32),
    f_z: wp.array(dtype=wp.float32),
    f_x: wp.array(dtype=wp.float32),
    f_y: wp.array(dtype=wp.float32),
    f_dyn: wp.array(dtype=wp.float32),
):
    """Per-element 2D-RFT stress scalings.

    For each surface element ``tid`` the kernel derives the velocity attack angle ``gamma``
    (from the velocity direction and the ground normal) and the plate angle of attack ``beta``
    (from the plate normal projected into the velocity–gravity plane), then evaluates the
    scaling functions. Trailing-edge elements (normal opposing the velocity) and near-static
    elements produce zero.

    Args:
        ground_normals: Local ground unit normal per element (typically ``(0, 0, 1)``) [-].
        foot_normals: Outward surface unit normal per element [-].
        velocity_vecs: Element velocity in world frame [m/s].
        rho: Granular bulk density per element [kg/m^3]; feeds the dynamic-pressure output.
        f_z: Output, world ``z`` stress component [Pa/m].
        f_x: Output, world ``x`` stress component [Pa/m].
        f_y: Output, world ``y`` stress component [Pa/m].
        f_dyn: Output, dynamic-pressure magnitude ``0.5 * rho * (n·v)^2`` [Pa].
    """
    tid = wp.tid()

    n_g = wp.normalize(ground_normals[tid])  # should already be normal but just in case
    n_f = wp.normalize(foot_normals[tid])  # should already be normal but just in case
    vel = velocity_vecs[tid]

    active, beta, gamma, r = planar_element_angles(n_g, n_f, vel)
    if not active:
        f_z[tid] = 0.0
        f_x[tid] = 0.0
        f_y[tid] = 0.0
        f_dyn[tid] = 0.0
        return

    lift, drag = rft_function_paper_treers(beta, gamma)
    stress = lift * n_g - drag * r
    f_x[tid] = stress[0]
    f_y[tid] = stress[1]
    f_z[tid] = stress[2]

    # dynamic pressure
    plate_normal_vel = wp.dot(n_f, vel)
    f_dyn[tid] = 0.5 * rho[tid] * plate_normal_vel * plate_normal_vel
