# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""3D Resistive Force Theory (3D-RFT) Warp kernel.

Implements the generalized 3D-RFT granular-reaction model of Agarwal et al. 2023
(*Modeling of the interaction of rigid wheels with dry granular media*, and the
accompanying 3D-RFT supplementary material — see supplementary section S7 for the
exact derivation). The model returns, per surface element, the per-unit-depth,
per-unit-area resistive stress vector :math:`\\alpha` (the "alpha function") given
the element's velocity direction, its surface normal, and the local ground normal.

The polynomial fit :func:`rft_function_paper_agarwal` (table S3) yields the three
scalar generators ``f1, f2, f3`` from the three characteristic angles, and
:func:`rft_from_3d_vecs_agarwal` assembles them into the world-frame stress vector
via main-paper equations 7-9.

This is a faithful port of ``lunarleaper_old`` ``soft_modeling/warp/rft_kernel_agarwal.py``;
the coefficients and angle conventions are preserved verbatim.
"""

import warp as wp

PI = 3.14159265359

# Minimum element speed [m/s] below which no resistive force is produced. The 3D-RFT alpha
# function is a function of the velocity *direction* (``normalize(v)``), so for a near-static
# element that direction is ill-defined and yields a spurious, persistent force (and a NaN at
# exactly zero speed). Velocity-based RFT models the force resisting *intrusion*; a static buried
# element carries no RFT reaction. Matches the speed guard in the 2D kernel.
_MIN_SPEED = 1.0e-4

# Fixed-length vector type for the 20-term polynomial basis and coefficient rows (table S3).
# (Current Warp has no in-kernel ``wp.vec(length=...)`` constructor; the type must be declared
# at module scope and instantiated as ``_VEC20()`` inside the function.)
_VEC20 = wp.types.vector(length=20, dtype=wp.float32)


@wp.func
def rft_function_paper_agarwal(p1: wp.float32, p2: wp.float32, p3: wp.float32):
    """Evaluate the 3D-RFT alpha-function generators ``f1, f2, f3`` (table S3).

    Args:
        p1: ``sin(gamma)`` — velocity-incline characteristic.
        p2: ``cos(beta)`` — surface-orientation characteristic.
        p3: combined orientation/velocity characteristic
            ``cos(psi)*cos(gamma)*sin(beta) + sin(gamma)*cos(beta)``.

    Returns:
        The three scalar generators ``(f1, f2, f3)`` of the discrete Fourier fit.
    """
    # table S3
    T = _VEC20()
    T[0] = 1.0
    T[1] = p1
    T[2] = p2
    T[3] = p3
    T[4] = p1 * p1
    T[5] = p2 * p2
    T[6] = p3 * p3
    T[7] = p1 * p2
    T[8] = p2 * p3
    T[9] = p3 * p1
    T[10] = p1 * p1 * p1
    T[11] = p2 * p2 * p2
    T[12] = p3 * p3 * p3
    T[13] = p1 * p2 * p2
    T[14] = p2 * p1 * p1
    T[15] = p2 * p3 * p3
    T[16] = p3 * p2 * p2
    T[17] = p3 * p1 * p1
    T[18] = p1 * p3 * p3
    T[19] = p1 * p2 * p3

    # Coefficients from Table S3
    # c1^k coefficients for f1
    c1 = _VEC20()
    c1[0] = 0.00212
    c1[1] = -0.02320
    c1[2] = -0.20890
    c1[3] = -0.43083
    c1[4] = -0.00259
    c1[5] = 0.48872
    c1[6] = -0.00415
    c1[7] = 0.07204
    c1[8] = -0.02750
    c1[9] = -0.08772
    c1[10] = 0.01992
    c1[11] = -0.45961
    c1[12] = 0.40799
    c1[13] = -0.10107
    c1[14] = -0.06576
    c1[15] = 0.05664
    c1[16] = -0.09269
    c1[17] = 0.01892
    c1[18] = 0.01033
    c1[19] = 0.15120

    # c2^k coefficients for f2
    c2 = _VEC20()
    c2[0] = -0.06796
    c2[1] = -0.10941
    c2[2] = 0.04725
    c2[3] = -0.06914
    c2[4] = -0.05835
    c2[5] = -0.65880
    c2[6] = -0.11985
    c2[7] = -0.25739
    c2[8] = -0.26834
    c2[9] = 0.02692
    c2[10] = -0.00736
    c2[11] = 0.63758
    c2[12] = 0.08997
    c2[13] = 0.21069
    c2[14] = 0.04748
    c2[15] = 0.20406
    c2[16] = 0.18519
    c2[17] = 0.04934
    c2[18] = 0.13527
    c2[19] = -0.33207

    # c3^k coefficients for f3
    c3 = _VEC20()
    c3[0] = -0.02634
    c3[1] = -0.03436
    c3[2] = 0.45256
    c3[3] = 0.00835
    c3[4] = 0.02553
    c3[5] = -1.31290
    c3[6] = -0.05532
    c3[7] = 0.06790
    c3[8] = -0.16404
    c3[9] = 0.02287
    c3[10] = 0.02927
    c3[11] = 0.95406
    c3[12] = -0.00131
    c3[13] = -0.11028
    c3[14] = 0.01487
    c3[15] = -0.02730
    c3[16] = 0.10911
    c3[17] = -0.04097
    c3[18] = 0.07881
    c3[19] = -0.27519

    f1 = float(0.0)
    f2 = float(0.0)
    f3 = float(0.0)
    for i in range(20):
        f1 += c1[i] * T[i]
        f2 += c2[i] * T[i]
        f3 += c3[i] * T[i]

    return f1, f2, f3


@wp.func
def stress_agarwal(g: wp.vec3, n: wp.vec3, v: wp.vec3):
    """3D-RFT stress vector [Pa/m] of one surface element in world axes.

    Builds the local polar RFT frame ``(r, theta, z)`` from the ground normal and the element
    velocity, derives the characteristic angles ``beta`` (surface incline), ``gamma`` (velocity
    incline) and ``psi`` (surface twist), evaluates the alpha generators and assembles the stress
    via main-paper equations 7-9. Trailing-edge elements (normal opposing the velocity) and
    near-static elements return zero.

    Args:
        g: Local ground unit normal (typically ``(0, 0, 1)``) [-].
        n: Outward surface unit normal [-].
        v: Element velocity in the world frame [m/s].

    Returns:
        The world-frame stress vector [Pa/m].
    """
    speed = wp.length(v)
    if speed < _MIN_SPEED:  # near-static element: velocity direction is ill-defined, no RFT reaction
        return wp.vec3(0.0)
    n_v = v / speed
    if wp.dot(n, n_v) <= 0.0:  # trailing edge
        return wp.vec3(0.0)

    # calculate our new polar frame
    z = g
    n_h = n - wp.dot(n, z) * z
    r = wp.vec3(1.0, 0.0, 0.0)  # fallback; any horizontal axis for a flat plate
    if wp.length(n_h) > 0.0:
        r = n_h / wp.length(n_h)
    v_h = v - wp.dot(v, z) * z
    if wp.length(v_h) > 0.0:  # this should almost always be true
        r = v_h / wp.length(v_h)
    th = wp.cross(z, r)

    nr = wp.dot(n, r)
    nz = wp.dot(n, z)

    beta = 0.0
    if nr >= 0.0 and nz >= 0.0:
        beta = -wp.acos(nz)
    elif nr >= 0.0 and nz < 0.0:
        beta = PI - wp.acos(nz)
    elif nr < 0.0 and nz >= 0.0:
        beta = wp.acos(nz)
    elif nr < 0.0 and nz < 0.0:
        beta = -PI + wp.acos(nz)

    gamma = 0.0
    if wp.dot(v, z) <= 0.0:
        gamma = wp.acos(wp.dot(n_v, r))
    elif wp.dot(v, z) >= 0.0:
        gamma = -wp.acos(wp.dot(n_v, r))

    psi = 0.0
    if wp.length(n_h) != 0.0:
        n_r_th = n_h / wp.length(n_h)
        psi = wp.atan((wp.dot(n_r_th, th)) / (wp.dot(n_r_th, r)))

    f1, f2, f3 = rft_function_paper_agarwal(
        wp.sin(gamma), wp.cos(beta), wp.cos(psi) * wp.cos(gamma) * wp.sin(beta) + wp.sin(gamma) * wp.cos(beta)
    )
    # alpha_gen calculation, main paper eqns 7-9
    a_r = f1 * wp.sin(beta) * wp.cos(psi) + f2 * wp.cos(gamma)
    a_th = f1 * wp.sin(beta) * wp.sin(psi)
    a_z = -1.0 * f1 * wp.cos(beta) - f2 * wp.sin(gamma) - f3

    return a_r * r + a_th * th + a_z * z


@wp.kernel
def rft_from_3d_vecs_agarwal(
    ground_normals: wp.array(dtype=wp.vec3),
    foot_normals: wp.array(dtype=wp.vec3),
    velocity_vecs: wp.array(dtype=wp.vec3),
    rho: wp.array(dtype=wp.float32),
    f_z: wp.array(dtype=wp.float32),
    f_x: wp.array(dtype=wp.float32),
    f_y: wp.array(dtype=wp.float32),
    f_dyn: wp.array(dtype=wp.float32),
):
    """Per-element 3D-RFT alpha (stress) vector in world axes (see :func:`stress_agarwal`).

    The dynamic-pressure output ``f_dyn`` is zero: the static 3D-RFT model carries no inertial term.

    Args:
        ground_normals: Local ground unit normal per element (typically ``(0, 0, 1)``) [-].
        foot_normals: Outward surface unit normal per element [-].
        velocity_vecs: Element velocity in world frame [m/s].
        rho: Granular bulk density per element [kg/m^3]; unused by the static model.
        f_z: Output, world ``z`` stress component [Pa/m].
        f_x: Output, world ``x`` stress component [Pa/m].
        f_y: Output, world ``y`` stress component [Pa/m].
        f_dyn: Output, dynamic-pressure magnitude [Pa]; always zero here.
    """
    tid = wp.tid()
    a_gen = stress_agarwal(wp.normalize(ground_normals[tid]), wp.normalize(foot_normals[tid]), velocity_vecs[tid])
    f_x[tid] = a_gen[0]
    f_y[tid] = a_gen[1]
    f_z[tid] = a_gen[2]
    f_dyn[tid] = 0.0
