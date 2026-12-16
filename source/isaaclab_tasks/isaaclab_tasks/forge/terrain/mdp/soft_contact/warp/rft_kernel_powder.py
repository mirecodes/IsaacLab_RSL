# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Powder RFT (pRFT) Warp kernel — cohesive powder-scale media, resolved per 3D surface element.

Implements the powder Resistive Force Theory of Kerimoglu, Marteau, Soto & Goldman 2024
(*Extending Granular Resistive Force Theory to Cohesive Powder-scale Media*, arXiv:2412.05801):
the same discrete-Fourier stress-per-unit-depth form as Li et al. 2013 (their eqs. 1-2), refit
to intrusion experiments in loosely consolidated dry cornstarch powder (a model for cohesive
regolith / plume deposits). Relative to non-cohesive granular RFT the powder shows a markedly
higher horizontal (drag) resistance (``C_{0,1}``: 0.391 vs 0.253) and a much weaker dependence
of lift on the plate attack angle (``A_{0,0}``, ``A_{1,0}`` near zero).

The extension from the planar model to 3D surface elements uses the same Treers-style resolution
as :mod:`.rft_kernel_treers` (shared angle helper
:func:`~lunarleaper_isaaclab.assets.soft_contact.warp.rft_kernel_treers.plate_angles_treers`):
the characteristic angles are measured in the vertical plane spanned by the element velocity and
the ground normal, the resulting **lift** scaling ``f_z`` acts along the ground normal and the
**drag** scaling ``f_x`` against the in-plane horizontal axis; the out-of-plane component
is zero by planar symmetry. The dynamic-pressure output ``f_dyn = 0.5 * rho * (n·v)^2`` [Pa] is
kept for consistency with the 2D kernel (``rho = 0`` disables it).

Coefficient provenance: the paper publishes the scaled Fourier coefficients only as a plot
(Fig. 5C); the values below were digitized from the 300-dpi figure with an extraction pipeline
validated against the known Li et al. 2013 granular coefficients on the same axes (mean
reproduction error 0.010, max 0.026), so each coefficient carries a digitization uncertainty of
roughly ±0.01. The absolute stress scale (the paper's dimensional ``alpha`` [N/cm^3]) is *not*
encoded here — as with the other RFT kernels it is carried by the articulation's
``soil_scaling_factor`` [Pa/m].

The fit domain is ``beta in (-pi/2, pi/2]``, ``gamma in [0, pi/2]`` (downward intrusion only);
for extraction (``gamma < 0``) the trigonometric form extrapolates smoothly, matching how the
2D granular kernel is used.
"""

import warp as wp

from .rft_kernel_treers import planar_element_angles


@wp.func
def rft_function_paper_powder(b: wp.float32, g: wp.float32):
    """Evaluate the powder-RFT scaling functions (Kerimoglu et al. 2024, Fig. 5C coefficients).

    Same closed form as the Li et al. 2013 discrete-Fourier fit (eqs. 1-2 of the paper with
    ``m in {-1, 0, 1}``, ``n in {0, 1}``), with the cornstarch-powder coefficients::

        f_z  = A00 + A10*cos(2b) + B11*sin(2b + g) + B01*sin(g) + Bm11*sin(-2b + g)
        f_xy = C11*cos(2b + g) + C01*cos(g) + Cm11*cos(-2b + g) + D10*sin(2b)

    Args:
        b: ``beta`` — plate angle of attack in the resistive plane [rad].
        g: ``gamma`` — velocity attack angle (positive = into the material) [rad].

    Returns:
        The two scalar stress scalings ``(f_z, f_xy)``: lift (along the ground normal)
        and drag (against the in-plane horizontal axis).
    """
    # A00, A10, B11, B01, B-11 (digitized from Fig. 5C, +-0.01)
    fz = (
        0.037 - 0.002 * wp.cos(2.0 * b) + 0.142 * wp.sin(2.0 * b + g) + 0.347 * wp.sin(g) + 0.003 * wp.sin(-2.0 * b + g)
    )
    # C11, C01, C-11, D10
    fxy = -0.052 * wp.cos(2.0 * b + g) + 0.391 * wp.cos(g) - 0.016 * wp.cos(-2.0 * b + g) + 0.080 * wp.sin(2.0 * b)
    return fz, fxy


@wp.kernel
def rft_from_3d_vecs_powder(
    ground_normals: wp.array(dtype=wp.vec3),
    foot_normals: wp.array(dtype=wp.vec3),
    velocity_vecs: wp.array(dtype=wp.vec3),
    rho: wp.array(dtype=wp.float32),
    f_z: wp.array(dtype=wp.float32),
    f_x: wp.array(dtype=wp.float32),
    f_y: wp.array(dtype=wp.float32),
    f_dyn: wp.array(dtype=wp.float32),
):
    """Per-element powder-RFT stress scalings.

    Identical structure to :func:`.rft_kernel_treers.rft_from_3d_vecs_treers` — speed and
    leading-edge gating, Treers-style characteristic angles — but with the cohesive-powder
    scaling functions of Kerimoglu et al. 2024.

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

    n_g = wp.normalize(ground_normals[tid])
    n_f = wp.normalize(foot_normals[tid])
    vel = velocity_vecs[tid]

    active, beta, gamma, r = planar_element_angles(n_g, n_f, vel)
    if not active:
        f_z[tid] = 0.0
        f_x[tid] = 0.0
        f_y[tid] = 0.0
        f_dyn[tid] = 0.0
        return

    lift, drag = rft_function_paper_powder(beta, gamma)
    stress = lift * n_g - drag * r
    f_x[tid] = stress[0]
    f_y[tid] = stress[1]
    f_z[tid] = stress[2]

    # dynamic pressure
    plate_normal_vel = wp.dot(n_f, vel)
    f_dyn[tid] = 0.5 * rho[tid] * plate_normal_vel * plate_normal_vel
