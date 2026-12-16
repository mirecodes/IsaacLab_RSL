# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""One-pass RFT wrench: every surface element of every soft body in a single Warp launch.

The per-element chain — link-frame cloud to world, up-ray against the terrain for the penetration
depth, element velocity, RFT stress for the environment's model, force, moment — runs in one
kernel over the flat ``(env, element)`` grid and reduces straight into the per-(env, body) wrench
with atomics. Nothing is padded to the largest cloud, each environment evaluates only the model it
is assigned, and rigid environments are skipped outright.

The stress functions are the ones the per-model kernels in :mod:`.rft_kernel_agarwal`,
:mod:`.rft_kernel_treers` and :mod:`.rft_kernel_powder` evaluate; :data:`KIND_AGARWAL`,
:data:`KIND_TREERS` and :data:`KIND_POWDER` select between them per environment.
"""

import warp as wp

from .rft_kernel_agarwal import _MIN_SPEED as _MIN_SPEED_3D
from .rft_kernel_agarwal import PI, rft_function_paper_agarwal
from .rft_kernel_powder import rft_function_paper_powder
from .rft_kernel_treers import _MIN_SPEED as _MIN_SPEED_2D
from .rft_kernel_treers import plate_angles_treers, rft_function_paper_treers

KIND_SKIP = -1
"""Environment evaluates no soft-contact model (rigid environment)."""
KIND_AGARWAL = 0
"""3D-RFT of Agarwal et al. 2023 (:class:`~lunarleaper_isaaclab.assets.soft_contact.RFT3DModel`)."""
KIND_TREERS = 1
"""Planar RFT, Li et al. 2013 coefficients (:class:`~lunarleaper_isaaclab.assets.soft_contact.RFT2DModel`)."""
KIND_POWDER = 2
"""Powder RFT, Kerimoglu et al. 2024 (:class:`~lunarleaper_isaaclab.assets.soft_contact.RFTPowderModel`)."""

_UP = wp.constant(wp.vec3(0.0, 0.0, 1.0))
FLOW_SPEED = wp.constant(max(_MIN_SPEED_3D, _MIN_SPEED_2D))
"""Outward lateral speed [m/s] above which an element beyond its anchor range is in plastic flow."""


@wp.func
def stress_agarwal(g: wp.vec3, n: wp.vec3, v: wp.vec3):
    """3D-RFT stress vector [Pa/m] of one element in world axes (zero on the trailing edge or at rest).

    Args:
        g: Ground unit normal.
        n: Outward element unit normal.
        v: Element velocity [m/s].

    Returns:
        The world-frame stress vector.
    """
    speed = wp.length(v)
    if speed < _MIN_SPEED_3D:
        return wp.vec3(0.0)
    n_v = v / speed
    if wp.dot(n, n_v) <= 0.0:
        return wp.vec3(0.0)

    z = g
    n_h = n - wp.dot(n, z) * z
    r = wp.vec3(1.0, 0.0, 0.0)
    if wp.length(n_h) > 0.0:
        r = n_h / wp.length(n_h)
    v_h = v - wp.dot(v, z) * z
    if wp.length(v_h) > 0.0:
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
    a_r = f1 * wp.sin(beta) * wp.cos(psi) + f2 * wp.cos(gamma)
    a_th = f1 * wp.sin(beta) * wp.sin(psi)
    a_z = -1.0 * f1 * wp.cos(beta) - f2 * wp.sin(gamma) - f3
    return a_r * r + a_th * th + a_z * z


@wp.func
def stress_planar(g: wp.vec3, n: wp.vec3, v: wp.vec3, rho: wp.float32, kind: wp.int32):
    """Planar-RFT stress vector [Pa/m] and dynamic pressure [Pa] of one element.

    Lift acts along the ground normal and drag against the in-plane horizontal axis of
    :func:`~.rft_kernel_treers.plate_angles_treers`; ``kind`` picks the granular (Treers/Li) or the
    powder (Kerimoglu) scaling functions.

    Args:
        g: Ground unit normal.
        n: Outward element unit normal.
        v: Element velocity [m/s].
        rho: Granular bulk density [kg/m^3] for the dynamic-pressure term.
        kind: :data:`KIND_TREERS` or :data:`KIND_POWDER`.

    Returns:
        ``(stress, f_dyn)``: the world-frame stress vector and the dynamic pressure ``0.5 * rho * (n·v)^2``.
    """
    speed = wp.length(v)
    if speed < _MIN_SPEED_2D:
        return wp.vec3(0.0), float(0.0)
    u_vel = v / speed
    if wp.dot(u_vel, n) < 0.0:
        return wp.vec3(0.0), float(0.0)

    beta, gamma, r = plate_angles_treers(g, n, u_vel)
    f_z = float(0.0)
    f_x = float(0.0)
    if kind == KIND_POWDER:
        f_z, f_x = rft_function_paper_powder(beta, gamma)
    else:
        f_z, f_x = rft_function_paper_treers(beta, gamma)

    plate_normal_vel = wp.dot(n, v)
    return f_z * g - f_x * r, 0.5 * rho * plate_normal_vel * plate_normal_vel


@wp.func
def stress_of_kind(kind: wp.int32, n: wp.vec3, v: wp.vec3, rho: wp.float32):
    """Stress vector [Pa/m] and dynamic pressure [Pa] of one element for the model ``kind``, flat ground.

    Args:
        kind: :data:`KIND_AGARWAL`, :data:`KIND_TREERS` or :data:`KIND_POWDER`.
        n: Outward element unit normal.
        v: Element velocity [m/s] (only its direction matters).
        rho: Granular bulk density [kg/m^3].

    Returns:
        ``(stress, f_dyn)``.
    """
    if kind == KIND_AGARWAL:
        return stress_agarwal(_UP, n, v), float(0.0)
    stress, f_dyn = stress_planar(_UP, n, v, rho, kind)
    return stress, f_dyn


@wp.kernel
def rft_wrench_fused(
    mesh: wp.uint64,
    model_kind: wp.array(dtype=wp.int32),
    elem_slot: wp.array(dtype=wp.int32),
    slot_body: wp.array(dtype=wp.int32),
    elem_pos_local: wp.array(dtype=wp.vec3),
    elem_normal_local: wp.array(dtype=wp.vec3),
    elem_area: wp.array(dtype=wp.float32),
    body_pos: wp.array2d(dtype=wp.vec3),
    body_quat: wp.array2d(dtype=wp.quat),
    body_lin_vel: wp.array2d(dtype=wp.vec3),
    body_ang_vel: wp.array2d(dtype=wp.vec3),
    soil_scaling: wp.array2d(dtype=wp.float32),
    rho: wp.array2d(dtype=wp.float32),
    lateral_anchor: wp.array2d(dtype=wp.float32),
    apply_torque: wp.array(dtype=wp.int32),
    static_bearing: wp.int32,
    lookahead_time: wp.float32,
    unload_rebound: wp.float32,
    sin_phi: wp.float32,
    elem_max_depth: wp.array2d(dtype=wp.float32),
    elem_anchor: wp.array2d(dtype=wp.vec3),
    max_depth: wp.float32,
    max_ray_dist: wp.float32,
    elem_depth: wp.array2d(dtype=wp.float32),
    body_force: wp.array2d(dtype=wp.vec3),
    body_torque: wp.array2d(dtype=wp.vec3),
    body_max_depth: wp.array2d(dtype=wp.float32),
):
    """Accumulate the RFT wrench of every surface element into its body, one thread per (env, element).

    The vertical stress is the static bearing stress faded over ``unload_rebound``, the lateral
    stress an elasto-plastic anchor of range ``lateral_anchor``, and the uphill stress on a slope is
    weakened by the Coulomb ratio of ``sin_phi``; see ``soft_contact/README.md``. Both memories
    (``elem_max_depth``, ``elem_anchor``) are re-seeded when an element enters the soil, and skipped
    environments leave them untouched, so a mix can launch its sub-models over a shared memory.

    Args:
        mesh: Warp mesh id of the terrain the elements are buried in.
        model_kind: Per-env model selector (``KIND_*``); a negative value skips the environment.
        elem_slot: Per-element index into the soft-body list.
        slot_body: Articulation body index of each soft-body slot.
        elem_pos_local: Element positions in the link frame [m].
        elem_normal_local: Outward element unit normals in the link frame.
        elem_area: Element areas [m^2].
        body_pos: Link origins in the world frame [m], shape ``[num_envs, num_bodies]``.
        body_quat: Link orientations ``(x, y, z, w)``, shape ``[num_envs, num_bodies]``.
        body_lin_vel: Link linear velocities [m/s], shape ``[num_envs, num_bodies]``.
        body_ang_vel: Link angular velocities [rad/s], shape ``[num_envs, num_bodies]``.
        soil_scaling: Granular stress scaling [Pa/m], shape ``[num_envs, num_bodies]``.
        rho: Granular bulk density [kg/m^3], shape ``[num_envs, num_bodies]``.
        lateral_anchor: Lateral elastic range ``R_h`` [m], shape ``[num_envs, num_bodies]``; zero
            keeps the velocity-direction drag (see ``RFT3DModelCfg.lateral_anchor_init``).
        apply_torque: Per-env flag: also accumulate the moment about the link origin.
        static_bearing: Non-zero replaces the vertical stress by the faded static bearing stress
            (see ``RFT3DModelCfg.static_bearing``); zero keeps the velocity-direction stress.
        lookahead_time: Time [s] by which the depth (vertical) and the anchor offset (lateral) are
            extrapolated along the element's velocity; ``0`` uses the measured state.
        unload_rebound: Depth [m] an element may rise above its deepest point before its force has
            faded to zero (see ``RFT3DModelCfg.unloading_rebound``).
        sin_phi: Sine of the soil's angle of repose (see ``RFT3DModelCfg.repose_angle``); zero
            leaves the stress blind to the slope.
        elem_max_depth: Running deepest depth per (env, element) [m], read and updated here; zero
            once the element is out of the soil, lowered by lateral plastic slip.
        elem_anchor: Lateral anchor per (env, element), world ``(x, y, 0)`` [m], read and updated here.
        max_depth: Cap on the depth entering the force [m]; non-positive disables the cap.
        max_ray_dist: Length of the up-ray that measures the penetration depth [m].
        elem_depth: Output, penetration depth per (env, element) [m]; zero above ground.
        body_force: Output, accumulated force per (env, body) [N]; zeroed by the caller.
        body_torque: Output, accumulated moment about the link origin per (env, body) [N·m]; zeroed by the caller.
        body_max_depth: Output, deepest element per (env, body) [m]; zeroed by the caller.
    """
    e, i = wp.tid()
    kind = model_kind[e]
    if kind < 0:
        elem_depth[e, i] = 0.0
        return
    b = slot_body[elem_slot[i]]
    q = body_quat[e, b]
    origin = body_pos[e, b]
    rel = wp.quat_rotate(q, elem_pos_local[i])
    p = origin + rel

    depth = float(0.0)
    query = wp.mesh_query_ray(mesh, p, _UP, max_ray_dist)
    if query.result:
        depth = query.t
    elem_depth[e, i] = depth
    if depth <= 0.0:
        elem_max_depth[e, i] = 0.0
        return
    wp.atomic_max(body_max_depth, e, b, depth)

    n = wp.quat_rotate(q, elem_normal_local[i])
    v_true = body_lin_vel[e, b] + wp.cross(body_ang_vel[e, b], rel)
    v_up = wp.dot(v_true, _UP)
    depth_p = wp.max(depth - v_up * lookahead_time, 0.0)
    record_prev = elem_max_depth[e, i]
    record = wp.max(record_prev, depth)
    scale = float(1.0)
    if unload_rebound > 0.0 and depth_p < record:
        scale = wp.max(1.0 - (record - depth_p) / unload_rebound, 0.0)
    elem_max_depth[e, i] = record

    stress, f_dyn = stress_of_kind(kind, n, v_true, rho[e, b])
    if static_bearing != 0:
        bearing, f_unused = stress_of_kind(kind, n, -_UP, rho[e, b])
        stress = stress - _UP * wp.dot(stress, _UP) + _UP * (wp.dot(bearing, _UP) * scale)

    p_h = wp.vec3(p[0], p[1], 0.0)
    r_h = lateral_anchor[e, b]
    anchor = p_h
    if r_h > 0.0:
        if record_prev > 0.0:
            anchor = elem_anchor[e, i]
        u = p_h - anchor
        u_len = wp.length(u)
        lateral = wp.vec3(0.0)
        if u_len > 0.0:
            dir_u = u / u_len
            v_h = wp.vec3(v_true[0], v_true[1], 0.0)
            flowing = u_len > r_h and wp.dot(v_h, dir_u) > FLOW_SPEED
            if flowing:
                lateral = stress - _UP * wp.dot(stress, _UP)
            else:
                s_h = wp.clamp(wp.dot(u + v_h * lookahead_time, dir_u) / r_h, 0.0, 1.0)
                drag, f_drag = stress_of_kind(kind, n, dir_u, rho[e, b])
                lateral = (drag - _UP * wp.dot(drag, _UP)) * s_h
            if u_len > r_h:
                anchor = p_h - dir_u * r_h
                eroded = wp.max(record - (u_len - r_h), depth + unload_rebound)
                elem_max_depth[e, i] = wp.min(record, eroded)
        stress = lateral + _UP * wp.dot(stress, _UP)
    elem_anchor[e, i] = anchor

    # Coulomb passive earth-pressure ratio K_p(phi, -slope) / K_p(phi, 0) on the uphill stress
    if sin_phi > 0.0:
        n_s = wp.normalize(query.normal)
        if n_s[2] < 0.0:
            n_s = -n_s
        downhill = wp.vec3(n_s[0], n_s[1], 0.0)
        sin_slope = wp.length(downhill)
        if sin_slope > 0.0:
            downhill = downhill / sin_slope
            uphill_stress = -wp.dot(stress, downhill)
            if uphill_stress > 0.0:
                cos_slope = wp.max(n_s[2], 1.0e-6)
                sin_rest = sin_phi * cos_slope - wp.sqrt(1.0 - sin_phi * sin_phi) * sin_slope  # sin(phi - slope)
                root = wp.sqrt(wp.max(sin_phi * sin_rest / cos_slope, 0.0))
                k = (1.0 - sin_phi) / (1.0 - root)
                stress = stress + downhill * (uphill_stress * (1.0 - k * k))

    depth_c = wp.min(depth_p, record)
    if max_depth > 0.0:
        depth_c = wp.min(depth_c, max_depth)
    force = (stress * depth_c * soil_scaling[e, b] - f_dyn * n) * elem_area[i]
    wp.atomic_add(body_force, e, b, force)
    if apply_torque[e] != 0:
        wp.atomic_add(body_torque, e, b, wp.cross(rel, force))


@wp.kernel
def rft_deepest_point(
    model_kind: wp.array(dtype=wp.int32),
    elem_slot: wp.array(dtype=wp.int32),
    slot_body: wp.array(dtype=wp.int32),
    elem_pos_local: wp.array(dtype=wp.vec3),
    body_pos: wp.array2d(dtype=wp.vec3),
    body_quat: wp.array2d(dtype=wp.quat),
    elem_depth: wp.array2d(dtype=wp.float32),
    body_max_depth: wp.array2d(dtype=wp.float32),
    deepest: wp.array2d(dtype=wp.vec4),
):
    """Record the deepest element's position when it beats the body's running record.

    Runs after :func:`rft_wrench_fused` has settled ``body_max_depth``. Several elements of one
    body can share the maximum depth; whichever writes last wins, which is immaterial.

    Args:
        model_kind: Per-env model selector; a negative value skips the environment.
        elem_slot: Per-element index into the soft-body list.
        slot_body: Articulation body index of each soft-body slot.
        elem_pos_local: Element positions in the link frame [m].
        body_pos: Link origins in the world frame [m].
        body_quat: Link orientations ``(x, y, z, w)``.
        elem_depth: Penetration depth per (env, element) [m].
        body_max_depth: Deepest element per (env, body) [m].
        deepest: In/out, running ``(x, y, z, depth)`` record per (env, body).
    """
    e, i = wp.tid()
    if model_kind[e] < 0:
        return
    depth = elem_depth[e, i]
    if depth <= 0.0:
        return
    b = slot_body[elem_slot[i]]
    if depth < body_max_depth[e, b] or depth <= deepest[e, b][3]:
        return
    p = body_pos[e, b] + wp.quat_rotate(body_quat[e, b], elem_pos_local[i])
    deepest[e, b] = wp.vec4(p[0], p[1], p[2], depth)
