# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Geometry helpers for the RFT soft-contact articulation.

These functions discretize a body's USD collision geometry (sphere, box,
cylinder or triangle mesh) into a cloud of surface elements — each with a local
position, outward normal and area — that the 3D-RFT kernel integrates over, plus
helpers to expand those clouds across environments and transform them to world
frame.

Faithful port of ``lunarleaper_old`` ``assets/robots/soft_contact_legged_robot/utils.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from pxr import UsdGeom

from isaaclab.utils.math import quat_apply


def expand_surfaces_to_envsize(
    surfaces: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    num_envs: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Broadcast a single body's surface cloud across all environments.

    Args:
        surfaces: ``(positions, normals, areas)`` with shapes ``[V, 3]``, ``[V, 3]``, ``[V]``.
        num_envs: Number of environments to expand to.

    Returns:
        The same cloud expanded to ``[num_envs, V, 3]``, ``[num_envs, V, 3]``, ``[num_envs, V]``.
    """
    expanded_pos = surfaces[0].unsqueeze(0).expand(num_envs, -1, -1).to(surfaces[0].device)
    expanded_normals = surfaces[1].unsqueeze(0).expand(num_envs, -1, -1).to(surfaces[1].device)
    expanded_areas = surfaces[2].unsqueeze(0).expand(num_envs, -1).to(surfaces[2].device)

    return expanded_pos, expanded_normals, expanded_areas


def transform_surfaces_to_world_poses(
    surfaces: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    positions: torch.Tensor,
    orientations: torch.Tensor,
    selector: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transform local surface points/normals to world frame.

    Args:
        surfaces: Per-env ``(positions, normals, areas)``, shapes ``[E, V, 3]``, ``[E, V, 3]``, ``[E, V]``.
        positions: Body world positions [m], shape ``[E, 3]``.
        orientations: Body world orientations as ``(x, y, z, w)`` quaternions, shape ``[E, 4]``.
        selector: Boolean mask ``[E]`` selecting which environments to transform.

    Returns:
        World-frame ``(positions, normals, areas)``; areas are returned unchanged.
    """
    world_positions = torch.zeros_like(surfaces[0], device=positions.device)
    world_normals = torch.zeros_like(surfaces[1], device=positions.device)

    world_normals[selector] = quat_apply(
        orientations.unsqueeze(1).expand(-1, surfaces[1].shape[1], -1)[selector], surfaces[1][selector]
    )
    world_positions[selector] = positions.unsqueeze(1).expand(-1, surfaces[0].shape[1], -1)[selector] + quat_apply(
        orientations.unsqueeze(1).expand(-1, surfaces[0].shape[1], -1)[selector], surfaces[0][selector]
    )
    return world_positions, world_normals, surfaces[2]


def sphere_from_prim(
    prim: Any, desired_contact_area: float, device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Discretize a sphere collision prim into surface elements.

    Uses a Fibonacci-lattice distribution so the elements are near-uniformly spaced.

    Args:
        prim: The ``UsdGeom.Sphere`` prim.
        desired_contact_area: Target area per element [m^2]; sets the element count.
        device: Torch device for the returned tensors.

    Returns:
        ``(positions, normals, areas)`` in the prim-local frame, shapes ``[V, 3]``, ``[V, 3]``, ``[V]``.
    """
    sphere_geom = UsdGeom.Sphere(prim)
    radius = sphere_geom.GetRadiusAttr().Get()
    quantization = int(4 * np.pi * (radius * radius) / desired_contact_area)

    indices = np.arange(0, quantization, dtype=float) + 0.5
    phi = np.arccos(1 - 2 * indices / quantization)
    theta = np.pi * (1 + 5**0.5) * indices

    x = np.cos(theta) * np.sin(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(phi)

    # these are untransformed
    sphere_normals_np = np.stack([x, y, z], axis=-1)  # (quantization, 3)
    sphere_areas_np = (4 * np.pi * radius * radius) / quantization * np.ones((quantization,), dtype=np.float32)
    sphere_positions_np = radius * sphere_normals_np  # (quantization, 3)

    return (
        torch.from_numpy(sphere_positions_np).float().to(device),
        torch.from_numpy(sphere_normals_np).float().to(device),
        torch.from_numpy(sphere_areas_np).float().to(device),
    )


def box_from_prim(
    prim: Any, desired_contact_area: float, device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Discretize a box (cube) collision prim into surface elements.

    Each of the six faces is gridded into roughly square cells sized to ``desired_contact_area``.
    The prim's local ``xformOp:scale`` is applied to the extent: USD assets commonly author a unit
    ``Cube`` (extent ±1) and size it purely through the scale op (e.g. the delta base plate,
    ``scale=(0.225, 0.225, 0.0025)``) — reading the raw extent alone would produce a 2 m cube.

    Args:
        prim: The ``UsdGeom.Cube`` prim.
        desired_contact_area: Target area per element [m^2].
        device: Torch device for the returned tensors.

    Returns:
        ``(positions, normals, areas)`` in the prim-local (scale-applied) frame, shapes
        ``[V, 3]``, ``[V, 3]``, ``[V]``.
    """
    extent = UsdGeom.Cube(prim).GetExtentAttr().Get()
    if extent is None:
        half = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0) / 2.0
        min_pt, max_pt = np.full(3, -half), np.full(3, half)
    else:
        min_pt, max_pt = np.array(extent[0]), np.array(extent[1])
    scale_attr = prim.GetAttribute("xformOp:scale")
    scale = scale_attr.Get() if scale_attr and scale_attr.HasAuthoredValue() else None
    if scale is not None:
        min_pt = min_pt * np.array(scale)
        max_pt = max_pt * np.array(scale)
    dims = max_pt - min_pt
    target_len = np.sqrt(desired_contact_area)

    pos_list, norm_list, area_list = [], [], []

    # Iterate over the axis perpendicular to the face (0=x, 1=y, 2=z)
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3  # The two axes spanning the face surface

        # Calculate subdivision counts to maintain ~1:1 aspect ratio
        n = np.maximum(1, np.round(dims[[j, k]] / target_len)).astype(int)
        steps = dims[[j, k]] / n

        # Create 2D grid of center points
        grid_j = min_pt[j] + (np.arange(n[0]) + 0.5) * steps[0]
        grid_k = min_pt[k] + (np.arange(n[1]) + 0.5) * steps[1]
        mj, mk = np.meshgrid(grid_j, grid_k, indexing="ij")

        # Prepare data for both faces along this axis (min and max)
        flat_j, flat_k = mj.flatten(), mk.flatten()
        num = flat_j.size

        for val, sign in [(min_pt[i], -1.0), (max_pt[i], 1.0)]:
            p = np.zeros((num, 3), dtype=np.float32)
            p[:, i], p[:, j], p[:, k] = val, flat_j, flat_k

            n_vec = np.zeros((num, 3), dtype=np.float32)
            n_vec[:, i] = sign

            pos_list.append(p)
            norm_list.append(n_vec)
            area_list.append(np.full(num, steps[0] * steps[1], dtype=np.float32))

    return (
        torch.from_numpy(np.concatenate(pos_list)).float().to(device),
        torch.from_numpy(np.concatenate(norm_list)).float().to(device),
        torch.from_numpy(np.concatenate(area_list)).float().to(device),
    )


def cylinder_from_prim(
    prim: Any, desired_contact_area: float, device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Discretize a cylinder collision prim into surface elements.

    Points are generated assuming the cylinder axis is Z, then rotated to match the USD axis attribute.

    Args:
        prim: The ``UsdGeom.Cylinder`` prim.
        desired_contact_area: Target area per element [m^2].
        device: Torch device for the returned tensors.

    Returns:
        ``(positions, normals, areas)`` in the prim-local frame, shapes ``[V, 3]``, ``[V, 3]``, ``[V]``.
    """
    cyl_geom = UsdGeom.Cylinder(prim)
    radius = float(cyl_geom.GetRadiusAttr().Get())
    height = float(cyl_geom.GetHeightAttr().Get())
    axis_attr = cyl_geom.GetAxisAttr().Get()  # "X", "Y", or "Z"

    pos_list, norm_list, area_list = [], [], []

    # --- Lateral (curved) surface ---
    lateral_area = 2 * np.pi * radius * height
    n_lateral = max(1, int(lateral_area / desired_contact_area))
    aspect = (2 * np.pi * radius) / height
    n_z = max(1, int(np.round(np.sqrt(n_lateral / aspect))))
    n_theta = max(1, int(np.round(float(n_lateral) / n_z)))

    thetas = (np.arange(n_theta) + 0.5) * (2 * np.pi / n_theta)
    zs = -height / 2 + (np.arange(n_z) + 0.5) * (height / n_z)
    theta_grid, z_grid = np.meshgrid(thetas, zs, indexing="ij")
    theta_flat, z_flat = theta_grid.flatten(), z_grid.flatten()
    n_pts = len(theta_flat)

    lat_pos = np.zeros((n_pts, 3), dtype=np.float32)
    lat_norm = np.zeros((n_pts, 3), dtype=np.float32)
    lat_pos[:, 0] = radius * np.cos(theta_flat)
    lat_pos[:, 1] = radius * np.sin(theta_flat)
    lat_pos[:, 2] = z_flat
    lat_norm[:, 0] = np.cos(theta_flat)
    lat_norm[:, 1] = np.sin(theta_flat)

    pos_list.append(lat_pos)
    norm_list.append(lat_norm)
    area_list.append(np.full(n_pts, lateral_area / n_pts, dtype=np.float32))

    # --- End caps ---
    cap_area = np.pi * radius * radius
    n_cap = max(1, int(cap_area / desired_contact_area))
    indices = np.arange(n_cap) + 0.5
    r_cap = radius * np.sqrt(indices / n_cap)
    phi_cap = np.pi * (1 + 5**0.5) * indices
    cap_x = r_cap * np.cos(phi_cap)
    cap_y = r_cap * np.sin(phi_cap)

    for sign, z_val in [(-1.0, -height / 2), (1.0, height / 2)]:
        cap_pos = np.zeros((n_cap, 3), dtype=np.float32)
        cap_pos[:, 0] = cap_x
        cap_pos[:, 1] = cap_y
        cap_pos[:, 2] = z_val
        cap_norm = np.zeros((n_cap, 3), dtype=np.float32)
        cap_norm[:, 2] = sign
        pos_list.append(cap_pos)
        norm_list.append(cap_norm)
        area_list.append(np.full(n_cap, cap_area / n_cap, dtype=np.float32))

    all_pos = np.concatenate(pos_list)
    all_norm = np.concatenate(norm_list)
    all_area = np.concatenate(area_list)

    # Rotate from Z-axis convention to the USD axis
    if axis_attr == "Y":
        # Rx(-90): (x, y, z) -> (x, z, -y)
        all_pos = np.stack([all_pos[:, 0], all_pos[:, 2], -all_pos[:, 1]], axis=-1)
        all_norm = np.stack([all_norm[:, 0], all_norm[:, 2], -all_norm[:, 1]], axis=-1)
    elif axis_attr == "X":
        # Ry(90): (x, y, z) -> (z, y, -x)
        all_pos = np.stack([all_pos[:, 2], all_pos[:, 1], -all_pos[:, 0]], axis=-1)
        all_norm = np.stack([all_norm[:, 2], all_norm[:, 1], -all_norm[:, 0]], axis=-1)
    # "Z" needs no rotation

    return (
        torch.from_numpy(all_pos.astype(np.float32)).to(device),
        torch.from_numpy(all_norm.astype(np.float32)).to(device),
        torch.from_numpy(all_area).to(device),
    )


def mesh_from_prim(
    prim: Any, desired_contact_area: float, device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Discretize a triangle-mesh collision prim into surface elements.

    Polygonal faces are fan-triangulated, then each triangle is subdivided into a
    regular barycentric grid so the resulting elements have an area close to
    ``desired_contact_area``. Element normals are the flat face normals derived
    from the winding order (respecting the mesh ``orientation`` attribute), so
    the mesh must be consistently wound with outward-facing normals. Triangles
    already smaller than the target area contribute a single element with their
    true area. The prim's local ``xformOp:scale`` is applied to the points before
    areas and normals are computed, mirroring :func:`box_from_prim`.

    Args:
        prim: The ``UsdGeom.Mesh`` prim.
        desired_contact_area: Target area per element [m^2].
        device: Torch device for the returned tensors.

    Returns:
        ``(positions, normals, areas)`` in the prim-local (scale-applied) frame,
        shapes ``[V, 3]``, ``[V, 3]``, ``[V]``.
    """
    mesh_geom = UsdGeom.Mesh(prim)
    points = np.asarray(mesh_geom.GetPointsAttr().Get(), dtype=np.float64)
    counts = np.asarray(mesh_geom.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    indices = np.asarray(mesh_geom.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)

    scale_attr = prim.GetAttribute("xformOp:scale")
    scale = scale_attr.Get() if scale_attr and scale_attr.HasAuthoredValue() else None
    if scale is not None:
        points = points * np.array(scale, dtype=np.float64)

    # Fan-triangulate polygonal faces.
    tris = []
    offset = 0
    for count in counts:
        for k in range(1, count - 1):
            tris.append((indices[offset], indices[offset + k], indices[offset + k + 1]))
        offset += count
    tris_np = np.asarray(tris, dtype=np.int64)
    if mesh_geom.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
        tris_np = tris_np[:, ::-1]

    v0 = points[tris_np[:, 0]]
    e1 = points[tris_np[:, 1]] - v0
    e2 = points[tris_np[:, 2]] - v0
    cross = np.cross(e1, e2)
    double_area = np.linalg.norm(cross, axis=-1)

    pos_list, norm_list, area_list = [], [], []
    for t in range(tris_np.shape[0]):
        tri_area = 0.5 * double_area[t]
        if tri_area <= 0.0:
            continue
        normal = cross[t] / double_area[t]
        # Subdivide each edge k times -> k^2 sub-triangles of area tri_area / k^2.
        k = max(1, int(np.round(np.sqrt(tri_area / desired_contact_area))))
        # Centroids of the k^2 sub-triangles in barycentric steps of e1/k and e2/k:
        # upward sub-triangles at ((3a+1), (3b+1))/(3k) for a+b <= k-1, downward at
        # ((3a+2), (3b+2))/(3k) for a+b <= k-2.
        a_idx, b_idx = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
        up = a_idx + b_idx <= k - 1
        down = a_idx + b_idx <= k - 2
        bary_a = np.concatenate([(3 * a_idx[up] + 1), (3 * a_idx[down] + 2)]) / (3.0 * k)
        bary_b = np.concatenate([(3 * b_idx[up] + 1), (3 * b_idx[down] + 2)]) / (3.0 * k)
        centroids = v0[t] + bary_a[:, None] * e1[t] + bary_b[:, None] * e2[t]

        pos_list.append(centroids)
        norm_list.append(np.tile(normal, (centroids.shape[0], 1)))
        area_list.append(np.full(centroids.shape[0], tri_area / (k * k)))

    if not pos_list:
        raise ValueError(f"Mesh prim '{prim.GetPath()}' has no non-degenerate triangles.")

    return (
        torch.from_numpy(np.concatenate(pos_list).astype(np.float32)).to(device),
        torch.from_numpy(np.concatenate(norm_list).astype(np.float32)).to(device),
        torch.from_numpy(np.concatenate(area_list).astype(np.float32)).to(device),
    )


def surface_from_prim(
    shape_prim: Any,
    link_prim: Any,
    desired_contact_area: float,
    device: str,
    xform_cache: UsdGeom.XformCache | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Discretize a collision prim and express the surface cloud in its link frame.

    Dispatches to :func:`sphere_from_prim`, :func:`box_from_prim`, :func:`cylinder_from_prim`
    or :func:`mesh_from_prim` based on the prim type, then applies the shape prim's pose
    relative to the link — rotation and translation. Scale is handled inside the per-shape
    discretizers via the prim-local ``xformOp:scale``; scale authored on intermediate prims
    between the shape and the link is not supported.

    Args:
        shape_prim: The collision shape prim (``Sphere``, ``Cube``, ``Cylinder`` or ``Mesh``).
        link_prim: The rigid-body link prim the cloud should be expressed relative to.
        desired_contact_area: Target area per element [m^2].
        device: Torch device for the returned tensors.
        xform_cache: Transform cache reused across calls. Defaults to None, in which
            case a fresh cache is created.

    Returns:
        ``(positions, normals, areas)`` in the link frame, shapes ``[V, 3]``, ``[V, 3]``, ``[V]``.

    Raises:
        ValueError: If the prim type is not one of the supported collision shapes.
    """
    type_name = shape_prim.GetTypeName()
    if type_name == "Sphere":
        surface = sphere_from_prim(shape_prim, desired_contact_area, device)
    elif type_name == "Cube":
        surface = box_from_prim(shape_prim, desired_contact_area, device)
    elif type_name == "Cylinder":
        surface = cylinder_from_prim(shape_prim, desired_contact_area, device)
    elif type_name == "Mesh":
        surface = mesh_from_prim(shape_prim, desired_contact_area, device)
    else:
        raise ValueError(f"Unsupported collision prim type '{type_name}' at '{shape_prim.GetPath()}'.")

    if xform_cache is None:
        xform_cache = UsdGeom.XformCache()
    rel_tf = xform_cache.ComputeRelativeTransform(shape_prim, link_prim)
    rel_mat = rel_tf[0] if isinstance(rel_tf, (tuple, list)) else rel_tf
    # USD matrices use the row-vector convention: p_link = p @ R + t. ``RemoveScaleShear``
    # keeps only rotation + translation (scale was already applied by the discretizer above).
    rot_np = np.array(rel_mat.RemoveScaleShear(), dtype=np.float64)[:3, :3]
    trans_np = np.array(rel_mat, dtype=np.float64)[3, :3]
    rot = torch.tensor(rot_np, dtype=torch.float32, device=device)
    trans = torch.tensor(trans_np, dtype=torch.float32, device=device)

    positions, normals, areas = surface
    return positions @ rot + trans, normals @ rot, areas


def filter_surfaces(
    surfaces: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    filter_criteria: dict,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Filter surface elements by their normal-component thresholds.

    Args:
        surfaces: ``(positions, normals, areas)`` tensors.
        filter_criteria: Dict with any of ``x_min``, ``x_max``, ``y_min``, ``y_max``,
            ``z_min``, ``z_max`` giving inclusive thresholds on the normal components.

    Returns:
        The filtered ``(positions, normals, areas)``.
    """
    positions, normals, areas = surfaces

    # Start with all points included
    mask = torch.ones(normals.shape[0], dtype=torch.bool, device=normals.device)

    # Apply each filter criterion
    if "x_min" in filter_criteria:
        mask &= normals[:, 0] >= filter_criteria["x_min"]
    if "x_max" in filter_criteria:
        mask &= normals[:, 0] <= filter_criteria["x_max"]
    if "y_min" in filter_criteria:
        mask &= normals[:, 1] >= filter_criteria["y_min"]
    if "y_max" in filter_criteria:
        mask &= normals[:, 1] <= filter_criteria["y_max"]
    if "z_min" in filter_criteria:
        mask &= normals[:, 2] >= filter_criteria["z_min"]
    if "z_max" in filter_criteria:
        mask &= normals[:, 2] <= filter_criteria["z_max"]

    return positions[mask], normals[mask], areas[mask]
