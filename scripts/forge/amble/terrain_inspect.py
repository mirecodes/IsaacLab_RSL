# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Inspect the A2 teacher terrain mesh where the four-times-wrench runs hit non-finite simulation states.

Builds the teacher terrain (``a2_velocity/robust_env_cfg.py: teacher_terrain_generator``) with a given seed on the CPU
and compares the triangles around the outer edge of the level-0 'boxes' tiles (where 59 of 60 events happened) with
the same edge of the 'hills' tiles (none). No simulation::

    python scripts/forge/amble/terrain_inspect.py --seed 11
"""

import argparse

import numpy as np

REGIONS = {
    # x: the level-0 end of the grid (x = -40 m) and 2 m on each side; y: the column ranges
    "boxes level-0 edge (events)": ((-42.0, -38.0), (56.0, 80.0)),
    "stairs_down level-0 edge": ((-42.0, -38.0), (40.0, 56.0)),
    "hills level-0 edge (control)": ((-42.0, -38.0), (-80.0, -56.0)),
    "grid_steps level-0 edge (control)": ((-42.0, -38.0), (-16.0, 8.0)),
}


def region_stats(mesh, xr, yr) -> dict:
    tri = mesh.triangles  # (n, 3, 3)
    c = tri.mean(axis=1)
    inside = (c[:, 0] >= xr[0]) & (c[:, 0] <= xr[1]) & (c[:, 1] >= yr[0]) & (c[:, 1] <= yr[1])
    t = tri[inside]
    if len(t) == 0:
        return {"triangles": 0}
    e = np.stack([t[:, 1] - t[:, 0], t[:, 2] - t[:, 1], t[:, 0] - t[:, 2]], axis=1)
    edge_len = np.linalg.norm(e, axis=-1)
    cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=-1)
    nz = np.abs(cross[:, 2]) / np.maximum(np.linalg.norm(cross, axis=-1), 1e-30)
    # thin triangles: area small relative to the longest edge squared
    aspect = area / np.maximum(edge_len.max(axis=1) ** 2, 1e-30)
    return {
        "triangles": int(len(t)),
        "z range [m]": (round(float(t[..., 2].min()), 4), round(float(t[..., 2].max()), 4)),
        "area < 1e-8 m^2": int((area < 1e-8).sum()),
        "min area [m^2]": float(area.min()),
        "thin (area/edge^2 < 1e-4)": int((aspect < 1e-4).sum()),
        "max edge [m]": round(float(edge_len.max()), 3),
        "vertical (|n_z| < 0.05)": int((nz < 0.05).sum()),
        "downward normals (n_z < -0.05)": int(
            (cross[:, 2] / np.maximum(np.linalg.norm(cross, axis=-1), 1e-30) < -0.05).sum()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    from isaaclab.terrains import TerrainGenerator

    from isaaclab_tasks.forge.velocity.a2_velocity.robust_env_cfg import teacher_terrain_generator

    cfg = teacher_terrain_generator()
    cfg.seed = args.seed
    gen = TerrainGenerator(cfg, device="cpu")
    mesh = gen.terrain_mesh
    print(f"terrain mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces, seed {args.seed}")
    # whole-mesh checks: open (boundary) edges and duplicate faces near the regions
    edges = np.sort(mesh.edges_sorted, axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    print(
        f"edges used once (open boundary): {int((counts == 1).sum())}, by >2 faces (non-manifold): "
        f"{int((counts > 2).sum())}"
    )
    for name, (xr, yr) in REGIONS.items():
        print(f"== {name}: x {xr}, y {yr}")
        for k, v in region_stats(mesh, xr, yr).items():
            print(f"   {k}: {v}")
    # triangle index ranges: the generator concatenates the tiles column by column (rows inner), then the border
    starts = np.cumsum([0] + [len(m.faces) for m in gen.terrain_meshes])
    print(f"== triangle index ranges (total {starts[-1]}, 2^20 = {2**20}, 2^21 = {2**21})")
    for k in range(len(gen.terrain_meshes)):
        col, row = divmod(k, cfg.num_rows) if k < cfg.num_rows * cfg.num_cols else ("border", "")
        if row in (0, "") or starts[k] <= 2**20 < starts[k + 1]:
            print(f"   mesh {k} (col {col}, row {row}): faces {starts[k]} .. {starts[k + 1] - 1}")
    # the border: its top faces are a few very large triangles (z = 0); list those with any vertex beyond the grid
    tri = mesh.triangles
    big = np.linalg.norm(tri[:, 1] - tri[:, 0], axis=-1) > 15.0
    print(f"== triangles with an edge longer than 15 m: {int(big.sum())}")
    for t in tri[big]:
        print("   " + "  ".join(f"({x:.1f}, {y:.1f}, {z:.2f})" for x, y, z in t))


if __name__ == "__main__":
    main()
