# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terrain generators of Sec. S4 and the particle-filter curriculum of Lee et al. 2020."""

import numpy as np
import torch

from isaaclab_tasks.forge.velocity.anymal_d_robust.mdp.terrain_curriculum import TerrainParticleFilter
from isaaclab_tasks.forge.velocity.anymal_d_robust.mdp.terrains import (
    LatticeSubTerrainCfg,
    boxes_terrain,
    grid_steps_terrain,
    large_steps_terrain,
    lattice_grid_shape,
    lattice_tiles,
    perlin,
    rough_discrete_terrain,
    spawn_points,
    stairs_terrain,
)


def _cfg(function, **kwargs) -> LatticeSubTerrainCfg:
    return LatticeSubTerrainCfg(function=function, lattice={}, size=(8.0, 8.0), **kwargs)


def _first_hit_z(mesh, x: float, y: float) -> float:
    """Height of the highest surface below (x, y)."""
    locations, _, _ = mesh.ray.intersects_location([[x, y, 10.0]], [[0.0, 0.0, -1.0]])
    return float(locations[:, 2].max())


def _horizontal_hits(mesh, start, direction) -> np.ndarray:
    locations, _, _ = mesh.ray.intersects_location([start], [direction])
    return locations


def test_perlin_amplitude_and_frequency():
    rng = np.random.default_rng(0)
    low = perlin(81, 0.1, 0.2, rng)
    high = perlin(81, 0.1, 1.0, rng)
    assert np.abs(low).max() <= 1.0 + 1e-9 and np.abs(high).max() <= 1.0 + 1e-9
    # a higher frequency changes sign more often along a row
    assert (np.diff(np.sign(high), axis=1) != 0).sum() > (np.diff(np.sign(low), axis=1) != 0).sum()


def test_rough_discrete_heights_are_multiples_of_the_step():
    mesh, _ = rough_discrete_terrain(
        {"amplitude": 0.6, "frequency": 0.5, "step": 0.1}, _cfg(rough_discrete_terrain), np.random.default_rng(1)
    )
    z = np.unique(np.round(mesh.vertices[:, 2], 3))
    assert np.allclose(z / 0.1, np.round(z / 0.1), atol=0.06)
    assert len(z) >= 3


def test_large_steps_have_two_levels():
    params = {"height": 0.3, "frequency": 0.3}
    mesh, _ = large_steps_terrain(params, _cfg(large_steps_terrain), np.random.default_rng(2))
    assert set(np.unique(np.round(mesh.vertices[:, 2], 3))) == {0.0, 0.3}


def test_grid_steps_cell_heights():
    mesh, origin = grid_steps_terrain({"height": 0.2, "width": 0.5}, _cfg(grid_steps_terrain), np.random.default_rng(3))
    assert mesh.vertices[:, 2].max() <= 0.2 + 1e-9
    assert 0.0 <= origin[2] <= 0.2


def test_boxes_have_random_yaw_and_clear_spawn():
    mesh, origin = boxes_terrain({"height": 0.25, "count": 30}, _cfg(boxes_terrain), np.random.default_rng(4))
    normals = mesh.face_normals[np.abs(mesh.face_normals[:, 2]) < 0.5]
    off_axis = np.minimum(np.abs(normals[:, 0]), np.abs(normals[:, 1])) > 0.1
    assert off_axis.mean() > 0.5
    assert mesh.vertices[:, 2].max() <= 0.25 + 1e-9
    assert _first_hit_z(mesh, 0.0, 0.0) == origin[2] == 0.0


def _stairs(kind: str, direction: int, seed: int = 5, height: float = 0.2, depth: float = 0.5):
    cfg = _cfg(stairs_terrain, stair_kind=kind)
    return stairs_terrain({"height": height, "depth": depth, "direction": direction}, cfg, np.random.default_rng(seed))


def test_stairs_direction_and_edges():
    for kind in ("standard", "open", "ledged", "random"):
        up, origin_up = _stairs(kind, 0)
        down, origin_down = _stairs(kind, 1)
        # the platform is the bottom for "up", the top for "down"; the tile edge is at z = 0 for both
        assert origin_up[2] < -0.5 and origin_down[2] > 0.5, kind
        assert abs(_first_hit_z(up, 3.95, 0.0)) < 1e-6 and abs(_first_hit_z(down, 3.95, 0.0)) < 1e-6, kind
        assert abs(_first_hit_z(up, 0.0, 0.0) - origin_up[2]) < 1e-6, kind


def test_standard_steps_have_paper_height_and_depth():
    mesh, origin = _stairs("standard", 0)
    # first step starts at the platform edge (1 m) and rises 0.2 m per 0.5 m
    assert abs(_first_hit_z(mesh, 1.25, 0.0) - (origin[2] + 0.2)) < 1e-6
    assert abs(_first_hit_z(mesh, 1.75, 0.0) - (origin[2] + 0.4)) < 1e-6


def test_open_stairs_have_no_risers():
    # a horizontal ray just below the first tread, from the platform outwards
    z = _stairs("standard", 0)[1][2] + 0.2 - 0.1
    standard, _ = _stairs("standard", 0)
    open_, _ = _stairs("open", 0)
    hits_standard = _horizontal_hits(standard, [0.5, 0.0, z], [1.0, 0.0, 0.0])
    hits_open = _horizontal_hits(open_, [0.5, 0.0, z], [1.0, 0.0, 0.0])
    # the closed riser of the first step blocks the ray at x = 1.0; the open stair lets it pass under the tread
    assert np.isclose(hits_standard[:, 0].min(), 1.0)
    assert hits_open[:, 0].min() > 1.0 + 1e-6


def test_ledged_treads_overhang_the_lower_step():
    standard, origin = _stairs("standard", 0)
    ledged, _ = _stairs("ledged", 0)
    # just inside the riser of the first step (x = 1.0), the ledged tread already covers the platform
    assert np.isclose(_first_hit_z(standard, 0.98, 0.0), origin[2])
    assert np.isclose(_first_hit_z(ledged, 0.98, 0.0), origin[2] + 0.2)


def test_random_stairs_vary_their_steps():
    mesh, origin = _stairs("random", 0, height=0.15, depth=0.5)
    xs = np.linspace(1.01, 3.7, 300)
    z = np.array([_first_hit_z(mesh, x, 0.0) for x in xs])
    rises = np.diff(z)[np.diff(z) > 1e-6]
    assert len(rises) >= 3 and rises.std() > 0.005


def test_spawn_points_lie_on_the_surface():
    rng = np.random.default_rng(6)
    mesh, origin = _stairs("standard", 1)
    points = spawn_points(mesh, 0.6, 16, rng)
    # on the platform of the "down" stairs, at its top
    assert np.allclose(points[:, 2], origin[2])
    grid, _ = grid_steps_terrain({"height": 0.3, "width": 0.5}, _cfg(grid_steps_terrain), rng)
    points = spawn_points(grid, 2.5, 64, rng)
    assert (points[:, 2] >= 0.0).all() and (points[:, 2] <= 0.3 + 1e-9).all() and points[:, 2].std() > 0.01
    assert (np.abs(points[:, :2]) <= 2.5).all()


def test_lattice_layout():
    sub = {
        "a": LatticeSubTerrainCfg(function=boxes_terrain, lattice={"h": (0.1, 0.2), "c": (1, 2, 3)}),
        "b": LatticeSubTerrainCfg(function=boxes_terrain, lattice={"h": (0.1, 0.2, 0.3)}),
    }
    tiles = lattice_tiles(sub)
    assert len(tiles) == 9 and tiles[0] == ("a", (0, 0)) and tiles[1] == ("a", (0, 1)) and tiles[6] == ("b", (0,))
    rows, cols = lattice_grid_shape(9)
    assert rows * cols >= 9 and cols == 3


def test_particle_filter_walk_stays_in_lattice():
    pf = TerrainParticleFilter([(3, 5)], num_particles=200, generator=torch.Generator().manual_seed(0))
    for _ in range(20):
        before = pf.particles[0].clone()
        pf.update(0, torch.rand(200))
        p = pf.particles[0]
        assert (p >= 0).all() and (p[:, 0] < 3).all() and (p[:, 1] < 5).all()
    assert before.shape == p.shape


def test_particle_filter_resamples_towards_measured_particles():
    pf = TerrainParticleFilter([(20,)], num_particles=10, p_replay=0.0, generator=torch.Generator().manual_seed(1))
    pf.particles[0] = torch.arange(10)[:, None] * 2
    measurement = torch.zeros(10)
    measurement[7] = 1.0
    pf.update(0, measurement)
    # every particle comes from particle 7 (index 14), moved by at most one value
    assert ((pf.particles[0][:, 0] - 14).abs() <= 1).all()


def test_particle_filter_handles_missing_and_zero_measurements():
    pf = TerrainParticleFilter([(4, 4)], num_particles=10, generator=torch.Generator().manual_seed(2))
    pf.update(0, torch.full((10,), float("nan")))
    pf.update(0, torch.zeros(10))
    assert pf.particles[0].shape == (10, 2)
    flat = pf.flat_index(0, torch.arange(10))
    assert ((flat >= 0) & (flat < 16)).all()
    assert torch.equal(flat, pf.particles[0][:, 0] * 4 + pf.particles[0][:, 1])
