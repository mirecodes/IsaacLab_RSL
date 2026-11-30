# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Parameterized training terrains of Miki et al. 2022 (Sec. S4) on a lattice of terrain parameters.

Each terrain type is a generator ``function(params, cfg, rng) -> (mesh, origin)`` and a lattice: for every
parameter, a tuple of values ordered from easy to hard. :class:`LatticeTerrainGenerator` builds one tile per
lattice point of every type, so the particle-filter curriculum (Lee et al. 2020) can send a robot to the tile of
any parameter vector. Meshes are centered on their tile; the origin is the spawn point at the tile center.

Types (S4): rough (Perlin, Lee et al. 2020 "Hills"), rough discrete (quantized Perlin), large steps (Perlin
thresholded to two levels), boxes (random position and yaw), grid steps (Lee et al. 2020 "Steps"), and stairs
in four kinds built from boxes (standard, open, ledged, random).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import MISSING

import numpy as np
import torch
import trimesh

from isaaclab.terrains import SubTerrainBaseCfg, TerrainGenerator, TerrainGeneratorCfg
from isaaclab.terrains.height_field.utils import convert_height_field_to_mesh
from isaaclab.utils import configclass

# unit cube: 8 corners at +-0.5 and its 12 triangles
_UNIT_BOX = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
_UNIT_BOX_VERTICES = np.asarray(_UNIT_BOX.vertices)
_UNIT_BOX_FACES = np.asarray(_UNIT_BOX.faces)


def boxes_mesh(centers: np.ndarray, extents: np.ndarray, yaw: np.ndarray | None = None) -> trimesh.Trimesh:
    """One mesh of ``N`` boxes with the given centers, extents (x, y, z) and yaw angles [rad]."""
    centers = np.asarray(centers, dtype=float).reshape(-1, 3)
    extents = np.asarray(extents, dtype=float).reshape(-1, 3)
    vertices = _UNIT_BOX_VERTICES[None] * extents[:, None]
    if yaw is not None:
        c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
        x, y = vertices[..., 0].copy(), vertices[..., 1].copy()
        vertices[..., 0], vertices[..., 1] = c * x - s * y, s * x + c * y
    vertices = vertices + centers[:, None]
    faces = _UNIT_BOX_FACES[None] + 8 * np.arange(len(centers))[:, None, None]
    return trimesh.Trimesh(vertices=vertices.reshape(-1, 3), faces=faces.reshape(-1, 3), process=False)


def perlin(num: int, spacing: float, frequency: float, rng: np.random.Generator) -> np.ndarray:
    """Single-octave 2-D Perlin noise on a ``num x num`` grid of the given spacing [m], scaled to about [-1, 1].

    ``frequency`` is in cycles per meter: random unit gradients sit on a lattice of pitch ``1 / frequency``.
    """
    pitch = 1.0 / frequency
    coords = np.arange(num) * spacing / pitch
    cells = int(np.floor(coords[-1])) + 2
    angles = rng.uniform(0.0, 2.0 * math.pi, size=(cells, cells))
    grad = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    x, y = np.meshgrid(coords, coords, indexing="ij")
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0

    def corner(dx: int, dy: int) -> np.ndarray:
        g = grad[x0 + dx, y0 + dy]
        return g[..., 0] * (fx - dx) + g[..., 1] * (fy - dy)

    def fade(t: np.ndarray) -> np.ndarray:
        return t * t * t * (t * (6.0 * t - 15.0) + 10.0)

    u, v = fade(fx), fade(fy)
    bottom = corner(0, 0) * (1 - u) + corner(1, 0) * u
    top = corner(0, 1) * (1 - u) + corner(1, 1) * u
    # the 2-D Perlin value lies within +-sqrt(2)/2
    return math.sqrt(2.0) * (bottom * (1 - v) + top * v)


def _edge_taper(num: int, spacing: float, width: float) -> np.ndarray:
    """Weight that falls from 1 to 0 over ``width`` [m] at the tile edges, so neighboring tiles meet at z = 0."""
    d = np.minimum(np.arange(num), np.arange(num)[::-1]) * spacing
    s = np.clip(d / width, 0.0, 1.0)
    w = s * s * (3.0 - 2.0 * s)
    return w[:, None] * w[None, :]


def _height_field_mesh(heights: np.ndarray, cfg: LatticeSubTerrainCfg) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Mesh of a height field [m] covering the tile, centered, with the spawn origin at the highest point near the
    center (within ``cfg.spawn_radius``)."""
    hs, vs = cfg.horizontal_scale, cfg.vertical_scale
    raw = np.round(heights / vs).astype(np.int16)
    vertices, faces = convert_height_field_to_mesh(raw, hs, vs, cfg.slope_threshold)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    half = 0.5 * (heights.shape[0] - 1) * hs
    mesh.apply_translation((-half, -half, 0.0))
    r = np.arange(heights.shape[0]) * hs - half
    near = (r[:, None] ** 2 + r[None, :] ** 2) <= cfg.spawn_radius**2
    return mesh, np.array([0.0, 0.0, float(raw[near].max() * vs)])


def _grid(cfg: LatticeSubTerrainCfg) -> int:
    return int(round(cfg.size[0] / cfg.horizontal_scale)) + 1


def rough_terrain(params: dict, cfg: LatticeSubTerrainCfg, rng: np.random.Generator):
    """Lee et al. 2020 "Hills": ``h = A * Perlin(f) + U(-r, r)`` per grid point."""
    n = _grid(cfg)
    h = params["amplitude"] * perlin(n, cfg.horizontal_scale, params["frequency"], rng)
    h += rng.uniform(-params["roughness"], params["roughness"], size=h.shape)
    return _height_field_mesh(h * _edge_taper(n, cfg.horizontal_scale, cfg.edge_taper), cfg)


def rough_discrete_terrain(params: dict, cfg: LatticeSubTerrainCfg, rng: np.random.Generator):
    """S4 "rough discrete": the rough terrain quantized to multiples of ``step`` (any number of levels)."""
    n = _grid(cfg)
    h = params["amplitude"] * perlin(n, cfg.horizontal_scale, params["frequency"], rng)
    h *= _edge_taper(n, cfg.horizontal_scale, cfg.edge_taper)
    return _height_field_mesh(np.round(h / params["step"]) * params["step"], cfg)


def large_steps_terrain(params: dict, cfg: LatticeSubTerrainCfg, rng: np.random.Generator):
    """S4 "large steps": the rough terrain quantized to two levels ``height`` apart."""
    n = _grid(cfg)
    noise = perlin(n, cfg.horizontal_scale, params["frequency"], rng)
    # keep a flat border so the tile meets its neighbors at z = 0
    inside = _edge_taper(n, cfg.horizontal_scale, cfg.edge_taper) > 0.999
    return _height_field_mesh(np.where((noise > 0.0) & inside, params["height"], 0.0), cfg)


def _ground(cfg: LatticeSubTerrainCfg, top: float = 0.0, depth: float = 1.0) -> trimesh.Trimesh:
    return boxes_mesh([(0.0, 0.0, top - 0.5 * depth)], [(cfg.size[0], cfg.size[1], depth)])


def boxes_terrain(params: dict, cfg: LatticeSubTerrainCfg, rng: np.random.Generator):
    """S4 "boxes": boxes of height up to ``height`` at random positions with random yaw on flat ground.

    Box sides U(0.4, 1.5) m and heights U(0.5, 1) x ``height`` are not stated in the paper. Boxes keep clear of
    the spawn area at the tile center.
    """
    count = int(params["count"])
    half = 0.5 * cfg.size[0]
    sides = rng.uniform(0.4, 1.5, size=(count, 2))
    xy = rng.uniform(-half + 0.75, half - 0.75, size=(count, 2))
    clear = np.linalg.norm(xy, axis=1) > cfg.spawn_radius + 0.75 * np.linalg.norm(sides, axis=1)
    sides, xy = sides[clear], xy[clear]
    heights = params["height"] * rng.uniform(0.5, 1.0, size=len(xy))
    centers = np.column_stack((xy, 0.5 * heights - 0.05))
    extents = np.column_stack((sides, heights + 0.1))
    mesh = trimesh.util.concatenate([_ground(cfg), boxes_mesh(centers, extents, rng.uniform(0, math.pi, len(xy)))])
    return mesh, np.zeros(3)


def grid_steps_terrain(params: dict, cfg: LatticeSubTerrainCfg, rng: np.random.Generator):
    """S4 "grid steps" (Lee et al. 2020 "Steps"): square cells of side ``width``, each U(0, ``height``) high."""
    width = params["width"]
    num = int(math.floor(cfg.size[0] / width))
    edges = (np.arange(num) - 0.5 * (num - 1)) * width
    x, y = np.meshgrid(edges, edges, indexing="ij")
    heights = rng.uniform(0.0, params["height"], size=x.shape)
    centers = np.column_stack((x.ravel(), y.ravel(), 0.5 * heights.ravel() - 0.5))
    extents = np.column_stack((np.full(x.size, width), np.full(x.size, width), heights.ravel() + 1.0))
    mesh = trimesh.util.concatenate([_ground(cfg), boxes_mesh(centers, extents)])
    near = np.maximum(np.abs(x), np.abs(y)) <= cfg.spawn_radius + 0.5 * width
    return mesh, np.array([0.0, 0.0, float(heights[near].max())])


def _square_ring(inner: float, outer: float, bottom: float, top: float) -> trimesh.Trimesh:
    """Boxes filling the square annulus between half-widths ``inner`` and ``outer`` from ``bottom`` to ``top``."""
    zc, dz = 0.5 * (bottom + top), top - bottom
    if inner <= 0.0:
        return boxes_mesh([(0.0, 0.0, zc)], [(2 * outer, 2 * outer, dz)])
    mid, w = 0.5 * (inner + outer), outer - inner
    centers = [(0.0, mid, zc), (0.0, -mid, zc), (mid, 0.0, zc), (-mid, 0.0, zc)]
    extents = [(2 * outer, w, dz), (2 * outer, w, dz), (w, 2 * inner, dz), (w, 2 * inner, dz)]
    return boxes_mesh(centers, extents)


def stairs_terrain(params: dict, cfg: LatticeSubTerrainCfg, rng: np.random.Generator):
    """S4 stairs built from boxes, as a square pyramid around a flat middle platform (Lee et al. 2020: the robot
    starts on the flat segment in the middle of the staircase).

    ``direction`` 0: the platform is the bottom and the stairs go up outwards; 1: the platform is the top and they
    go down. The outer edge of the tile is at z = 0 either way. ``cfg.stair_kind``:

    - ``standard``: closed risers.
    - ``open``: treads of ``cfg.tread_thickness`` with no risers; the space below a tread is empty.
    - ``ledged``: closed risers set back; each tread overhangs the lower step by ``cfg.nosing``.
    - ``random``: each step's height and depth multiplied by eps ~ N(1, 0.2) (S4), clipped to [0.4, 1.6].
    """
    kind = cfg.stair_kind
    half = 0.5 * cfg.size[0]
    platform = cfg.platform_width / 2
    room = half - platform - cfg.edge_margin
    # step depths and heights, from the platform outwards
    depths, heights = [], []
    while True:
        scale = np.clip(rng.normal(1.0, 0.2, size=2), 0.4, 1.6) if kind == "random" else np.ones(2)
        depth = params["depth"] * scale[0]
        if sum(depths) + depth > room:
            break
        depths.append(depth)
        heights.append(params["height"] * scale[1])
    num = len(depths)
    # levels: platform (index 0), one per step, then the outer ground; each (inner, outer, top)
    bounds = np.concatenate(([0.0], platform + np.cumsum([0.0] + depths), [half]))
    rise = np.concatenate(([0.0], np.cumsum(heights)))
    if params["direction"] == 0:
        tops = rise - rise[-1]  # platform at the bottom, outer ground at 0
    else:
        tops = rise[::-1].copy()  # platform at the top, outer ground at 0
    tops = np.concatenate((tops, [0.0]))
    levels = [(bounds[i], bounds[i + 1], tops[i]) for i in range(num + 2)]
    floor = min(tops) - 0.5
    # the space below open treads ends at the lowest walking level
    meshes = [_ground(cfg, top=min(tops), depth=0.5)]
    for i, (inner, outer, top) in enumerate(levels):
        is_step = 0 < i <= num
        if kind == "open" and is_step:
            meshes.append(_square_ring(inner, outer, top - min(cfg.tread_thickness, heights[i - 1]), top))
        elif kind == "ledged" and is_step:
            t = min(cfg.tread_thickness, heights[i - 1])
            meshes.append(_square_ring(inner, outer, floor, top - t))
            # the tread overhangs the neighboring lower level
            lower_is_outer = params["direction"] == 1
            ext_in, ext_out = (0.0, cfg.nosing) if lower_is_outer else (cfg.nosing, 0.0)
            meshes.append(_square_ring(max(inner - ext_in, 0.0), outer + ext_out, top - t, top))
        else:
            meshes.append(_square_ring(inner, outer, floor, top))
    return trimesh.util.concatenate(meshes), np.array([0.0, 0.0, float(tops[0])])


def flat_terrain(params: dict, cfg: LatticeSubTerrainCfg, rng: np.random.Generator):
    """Unused filler tile."""
    return _ground(cfg), np.zeros(3)


@configclass
class LatticeSubTerrainCfg(SubTerrainBaseCfg):
    """One terrain type: a generator function and a lattice of its parameters.

    ``function`` takes ``(params, cfg, rng)``, where ``params`` maps each lattice parameter to one of its values.
    """

    function: Callable = MISSING

    lattice: dict[str, tuple[float, ...]] = MISSING
    """Parameter name -> values, ordered from easy to hard (the particle filter moves between neighbors)."""

    horizontal_scale: float = 0.1
    """Grid spacing [m] of height-field types."""

    vertical_scale: float = 0.005
    """Height resolution [m] of height-field types."""

    slope_threshold: float | None = 0.75
    """Slopes above this become vertical walls in height-field meshes (Isaac Lab's default)."""

    edge_taper: float = 1.5
    """Height-field types fall to z = 0 over this distance [m] at the tile edges."""

    spawn_radius: float = 0.5
    """The origin height is the highest terrain within this radius [m] of the tile center."""

    spawn_half_width: float = 2.5
    """Spawn points lie within this distance [m] of the tile center in x and y (stairs: on the platform)."""

    stair_kind: str = "standard"
    """Stairs only: ``standard``, ``open``, ``ledged`` or ``random``."""

    platform_width: float = 2.0
    """Stairs only: side [m] of the middle platform."""

    edge_margin: float = 0.25
    """Stairs only: flat margin [m] between the last step and the tile edge."""

    tread_thickness: float = 0.05
    """Stairs only: tread thickness [m] of open and ledged stairs (thin mesh slabs let feet push through)."""

    nosing: float = 0.04
    """Stairs only: overhang [m] of ledged treads (not stated in the paper)."""


def lattice_tiles(sub_terrains: dict[str, LatticeSubTerrainCfg]) -> list[tuple[str, tuple[int, ...]]]:
    """All (type, lattice index) pairs, type by type in dict order, each type's lattice in row-major order."""
    return [
        (name, idx)
        for name, cfg in sub_terrains.items()
        for idx in itertools.product(*(range(len(v)) for v in cfg.lattice.values()))
    ]


def lattice_grid_shape(num_tiles: int) -> tuple[int, int]:
    """(rows, cols) of the most square grid that holds ``num_tiles``."""
    cols = int(math.ceil(math.sqrt(num_tiles)))
    return int(math.ceil(num_tiles / cols)), cols


def spawn_points(mesh: trimesh.Trimesh, half_width: float, count: int, rng: np.random.Generator) -> np.ndarray:
    """``count`` points on the terrain surface at random (x, y) within ``half_width`` [m] of the tile center."""
    xy = rng.uniform(-half_width, half_width, size=(count, 2))
    starts = np.column_stack((xy, np.full(count, 100.0)))
    hits, ray_ids, _ = mesh.ray.intersects_location(starts, np.tile([0.0, 0.0, -1.0], (count, 1)))
    z = np.full(count, -np.inf)
    np.maximum.at(z, ray_ids, hits[:, 2])
    # a ray through a gap of the mesh (none expected) falls back to the ground level
    return np.column_stack((xy, np.where(np.isfinite(z), z, 0.0)))


class LatticeTerrainGenerator(TerrainGenerator):
    """Builds one tile per lattice point of every terrain type; tile ``i`` sits at (row, col) = divmod(i, cols).

    Leftover grid cells are flat. The rows and columns of the cfg are set by :func:`lattice_terrain_generator`.
    Each tile also gets ``cfg.num_spawn_points`` spawn points on its surface (Lee et al. 2020: the robot starts
    at a random position), stored as the flat patches ``"spawn"`` of shape (rows, cols, num_spawn_points, 3).
    """

    cfg: LatticeTerrainGeneratorCfg

    def _generate_curriculum_terrains(self):
        flat = LatticeSubTerrainCfg(function=flat_terrain, lattice={}, size=self.cfg.size)
        tiles = lattice_tiles(self.cfg.sub_terrains)
        spawn = torch.zeros(self.cfg.num_rows, self.cfg.num_cols, self.cfg.num_spawn_points, 3, device=self.device)
        for i in range(self.cfg.num_rows * self.cfg.num_cols):
            row, col = divmod(i, self.cfg.num_cols)
            if i < len(tiles):
                name, idx = tiles[i]
                sub_cfg = self.cfg.sub_terrains[name]
                params = {k: v[j] for (k, v), j in zip(sub_cfg.lattice.items(), idx)}
            else:
                sub_cfg, params = flat, {}
            mesh, origin = sub_cfg.function(params, sub_cfg, self.np_rng)
            # in the tile frame, relative to the origin, as Isaac Lab stores flat patches
            points = spawn_points(mesh, sub_cfg.spawn_half_width, self.cfg.num_spawn_points, self.np_rng)
            spawn[row, col] = torch.tensor(points - origin, dtype=torch.float, device=self.device)
            self._add_sub_terrain(mesh, origin, row, col, sub_cfg)
        # the base class moves flat patches by the tile origins after generation
        self.flat_patches["spawn"] = spawn


@configclass
class LatticeTerrainGeneratorCfg(TerrainGeneratorCfg):
    class_type: type = LatticeTerrainGenerator
    curriculum: bool = True

    num_spawn_points: int = 32
    """Spawn points per tile (flat patches ``"spawn"``)."""


def lattice_terrain_generator(
    sub_terrains: dict[str, LatticeSubTerrainCfg], size: tuple[float, float] = (8.0, 8.0), **kwargs
) -> LatticeTerrainGeneratorCfg:
    """Generator cfg whose grid holds every lattice tile of ``sub_terrains``."""
    rows, cols = lattice_grid_shape(len(lattice_tiles(sub_terrains)))
    return LatticeTerrainGeneratorCfg(
        size=size, num_rows=rows, num_cols=cols, sub_terrains=sub_terrains, use_cache=False, **kwargs
    )
