# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The ANYmal D lattice terrains (Miki et al. 2022 S4, ``forge/velocity/anymal_d_robust/mdp/terrains.py``) as height-field
templates: hills (Lee et al. 2020 "Hills"), rough discrete, large steps, boxes, grid steps and pyramid stairs.

The lattice task gives every type a lattice of independent parameters; here one difficulty moves all of a type's knobs
together from the lattice's easy end to a hard end. Heights and lengths are the ANYmal D values x :data:`A2_SCALE`, as
in the A2 lattice task (``forge/velocity/a2_velocity/lattice_env_cfg.py``); frequencies and box sides are kept. The
Perlin noise is the lattice task's own function. Boxes and grid steps, box meshes there, are rasterized onto the height
field (vertical walls between neighboring pixels).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from isaaclab.utils import configclass

from isaaclab_tasks.forge.velocity.anymal_d_robust.mdp.terrains import perlin

from .common import Grid, Range, TerrainTemplateCfg, finish, height_field_template, lerp, noise

A2_SCALE = (0.275 + 0.275) / (0.285 + 0.349)
"""A2 / ANYmal D leg length (thigh + calf), as ``forge/velocity/a2_velocity/base_env_cfg.py``."""

EDGE_MARGIN = 0.25
"""Flat margin [m] between the last stair and the edge band (the lattice's ``edge_margin``)."""

ROUGHNESS_UNIT = 0.2
"""Grid spacing [m] of the uniform roughness U(-r, r): the lattice's 0.2 m height-field grid of the hills."""

GENTLE = {"frequency": (0.4, 0.4), "hill_amplitude": (0.2 * A2_SCALE,) * 2, "roughness": (0.025 * A2_SCALE,) * 2}
"""Gently rolling hills at every difficulty, for the maps whose difficulty sets an event (slip, ice, sand, crusts) or an
incline (chosen here: near the lattice's easy end, about 0.25 m from top to bottom and 10 deg slopes on a 24 m tile)."""


def hills(grid: Grid, cfg: TerrainTemplateCfg, difficulty: float) -> np.ndarray:
    """Lee et al. 2020 "Hills" on the tile, ``A Perlin(f) + U(-r, r)``, faded out at the edge band and the platform.

    Knobs ``frequency`` [1/m], ``hill_amplitude`` and ``roughness`` [m]. ``U(-r, r)`` is drawn on the lattice's 0.2 m
    grid and interpolated linearly (as the lattice's height-field mesh does between its 0.2 m vertices).
    """
    if grid.X.shape[0] != grid.X.shape[1]:
        raise ValueError("Hills need square tiles (the lattice's Perlin grid is square).")
    h = lerp(cfg.hill_amplitude, difficulty) * perlin(grid.X.shape[0], grid.hs, lerp(cfg.frequency, difficulty), grid.rng)
    h += noise(grid, ROUGHNESS_UNIT, lerp(cfg.roughness, difficulty), 1)
    return grid.fade * h


##
# Templates.
##


@height_field_template
def hills_terrain(difficulty: float, cfg: HillsCfg) -> tuple[np.ndarray, np.ndarray]:
    """:func:`hills` on flat ground."""
    g = Grid(cfg, difficulty)
    return finish(g, hills(g, cfg, difficulty), cfg)


@configclass
class HillsCfg(TerrainTemplateCfg):
    """``rough_field``: the lattice's ``rough``. The hard end stops at (0.6 1/m, 0.9 m): the ANYmal D policy
    ``anymal_d_smooth_s0`` crossed a third of those tiles and almost none beyond (amplitude 1.4 or frequency 0.8)."""

    function: Callable = hills_terrain
    difficulty_range: Range | None = (0.0, 1.0)
    frequency: Range = (0.2, 0.6)
    hill_amplitude: Range = (0.2 * A2_SCALE, 0.9 * A2_SCALE)
    roughness: Range = (0.0, 0.05 * A2_SCALE)


@height_field_template
def rough_discrete_terrain(difficulty: float, cfg: RoughDiscreteCfg) -> tuple[np.ndarray, np.ndarray]:
    """Hills without roughness, rounded to multiples of ``step``: terraces of any number of levels."""
    g = Grid(cfg, difficulty)
    step = lerp(cfg.step, difficulty)
    return finish(g, np.round(hills(g, cfg, difficulty) / step) * step, cfg)


@configclass
class RoughDiscreteCfg(TerrainTemplateCfg):
    """``rough_discrete``: the lattice's ``rough_discrete`` (amplitude 0.3-1.0 m, frequency 0.5, step 0.02-0.2 m)."""

    function: Callable = rough_discrete_terrain
    difficulty_range: Range | None = (0.0, 1.0)
    frequency: Range = (0.5, 0.5)
    hill_amplitude: Range = (0.3 * A2_SCALE, 1.0 * A2_SCALE)
    step: Range = (0.02 * A2_SCALE, 0.2 * A2_SCALE)
    """Terrace height [m]."""


@height_field_template
def large_steps_terrain(difficulty: float, cfg: LargeStepsCfg) -> tuple[np.ndarray, np.ndarray]:
    """Two levels ``step_height`` apart: up where the Perlin noise is positive, away from the edge band and platform."""
    g = Grid(cfg, difficulty)
    up = perlin(g.X.shape[0], g.hs, lerp(cfg.frequency, difficulty), g.rng) > 0.0
    h = np.where(up & (g.fade > 0.999), lerp(cfg.step_height, difficulty), 0.0)
    return finish(g, h, cfg)


@configclass
class LargeStepsCfg(TerrainTemplateCfg):
    """``large_steps``: the lattice's ``large_steps`` (frequency 0.2-0.4, height 0-0.4 m)."""

    function: Callable = large_steps_terrain
    difficulty_range: Range | None = (0.0, 1.0)
    frequency: Range = (0.2, 0.4)
    step_height: Range = (0.0, 0.4 * A2_SCALE)


@height_field_template
def boxes_terrain(difficulty: float, cfg: BoxesCfg) -> tuple[np.ndarray, np.ndarray]:
    """Boxes of sides ``U(box_side)`` and height ``U(0.5, 1) x box_height`` at random positions and yaw on flat ground;
    each box keeps clear of the edge band and the platform."""
    g = Grid(cfg, difficulty)
    h = np.zeros_like(g.X)
    count = round(lerp(cfg.box_density, difficulty) * g.area(cfg))
    reach = np.hypot(cfg.box_side[1], cfg.box_side[1]) / 2
    boxes = []
    for x, y in g.sample_xy(count, cfg, margin=reach):
        sides = g.rng.uniform(*cfg.box_side, 2)
        top = lerp(cfg.box_height, difficulty) * g.rng.uniform(0.5, 1.0)
        yaw = g.rng.uniform(0.0, np.pi)
        win = g.window(x, y, reach)
        dx, dy = g.X[win] - x, g.Y[win] - y
        u = np.cos(yaw) * dx + np.sin(yaw) * dy
        v = -np.sin(yaw) * dx + np.cos(yaw) * dy
        inside = (np.abs(u) <= sides[0] / 2) & (np.abs(v) <= sides[1] / 2)
        h[win] = np.where(inside, np.maximum(h[win], top), h[win])
        boxes.append({"x": x, "y": y, "yaw": yaw, "size": sides.tolist(), "height": top})
    cfg.features = {"boxes": boxes}
    return finish(g, h, cfg)


@configclass
class BoxesCfg(TerrainTemplateCfg):
    """``boxes``: the lattice's ``boxes`` (10-40 boxes per 8 m tile, height up to 0.05-0.25 m, sides 0.4-1.5 m)."""

    function: Callable = boxes_terrain
    difficulty_range: Range | None = (0.0, 1.0)
    box_density: Range = (10 / 64, 40 / 64)
    """Boxes per m^2 of the feature region (the lattice's count per 8 x 8 m tile)."""
    box_height: Range = (0.05 * A2_SCALE, 0.25 * A2_SCALE)
    """Tallest box [m]; each box is U(0.5, 1) of it."""
    box_side: Range = (0.4, 1.5)
    """Side [m] of a box, uniform per side (not interpolated)."""


@height_field_template
def grid_steps_terrain(difficulty: float, cfg: GridStepsCfg) -> tuple[np.ndarray, np.ndarray]:
    """Square cells of side ``cell_width``, each ``U(0, step_height)`` high (Lee et al. 2020 "Steps"), cut off at the
    edge band and the platform."""
    g = Grid(cfg, difficulty)
    width = lerp(cfg.cell_width, difficulty)
    i = np.floor(g.X / width).astype(int)
    j = np.floor(g.Y / width).astype(int)
    i, j = i - i.min(), j - j.min()
    cells = g.rng.uniform(0.0, lerp(cfg.step_height, difficulty), (i.max() + 1, j.max() + 1))
    h = np.where((g.r > 0.0) & (g.p > 0.0), cells[i, j], 0.0)
    return finish(g, h, cfg)


@configclass
class GridStepsCfg(TerrainTemplateCfg):
    """``grid_steps``: the lattice's ``grid_steps`` (cell 0.7-0.2 m, height up to 0.05-0.4 m)."""

    function: Callable = grid_steps_terrain
    difficulty_range: Range | None = (0.0, 1.0)
    cell_width: Range = (0.7 * A2_SCALE, 0.2 * A2_SCALE)
    step_height: Range = (0.05 * A2_SCALE, 0.4 * A2_SCALE)


@height_field_template
def pyramid_stairs_terrain(difficulty: float, cfg: PyramidStairsCfg) -> tuple[np.ndarray, np.ndarray]:
    """The lattice's stairs: a square pyramid of steps around the platform, ``flight_length`` long (None: up to
    ``EDGE_MARGIN`` before the edge band, as the lattice's tile), flat ground beyond.

    Columns in ``down_tiles`` descend from the platform (platform on top), the others climb away from it (platform at
    the bottom); the outer ground is at z = 0 either way. With ``random_scale`` > 0 each step's height and depth are
    multiplied by ``N(1, random_scale)`` clipped to [0.4, 1.6] (Miki et al. 2022 S4 random stairs).
    """
    g = Grid(cfg, difficulty)
    height, depth = lerp(cfg.step_height, difficulty), lerp(cfg.step_depth, difficulty)
    flight = cfg.flight_length
    if flight is None:
        flight = g.half.min() - cfg.edge_width - cfg.platform_width / 2 - EDGE_MARGIN
    depths, heights = [], []
    while True:
        scale = np.clip(g.rng.normal(1.0, cfg.random_scale, 2), 0.4, 1.6) if cfg.random_scale > 0 else np.ones(2)
        if sum(depths) + depth * scale[0] > flight:
            break
        depths.append(depth * scale[0])
        heights.append(height * scale[1])
    edges = cfg.platform_width / 2 + np.concatenate([[0.0], np.cumsum(depths)])
    rise = np.concatenate([[0.0], np.cumsum(heights)])
    # level of each pixel: 0 on the platform, i on step i, len(depths) beyond the flight
    level = np.minimum(np.searchsorted(edges, np.maximum(np.abs(g.X), np.abs(g.Y)), side="right"), len(depths))
    down = cfg.tile in cfg.down_tiles
    h = rise[-1] - rise[level] if down else rise[level] - rise[-1]
    cfg.features = {"steps": len(depths), "step_height": height, "step_depth": depth, "down": down}
    return finish(g, h, cfg)


@configclass
class PyramidStairsCfg(TerrainTemplateCfg):
    """``stairs`` / ``random_stairs``: the lattice's standard and random stairs (height 0.01-0.22 m, depth 1.0-0.25 m).
    Its open and ledged stairs need space under a tread, which a height field cannot hold."""

    function: Callable = pyramid_stairs_terrain
    difficulty_range: Range | None = (0.0, 1.0)
    step_height: Range = (0.01 * A2_SCALE, 0.22 * A2_SCALE)
    step_depth: Range = (1.0 * A2_SCALE, 0.25 * A2_SCALE)
    flight_length: float | None = None
    """Length [m] of the flight from the platform; None runs it to ``EDGE_MARGIN`` before the edge band, as the
    lattice does on its 8 m tile (on a 24 m tile: 9.25 m, at d = 1 about 42 steps and 8 m from platform to ground,
    the user's choice). ``2.75 * A2_SCALE`` keeps the lattice's own pyramid (2.4 m) with flat ground around it."""
    down_tiles: list = []
    """Tile columns whose stairs descend from the platform; the others climb (the lattice's ``direction``). Empty: every
    tile is a pit with the platform at its bottom, so a robot cannot leave the stairs sideways (the user's choice)."""
    random_scale: float = 0.0
    """Standard deviation of the per-step factor on height and depth; 0 for standard stairs."""
