# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rough slope: a pit, an inverted square pyramid with the flat spawn platform at its bottom and walls of ``slope_deg``
rising to the outer ground on all four sides, plain or with gentle hills (the ANYmal D lattice's rough terrain near its
easy end, ``lattice.hills``) on top (climb and descent failures).

Every heading from the platform climbs, so a robot cannot walk along the contour and off the slope sideways (the
user's choice, 2026-11-30, as for the stairs; it was a one-direction incline along x before). The walls run from the
platform to the edge band and the outer ground is at z = 0, so tiles meet without a lift. With ``zone="slip"`` and a
fixed angle it is the ``slip_slope`` terrain (random foot slips).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from isaaclab.utils import configclass

from .common import Grid, Range, TerrainTemplateCfg, finish, height_field_template, lerp, smoothstep
from .lattice import GENTLE, hills


def pit(grid: Grid, cfg: RoughSlopeCfg, slope: float) -> np.ndarray:
    """Heights [m] of the pit: a profile ``b(c)`` of the Chebyshev distance ``c`` from the tile center, gradient
    ``slope`` (rise over run) between the platform and the edge band, blended in and out over ``blend_width``, 0 at the
    edge band and ``-depth`` on the platform."""
    r = np.arange(0.0, grid.half.max() + grid.hs, grid.hs)
    end = grid.half.min() - cfg.edge_width
    s = slope * smoothstep((r - cfg.platform_width / 2) / cfg.blend_width) * smoothstep((end - r) / cfg.blend_width)
    b = np.concatenate([[0.0], np.cumsum((s[1:] + s[:-1]) / 2 * grid.hs)])
    return np.interp(np.maximum(np.abs(grid.X), np.abs(grid.Y)), r, b - b[-1])


def is_smooth(cfg: RoughSlopeCfg) -> bool:
    return cfg.tile in cfg.smooth_tiles


@height_field_template
def slope_terrain(difficulty: float, cfg: RoughSlopeCfg) -> tuple[np.ndarray, np.ndarray]:
    """Pit with walls of ``slope_deg``, plus the hills on the tiles not in ``smooth_tiles``."""
    g = Grid(cfg, difficulty)
    slope_deg = lerp(cfg.slope_deg, difficulty)
    base = pit(g, cfg, np.tan(np.radians(slope_deg)))
    h = base if is_smooth(cfg) else base + hills(g, cfg, difficulty)
    cfg.features = {"slope_deg": slope_deg, "smooth": is_smooth(cfg), "depth": float(-base.min())}
    return finish(g, h, cfg)


@configclass
class RoughSlopeCfg(TerrainTemplateCfg):
    function: Callable = slope_terrain
    difficulty_range: Range | None = (0.0, 1.0)
    """The rows span the full ``slope_deg`` range: 0 deg at the first row, 45 deg at the last."""
    slope_deg: Range = (0.0, 45.0)
    """Wall angle [deg]."""
    smooth_tiles: list = [0, 1]
    """Tile columns with plain walls; the other columns carry the gentle hills below."""
    frequency: Range = GENTLE["frequency"]
    hill_amplitude: Range = GENTLE["hill_amplitude"]
    roughness: Range = GENTLE["roughness"]
