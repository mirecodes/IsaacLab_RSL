# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""What each terrain type looks like by difficulty: one tile per difficulty, rendered from its height field.

For every type of ``forge.terrain.TERRAINS`` it writes ``<out>/<type>.jpg``: the top row shows the tile from above
(shaded relief, colored by height), the bottom row the height profile along the line drawn in the top row. It also
prints the height statistics of every tile as a Markdown table (relief, p95 slope, platform depth). The tiles come
straight from the templates (no simulation, no Kit), seed and tile column as the map's first column::

    isaaclab -p scripts/forge/terrain/render_levels.py \\
        --out source/isaaclab_tasks/isaaclab_tasks/forge/terrain/images/levels
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LightSource  # noqa: E402

from isaaclab.utils import clone  # noqa: E402

from isaaclab_tasks.forge.terrain import TERRAINS  # noqa: E402
from isaaclab_tasks.forge.terrain.world_cfg import TerrainWorldCfg  # noqa: E402

LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
PROFILE_Y = 4.0
"""Offset [m] of the profile line from the tile center (off the flat spawn platform)."""


def tile_heights(world: TerrainWorldCfg, name: str, difficulty: float, tile: int) -> np.ndarray:
    """Heights [m] of one tile, as the map's generator makes it (``mdp/generator.py``)."""
    cfg = clone(world.terrains[name])
    cfg.name, cfg.platform_width = name, world.platform_width
    cfg.size = (world.tile_size, world.tile_size)
    cfg.horizontal_scale, cfg.vertical_scale, cfg.slope_threshold = world.horizontal_scale, world.vertical_scale, None
    cfg.difficulty, cfg.seed, cfg.tile = difficulty, world.seed, tile
    cfg.function(difficulty, cfg)
    return cfg.heights


def stats(h: np.ndarray, hs: float) -> dict:
    gx, gy = np.gradient(h, hs)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    c = np.array(h.shape) // 2
    return {
        "relief": float(np.percentile(h, 99.5) - np.percentile(h, 0.5)),
        "slope95": float(np.percentile(slope, 95)),
        "platform": float(h[c[0], c[1]] - np.median(h)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Folder for the images.")
    parser.add_argument("--tile_size", type=float, default=None, help="Tile side [m]; default the map's (24 m).")
    parser.add_argument("--tile", type=int, default=2, help="Tile column (seeds the layout; rough_slope: 0-1 plain).")
    parser.add_argument("--types", nargs="*", default=list(TERRAINS))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    world = TerrainWorldCfg()
    if args.tile_size:
        world.tile_size = args.tile_size
    hs, half = world.horizontal_scale, world.tile_size / 2
    light = LightSource(azdeg=315, altdeg=40)
    rows = ["| Type | " + " | ".join(f"d = {d:g}" for d in LEVELS) + " |", "| --- |" + " --- |" * len(LEVELS)]
    for name in args.types:
        heights = [tile_heights(world, name, d, args.tile) for d in LEVELS]
        lo = min(float(h.min()) for h in heights)
        hi = max(max(float(h.max()) for h in heights), lo + 0.05)
        fig, axes = plt.subplots(2, len(LEVELS), figsize=(3.2 * len(LEVELS), 4.6), height_ratios=(3, 1.1))
        cells = []
        for ax, prof, d, h in zip(axes[0], axes[1], LEVELS, heights):
            # height field index (i, j) is (x, y); show x to the right, y up
            img = light.shade(
                h.T, cmap=plt.cm.terrain, vert_exag=1.0, dx=hs, dy=hs, vmin=lo, vmax=hi, blend_mode="soft"
            )
            ax.imshow(img, origin="lower", extent=(-half, half, -half, half))
            ax.axhline(PROFILE_Y, color="k", lw=0.6, ls="--")
            ax.set_title(f"d = {d:g}", fontsize=10)
            ax.set_xticks([-half, 0, half])
            ax.set_yticks([-half, 0, half])
            ax.tick_params(labelsize=7)
            j = int(round((PROFILE_Y + half) / hs))
            x = np.linspace(-half, half, h.shape[0])
            prof.plot(x, h[:, min(j, h.shape[1] - 1)], color="#1f4e8c", lw=0.8)
            prof.set_ylim(lo - 0.05, hi + 0.05)
            prof.set_xlim(-half, half)
            prof.tick_params(labelsize=7)
            prof.grid(alpha=0.3)
            s = stats(h, hs)
            cells.append(f"{s['relief']:.2f} m, {s['slope95']:.0f}°, {s['platform']:+.2f} m")
        axes[1][0].set_ylabel("height [m]", fontsize=8)
        fig.suptitle(f"{name}: {world.tile_size:g} m tile, seed {world.seed}, column {args.tile}", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"{name}.jpg"), dpi=80, pil_kwargs={"quality": 85})
        plt.close(fig)
        rows.append(f"| `{name}` | " + " | ".join(cells) + " |")
        print(f"wrote {name}.jpg", flush=True)
    print("\nrelief (0.5-99.5 % height range), p95 slope, platform height above the median ground:\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
