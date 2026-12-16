# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Every knob of a terrain map, in one place: which template, the grid, spawning, commands, and runtime physics.

* A map holds one terrain type: ``num_levels`` difficulty rows x ``tiles_per_level`` tiles of that type.
* Template knobs are ``(min, max)`` pairs interpolated by the tile difficulty (see ``templates/common.py``).
* Terrain types (geometry, difficulty sets the shape) come from the ANYmal D lattice terrains (``templates/lattice.py``);
  event types put gentle hills under one runtime event (slip, ice, sand, crusts), the difficulty setting the event.
  Legacy types (the Harsh World's pits, stubs, stairs and gravel) still build but are not in the catalog.
* ``REPORT.md`` lists every value and why.
"""

from __future__ import annotations

import numpy as np

from isaaclab.utils import configclass

from .mdp.generator import TerrainGridGeneratorCfg
from .templates.common import TerrainTemplateCfg
from .templates.gravel_field import GravelFieldCfg, stone_shape
from .templates.lattice import (
    GENTLE,
    BoxesCfg,
    GridStepsCfg,
    HillsCfg,
    LargeStepsCfg,
    PyramidStairsCfg,
    RoughDiscreteCfg,
)
from .templates.pit_field import PitFieldCfg
from .templates.sand import SandFieldCfg
from .templates.slope import RoughSlopeCfg
from .templates.stairs import RoughStairsCfg
from .templates.stub_field import StubFieldCfg

A2_FOOT_RADIUS = 0.032
"""A2 foot collider: a sphere of 0.032 m (``a2.urdf``)."""

A2_NOMINAL_FOOT_LOAD = 40.07 * 9.81 / 4
"""Static load [N] per foot of A2 (40.07 kg) standing on four feet."""


def default_terrains() -> dict:
    """The terrain catalog: name -> template cfg. Keep the keys equal to ``TERRAINS`` in ``__init__.py``."""
    return {
        # -- terrain: the difficulty sets the shape (ANYmal D lattice terrains, x A2_SCALE)
        # harsh ground: Perlin hills plus roughness (the lattice's rough)
        "rough_field": HillsCfg(),
        # steps: random boxes, square cells of random height, terraces, two-level steps
        "boxes": BoxesCfg(),
        "grid_steps": GridStepsCfg(),
        "rough_discrete": RoughDiscreteCfg(),
        "large_steps": LargeStepsCfg(),
        # stairs: a pit of steps climbing away from the platform on all sides; random: per-step N(1, 0.2) factors
        "stairs": PyramidStairsCfg(),
        "random_stairs": PyramidStairsCfg(random_scale=0.2),
        # climb / descent on a 0-45 deg incline (rows), plain or with gentle hills (tiles)
        "rough_slope": RoughSlopeCfg(),
        # slippery: a checkerboard of icy cells on gentle hills; the difficulty sets only the ice's friction
        # (``SlipCfg.ice_field_mu``)
        "ice_field": HillsCfg(zone="ice", **GENTLE),
        # -- events on gentle ground: the difficulty sets the event
        # random foot slips (one stance each)
        "slip_field": HillsCfg(zone="slip", **GENTLE),
        # random foot slips on a fixed 15 deg incline (chosen here) with gentle hills
        "slip_slope": RoughSlopeCfg(zone="slip", difficulty_range=None, slope_deg=(15.0, 15.0)),
        # sinking, lift-off failure, whole-body sinkage
        "sand_field": SandFieldCfg(),
        # support lost right after touchdown (sand with collapsing crust patches)
        "crust_collapse": SandFieldCfg(crust_prob=0.4),
        # the whole ground is granular soil (3D-RFT, ``SoilCfg``) on gentle hills; the difficulty sets the softness
        "sand_dunes": HillsCfg(difficulty_range=(0.0, 1.0), **GENTLE),
    }


def legacy_terrains() -> dict:
    """Harsh World types kept buildable (``IsaacContrib-Terrain-<Type>-...`` and the surveillance tasks) but out of
    the catalog. Keep the keys equal to ``LEGACY_TERRAINS`` in ``__init__.py``."""
    return {
        # foot traps, trips
        "pit_field": PitFieldCfg(),
        # toe stubbing on bumps below the scanner resolution
        "stub_field": StubFieldCfg(),
        # missed steps, edge catches on 0-45 deg stairs, clean or uneven
        "rough_stairs": RoughStairsCfg(),
        # support tilting under the foot (loose, mostly flat stones), kicked stones
        "gravel_field": GravelFieldCfg(),
    }


@configclass
class SlipCfg:
    """Foot friction on ``slip`` terrain: drawn at every touchdown, low with ``slip_prob``, so a slip is a rare random
    event that lasts one stance and the next touchdown restores the friction."""

    mu_nominal: float = 0.8
    """Foot friction off slip terrain and after leaving it: A2's material value in the base task."""
    mu_slip_easy: tuple[float, float] = (0.05, 0.35)
    """Low-friction range at difficulty 0."""
    mu_slip_hard: tuple[float, float] = (0.03, 0.25)
    """Low-friction range at difficulty 1 (bounds interpolated in between)."""
    slip_prob: float = 0.25
    """Probability that a touchdown (or a foot entering the map) gets a low-friction sample: about two slips per robot
    and second at 2 touchdowns per foot and second. The user's request (2026-11-09); before, 0.02 (2026-10-26: v2
    gave no falls on the slip terrains with it) and 0.75 once per foot and episode (spec 0.5)."""
    resample_on_touchdown: bool = True
    """Re-draw at every touchdown; False draws once per entry (in practice once per foot and episode)."""
    observe_slip: bool = False
    """Whether the policy's privileged friction input reports the applied friction (True) or the nominal one."""
    ice_frac: float = 0.0
    """Share of the ``ice_cell`` squares of the map that are icy patches: a touchdown on one gets that cell's
    friction ``U(ice_mu)``, so every foot that steps on the patch slips, not one at random. 0: no ice. Above 0 the
    slip physics also runs off ``slip`` terrain (with its ``slip_prob`` draws too)."""
    ice_cell: float = 2.0
    """Side [m] of the ice cells, a square grid from the map corner."""
    ice_mu: tuple[float, float] = (0.05, 0.15)
    """Friction of an ice cell, uniform per cell."""
    ice_field_mu: tuple[float, float] = (0.30, 0.05)
    """Friction of ``ice_field``'s checkerboard cells at difficulty 0 and 1, the same for every icy cell of a tile
    (chosen here, around ``ice_mu``, not tuned): 0.20 / 0.1625 / 0.125 / 0.0875 / 0.05 on the default rows."""
    ground_mu: float = 0.02
    """Friction of the terrain itself. MuJoCo-Warp uses ``max(mu_foot, mu_ground)``, so it must stay below the
    slip range for the foot value to decide the contact friction."""


@configclass
class SandCfg:
    """Sand patches: compliant slabs plus velocity-dependent drag on feet inside the sand."""

    c_drag: tuple[float, float] = (20.0, 80.0)
    """Horizontal drag [N s/m], interpolated by difficulty: ``F_xy = -c_drag * v_xy``."""
    c_suction: tuple[float, float] = (30.0, 150.0)
    """Lift-off suction [N s/m]: ``F_z = -c_suction * max(v_z, 0)``."""
    force_limit: float = 60.0
    """Cap [N] on the drag force of one foot: the force is applied for a whole 20 ms policy step, and an
    uncapped 80 N s/m on a ~1 kg leg would overshoot the velocity it damps."""
    foot_radius: float = A2_FOOT_RADIUS
    damping_ratio: float = 0.1
    """Slab contact damping as a fraction of its stiffness, ``kd = damping_ratio * ke`` [N s/m]."""
    friction: float = 0.6
    """Foot-slab friction (the slab's value; it has contact priority over the foot)."""


@configclass
class CollapseCfg:
    """Crust patches of ``crust_collapse``: stiff until loaded, then they give way and recover later."""

    enabled: bool = True
    crust_stiffness: float = 3.0e4
    """Stiffness [N/m] of an intact crust (about 3 mm sinkage under one foot)."""
    collapse_force: tuple[float, float] = (1.5 * A2_NOMINAL_FOOT_LOAD, 3.0 * A2_NOMINAL_FOOT_LOAD)
    """Load [N] on one patch (summed over one robot's feet) that collapses it, interpolated by difficulty."""
    collapse_mode: str = "soften"
    """``"soften"``: stiffness / 10. ``"disable"``: stiffness x 1e-4, the foot drops to the hardpan."""
    recover_time: float = 30.0
    """Seconds until a collapsed patch is restored."""


@configclass
class SoilCfg:
    """Granular ground of the soil terrains: the whole terrain is sand under 3D resistive force theory (3D-RFT,
    Agarwal et al., PNAS 2023), ported from LunarLeaper (``soft_contact/``, ``REPORT.md``).

    The feet and calves lose their rigid terrain contact; each surface element of their colliders buried at depth
    ``z`` gets the stress ``xi * alpha(n, v) * z`` (``alpha`` from the paper's fit, ``xi`` the soil's scaling), plus
    LunarLeaper's static branch (a loaded foot rests instead of creeping) and slope weakening. The other bodies keep
    their rigid contact with the surface.
    """

    terrains: tuple[str, ...] = ("sand_dunes",)
    """Terrain types whose whole ground is soil."""
    xi: tuple[float, float] = (5.0e6, 5.15e5)
    """Soil scaling [Pa/m] at difficulty 0 and 1, interpolated log-linearly per foot from the tile under it: from
    firm (LunarLeaper's curriculum start) to the sand LunarLeaper identified with a fall cone (5.15e5)."""
    bodies: dict[str, float] = {".*_calf": 1.0e-4}
    """Bodies whose colliders take the soil force -> area [m^2] of one surface element (LunarLeaper's 1 cm^2). The
    calf link's colliders include the foot sphere (the foot prim is nested in the calf and welded to it), so the calf
    gets the force of foot and shank together; RFT on the foot as well would count the sphere twice. The shank is
    included because a foot sinks deeper than its 0.032 m radius in loose sand."""
    filtered: tuple[str, ...] = (".*_calf", ".*_foot")
    """Bodies that lose their rigid contact with the terrain."""


@configclass
class RockCfg:
    """The loose stones of ``gravel_field``: every stone is a dynamic body, and the stones follow their robot.

    MuJoCo-Warp simulates every robot in its own world, so a stone cannot be shared: each robot gets its own
    ``dynamic_rocks`` stones, and the cost grows with stones per robot, not with the field's size. So instead of
    strewing a whole tile, every ``recycle_interval`` the stones left farther than ``recycle_radius`` behind their
    robot are moved to free spots ahead of it (``ahead``, within ``sector`` of its walking direction), where the robot
    walks into them. The robust policy's foot scanners see only the global terrain, so a moved stone never pops
    into its view.
    """

    dynamic_rocks: int = 8
    """Stones per robot. Measured on ``gravel_field`` with 100 robots (RTX 4090): real-time factor 3.44 without
    stones, 0.91 with 8, 0.76 with 12, 0.57 with 16. A stone collides with every height-field cell under it, so
    large flat stones cost far more than the earlier small rocks."""
    size: tuple[float, float] = (0.10, 0.45)
    """Length [m] of the stones: log-uniform and stratified, so the stones of a robot always run from kickable ones
    to slabs it can stand on. Shapes (mostly flat) come from the ``gravel_field`` template's knobs."""
    density: tuple[float, float] = (2000.0, 3000.0)
    """Density [kg/m^3], uniform per stone."""
    friction: tuple[float, float] = (0.8, 1.0)
    """Stone friction, uniform per stone (it decides the stone-ground contact). High, so a stone stepped on near its
    edge tilts and rocks on its support rather than sliding away."""
    torsional_friction: float = 0.05
    rolling_friction: float = 0.04
    """MuJoCo torsional [m] and rolling [m] friction of the stones (``condim`` 6). Without sleeping, flat stones
    resting on three bumps otherwise keep rocking at 1-3 cm/s (0.02 / 0.005: 88 % of stone-steps at rest; 0.03 /
    0.02: 95 %). Under a foot the rolling resistance stays small: 0.04 m x 150 N = 6 N m against about 20 N m from a
    foot near the edge."""
    recycle_interval: float = 1.0
    """Seconds between moves of the stones left behind."""
    recycle_radius: float = 3.0
    """Stones farther than this [m] from their robot's base (horizontally) are moved ahead."""
    ahead: tuple[float, float] = (1.2, 3.0)
    """Distance [m] from the base at which moved stones are placed (beyond the foot scanners' 0.5 m)."""
    sector: float = 1.0
    """Half angle [rad] around the walking direction (the heading when the robot stands) for moved stones."""
    candidates: int = 8
    """Random spots tried per moved stone; the one with the most clearance to the robot's other stones wins."""


@configclass
class TerrainWorldCfg:
    """One terrain map: ``num_levels`` difficulty rows x ``tiles_per_level`` tiles of the terrain type ``terrain``."""

    terrain: str = "rough_field"
    """Terrain type: a key of :attr:`terrains`."""
    terrains: dict = {**default_terrains(), **legacy_terrains()}
    """Name -> template cfg, the catalog and the legacy types (edit a template's knobs here)."""

    seed: int = 42
    """Seed of the terrain, spawns, and commands. ``collect.py --seed`` overrides it."""
    tile_size: float = 24.0
    """Side [m] of one square tile."""
    num_levels: int = 5
    """Difficulty rows (0.4, 0.55, 0.7, 0.85, 1.0 with the default range)."""
    tiles_per_level: int = 5
    """Tiles per difficulty row; each has its own random layout."""
    difficulty_range: tuple[float, float] = (0.4, 1.0)
    """Difficulty of the first and the last row (a template's own ``difficulty_range`` takes precedence)."""
    horizontal_scale: float = 0.03
    vertical_scale: float = 0.005
    border_width: float = 5.0
    """Flat border [m] around the grid."""
    platform_width: float = 3.0
    """Side [m] of the flat spawn square (spec 2.0: robots standing on it touched the stairs and slopes starting at
    its edge within their first second)."""
    spawn_radius: float = 0.8
    """Spawn offset [m] from the tile center (a square of half side ``spawn_radius / sqrt(2)``), yaw uniform."""
    spawn_height: float = 0.45
    """Base height [m] above the platform at spawn."""
    robots_per_tile: int = 4
    """Robots per tile; ``num_envs = num_levels x tiles_per_level x robots_per_tile`` (100 by default)."""
    episode_length_s: float = 60.0
    command_resampling_s: tuple[float, float] = (5.0, 10.0)
    lin_vel_x: tuple[float, float] = (-0.5, 1.5)
    lin_vel_y: tuple[float, float] = (-0.5, 0.5)
    ang_vel_z: tuple[float, float] = (-1.0, 1.0)
    meta_path: str = "logs/terrain/{terrain}_seed{seed}.yaml"
    """Where the importer writes the map description (``{terrain}``, ``{seed}`` filled in); empty to skip."""

    slip: SlipCfg = SlipCfg()
    sand: SandCfg = SandCfg()
    collapse: CollapseCfg = CollapseCfg()
    rocks: RockCfg = RockCfg()
    soil: SoilCfg = SoilCfg()

    @property
    def is_soil(self) -> bool:
        return self.terrain in self.soil.terrains

    @property
    def template(self) -> TerrainTemplateCfg:
        """The selected template's cfg with the world's values filled in."""
        cfg = self.terrains[self.terrain]
        cfg.name = self.terrain
        cfg.platform_width = self.platform_width
        return cfg

    @property
    def num_envs(self) -> int:
        return self.num_levels * self.tiles_per_level * self.robots_per_tile

    @property
    def has_dynamic_rocks(self) -> bool:
        return isinstance(self.terrains[self.terrain], GravelFieldCfg) and self.rocks.dynamic_rocks > 0

    def terrain_generator(self) -> TerrainGridGeneratorCfg:
        """The generator: one row per difficulty, ``tiles_per_level`` columns of the selected template."""
        template = self.template
        return TerrainGridGeneratorCfg(
            seed=self.seed,
            size=(self.tile_size, self.tile_size),
            border_width=self.border_width,
            num_rows=self.num_levels,
            num_cols=self.tiles_per_level,
            horizontal_scale=self.horizontal_scale,
            vertical_scale=self.vertical_scale,
            # no vertical correction: the mesh vertices stay on the height-field grid, so the heightfield collider
            # equals the template, and a 45 deg incline is not turned into one-pixel steps
            slope_threshold=None,
            difficulty_range=template.difficulty_range or self.difficulty_range,
            use_cache=False,
            sub_terrains={self.terrain: template},
        )

    def dynamic_rock_specs(self) -> list[dict]:
        """Shape and material of each stone, shared by all environments."""
        rng = np.random.default_rng([self.seed, 9])
        template = self.terrains[self.terrain] if self.has_dynamic_rocks else GravelFieldCfg()
        lo, hi, k = self.rocks.size[0], self.rocks.size[1], self.rocks.dynamic_rocks
        specs = []
        for i in range(k):
            size = float(lo * (hi / lo) ** ((i + rng.uniform()) / k))
            specs.append({
                "template": i % template.template_count,
                "size": size,
                "axis_ratio": stone_shape(rng, template, size),
                "density": float(rng.uniform(*self.rocks.density)),
                "friction": float(rng.uniform(*self.rocks.friction)),
            })  # fmt: skip
        return specs
