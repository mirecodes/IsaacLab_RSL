# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the soft-contact articulation."""

from __future__ import annotations

import dataclasses

from isaaclab.assets import ArticulationCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils.configclass import configclass

from .models import RFT3DModelCfg, SoftContactModelCfg
from .soft_contact_articulation import SoftContactArticulation
from .spawn import UsdFileWithDisabledCollisionsCfg


@configclass
class SoftContactArticulationCfg(ArticulationCfg):
    """Configuration for :class:`SoftContactArticulation`.

    Extends :class:`~isaaclab.assets.ArticulationCfg` with a pluggable soft-contact ground model
    (:attr:`contact_model`, see :mod:`.models`) and a per-env soft/rigid partition
    (:attr:`soft_env_fraction` / :attr:`soft_env_ids`). In the soft environments the rigid
    robot↔terrain contact pairs are filtered out of the Newton collision pipeline and the model's
    reaction forces are applied as an external body wrench instead; rigid environments keep
    unmodified rigid contact. The robot keeps all of its collision shapes everywhere, so it still
    collides with any non-terrain rigid collider (e.g. rock prims outside ``/World/ground``) in
    every environment. Use :func:`as_soft_contact_cfg` to wrap an existing
    :class:`~isaaclab.assets.ArticulationCfg`.
    """

    class_type: type = SoftContactArticulation

    contact_model: SoftContactModelCfg = RFT3DModelCfg()
    """The soft-contact ground-reaction model (see :mod:`.models`).

    Defaults to the 3D-RFT (Agarwal et al. 2023) granular model. Other options:
    :class:`~lunarleaper_isaaclab.assets.soft_contact.models.RFT2DModelCfg` (planar granular),
    :class:`~lunarleaper_isaaclab.assets.soft_contact.models.RFTPowderModelCfg` (cohesive powder),
    :class:`~lunarleaper_isaaclab.assets.soft_contact.models.GranularConeModelCfg` (jammed
    granular cone with plastic terrain deformation, Choi et al. 2023),
    :class:`~lunarleaper_isaaclab.assets.soft_contact.models.SpringDamperModelCfg` (single-point
    penalty contact), or :class:`~lunarleaper_isaaclab.assets.soft_contact.models.MixedModelCfg`
    to assign different models to different environments in one run."""

    soft_env_fraction: float = 1.0
    """Fraction of environments that use the soft-contact ground model, in ``[0, 1]``.

    The soft envs are selected as an evenly strided subset of the env indices, so they spread
    across the terrain grid. The remaining (rigid) envs keep unmodified rigid robot↔terrain
    contact and receive zero soft-contact wrench — enabling mixed rigid/soft training with a
    single policy. Ignored when :attr:`soft_env_ids` is set. The partition is static for the run
    (contact pairs are baked at physics-model build time)."""

    soft_env_ids: list[int] | None = None
    """Explicit environment indices that use the soft-contact model. ``None`` (default) selects
    via :attr:`soft_env_fraction`."""

    soft_env_filtered_bodies: list[str] | None = None
    """Body-name regexes whose rigid robot↔terrain contact is removed in the soft environments.

    ``None`` (default) filters **every** collision shape of the asset, so the terrain is entirely
    invisible to rigid contact there and the soft-contact model is the only ground reaction.
    Set this to scope the filtering — typically to the same bodies as :attr:`rft_bodies`, e.g.
    ``[".*_TL_arm"]`` — so that bodies without a soft-contact model (the base, a shell, ...) keep
    colliding rigidly with the terrain in soft envs instead of falling through it. Contact-sensor
    terms on those bodies then read normally in every environment.

    Keep the two lists consistent: a body in both this list and :attr:`rft_bodies` is carried by
    the soft model (the intended setup for the feet), a body in neither keeps rigid contact, but a
    body filtered here **without** an entry in :attr:`rft_bodies` feels no ground at all and falls
    through the terrain. Ignored in rigid environments (nothing is filtered there)."""

    terrain_prim_path: str = "/World/ground"
    """Prim path of the terrain the soft-contact model stands in for. Defaults to ``/World/ground``.

    This single path defines what counts as *soil*: the granular model ray-casts against the mesh
    under it (:meth:`~.SoftContactArticulation.initialize_ground_mesh`), and the robot↔terrain
    contact pairs removed in the soft environments are exactly those against collision shapes whose
    prim path starts with it.

    Every rigid collider **outside** this path therefore stays hard in every environment. Point it
    at a sub-prim to mix the two on one terrain: with the rocks of a rock field spawned as their own
    prim (see :class:`~lunarleaper_isaaclab.terrains.RigidSplitTerrainImporter`), setting this to
    ``/World/ground/terrain`` gives granular soil *and* rigid rocks, whereas the default
    ``/World/ground`` would make the rocks read as soil too."""

    rft_bodies: dict[str, float] = {".*_TL_arm": 0.01 * 0.01}
    """Map of body-name regex to the desired contact area per surface element [m^2].

    Each matched body's collision geometry — analytic prims (sphere, box, cylinder) or,
    for links without any, triangle-mesh colliders — is discretized into surface elements
    sized to roughly this area; geometry larger than the target is subdivided until each
    element is close to it, and a smaller value yields more elements (finer integration).
    The default targets the four delta-quadruped feet (the ``*_TL_arm`` links)."""

    rft_normal_filters: dict[str, dict[str, float]] | None = None
    """Optional per-body filters on element normals, keyed by body-name regex.

    Each value is a dict with any of ``x_min``/``x_max``/``y_min``/``y_max``/``z_min``/``z_max``
    giving inclusive thresholds on the (local) normal components; elements outside the
    range are dropped. ``None`` keeps all elements."""

    max_contact_force_ratio: float | None = 30.0
    """Cap on the soft-contact force magnitude per body, as a multiple of the robot's total weight.

    The ground-reaction wrench is applied *explicitly* (written straight into Newton's external
    wrench buffer), so it sits outside the implicit solve and obeys the explicit stability limit
    ``dt < 2 * sqrt(m / k)``. On stiff soil a body that penetrates too far in one step gets a
    restoring force large enough to launch it further next step — a runaway that ends in a
    non-finite state and kills the environment. Capping the applied force magnitude breaks that
    loop while leaving normal locomotion untouched: a foot carries roughly a quarter of the robot's
    weight in stance, so a cap tens of times the total weight only ever engages on a blow-up.

    The reference weight is ``total robot mass * |gravity|`` evaluated once at initialization.
    The cap scales the force and its moment together, and the reported
    :attr:`contact_forces` reflect the capped (actually applied) value. ``None`` disables it.
    Clamping is silent — checking whether it engaged would need a per-step device sync."""

    max_penetration_depth: float | None = 0.10
    """Cap on the penetration depth used in the force integral [m].

    The reaction force is proportional to depth, so a body that tunnels deep into the terrain
    (after a blow-up, or through a thin sub-terrain feature) generates a correspondingly enormous
    restoring impulse. Clamping the depth *for the force computation only* bounds that impulse;
    the depth bookkeeping (:attr:`current_depth`, :attr:`deepest_penetration_during_contact`) still
    reports the true measured value, so diagnostics and terminations are unaffected. ``None``
    disables the clamp."""

    uses_penetration_grid: bool = False
    """Whether to maintain a per-environment grid recording the deepest penetration at each cell."""

    penetration_grid_resolution: float = 0.02
    """Cell size of the penetration grid [m]."""

    penetration_grid_sidelength: float = 6.0
    """Side length of the (square) penetration grid [m]."""

    penetration_grid_expiry: int = 500
    """Number of simulation steps a penetration-grid cell value persists before resetting."""

    debug_mode: bool = False
    """Master switch for debug visualization; when ``False`` no debug drawing is done."""

    surface_normals_viz: bool = False
    """Draw the surface-element normals (requires :attr:`debug_mode`)."""

    surface_forces_viz: bool = True
    """Draw the per-element reaction forces (requires :attr:`debug_mode`)."""

    surface_velocities_viz: bool = False
    """Draw the per-element surface velocities (requires :attr:`debug_mode`)."""

    penetration_grid_viz: bool = False
    """Draw the penetration grid (requires :attr:`debug_mode` and :attr:`uses_penetration_grid`)."""

    deepest_penetration_viz: bool = False
    """Draw the deepest-penetration point per body (requires :attr:`debug_mode`)."""


def _to_disabled_collisions_spawn(spawn: UsdFileCfg) -> UsdFileWithDisabledCollisionsCfg:
    """Return a copy of ``spawn`` that disables collisions on the spawned asset.

    Args:
        spawn: A :class:`UsdFileCfg` (or subclass) spawn configuration.

    Returns:
        A :class:`UsdFileWithDisabledCollisionsCfg` carrying the same fields, with the
        collision-disabling spawn function substituted.
    """
    if isinstance(spawn, UsdFileWithDisabledCollisionsCfg):
        return spawn
    spawn_fields = {f.name: getattr(spawn, f.name) for f in dataclasses.fields(spawn)}
    # drop ``func`` so the new class keeps its own collision-disabling spawn function
    spawn_fields.pop("func", None)
    return UsdFileWithDisabledCollisionsCfg(**spawn_fields)


def as_soft_contact_cfg(
    base_cfg: ArticulationCfg, *, disable_collisions: bool = False, **overrides
) -> SoftContactArticulationCfg:
    """Wrap an existing :class:`ArticulationCfg` into a :class:`SoftContactArticulationCfg`.

    Copies every field of ``base_cfg`` (spawn, init state, actuators, ...), swaps in the
    :class:`SoftContactArticulation` class type and applies any field overrides.

    Args:
        base_cfg: The source articulation configuration to convert.
        disable_collisions: Legacy mode. If ``True`` and the spawn is a :class:`UsdFileCfg`,
            replace it with a :class:`UsdFileWithDisabledCollisionsCfg` that disables rigid
            contact on the ``rft_bodies`` — in **every** environment. The default (``False``)
            keeps all robot colliders; soft envs instead filter the robot↔terrain contact
            pairs per environment (see :attr:`SoftContactArticulationCfg.soft_env_fraction`).
        **overrides: Overrides for any :class:`SoftContactArticulationCfg` field — soft-contact
            fields (e.g. ``rft_bodies=...``, ``contact_model=...``, ``soft_env_fraction=...``) or
            inherited :class:`ArticulationCfg` fields (e.g. ``prim_path=...``).

    Returns:
        The equivalent :class:`SoftContactArticulationCfg`.
    """
    fields = {f.name: getattr(base_cfg, f.name) for f in dataclasses.fields(base_cfg)}
    fields["class_type"] = SoftContactArticulation
    fields.update(overrides)
    cfg = SoftContactArticulationCfg(**fields)
    if disable_collisions and isinstance(cfg.spawn, UsdFileCfg):
        cfg.spawn = _to_disabled_collisions_spawn(cfg.spawn)
        # disable rigid collisions only on the RFT bodies (the feet), so the rest of the robot keeps
        # rigid contact with the terrain; only the RFT feet need to penetrate for the depth raycast.
        cfg.spawn.disabled_collision_body_patterns = list(cfg.rft_bodies.keys())
    return cfg
