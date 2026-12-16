# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""USD spawner that disables a robot's rigid collisions.

The RFT soft-contact model supplies the feet's ground-reaction forces analytically as an
external wrench, so the RFT feet's rigid collisions with the terrain must be turned
off — otherwise the rigid solver would also push the feet out of the ground (and
the feet could never penetrate, which the RFT raycast needs to measure depth). The rest
of the robot keeps rigid contact (see :attr:`UsdFileWithDisabledCollisionsCfg.disabled_collision_body_patterns`).

:func:`spawn_usd_with_disabled_collisions` mirrors Isaac Lab's
:func:`~isaaclab.sim.spawners.from_files.from_files.spawn_from_usd` but disables
the ``UsdPhysics.CollisionAPI`` on the selected colliders under the spawned prim. Like the
stock spawner it is decorated with :func:`~isaaclab.sim.utils.clone`, so the
collisions are disabled on the *source* prim before it is cloned to every
environment — this is required for ``clone_in_fabric=True`` cloning to inherit the
change.

Disabling collisions only clears the ``physics:collisionEnabled`` flag; the
collider geometry prims remain in the stage so the articulation can still read
their shapes to build the RFT surface clouds.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from pxr import Usd

from isaaclab.sim import schemas
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.sim.utils import clone
from isaaclab.utils.configclass import configclass


@clone
def spawn_usd_with_disabled_collisions(
    prim_path: str,
    cfg: UsdFileWithDisabledCollisionsCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn a USD asset and disable collisions on all of its colliders.

    Extends :func:`~isaaclab.sim.spawners.from_files.from_files.spawn_from_usd`: the
    asset is referenced as usual, then ``collision_enabled=False`` is written to
    every prim under ``prim_path`` that carries a ``UsdPhysics.CollisionAPI``.

    Args:
        prim_path: The prim path or regex pattern to spawn the asset at.
        cfg: The spawn configuration instance.
        translation: Translation w.r.t. the parent prim [m]. Defaults to the USD value.
        orientation: Orientation ``(x, y, z, w)`` w.r.t. the parent prim. Defaults to the USD value.
        **kwargs: Additional keyword arguments, e.g. ``clone_in_fabric``.

    Returns:
        The prim of the spawned asset with its collisions disabled.

    Raises:
        FileNotFoundError: If the USD file does not exist at the given path.
    """
    # spawn the asset from the usd file (applies any cfg schema overrides, e.g. cfg.collision_props)
    prim = spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation)
    disabled = schemas.CollisionPropertiesCfg(collision_enabled=False)
    if cfg.disabled_collision_body_patterns is None:
        # disable collisions on every collider under the spawned prim. ``modify_collision_properties``
        # is decorated with ``apply_nested`` so it recurses into all child collider prims.
        schemas.modify_collision_properties(prim_path, disabled)
    else:
        # disable collisions only on the matched body links (e.g. the RFT feet), leaving the rest of
        # the robot with rigid contact. ``modify_collision_properties`` recurses (``apply_nested``)
        # from each matched link down to its collider, so we call it on the link prims, not the root.
        patterns = [re.compile(p) for p in cfg.disabled_collision_body_patterns]
        for descendant in Usd.PrimRange(prim):
            if any(p.fullmatch(descendant.GetName()) for p in patterns):
                schemas.modify_collision_properties(descendant.GetPath().pathString, disabled)
    return prim


@configclass
class UsdFileWithDisabledCollisionsCfg(UsdFileCfg):
    """:class:`~isaaclab.sim.spawners.from_files.from_files_cfg.UsdFileCfg` that disables collisions.

    Identical to :class:`UsdFileCfg` except the spawn function is
    :func:`spawn_usd_with_disabled_collisions`, which turns off the
    ``UsdPhysics.CollisionAPI`` on the spawned asset's colliders. Used by the
    RFT soft-contact articulation, where granular reaction forces replace rigid contact.
    """

    func: Callable | str = spawn_usd_with_disabled_collisions

    disabled_collision_body_patterns: list[str] | None = None
    """Body-name regexes whose colliders get disabled.

    Each pattern is :func:`re.fullmatch`-ed against prim names under the spawned asset; collisions are
    disabled on every matched link (and its colliders), leaving all other bodies with rigid contact.
    ``None`` (the default) disables collisions on *every* collider of the asset. The RFT soft-contact
    wrapper sets this to the ``rft_bodies`` patterns so only the feet lose rigid contact."""
