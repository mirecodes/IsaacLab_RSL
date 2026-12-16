# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton-backed articulation with a granular soft-contact ground model and per-env soft/rigid mixing.

:class:`SoftContactArticulation` extends the Newton :class:`~isaaclab.assets.Articulation` with a
pluggable soft-contact ground-reaction model (see :mod:`.models`; default is the 3D Resistive
Force Theory model of Agarwal et al. 2023). Environments are partitioned into **soft** and
**rigid** subsets (static for the run, via :attr:`SoftContactArticulationCfg.soft_env_fraction`
/ :attr:`~SoftContactArticulationCfg.soft_env_ids`):

* In **soft** environments, the rigid robot↔terrain contact pairs are filtered out of Newton's
  collision pipeline at model-build time, and the soft-contact model supplies the entire ground
  reaction as an external wrench on the configured bodies (:attr:`SoftContactArticulationCfg.rft_bodies`).
* In **rigid** environments, nothing changes: the robot collides rigidly with the terrain and the
  soft-contact wrench is masked to zero.

The robot keeps **all** of its collision shapes in every environment — only the pair
(robot shape, terrain shape under :attr:`SoftContactArticulationCfg.terrain_prim_path`) is
filtered in soft envs, and :attr:`SoftContactArticulationCfg.soft_env_filtered_bodies` can narrow
that to the soft-contact bodies alone, so bodies without a soft model (e.g. the base) still
collide rigidly with the terrain there.

That one config path defines what counts as soil: it is both what gets filtered and what
:meth:`initialize_ground_mesh` ray-casts against. Any rigid collider **outside** it therefore
collides with the robot in every environment and stays invisible to the soft-soil raycast. This is
how rigid rocks on granular ground are built — spawn the rocks as their own prim with
:class:`~lunarleaper_isaaclab.terrains.RigidSplitTerrainImporter` and point
:attr:`~SoftContactArticulationCfg.terrain_prim_path` at the soil prim (``/World/ground/terrain``).
Note the converse: mesh boulders baked *into* the terrain mesh (e.g. the boulderfield sub-terrain)
read as *soil* to the soft-contact model.

Each step the active model computes per-body world-frame wrenches, which are written directly
into Newton's external-wrench buffer (``body_f``), bypassing the wrench composer — see
:meth:`SoftContactArticulation.write_data_to_sim`.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp
from isaaclab_newton.assets import Articulation
from isaaclab_newton.physics import NewtonBuilderCfg
from newton import GeoType, ShapeFlags

from pxr import UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.physics import PhysicsEvent
from isaaclab.sim import SimulationContext
from isaaclab.terrains.trimesh.utils import make_plane
from isaaclab.utils.warp import convert_to_warp_mesh

from .models import RFT3DModelCfg, SoftContactModel, SpringDamperModelCfg
from .utils import expand_surfaces_to_envsize, filter_surfaces, surface_from_prim

if TYPE_CHECKING:
    from .soft_contact_articulation_cfg import SoftContactArticulationCfg


class SoftContactArticulation(Articulation):
    """Articulation that applies soft-contact granular ground-reaction forces as an external wrench."""

    cfg: SoftContactArticulationCfg

    # Guards the soft-contact buffers: the Newton base ``_initialize_impl`` calls ``update()`` before
    # our ``_create_buffers_rft()`` has run, so bookkeeping must be skipped until this is True.
    _rft_initialized: bool = False

    # -- soft-contact bookkeeping (allocated in :meth:`_create_buffers_rft`) --
    ground_mesh: wp.Mesh
    rft_body_info: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    """Map of body index to its per-env surface cloud ``(positions, normals, areas)``."""
    rft_body_idxs: list[int]
    num_rft_bodies: int

    contact_model: SoftContactModel
    """The active soft-contact ground-reaction model (see :mod:`.models`)."""

    _max_contact_force: float | None = None
    """Per-body cap on the applied soft-contact force [N]; ``None`` when uncapped."""

    soft_env_mask: torch.Tensor
    """Which environments use the soft-contact ground model; shape ``[num_envs]``, bool.

    ``True`` = soft env (robot↔terrain rigid contact filtered out, model wrench applied);
    ``False`` = rigid env (unmodified rigid contact, zero model wrench)."""

    soil_scaling_factor: torch.Tensor
    """Per-(env, body) granular stress scaling [Pa/m]; shape ``[num_envs, num_bodies]``."""
    rho: torch.Tensor
    """Per-(env, body) granular bulk density [kg/m^3]; shape ``[num_envs, num_bodies]``."""
    lateral_anchor: torch.Tensor
    """Per-(env, body) lateral elastic range of the RFT soil [m]; shape ``[num_envs, num_bodies]``.

    Zero keeps the velocity-direction drag; seeded from
    :attr:`~lunarleaper_isaaclab.assets.soft_contact.RFT3DModelCfg.lateral_anchor_init`."""
    spring_stiffness: torch.Tensor
    """Per-(env, body) spring stiffness [N/m] for the spring-damper model; shape ``[num_envs, num_bodies]``."""
    spring_damping: torch.Tensor
    """Per-(env, body) damping coefficient [N·s/m] for the spring-damper model; shape ``[num_envs, num_bodies]``."""

    contact_forces: torch.Tensor
    """Per-(env, body) soft-contact reaction force in world frame [N]; shape ``[num_envs, num_bodies, 3]``.

    Bodies without soft contact — and every body in rigid envs — report zero, so this doubles as a
    soft-contact-state signal."""
    air_time: torch.Tensor
    """Time each body has spent out of soft contact [s]; shape ``[num_envs, num_bodies]``."""
    ground_time: torch.Tensor
    """Time each body has spent in soft contact [s]; shape ``[num_envs, num_bodies]``.

    Only accumulates in soft envs (the masked wrench is zero elsewhere)."""
    last_contact_state: torch.Tensor
    """Whether each body was in soft contact last step; shape ``[num_envs, num_bodies]``."""
    current_depth: torch.Tensor
    """Current maximum penetration depth per body [m]; shape ``[num_envs, num_bodies]``."""
    deepest_penetration_during_contact: torch.Tensor
    """Deepest point reached during the current contact, ``(x, y, z, depth)``; shape ``[num_envs, num_bodies, 4]``."""

    penetration_depth: torch.Tensor | None
    """Optional penetration grid: deepest z per cell; shape ``[num_envs, side, side]`` or ``None``."""
    penetration_expiry: torch.Tensor | None
    """Optional penetration grid: steps remaining per cell; shape ``[num_envs, side, side]`` or ``None``."""
    env_origins: torch.Tensor
    """Per-env origin used to place the penetration grid; shape ``[num_envs, 3]``."""

    def __init__(self, cfg: SoftContactArticulationCfg):
        """Initialize the soft-contact articulation.

        Args:
            cfg: The soft-contact articulation configuration.

        Raises:
            ValueError: If :attr:`~SoftContactArticulationCfg.contact_model` selects no valid model.
        """
        if cfg.contact_model is None or cfg.contact_model.class_type is None:
            raise ValueError("SoftContactArticulationCfg.contact_model must be a model cfg with a valid class_type.")
        self._contact_model_cfg = cfg.contact_model
        super().__init__(cfg)

    def _register_callbacks(self) -> None:
        super()._register_callbacks()
        # Disable rigid robot<->terrain contact in the soft envs on the fully replicated builder,
        # before ``finalize()`` bakes the candidate contact pairs (broad_phase="explicit" freezes them).
        if self.cfg.soft_env_ids or self.cfg.soft_env_fraction > 0.0:
            self._soft_filter_handle = self._backend_manager.register_callback(
                # forge port: this Isaac Lab keeps the builder as a backend object, not on the manager
                lambda _event: self._filter_ground_contacts_hook(
                    SimulationContext.instance().get_or_create_backend(
                        NewtonBuilderCfg(physics_cfg=SimulationContext.instance().cfg.physics)
                    )
                ),
                PhysicsEvent.MODEL_INIT,
                name=f"soft_contact_ground_filter_{self.cfg.prim_path}",
                wrap_weak_ref=False,
            )

    # -- per-env soft/rigid partition ----------------------------------------------------------

    def _resolve_soft_env_ids(self, num_envs: int) -> list[int]:
        """Resolve which environments are soft.

        Args:
            num_envs: The total number of environments.

        Returns:
            Sorted soft environment indices. :attr:`~SoftContactArticulationCfg.soft_env_ids`
            wins over :attr:`~SoftContactArticulationCfg.soft_env_fraction`; the fraction selects
            an evenly strided subset so soft envs spread across the terrain grid.
        """
        if self.cfg.soft_env_ids is not None:
            ids = sorted(set(self.cfg.soft_env_ids))
            if ids and (ids[0] < 0 or ids[-1] >= num_envs):
                raise ValueError(f"soft_env_ids out of range [0, {num_envs}): {ids}")
            return ids
        fraction = self.cfg.soft_env_fraction
        if fraction < 0.0 or fraction > 1.0:
            raise ValueError(f"soft_env_fraction must be in [0, 1], got {fraction}.")
        # Bresenham-style spread: floor((i+1)*f) increments exactly round(num_envs*f) times, evenly.
        return [i for i in range(num_envs) if math.floor((i + 1) * fraction) - math.floor(i * fraction) == 1]

    def _shape_body_name(self, builder, shape_idx: int) -> str:
        """Return the name of the rigid body a builder shape belongs to.

        Args:
            builder: The Newton :class:`~newton.ModelBuilder` being populated.
            shape_idx: Index of the shape in the builder's shape arrays.

        Returns:
            The body's name (the last segment of its label, e.g. ``"LF_TL_arm"``), or an empty
            string if the shape has no body (a static/world shape).
        """
        body_idx = builder.shape_body[shape_idx]
        if body_idx is None or body_idx < 0 or body_idx >= len(builder.body_label):
            # fall back to the shape prim's parent segment, e.g. ".../LF_TL_arm/col" -> "LF_TL_arm"
            parts = str(builder.shape_label[shape_idx]).split("/")
            return parts[-2] if len(parts) >= 2 else ""
        return str(builder.body_label[body_idx]).rsplit("/", 1)[-1]

    def _filter_ground_contacts_hook(self, builder):
        """Post-replicate builder hook: filter robot↔terrain contact pairs in the soft envs.

        Runs once on the fully populated Newton :class:`~newton.ModelBuilder` (all env worlds
        added, ``finalize()`` not yet called). The terrain is the global shape(s) under
        ``/World/ground`` (``shape_world == -1``); robot shapes are the collision-enabled shapes
        of this asset's prim in each soft world, restricted to the bodies matched by
        :attr:`~SoftContactArticulationCfg.soft_env_filtered_bodies` when it is set. Filter pairs
        are scoped to exactly these pairs, so robot self-collision and robot↔any-other-collider
        are untouched.

        """
        num_worlds = builder.world_count
        soft_worlds = set(self._resolve_soft_env_ids(num_worlds))
        if not soft_worlds:
            return
        collide = int(ShapeFlags.COLLIDE_SHAPES)
        # asset prim name, e.g. "{ENV_REGEX_NS}/Robot" -> "/Robot/"
        asset_token = f"/{self.cfg.prim_path.rsplit('/', 1)[-1]}/"

        terrain_path = self.cfg.terrain_prim_path
        # a terrain converted to a Newton heightfield (``newton_manager._inject_terrain_heightfields``) is added
        # without a label, so global heightfields count as terrain whatever their label
        terrain_shapes = [
            i
            for i in range(len(builder.shape_world))
            if builder.shape_world[i] == -1
            and (int(builder.shape_flags[i]) & collide)
            and (str(builder.shape_label[i]).startswith(terrain_path) or builder.shape_type[i] == GeoType.HFIELD)
        ]
        if not terrain_shapes:
            print(
                f"[SoftContactArticulation] WARNING: no global collision shape under {terrain_path} found;"
                " soft envs keep rigid ground contact."
            )
            return

        body_patterns = self.cfg.soft_env_filtered_bodies

        num_pairs = 0
        filtered_worlds = set()
        filtered_bodies = set()
        for i, world in enumerate(builder.shape_world):
            if (
                world in soft_worlds
                and (int(builder.shape_flags[i]) & collide)
                and asset_token in str(builder.shape_label[i])
            ):
                body_name = self._shape_body_name(builder, i)
                if body_patterns is not None and not any(re.fullmatch(p, body_name) for p in body_patterns):
                    continue  # body keeps its rigid terrain contact in the soft envs
                for t in terrain_shapes:
                    builder.add_shape_collision_filter_pair(i, t)
                    num_pairs += 1
                filtered_worlds.add(world)
                filtered_bodies.add(body_name)
        scope = "all robot bodies" if body_patterns is None else f"bodies {sorted(filtered_bodies)}"
        print(
            f"[SoftContactArticulation] Disabled rigid robot<->terrain contact on {scope} in"
            f" {len(filtered_worlds)}/{num_worlds} soft envs ({num_pairs} filter pairs)."
        )
        if body_patterns is not None and not filtered_bodies:
            print(
                f"[SoftContactArticulation] WARNING: soft_env_filtered_bodies={body_patterns} matched no"
                " collision shape; soft envs keep rigid ground contact everywhere."
            )

    # -- initialization ------------------------------------------------------------------------

    def _initialize_impl(self):
        super()._initialize_impl()
        self._create_buffers_rft()

    def _create_buffers_rft(self):
        """Allocate soft-contact buffers, read the terrain mesh, build the surface clouds and the model."""
        # instance-level (not class-level) so multiple articulations don't share state
        self.rft_body_info = {}
        self.rft_body_idxs = []
        self.num_rft_bodies = 0
        # local-frame body center + effective radius per body (from the surface cloud) — spring_damper model
        self.rft_foot_center_local = {}
        self.rft_foot_radius = {}

        model_cfg = self._contact_model_cfg
        self.default_soil_scaling_factor = getattr(
            model_cfg, "soil_scaling_factor_init", RFT3DModelCfg().soil_scaling_factor_init
        )
        self.default_rho = getattr(model_cfg, "rho_init", RFT3DModelCfg().rho_init)
        default_lateral_anchor = getattr(model_cfg, "lateral_anchor_init", 0.0)
        default_spring_k = getattr(model_cfg, "spring_stiffness", SpringDamperModelCfg().spring_stiffness)
        default_spring_d = getattr(model_cfg, "spring_damping", SpringDamperModelCfg().spring_damping)

        self.initialize_ground_mesh()

        for body_name_pattern, desired_contact_area in self.cfg.rft_bodies.items():
            self.add_rft_body(body_name_pattern, desired_contact_area)

        self.soil_scaling_factor = (
            torch.ones((self.num_instances, self.num_bodies), device=self.device) * self.default_soil_scaling_factor
        )
        self.rho = torch.ones((self.num_instances, self.num_bodies), device=self.device) * self.default_rho
        self.lateral_anchor = torch.full(
            (self.num_instances, self.num_bodies), default_lateral_anchor, device=self.device
        )
        self.spring_stiffness = torch.full((self.num_instances, self.num_bodies), default_spring_k, device=self.device)
        self.spring_damping = torch.full((self.num_instances, self.num_bodies), default_spring_d, device=self.device)

        if self.cfg.uses_penetration_grid:
            side_resolution = int(self.cfg.penetration_grid_sidelength / self.cfg.penetration_grid_resolution)
            self.penetration_depth = torch.zeros(
                (self.num_instances, side_resolution, side_resolution), device=self.device, dtype=torch.float32
            )
            self.penetration_expiry = torch.zeros(
                (self.num_instances, side_resolution, side_resolution), device=self.device, dtype=torch.int32
            )
        else:
            self.penetration_depth = None
            self.penetration_expiry = None

        self.contact_forces = torch.zeros((self.num_instances, self.num_bodies, 3), device=self.device)
        self.air_time = torch.zeros((self.num_instances, self.num_bodies), device=self.device)
        self.ground_time = torch.zeros((self.num_instances, self.num_bodies), device=self.device)
        self.last_contact_state = torch.zeros(
            (self.num_instances, self.num_bodies), dtype=torch.bool, device=self.device
        )
        self.deepest_penetration_during_contact = torch.zeros(
            (self.num_instances, self.num_bodies, 4), device=self.device
        )
        self.current_depth = torch.zeros((self.num_instances, self.num_bodies), device=self.device)
        self.env_origins = torch.zeros((self.num_instances, 3), device=self.device)

        # per-env soft/rigid partition (must match the collision-filter hook's selection)
        soft_ids = self._resolve_soft_env_ids(self.num_instances)
        self.soft_env_mask = torch.zeros(self.num_instances, dtype=torch.bool, device=self.device)
        if soft_ids:
            self.soft_env_mask[torch.tensor(soft_ids, dtype=torch.long, device=self.device)] = True
        self._num_soft_envs = len(soft_ids)
        self._soft_env_mask_f = self.soft_env_mask.float().view(-1, 1, 1)

        self._max_contact_force = self._resolve_max_contact_force()

        # instantiate the ground-reaction model
        self.contact_model = self._contact_model_cfg.class_type(self._contact_model_cfg, self)
        self.contact_model.initialize()

        self._rft_initialized = True

    def _resolve_max_contact_force(self) -> float | None:
        """Resolve the per-body soft-contact force cap [N] from the configured weight ratio.

        Returns:
            ``max_contact_force_ratio * total robot mass * |gravity|`` [N], or ``None`` when
            :attr:`~SoftContactArticulationCfg.max_contact_force_ratio` is unset.
        """
        ratio = self.cfg.max_contact_force_ratio
        if ratio is None:
            return None
        total_mass = float(self.data.body_mass.torch[0].sum())
        if not math.isfinite(total_mass) or total_mass <= 0.0:
            # Never cap on a bogus reference: a zero limit would silently zero every contact force.
            print(
                f"[SoftContactArticulation] WARNING: could not read a positive total mass"
                f" (got {total_mass}); soft-contact force cap disabled."
            )
            return None
        sim = sim_utils.SimulationContext.instance()
        gravity = getattr(getattr(sim, "cfg", None), "gravity", (0.0, 0.0, -9.81))
        gravity_mag = float(np.linalg.norm(np.asarray(gravity, dtype=float)))
        limit = ratio * total_mass * gravity_mag
        print(
            f"[SoftContactArticulation] Soft-contact force capped at {limit:.1f} N per body"
            f" ({ratio:g} x {total_mass:.2f} kg x {gravity_mag:.2f} m/s^2)."
        )
        return limit

    # -- per-step updates ----------------------------------------------------------------------

    def reset(self, env_ids=None, env_mask=None):
        """Reset the soft-contact bookkeeping of the given environments.

        Without this, a stale :attr:`ground_time` survives the episode reset (it is only
        re-zeroed on the *next landing*), so a contact-duration termination keeps firing while
        the freshly reset robot is still mid-air — an infinite terminate/reset loop.
        """
        super().reset(env_ids, env_mask)
        if not self._rft_initialized:
            return
        ids = slice(None) if env_ids is None else env_ids
        self.contact_forces[ids] = 0.0
        self.air_time[ids] = 0.0
        self.ground_time[ids] = 0.0
        self.last_contact_state[ids] = False
        self.current_depth[ids] = 0.0
        self.deepest_penetration_during_contact[ids] = 0.0
        # stateful models (e.g. the granular-cone model's plastic terrain memory) reset here too
        self.contact_model.reset(env_ids)

    def update(self, dt: float):
        super().update(dt)
        if not self._rft_initialized:
            return
        has_contact = torch.norm(self.contact_forces, dim=2) > 1e-4
        no_contact = ~has_contact

        just_landed = has_contact & ~self.last_contact_state
        just_took_off = no_contact & self.last_contact_state

        self.ground_time[just_landed] = 0.0
        self.air_time[just_took_off] = 0.0

        self.ground_time[has_contact] += dt
        self.air_time[no_contact] += dt

        self.deepest_penetration_during_contact[just_took_off] = 0.0

        self.last_contact_state[:] = has_contact

        if self.cfg.uses_penetration_grid:
            self._decay_penetration_grid()

    def write_data_to_sim(self):
        # Write the contact wrench straight into Newton's external-wrench buffer ``body_f``, bypassing the
        # WrenchComposer — the direct analog of the original model setting ``_external_force_b`` /
        # ``_external_torque_b``. ``body_f`` is a ``wp.spatial_vector(force, torque)``: components [0:3]
        # are the force and [3:6] the torque, both in the WORLD frame (Newton/MJWarp's ``body_f`` is the
        # global external wrench, like MuJoCo ``xfrc_applied``). We therefore write the world-frame
        # wrench directly — NOT a body-frame-converted one: the WrenchComposer's compose-to-body-frame
        # rotation is wrong for this backend and silently corrupts the force on any non-axis-aligned body
        # (verified: a tilted free sphere is yanked sideways through the composer but falls straight with
        # this direct world write). The base only overwrites ``body_f`` when a composer is active, which
        # we never activate, so this direct write is what reaches the solver each step.
        # (Guarded: the base calls write_data_to_sim during init before the contact buffers exist.)
        if self._rft_initialized and self._num_soft_envs > 0:
            forces_w, torques_w = self.contact_model.compute_wrench()
            forces_w, torques_w = self._limit_wrench(forces_w, torques_w)
            if self._num_soft_envs < self.num_instances:
                # rigid envs get zero wrench; mask the bookkeeping identically so ground_time /
                # air_time / contact_forces reflect the wrench actually applied.
                forces_w = forces_w * self._soft_env_mask_f
                torques_w = torques_w * self._soft_env_mask_f
                self.contact_forces *= self._soft_env_mask_f
            wrench = wp.to_torch(self._data._sim_bind_body_external_wrench)  # (num_instances, num_bodies, 6)
            wrench[:, :, 0:3] = forces_w
            wrench[:, :, 3:6] = torques_w
        super().write_data_to_sim()

    def _limit_wrench(self, forces_w: torch.Tensor, torques_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sanitize and bound the computed wrench before it reaches the solver.

        Replaces any non-finite entry with zero and, when
        :attr:`~SoftContactArticulationCfg.max_contact_force_ratio` is set, scales down every body
        whose force exceeds the cap. Force and moment are scaled by the same factor, so the wrench
        stays the moment of the (reduced) contact force about the link origin. :attr:`contact_forces`
        is rescaled identically so the bookkeeping reports what was actually applied.

        Args:
            forces_w: Net force per body in the world frame [N], shape ``[num_envs, num_bodies, 3]``.
            torques_w: Net torque per body in the world frame [N·m], same shape.

        Returns:
            The sanitized ``(forces_w, torques_w)``.
        """
        forces_w = torch.nan_to_num(forces_w, nan=0.0, posinf=0.0, neginf=0.0)
        torques_w = torch.nan_to_num(torques_w, nan=0.0, posinf=0.0, neginf=0.0)
        # The bookkeeping buffer is written by the model and read by the contact-state observations,
        # the air/ground-time tracker and the soft-contact terminations — sanitize it too, or a
        # non-finite reaction leaks into the policy's observations even though the applied wrench is
        # clean.
        torch.nan_to_num_(self.contact_forces, nan=0.0, posinf=0.0, neginf=0.0)
        if self._max_contact_force is None:
            return forces_w, torques_w
        magnitude = torch.linalg.norm(forces_w, dim=-1, keepdim=True)
        # scale <= 1: a body under the cap is left exactly as computed
        scale = (self._max_contact_force / magnitude.clamp_min(1e-9)).clamp(max=1.0)
        self.contact_forces *= scale
        return forces_w * scale, torques_w * scale

    # -- shared soft-contact setup -------------------------------------------------------------

    def initialize_ground_mesh(self):
        """Read the terrain at :attr:`~.SoftContactArticulationCfg.terrain_prim_path` into a warp mesh.

        A USD plane is represented as a large flat mesh; an explicit mesh is read with its
        world transform applied. If neither is found, falls back to an infinite flat plane.
        Only the *first* mesh under the path is read, so when the terrain is split into several
        prims (e.g. soil plus a rigid rock collider) the config path has to name the soil prim.
        """
        ground_mesh_prim_path = self.cfg.terrain_prim_path
        # PhysX/flat planes are exposed as a "Plane" prim — represent them as a large flat mesh.
        plane_prim = sim_utils.get_first_matching_child_prim(
            ground_mesh_prim_path, lambda prim: prim.GetTypeName() == "Plane"
        )
        if plane_prim is not None:
            mesh = make_plane(size=(2e6, 2e6), height=0.0, center_zero=True)
            self.ground_mesh = convert_to_warp_mesh(mesh.vertices, mesh.faces, device=self.device)
            print(f"[SoftContactArticulation] Created infinite plane ground mesh from {plane_prim.GetPath()}.")
            return

        # Otherwise read the terrain mesh (e.g. a generated trimesh terrain).
        mesh_prim = sim_utils.get_first_matching_child_prim(
            ground_mesh_prim_path, lambda prim: prim.GetTypeName() == "Mesh"
        )
        if mesh_prim is not None and mesh_prim.IsValid():
            mesh_geom = UsdGeom.Mesh(mesh_prim)
            points = np.asarray(mesh_geom.GetPointsAttr().Get())
            # world transform via pxr (XformCache), not omni.usd — the latter is unavailable on the
            # kitless Newton backend (e.g. --visualizer newton / headless Newton).
            transform_matrix = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(mesh_prim)).T
            points = np.matmul(points, transform_matrix[:3, :3].T)
            points += transform_matrix[:3, 3]
            indices = np.asarray(mesh_geom.GetFaceVertexIndicesAttr().Get())
            self.ground_mesh = convert_to_warp_mesh(points, indices, device=self.device)
            print(
                f"[SoftContactArticulation] Read ground mesh {mesh_prim.GetPath()} with"
                f" {len(points)} vertices and {len(indices)} indices."
            )
            return

        # Fallback: no plane or mesh found — use an analytic infinite plane at z=0.
        print(
            f"[SoftContactArticulation] No 'Plane' or 'Mesh' prim under {ground_mesh_prim_path};"
            " falling back to an infinite plane at z=0 for RFT ray-casting."
        )
        mesh = make_plane(size=(2e6, 2e6), height=0.0, center_zero=True)
        self.ground_mesh = convert_to_warp_mesh(mesh.vertices, mesh.faces, device=self.device)

    def add_rft_body(self, body_name: str, surface_area: float):
        """Build and register the surface cloud for the bodies matching ``body_name``.

        Args:
            body_name: Body-name regex selecting which articulation bodies get soft contact.
            surface_area: Desired contact area per surface element [m^2].
        """
        indices, body_names = self.find_bodies(body_name)

        env_prims = sim_utils.find_matching_prims(self.cfg.prim_path)
        if env_prims is None or len(env_prims) == 0:
            print(f"[SoftContactArticulation] No prims found for asset path: {self.cfg.prim_path}")
            return

        # Resolve an optional normal filter for this body-name pattern.
        filter_criteria = None
        if self.cfg.rft_normal_filters is not None:
            for pattern, criteria in self.cfg.rft_normal_filters.items():
                if re.match(pattern, body_name):
                    filter_criteria = criteria
                    print(f"[SoftContactArticulation] Applying normal filter to '{body_name}': {criteria}")
                    break

        # Read geometry from the first environment prim only (cloned to the rest).
        env_path = env_prims[0].GetPath().pathString
        xform_cache = UsdGeom.XformCache()

        for idx, bname in zip(indices, body_names):
            # Locate the rigid-body link prim by name anywhere under the env prim (robust to
            # whether the USD nests bodies under an articulation-root prim, e.g. ``quadruped/``).
            link_prim = sim_utils.get_first_matching_child_prim(
                env_path, lambda p, _n=bname: p.GetName() == _n and p.HasAPI(UsdPhysics.RigidBodyAPI)
            )
            if link_prim is None:
                print(f"[SoftContactArticulation] Could not find rigid-body link '{bname}' under '{env_path}'.")
                continue
            link_path = link_prim.GetPath().pathString
            # All collision-enabled spheres/boxes/cylinders anywhere under the link; fall back to
            # the collision meshes so mesh-only assets work without authoring analytic proxy
            # shapes. The two classes are never mixed: an analytic proxy usually approximates the
            # same volume as the mesh, so combining them would double-count the surface.
            shape_prims = sim_utils.get_all_matching_child_prims(
                link_path,
                lambda p: p.GetTypeName() in ("Sphere", "Cube", "Cylinder") and p.HasAPI(UsdPhysics.CollisionAPI),
            )
            if not shape_prims:
                shape_prims = sim_utils.get_all_matching_child_prims(
                    link_path,
                    lambda p: p.GetTypeName() == "Mesh" and p.HasAPI(UsdPhysics.CollisionAPI),
                )
            if not shape_prims:
                print(f"[SoftContactArticulation] No collision sphere/box/cylinder/mesh found under '{link_path}'.")
                continue

            # Discretize every shape in its link frame and merge the clouds.
            parts = [
                surface_from_prim(shape_prim, link_prim, surface_area, self.device, xform_cache)
                for shape_prim in shape_prims
            ]
            surface = tuple(torch.cat(tensors) for tensors in zip(*parts))

            shape_desc = ", ".join(f"{p.GetTypeName()} '{p.GetPath()}'" for p in shape_prims)
            print(f"[SoftContactArticulation] Using {shape_desc} for body '{bname}'.")
            self.add_surface_to_buffers(surface, idx, filter_criteria)

    def add_surface_to_buffers(
        self,
        surface: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        idx: int,
        filter_criteria: dict | None = None,
    ):
        """Optionally filter and register a body's link-frame surface cloud across environments."""
        pos, normal, area = surface

        if filter_criteria is not None:
            original_count = pos.shape[0]
            pos, normal, area = filter_surfaces((pos, normal, area), filter_criteria)
            print(
                f"[SoftContactArticulation] Filtered surfaces for body idx {idx}:"
                f" {original_count} -> {pos.shape[0]} points"
            )

        self.rft_body_info[idx] = expand_surfaces_to_envsize((pos, normal, area), num_envs=self.num_instances)
        # body center (link-frame centroid) + effective radius (mean point distance) — spring_damper model
        center = pos.mean(dim=0)
        self.rft_foot_center_local[idx] = center
        self.rft_foot_radius[idx] = float((pos - center).norm(dim=1).mean())
        self.rft_body_idxs.append(idx)
        self.num_rft_bodies += 1

    # -- penetration grid & debug drawing (shared infrastructure for the models) ----------------

    def _decay_penetration_grid(self):
        """Decrement penetration-grid expiry timers and reset cells when they expire."""
        if self.penetration_depth is None or self.penetration_expiry is None:
            return
        active_mask = self.penetration_expiry > 0
        self.penetration_expiry[active_mask] -= 1
        expired_mask = (self.penetration_expiry == 0) & (self.penetration_depth != 0.0)
        self.penetration_depth[expired_mask] = 0.0

    def _update_penetration_grid(self, pos_underground: torch.Tensor, env_indices: torch.Tensor):
        """Record the deepest z reached at each penetration-grid cell for the buried elements."""
        if self.penetration_depth is None or pos_underground.shape[0] == 0:
            return

        grid_res = self.cfg.penetration_grid_resolution
        grid_len = self.cfg.penetration_grid_sidelength
        side_res = self.penetration_depth.shape[1]

        origins = self.env_origins[env_indices]

        relative_pos_x = pos_underground[:, 0] - origins[:, 0] + (grid_len / 2.0)
        relative_pos_y = pos_underground[:, 1] - origins[:, 1] + (grid_len / 2.0)

        grid_x = torch.clamp((relative_pos_x / grid_res).long(), 0, side_res - 1)
        grid_y = torch.clamp((relative_pos_y / grid_res).long(), 0, side_res - 1)

        flat_indices = (env_indices * (side_res * side_res)) + (grid_x * side_res) + grid_y
        z_values = pos_underground[:, 2]

        flat_depth_view = self.penetration_depth.view(-1)
        flat_depth_view.scatter_reduce_(0, flat_indices, z_values, reduce="amin", include_self=True)

        flat_expiry_view = self.penetration_expiry.view(-1)
        expiry_val = torch.tensor(self.cfg.penetration_grid_expiry, device=self.device, dtype=torch.int32)
        flat_expiry_view.index_fill_(0, flat_indices, expiry_val)

    def _visualize_penetration_grid(self, draw_interface):
        """Draw all penetration-grid cells with non-zero recorded depth."""
        active_mask = self.penetration_depth != 0.0
        if not active_mask.any():
            return
        indices = torch.nonzero(active_mask)
        env_idxs, grid_x, grid_y = indices[:, 0], indices[:, 1], indices[:, 2]
        z_vals = self.penetration_depth[env_idxs, grid_x, grid_y]

        grid_res = self.cfg.penetration_grid_resolution
        grid_len = self.cfg.penetration_grid_sidelength
        origins = self.env_origins[env_idxs]

        world_x = (grid_x.float() * grid_res) - (grid_len / 2.0) + origins[:, 0]
        world_y = (grid_y.float() * grid_res) - (grid_len / 2.0) + origins[:, 1]
        all_points = torch.stack([world_x, world_y, z_vals], dim=1)

        draw_interface.plot_points(points=all_points.cpu().numpy().tolist(), color=(1.0, 0.5, 0.0, 1.0))

    def _draw_debug(
        self,
        draw_interface,
        world_positions: torch.Tensor,
        world_normals: torch.Tensor,
        surface_vel: torch.Tensor,
        mask: torch.Tensor,
        forces_active: torch.Tensor,
        body_idx: int,
    ):
        """Draw the configured debug overlays for one body."""
        flat_pos = world_positions.reshape(-1, 3)
        flat_normals = world_normals.reshape(-1, 3)
        if self.cfg.surface_normals_viz:
            draw_interface.plot_lines(
                start_pts=flat_pos.cpu().numpy().tolist(),
                end_pts=(flat_pos + 0.05 * flat_normals).cpu().numpy().tolist(),
                color=(0.0, 0.0, 1.0, 1.0),
            )
        if self.cfg.surface_forces_viz:
            pos_underground = world_positions[mask]
            draw_interface.plot_lines(
                start_pts=pos_underground.cpu().numpy().tolist(),
                end_pts=(pos_underground - 0.001 * forces_active).cpu().numpy().tolist(),
                color=(1.0, 0.0, 0.0, 1.0),
            )
        if self.cfg.surface_velocities_viz:
            flat_vel = surface_vel.reshape(-1, 3)
            draw_interface.plot_lines(
                start_pts=flat_pos.cpu().numpy().tolist(),
                end_pts=(flat_pos + 0.1 * flat_vel).cpu().numpy().tolist(),
                color=(0.0, 1.0, 0.0, 1.0),
            )
        if self.cfg.deepest_penetration_viz:
            draw_interface.plot_points(
                points=self.deepest_penetration_during_contact[:, body_idx, :3].cpu().numpy().tolist(),
                color=(1.0, 0.0, 1.0, 1.0),
            )
