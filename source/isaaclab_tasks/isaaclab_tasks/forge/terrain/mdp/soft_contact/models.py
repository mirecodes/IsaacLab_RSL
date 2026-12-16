# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pluggable soft-contact ground-reaction models.

Each model computes the per-body external wrench that replaces rigid ground contact on the
soft environments of a :class:`~lunarleaper_isaaclab.assets.soft_contact.SoftContactArticulation`.
Models are selected via :attr:`SoftContactArticulationCfg.contact_model` and share the
articulation's surface clouds, ground mesh and per-(env, body) parameter tensors; adding a new
model means subclassing :class:`SoftContactModel`/:class:`SoftContactModelCfg` without touching
the articulation itself.

Implemented models:

* :class:`RFT3DModel` — 3D Resistive Force Theory (Agarwal et al. 2023): integrates a granular
  resistive stress over the discretized body surfaces (see :mod:`.warp.rft_kernel_agarwal`).
* :class:`RFT2DModel` — planar (2D) Resistive Force Theory (Treers et al. 2021, Li et al. 2013
  coefficients) resolved per surface element: lift along the ground normal, drag against the
  in-plane horizontal axis, optional dynamic pressure (see :mod:`.warp.rft_kernel_treers`).
* :class:`RFTPowderModel` — powder RFT (Kerimoglu et al. 2024) for cohesive powder-scale media:
  the planar model refit to cornstarch-powder intrusions, same Treers-style 3D resolution (see
  :mod:`.warp.rft_kernel_powder`).
* :class:`SpringDamperModel` — single-point push-only penalty contact per body (see
  :mod:`.warp.spring_damper_kernel`).
* :class:`GranularConeModel` — jammed granular-cone point-contact model (Choi et al. 2023,
  building on Aguilar & Goldman 2016): depth-dependent quasistatic reaction split over the flat
  and conical surfaces of the jammed cone, inertial drag and added-mass terms, plastic terrain
  deformation (no reaction while the foot moves up), kinetic Coulomb friction and a horizontal
  stroke–resistive (HSR) force against the crater wall.
* :class:`MixedModel` — composite that assigns each environment one of several sub-models,
  training a single policy against multiple ground models at once.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch
import warp as wp

import isaaclab.sim as sim_utils
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import quat_apply
from isaaclab.utils.warp import raycast_mesh

from .utils import transform_surfaces_to_world_poses
from .warp import rft_fused_kernel, rft_kernel_agarwal, rft_kernel_powder, rft_kernel_treers, spring_damper_kernel

if TYPE_CHECKING:
    from .soft_contact_articulation import SoftContactArticulation


class SoftContactModel(ABC):
    """Base class for soft-contact ground-reaction models.

    A model instance is owned by a single :class:`SoftContactArticulation` and reads the shared
    state built by the articulation (surface clouds, ground mesh, parameter tensors, body-state
    proxies). It writes the articulation's contact bookkeeping (:attr:`contact_forces`,
    :attr:`current_depth`, :attr:`deepest_penetration_during_contact`) as a side effect of
    :meth:`compute_wrench`.
    """

    def __init__(self, cfg: SoftContactModelCfg, articulation: SoftContactArticulation):
        """Initialize the model.

        Args:
            cfg: The model configuration.
            articulation: The owning soft-contact articulation.
        """
        self.cfg = cfg
        self._articulation = articulation

    @abstractmethod
    def initialize(self):
        """Build model-specific buffers.

        Called at the end of the articulation's soft-contact initialization, after the surface
        clouds, ground mesh and parameter tensors exist.
        """
        raise NotImplementedError

    def _clamp_depth(self, depth: torch.Tensor) -> torch.Tensor:
        """Bound a penetration depth for use in a force computation.

        Applies :attr:`~lunarleaper_isaaclab.assets.soft_contact.SoftContactArticulationCfg.max_penetration_depth`
        so a body that tunnels deep into the terrain cannot generate an unbounded restoring
        impulse. Call this on the depth that feeds the force only — the articulation's depth
        bookkeeping should keep the true measured value.

        Args:
            depth: Penetration depth [m], any shape.

        Returns:
            The depth clamped to the configured maximum, or unchanged when it is ``None``.
        """
        max_depth = self._articulation.cfg.max_penetration_depth
        if max_depth is None:
            return depth
        return depth.clamp(max=max_depth)

    @abstractmethod
    def compute_wrench(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the per-body external wrench in the WORLD frame.

        Returns:
            ``(forces_w, torques_w)`` net force [N] and torque [N·m] per body, each of shape
            ``[num_envs, num_bodies, 3]`` (zero for bodies without soft contact).
        """
        raise NotImplementedError

    def reset(self, env_ids: torch.Tensor | slice | None = None):
        """Reset model-internal per-contact state for the given environments.

        Called by the articulation's :meth:`~SoftContactArticulation.reset`. The base
        implementation is a no-op; stateful models (e.g. :class:`GranularConeModel`, which
        tracks the plastic terrain deformation per contact) override it.

        Args:
            env_ids: Environment indices to reset, or ``None`` for all environments.
        """


@configclass
class SoftContactModelCfg:
    """Base configuration for soft-contact ground-reaction models."""

    class_type: type[SoftContactModel] = None
    """The model class to instantiate."""

    apply_torque: bool = True
    """Whether to apply the reaction torque (moment of the contact forces about the body link
    origin) in addition to the net force.

    The contact forces act offset from the link origin, so they produce a real moment; however,
    applying a large moment to a light distal link can be numerically stiff. Set ``False`` to
    apply the net force only (force at the body CoM, no moment) for a gentler, more stable wrench."""


RFT_MAX_RAY_DIST = 1.0e6
"""Length of the up-ray that measures an element's penetration depth [m]; a miss means above ground."""


class RFTSurfaceBatch:
    """The soft bodies' surface elements as one flat list, and the one-pass RFT wrench over it.

    Built once from the articulation's link-frame clouds (:attr:`SoftContactArticulation.rft_body_info`);
    :meth:`launch` then evaluates every element of every soft body in a single Warp kernel
    (:func:`~.warp.rft_fused_kernel.rft_wrench_fused`): world transform, depth ray, velocity,
    the stress of the environment's model, force and moment, reduced into the per-body wrench
    with atomics. Per-environment model selection lets a single launch serve a mixed run, and
    environments marked :data:`~.warp.rft_fused_kernel.KIND_SKIP` cost nothing. The element
    force sums arrive in atomic order, so results are reproducible to float32 rounding, not bit
    for bit.
    """

    def __init__(self, articulation: SoftContactArticulation):
        art = self._articulation = articulation
        dev = art.device
        slots = list(art.rft_body_info.keys())
        pos, normals, areas, slot_of = [], [], [], []
        for slot, body_idx in enumerate(slots):
            body_pos, body_normals, body_areas = (t[0] for t in art.rft_body_info[body_idx])
            pos.append(body_pos)
            normals.append(body_normals)
            areas.append(body_areas)
            slot_of.append(torch.full((body_pos.shape[0],), slot, dtype=torch.int32, device=dev))
        # torch owns the memory; the Warp views alias it
        self._elem_pos_t = torch.cat(pos).contiguous()
        self._elem_normal_t = torch.cat(normals).contiguous()
        self._elem_area_t = torch.cat(areas).contiguous()
        self._elem_slot_t = torch.cat(slot_of).contiguous()
        self._slot_body_t = torch.tensor(slots, dtype=torch.int32, device=dev)
        self.num_elements = self._elem_pos_t.shape[0]
        """Surface elements per environment, all soft bodies together."""
        self._elem_pos = wp.from_torch(self._elem_pos_t, dtype=wp.vec3)
        self._elem_normal = wp.from_torch(self._elem_normal_t, dtype=wp.vec3)
        self._elem_area = wp.from_torch(self._elem_area_t, dtype=wp.float32)
        self._elem_slot = wp.from_torch(self._elem_slot_t, dtype=wp.int32)
        self._slot_body = wp.from_torch(self._slot_body_t, dtype=wp.int32)
        self._elem_depth_t = torch.zeros((art.num_instances, self.num_elements), device=dev)
        self._elem_max_depth_t = torch.zeros((art.num_instances, self.num_elements), device=dev)
        self._elem_max_depth = wp.from_torch(self._elem_max_depth_t, dtype=wp.float32)
        self._elem_depth = wp.from_torch(self._elem_depth_t, dtype=wp.float32)
        self._elem_anchor_t = torch.zeros((art.num_instances, self.num_elements, 3), device=dev)
        self._elem_anchor = wp.from_torch(self._elem_anchor_t, dtype=wp.vec3)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """Forget the elements' deepest-depth records, and with them the lateral anchors, of the given environments."""
        self._elem_max_depth_t[slice(None) if env_ids is None else env_ids] = 0.0

    def _body_columns(self, body_idx: int) -> slice:
        """The element columns of one body in the flat buffers."""
        slot = int((self._slot_body_t == body_idx).nonzero()[0])
        where = (self._elem_slot_t == slot).nonzero().squeeze(-1)
        return slice(int(where[0]), int(where[-1]) + 1)

    def record_view(self, body_idx: int) -> torch.Tensor:
        """The deepest-depth records of one body's elements, ``[num_envs, V]``, a view into the flat buffer."""
        return self._elem_max_depth_t[:, self._body_columns(body_idx)]

    def anchor_view(self, body_idx: int) -> torch.Tensor:
        """The lateral anchors of one body's elements, ``[num_envs, V, 3]``, a view into the flat buffer."""
        return self._elem_anchor_t[:, self._body_columns(body_idx)]

    def launch(
        self,
        model_kind: wp.array,
        apply_torque: wp.array,
        static_bearing: bool,
        lookahead_time: float,
        unload_rebound: float,
        repose_angle: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the per-body wrench and refresh the articulation's contact bookkeeping.

        Args:
            model_kind: Per-env ``KIND_*`` selector of :mod:`~.warp.rft_fused_kernel`, ``int32``,
                shape ``[num_envs]``; negative skips the environment.
            apply_torque: Per-env flag to accumulate the moment about the link origin, ``int32``,
                shape ``[num_envs]``.
            static_bearing: Take the vertical stress from the faded static bearing stress.
            lookahead_time: Look-ahead time of the depth and of the lateral anchor offset [s].
            unload_rebound: Rise above the deepest depth over which the bearing fades [m].
            repose_angle: Soil friction angle [deg] of the slope weakening; ``0`` disables it.

        Returns:
            ``(forces_w, torques_w)`` net force [N] and torque [N·m] per body in the world frame,
            each of shape ``[num_envs, num_bodies, 3]``.
        """
        art = self._articulation
        num_envs, num_bodies = art.num_instances, art.num_bodies
        forces_w = torch.zeros((num_envs, num_bodies, 3), device=art.device)
        torques_w = torch.zeros((num_envs, num_bodies, 3), device=art.device)
        art.current_depth.zero_()

        body_pos = wp.from_torch(art.data.body_link_pos_w.torch.contiguous(), dtype=wp.vec3)
        body_quat = wp.from_torch(art.data.body_link_quat_w.torch.contiguous(), dtype=wp.quat)
        body_lin_vel = wp.from_torch(art.data.body_link_lin_vel_w.torch.contiguous(), dtype=wp.vec3)
        body_ang_vel = wp.from_torch(art.data.body_link_ang_vel_w.torch.contiguous(), dtype=wp.vec3)
        max_depth = art.cfg.max_penetration_depth
        dim = (num_envs, self.num_elements)
        wp.launch(
            kernel=rft_fused_kernel.rft_wrench_fused,
            dim=dim,
            inputs=[
                art.ground_mesh.id,
                model_kind,
                self._elem_slot,
                self._slot_body,
                self._elem_pos,
                self._elem_normal,
                self._elem_area,
                body_pos,
                body_quat,
                body_lin_vel,
                body_ang_vel,
                wp.from_torch(art.soil_scaling_factor, dtype=wp.float32),
                wp.from_torch(art.rho, dtype=wp.float32),
                wp.from_torch(art.lateral_anchor, dtype=wp.float32),
                apply_torque,
                int(static_bearing),
                float(lookahead_time),
                float(unload_rebound),
                math.sin(math.radians(repose_angle)),
                self._elem_max_depth,
                self._elem_anchor,
                float(max_depth) if max_depth is not None else 0.0,
                RFT_MAX_RAY_DIST,
                self._elem_depth,
            ],
            outputs=[
                wp.from_torch(forces_w, dtype=wp.vec3),
                wp.from_torch(torques_w, dtype=wp.vec3),
                wp.from_torch(art.current_depth, dtype=wp.float32),
            ],
            device=art.device,
        )
        wp.launch(
            kernel=rft_fused_kernel.rft_deepest_point,
            dim=dim,
            inputs=[
                model_kind,
                self._elem_slot,
                self._slot_body,
                self._elem_pos,
                body_pos,
                body_quat,
                self._elem_depth,
                wp.from_torch(art.current_depth, dtype=wp.float32),
            ],
            outputs=[wp.from_torch(art.deepest_penetration_during_contact, dtype=wp.vec4)],
            device=art.device,
        )
        art.contact_forces.copy_(forces_w)
        return forces_w, torques_w


def _per_env_int32(values: torch.Tensor) -> tuple[torch.Tensor, wp.array]:
    """Return an ``int32`` copy of ``values`` and a Warp view of it (the tensor keeps the memory alive)."""
    tensor = values.to(torch.int32).contiguous()
    return tensor, wp.from_torch(tensor, dtype=wp.int32)


class RFT3DModel(SoftContactModel):
    """3D-RFT (Agarwal et al. 2023) granular reaction model.

    Each step it transforms the articulation's surface clouds to world frame, ray-casts straight
    up against the terrain mesh to find the buried elements and their penetration depths, computes
    each buried element's velocity (``v_lin + omega x r``), evaluates the 3D-RFT alpha (stress)
    vector via :mod:`.warp.rft_kernel_agarwal` and integrates the per-element forces
    (``alpha * depth * soil_scaling * area``) and torques into a per-body net wrench.

    Two equivalent execution paths exist:

    * the one-pass launch of :class:`RFTSurfaceBatch`, every element of every soft body in a
      single Warp kernel, used when no per-element debug overlay or penetration grid is active;
    * a per-body reference loop that additionally renders debug overlays and updates the
      penetration grid.

    Subclasses can implement a different per-element RFT formulation by swapping the Warp
    kernel (:meth:`_get_kernel` — same array signature), overriding :meth:`_assemble_stress`,
    which turns the kernel's three scalar outputs into world-frame stress vectors, and setting
    :attr:`_fused_kind` to the matching stress function of the one-pass launch.
    """

    cfg: RFT3DModelCfg

    def reset(self, env_ids: torch.Tensor | slice | None = None):
        """Forget the deepest-depth records (the unloading memory and the lateral anchors) of the given environments."""
        ids = slice(None) if env_ids is None else env_ids
        if getattr(self, "_batch", None) is not None:
            self._batch.reset(ids)
        for record in getattr(self, "_ref_max_depth", {}).values():
            record[ids] = 0.0

    def _get_kernel(self):
        """Return the per-element Warp kernel.

        Signature: ``(ground_normals, foot_normals, velocities, rho) -> (f_z, f_x, f_y, f_dyn)``
        scalar outputs. (A method rather than a class attribute: a Warp kernel object stored on
        the class would be walked by ``configclass.validate()`` via ``class_type`` and its deep,
        cyclic object graph blows the recursion limit.)
        """
        return rft_kernel_agarwal.rft_from_3d_vecs_agarwal

    def _assemble_stress(
        self, f_x: torch.Tensor, f_y: torch.Tensor, f_z: torch.Tensor, surface_vel: torch.Tensor
    ) -> torch.Tensor:
        """Assemble the world-frame stress vector from the kernel's scalar outputs.

        For the 3D-RFT (Agarwal) kernel the three outputs *are* the world-axis components of
        the alpha (stress) vector, so assembly is a plain stack.

        Args:
            f_x: Kernel ``f_x`` output [Pa/m], shape ``[...]``.
            f_y: Kernel ``f_y`` output [Pa/m], shape ``[...]``.
            f_z: Kernel ``f_z`` output [Pa/m], shape ``[...]``.
            surface_vel: Element velocities in world frame [m/s], shape ``[..., 3]`` (unused here).

        Returns:
            World-frame stress vector per element [Pa/m], shape ``[..., 3]``.
        """
        return torch.stack([f_x, f_y, f_z], dim=-1)

    _fused_kind: int = rft_fused_kernel.KIND_AGARWAL
    """Which stress function :func:`~.warp.rft_fused_kernel.rft_wrench_fused` evaluates for this model."""

    def initialize(self):
        """Lay the surface clouds out flat for the one-pass launch and mark the soft environments."""
        art = self._articulation
        self._batch = RFTSurfaceBatch(art) if art.num_rft_bodies > 0 else None
        kind = torch.full((art.num_instances,), rft_fused_kernel.KIND_SKIP, dtype=torch.int32, device=art.device)
        kind[art.soft_env_mask] = self._fused_kind
        self._model_kind_t, self._model_kind = _per_env_int32(kind)
        torque = torch.full((art.num_instances,), int(self.cfg.apply_torque), dtype=torch.int32, device=art.device)
        self._apply_torque_t, self._apply_torque = _per_env_int32(torque)
        self._static_bearing = bool(self.cfg.static_bearing)
        self._lookahead_time = float(self.cfg.lookahead_time)
        self._unload_rebound = float(self.cfg.unloading_rebound)
        self._repose_angle = float(self.cfg.repose_angle)
        self._ref_max_depth: dict[int, torch.Tensor] = {}
        self._ref_anchor: dict[int, torch.Tensor] = {}

    def compute_wrench(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the per-body external wrench from the RFT model.

        Uses the one-pass launch (:class:`RFTSurfaceBatch`) unless a per-element debug overlay or
        the penetration grid is active, which only the per-body :meth:`_compute_wrench_loop`
        renders and updates. Both paths integrate the same physics.

        Returns:
            ``(forces_w, torques_w)`` net force and torque per body in the WORLD frame, each of
            shape ``[num_envs, num_bodies, 3]`` (zero for non-RFT bodies).
        """
        art = self._articulation
        draw_interface = None
        if art.cfg.debug_mode:
            draw_interface = getattr(sim_utils.SimulationContext.instance(), "draw_interface", None)
        if self._batch is not None and not art.cfg.uses_penetration_grid and draw_interface is None:
            return self._batch.launch(
                self._model_kind,
                self._apply_torque,
                self._static_bearing,
                self._lookahead_time,
                self._unload_rebound,
                self._repose_angle,
            )
        return self._compute_wrench_loop(draw_interface)

    def _compute_wrench_loop(self, draw_interface) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-body 3D-RFT wrench (reference path) with debug overlays and penetration-grid support.

        Args:
            draw_interface: The Kit debug-draw interface, or ``None`` when unavailable.
        """
        art = self._articulation
        forces_w = torch.zeros((art.num_instances, art.num_bodies, 3), device=art.device)
        torques_w = torch.zeros((art.num_instances, art.num_bodies, 3), device=art.device)
        art.contact_forces.zero_()

        if draw_interface is not None:
            draw_interface.clear_cache()

        for body_idx, rft_body in art.rft_body_info.items():
            num_vertices = rft_body[0].shape[1]

            pos = art.data.body_link_pos_w.torch[:, body_idx, :]  # (E, 3)
            ori = art.data.body_link_quat_w.torch[:, body_idx, :]  # (E, 4) as (x, y, z, w)

            selector = torch.ones((art.num_instances,), dtype=torch.bool, device=art.device)
            world_positions, world_normals, areas = transform_surfaces_to_world_poses(rft_body, pos, ori, selector)

            # Cast straight up: a buried element's ray crosses the terrain (finite distance =
            # penetration depth); an element above ground never does (distance = inf).
            up_vectors = torch.zeros_like(world_positions)
            up_vectors[..., 2] = 1.0
            _, distance, _, _ = raycast_mesh(
                world_positions, up_vectors, art.ground_mesh, return_distance=True, return_normal=True
            )  # distance: (E, V)
            underground = torch.isfinite(distance)  # (E, V)

            if not underground.any() and not art.cfg.debug_mode:
                if getattr(self, "_batch", None) is not None:
                    self._batch.record_view(body_idx)[self._model_kind_t >= 0] = 0.0
                elif body_idx in self._ref_max_depth:
                    self._ref_max_depth[body_idx][self._model_kind_t >= 0] = 0.0
                continue  # leave this body's wrench at zero

            # Element velocities: v = v_lin + omega x (p - body_origin)
            lin_vel = art.data.body_link_lin_vel_w.torch[:, body_idx, :].unsqueeze(1)  # (E, 1, 3)
            ang_vel = art.data.body_link_ang_vel_w.torch[:, body_idx, :].unsqueeze(1)  # (E, 1, 3)
            rel_pos = world_positions - pos.unsqueeze(1)  # (E, V, 3)
            surface_vel = lin_vel + torch.cross(ang_vel.expand(-1, num_vertices, -1), rel_pos, dim=2)  # (E, V, 3)
            active = (self._model_kind_t >= 0).unsqueeze(1)  # (E, 1)
            measured = torch.where(underground, distance, torch.zeros_like(distance))
            force_depth = (measured - surface_vel[..., 2] * self._lookahead_time).clamp_min(0.0)
            if getattr(self, "_batch", None) is not None:
                record, anchor = self._batch.record_view(body_idx), self._batch.anchor_view(body_idx)
            else:
                record = self._ref_max_depth.setdefault(body_idx, torch.zeros_like(distance))
                anchor = self._ref_anchor.setdefault(body_idx, torch.zeros_like(world_positions))
            record_prev = record.clone()
            new_record = torch.maximum(record, measured)
            scale = torch.ones_like(measured)
            if self._unload_rebound > 0.0:
                scale = torch.where(
                    force_depth < new_record,
                    (1.0 - (new_record - force_depth) / self._unload_rebound).clamp_min(0.0),
                    1.0,
                )
            force_depth = torch.minimum(force_depth, new_record)
            record.copy_(torch.where(active, torch.where(underground, new_record, 0.0), record))

            r_h = art.lateral_anchor[:, body_idx].unsqueeze(1)  # (E, 1)
            anchored = underground & (r_h > 0.0)
            p_h = world_positions * world_positions.new_tensor([1.0, 1.0, 0.0])
            anchor_old = torch.where((record_prev > 0.0).unsqueeze(-1), anchor, p_h)
            offset = p_h - anchor_old
            offset_len = offset.norm(dim=-1)
            lateral_dir = offset / offset_len.clamp_min(1e-30).unsqueeze(-1)
            v_h = surface_vel * surface_vel.new_tensor([1.0, 1.0, 0.0])
            s_h = ((offset + v_h * self._lookahead_time) * lateral_dir).sum(-1) / r_h.clamp_min(1e-30)
            s_h = torch.where(offset_len > 0.0, s_h.clamp(0.0, 1.0), 0.0)
            elastic = anchored & ~((offset_len > r_h) & ((v_h * lateral_dir).sum(-1) > rft_fused_kernel.FLOW_SPEED))
            anchor_new = torch.where(
                (offset_len > r_h).unsqueeze(-1), p_h - lateral_dir * r_h.unsqueeze(-1), anchor_old
            )
            anchor_new = torch.where(anchored.unsqueeze(-1), anchor_new, p_h)
            anchor.copy_(torch.where((active & underground).unsqueeze(-1), anchor_new, anchor))
            slip = torch.where(anchored, (offset_len - r_h).clamp_min(0.0), 0.0)
            eroded = torch.minimum(new_record, torch.maximum(new_record - slip, measured + self._unload_rebound))
            record.copy_(torch.where(active & (slip > 0.0), eroded, record))

            surface_vel_true = surface_vel
            # the bearing stress is the intrusion stress of a plate driven straight down
            surface_vel = torch.zeros_like(surface_vel)
            surface_vel[..., 2] = -1.0

            # Deepest-penetration bookkeeping (per env, this body).
            depths = torch.where(underground, distance, torch.zeros_like(distance))  # (E, V)
            max_depths, max_idx = depths.max(dim=1)  # (E,)
            art.current_depth[:, body_idx] = max_depths
            deepest_points = world_positions[torch.arange(art.num_instances, device=art.device), max_idx]  # (E, 3)
            deeper = max_depths > art.deepest_penetration_during_contact[:, body_idx, 3]
            art.deepest_penetration_during_contact[deeper, body_idx, :3] = deepest_points[deeper]
            art.deepest_penetration_during_contact[deeper, body_idx, 3] = max_depths[deeper]

            # Gather the buried elements (env-major flatten).
            mask = underground  # (E, V)
            env_idx = torch.nonzero(mask, as_tuple=False)[:, 0]  # (Nc,)
            sel_vel = surface_vel[mask].contiguous()  # (Nc, 3), bearing direction
            sel_vel_true = surface_vel_true[mask].contiguous()  # (Nc, 3)
            sel_dir = lateral_dir[mask].contiguous()  # (Nc, 3)
            sel_elastic = elastic[mask].unsqueeze(1)  # (Nc, 1)
            sel_normals = world_normals[mask].contiguous()  # (Nc, 3)
            sel_ground = torch.zeros_like(sel_vel)
            sel_ground[:, 2] = 1.0
            num_contacts = sel_vel.shape[0]

            # Evaluate the per-element RFT stress scalars for the buried elements.
            f_total = torch.zeros((num_contacts, 3), device=art.device)
            f_dyn_t = torch.zeros((num_contacts,), device=art.device)
            if num_contacts > 0:
                f_z_wp = wp.zeros(num_contacts, dtype=wp.float32)
                f_x_wp = wp.zeros(num_contacts, dtype=wp.float32)
                f_y_wp = wp.zeros(num_contacts, dtype=wp.float32)
                f_dyn_wp = wp.zeros(num_contacts, dtype=wp.float32)
                # per-element granular density (feeds the dynamic-pressure output of kernels that use it)
                sel_rho = art.rho[:, body_idx].unsqueeze(1).expand(-1, num_vertices)[mask].contiguous()
                stresses = []
                for velocity in (sel_vel_true, sel_vel, sel_dir):
                    wp.launch(
                        kernel=self._get_kernel(),
                        dim=num_contacts,
                        inputs=[
                            wp.from_torch(sel_ground, dtype=wp.vec3),
                            wp.from_torch(sel_normals, dtype=wp.vec3),
                            wp.from_torch(velocity, dtype=wp.vec3),
                            wp.from_torch(sel_rho, dtype=wp.float32),
                        ],
                        outputs=[f_z_wp, f_x_wp, f_y_wp, f_dyn_wp],
                    )
                    stresses.append(
                        self._assemble_stress(
                            wp.to_torch(f_x_wp).clone(),
                            wp.to_torch(f_y_wp).clone(),
                            wp.to_torch(f_z_wp).clone(),
                            sel_vel_true if velocity is not sel_dir else sel_dir,
                        )
                    )
                    if velocity is sel_vel_true:
                        f_dyn_t = wp.to_torch(f_dyn_wp).clone()
                f_true, f_bear, f_lat = stresses
                f_total = f_true.clone()
                if self._static_bearing:
                    f_total[:, 2] = f_bear[:, 2] * scale[mask]
                f_total[:, :2] = torch.where(sel_elastic, f_lat[:, :2] * s_h[mask].unsqueeze(1), f_total[:, :2])

            # Per-element force = (alpha * depth * soil_scaling + dynamic_pressure) * area
            # (depth clamped for the force only — the bookkeeping above keeps the true value)
            sel_depth = self._clamp_depth(force_depth[mask]).unsqueeze(1)  # (Nc, 1)
            sel_area = areas[mask].unsqueeze(1)  # (Nc, 1)
            sel_soil = art.soil_scaling_factor[:, body_idx].unsqueeze(1).expand(-1, num_vertices)[mask].unsqueeze(1)
            dyn_force_vec = f_dyn_t.unsqueeze(1) * sel_normals * -1.0
            forces_active = (f_total * sel_depth * sel_soil + dyn_force_vec) * sel_area  # (Nc, 3)

            # Reduce element forces/torques into a per-env net wrench about the body link origin.
            total_forces_world = torch.zeros((art.num_instances, 3), device=art.device)
            total_forces_world.index_add_(0, env_idx, forces_active)

            total_torques_world = torch.zeros((art.num_instances, 3), device=art.device)
            if self.cfg.apply_torque:
                rel_active = rel_pos[mask]  # (Nc, 3)
                torques_active = torch.cross(rel_active, forces_active, dim=1)
                total_torques_world.index_add_(0, env_idx, torques_active)

            forces_w[:, body_idx, :] = total_forces_world
            torques_w[:, body_idx, :] = total_torques_world
            art.contact_forces[:, body_idx, :] = total_forces_world

            if art.cfg.uses_penetration_grid:
                art._update_penetration_grid(world_positions[mask], env_idx)

            if art.cfg.debug_mode and draw_interface is not None:
                art._draw_debug(
                    draw_interface, world_positions, world_normals, surface_vel, mask, forces_active, body_idx
                )

        if (
            art.cfg.debug_mode
            and draw_interface is not None
            and art.cfg.uses_penetration_grid
            and art.cfg.penetration_grid_viz
        ):
            art._visualize_penetration_grid(draw_interface)

        return forces_w, torques_w


@configclass
class RFT3DModelCfg(SoftContactModelCfg):
    """Configuration for :class:`RFT3DModel` (3D-RFT, Agarwal et al. 2023)."""

    class_type: type[SoftContactModel] = RFT3DModel

    soil_scaling_factor_init: float = 1e6
    """Initial granular stress scaling [Pa/m] applied to every RFT surface element.

    The RFT stress is proportional to penetration depth; this factor converts the dimensionless
    alpha function and depth into a force per unit area. Seeds the articulation's per-(env, body)
    :attr:`~lunarleaper_isaaclab.assets.soft_contact.SoftContactArticulation.soil_scaling_factor`."""

    rho_init: float = 0.0
    """Initial granular bulk density [kg/m^3] for the dynamic-pressure term (unused by the static 3D model)."""

    unloading_rebound: float = 0.005
    """Elastic rebound of the soil [m]: how far an element may rise off its deepest depth before its
    vertical force has faded to zero; ``0`` disables the fade.

    The depth record is per element, forgotten once the element leaves the soil, and eroded by
    lateral plastic slip beyond :attr:`lateral_anchor_init` for an element lifted more than this
    rebound off it. See ``README.md`` for the model and the stability bound."""

    static_bearing: bool = True
    """Take the vertical stress from the static bearing stress (a plate driven straight down at the
    element's depth), faded by :attr:`unloading_rebound`, instead of the velocity-direction stress.

    ``False`` with :attr:`unloading_rebound`, :attr:`lookahead_time`, :attr:`lateral_anchor_init`
    and :attr:`repose_angle` at ``0`` is the original RFT force."""

    lookahead_time: float = 0.0025
    """Time [s] by which the depth and the lateral anchor offset entering the force are extrapolated
    along the element's velocity, damping both elastic branches; ``0`` uses the measured state.

    The vertical look-ahead depth is capped at the deepest depth, so it never adds to the intrusion
    force."""

    lateral_anchor_init: float = 0.005
    """Lateral elastic range [m] of the soil; ``0`` keeps the velocity-direction drag.

    Each buried element keeps a horizontal anchor; within this range of it the lateral force is the
    RFT drag scaled by the offset, so a loaded foot below the drag capacity holds instead of
    creeping, and beyond it the element slides with the original drag. See ``README.md``.
    Seeds the articulation's per-(env, body)
    :attr:`~lunarleaper_isaaclab.assets.soft_contact.SoftContactArticulation.lateral_anchor`."""

    repose_angle: float = 30.0
    """Friction angle [deg] of the soil, taken as its angle of repose; ``0`` keeps RFT blind to the slope.

    With a positive angle the uphill part of each element's horizontal stress is scaled by the
    Coulomb passive earth-pressure ratio of the slope, so a foot pushing downhill on an incline finds
    less soil to push against; bearing and downhill stress are unchanged. See ``README.md``.
    Only read by the fused launch."""


class RFT2DModel(RFT3DModel):
    """2D-RFT (Treers et al. 2021, Li et al. 2013 coefficients) granular reaction model.

    Shares all of :class:`RFT3DModel`'s machinery (surface clouds, depth raycast, one-pass and
    per-body paths) but evaluates the planar RFT scaling functions per element instead of the
    full 3D alpha fit (see :mod:`.warp.rft_kernel_treers`): a **lift** scaling applied along the
    ground normal and a **drag** scaling against the in-plane horizontal axis; the out-of-plane
    component is zero. The kernel writes the world-axis stress, assembled like the 3D model's.
    Unlike the static 3D model, the kernel's dynamic-pressure term is live: with a non-zero
    :attr:`RFT2DModelCfg.rho_init` each element additionally feels ``0.5 * rho * (n·v)^2``
    against its normal.
    """

    cfg: RFT2DModelCfg
    _fused_kind: int = rft_fused_kernel.KIND_TREERS

    def _get_kernel(self):
        """Return the 2D-RFT (Treers) per-element Warp kernel."""
        return rft_kernel_treers.rft_from_3d_vecs_treers


@configclass
class RFT2DModelCfg(RFT3DModelCfg):
    """Configuration for :class:`RFT2DModel` (2D-RFT, Treers et al. 2021 / Li et al. 2013)."""

    class_type: type[SoftContactModel] = RFT2DModel

    rho_init: float = 0.0
    """Initial granular bulk density [kg/m^3].

    Feeds the kernel's dynamic-pressure term ``0.5 * rho * (n·v)^2`` (applied against the element
    normal); ``0`` disables it. Seeds the articulation's per-(env, body) ``rho`` tensor."""


class RFTPowderModel(RFT2DModel):
    """Powder RFT (pRFT) — cohesive powder-scale media (Kerimoglu et al. 2024, arXiv:2412.05801).

    Identical machinery and 3D resolution to :class:`RFT2DModel` (Treers-style: lift along the
    ground normal, drag against the in-plane horizontal axis), but with the scaling functions refit to
    intrusion experiments in loosely consolidated dry cornstarch powder — a model substrate for
    cohesive regolith and plume deposits (see :mod:`.warp.rft_kernel_powder`). Compared to the
    non-cohesive granular scalings, the powder resists horizontal motion much more strongly and
    its lift depends only weakly on the plate attack angle.
    """

    cfg: RFTPowderModelCfg
    _fused_kind: int = rft_fused_kernel.KIND_POWDER

    def _get_kernel(self):
        """Return the powder-RFT (Kerimoglu) per-element Warp kernel."""
        return rft_kernel_powder.rft_from_3d_vecs_powder


@configclass
class RFTPowderModelCfg(RFT2DModelCfg):
    """Configuration for :class:`RFTPowderModel` (powder RFT, Kerimoglu et al. 2024)."""

    class_type: type[SoftContactModel] = RFTPowderModel


class SpringDamperModel(SoftContactModel):
    """Single-point push-only spring-damper penalty contact.

    For each soft-contact body the penetration depth is measured at the body's lowest point (its
    surface-cloud centroid minus the effective radius) by ray-casting up against the terrain, and
    a push-only spring-damper normal force ``F_z = k * depth - d * v_z`` (clamped ``>= 0``) is
    applied at the body center in world ``+z``.
    """

    cfg: SpringDamperModelCfg

    def initialize(self):
        # nothing beyond the articulation's shared buffers (foot centers/radii, gain tensors)
        pass

    def compute_wrench(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the per-body external wrench from the spring-damper contact model.

        Returns:
            ``(forces_w, torques_w)`` net force and torque per body in the WORLD frame, each of
            shape ``[num_envs, num_bodies, 3]`` (zero for non-soft-contact bodies).
        """
        art = self._articulation
        forces_w = torch.zeros((art.num_instances, art.num_bodies, 3), device=art.device)
        torques_w = torch.zeros((art.num_instances, art.num_bodies, 3), device=art.device)
        art.contact_forces.zero_()

        for body_idx, center_local in art.rft_foot_center_local.items():
            pos = art.data.body_link_pos_w.torch[:, body_idx, :]  # (E, 3) link origin
            ori = art.data.body_link_quat_w.torch[:, body_idx, :]  # (E, 4)
            # body center in world frame, and its offset from the link origin
            rel = quat_apply(ori, center_local.unsqueeze(0).expand(art.num_instances, -1))  # (E, 3)
            center_w = pos + rel

            # vertical velocity of the body center: v = v_lin + omega x rel
            lin_vel = art.data.body_link_lin_vel_w.torch[:, body_idx, :]
            ang_vel = art.data.body_link_ang_vel_w.torch[:, body_idx, :]
            vel_z = (lin_vel + torch.cross(ang_vel, rel, dim=1))[:, 2].contiguous()  # (E,)

            # Penetration depth: ray-cast up from the body's lowest point (center minus the
            # effective radius) so contact engages when the surface touches the ground (no dead zone).
            radius = art.rft_foot_radius[body_idx]
            ray_start = center_w.clone()
            ray_start[:, 2] -= radius
            up = torch.zeros_like(center_w)
            up[:, 2] = 1.0
            _, distance, _, _ = raycast_mesh(
                ray_start.unsqueeze(1), up.unsqueeze(1), art.ground_mesh, return_distance=True, return_normal=True
            )
            depth = distance.squeeze(1)  # (E,)
            depth = torch.where(torch.isfinite(depth), depth, torch.zeros_like(depth)).contiguous()
            art.current_depth[:, body_idx] = depth

            # push-only spring-damper normal force in world +z (depth clamped for the force only)
            f_z_wp = wp.zeros(art.num_instances, dtype=wp.float32)
            wp.launch(
                kernel=spring_damper_kernel.spring_damper_contact,
                dim=art.num_instances,
                inputs=[
                    wp.from_torch(self._clamp_depth(depth).contiguous(), dtype=wp.float32),
                    wp.from_torch(vel_z, dtype=wp.float32),
                    wp.from_torch(art.spring_stiffness[:, body_idx].contiguous(), dtype=wp.float32),
                    wp.from_torch(art.spring_damping[:, body_idx].contiguous(), dtype=wp.float32),
                ],
                outputs=[f_z_wp],
            )
            force_w = torch.zeros((art.num_instances, 3), device=art.device)
            force_w[:, 2] = wp.to_torch(f_z_wp)

            # moment of the contact force about the link origin (the body center is offset from it)
            torque_w = torch.zeros((art.num_instances, 3), device=art.device)
            if self.cfg.apply_torque:
                torque_w = torch.cross(rel, force_w, dim=1)

            forces_w[:, body_idx, :] = force_w
            torques_w[:, body_idx, :] = torque_w
            art.contact_forces[:, body_idx, :] = force_w

        return forces_w, torques_w


@configclass
class SpringDamperModelCfg(SoftContactModelCfg):
    """Configuration for :class:`SpringDamperModel`."""

    class_type: type[SoftContactModel] = SpringDamperModel

    spring_stiffness: float = 500.0
    """Spring stiffness ``k`` per body [N/m] (``F_z += k * depth``).

    Tune to the robot's weight and gravity so the equilibrium penetration is small. Keep it
    gentle: the contact force is recomputed each ``sim.dt`` and held across substeps, so on very
    light links too stiff a spring (``k`` of a few thousand) destabilizes the explicit update."""

    spring_damping: float = 5.0
    """Damping coefficient ``d`` per body [N·s/m] (``F_z -= d * v_z``).

    Roughly critical damping for the light delta foot links at the default :attr:`spring_stiffness`."""


class GranularConeModel(SoftContactModel):
    """Jammed granular-cone point-contact model (Choi et al. 2023, Sci. Robotics ade2256).

    Implements the deformable-terrain contact model of "Learning quadrupedal locomotion on
    deformable terrain": the foot–terrain interaction is approximated as a single point contact
    at the body's deepest spot, and the granular reaction is derived from the jammed granular
    cone of Aguilar & Goldman 2016 (paper eqs. S11–S15). Per contact:

    * **Vertical reaction** ``F_GM = sigma_flat * ∫A_flat dz + sigma_cone * ∫A_cone dz
      + c_d * (dm_a/dz) * zdot^2 + m_a * zddot`` — a depth-dependent quasistatic force split
      over the flat and conical surfaces of the truncated jammed cone growing beneath the
      intruder, plus an inertial (hydrodynamic-like) drag and the added-mass momentum term.
      The cone geometry is ``A_flat(z) = pi * (r_h - nu * z / tan(theta))^2`` and
      ``A_cone(z) = (pi * r_h^2 - A_flat(z)) / cos(theta)``, with ``r_h`` the hydraulic radius
      of the intruder cross-section and the depth integrals evaluated in closed form.
    * **Plastic deformation**: the terrain yields permanently — the reaction is exerted only
      while the foot moves *down* (``zdot > 0``) at the deformation front
      (``z >= z_max - deformation_offset``); a foot moving up feels nothing.
    * **EMA impulse filter** (paper eq. S16): an exponential moving average with an adaptive
      coefficient smooths the normal force whenever the contact starts oscillating (vertical
      velocity flips sign), suppressing the positional-drift artifact of the on/off force gate.
    * **Kinetic Coulomb friction** against the planar contact-point velocity, scaled by the
      applied (filtered) normal force. The paper deliberately models no static friction — the
      substrate yields and flows — so a smoothed (``tanh``) kinetic law is used here.
    * **Horizontal stroke resistance (HSR)** (paper eqs. 1–2): when the buried foot is dragged
      horizontally beyond the crater-cone boundary, a spring-damper force
      ``k_h * (d_HSR + beta_d * z) + b_h * ||pdot||`` opposes the motion, exerted only while
      the stroke distance exceeds its running maximum (the crater wall also deforms plastically).

    All Table-S3-randomized parameters are per-(env, body) tensors on the model instance
    (:attr:`sigma_flat`, :attr:`sigma_cone`, :attr:`friction_coeff`, :attr:`volume_fraction`,
    :attr:`shear_band_angle`, :attr:`surrounding_mass_scaling`, :attr:`inertial_drag_scaling`,
    :attr:`hsr_stiffness`, :attr:`hsr_damping`), seeded from the config and free to be
    overwritten by randomization events.

    Unlike the paper, which fixes the normal impulse inside a projected Gauss-Seidel contact
    solver, this implementation applies the model force explicitly as an external wrench (like
    every model in this module), so the articulation's force cap and depth clamp still apply.
    """

    cfg: GranularConeModelCfg

    sigma_flat: torch.Tensor
    """Flat-surface resistive stress [N/m^3]; shape ``[num_envs, num_bodies]``."""
    sigma_cone: torch.Tensor
    """Conical-surface resistive stress [N/m^3]; shape ``[num_envs, num_bodies]``."""
    friction_coeff: torch.Tensor
    """Kinetic Coulomb friction coefficient [-]; shape ``[num_envs, num_bodies]``."""
    volume_fraction: torch.Tensor
    """Granular packing (volume) fraction ``phi`` [-]; shape ``[num_envs, num_bodies]``."""
    shear_band_angle: torch.Tensor
    """Shear band angle ``theta`` of the jammed cone [rad]; shape ``[num_envs, num_bodies]``."""
    surrounding_mass_scaling: torch.Tensor
    """Surrounding (added) mass scaling ``c_g`` [-]; shape ``[num_envs, num_bodies]``."""
    inertial_drag_scaling: torch.Tensor
    """Inertial drag scaling ``c_d`` [-]; shape ``[num_envs, num_bodies]``."""
    hsr_stiffness: torch.Tensor
    """Horizontal stroke resistive stiffness ``k_h`` [N/m]; shape ``[num_envs, num_bodies]``."""
    hsr_damping: torch.Tensor
    """Horizontal stroke resistive damping ``b_h`` [N·s/m]; shape ``[num_envs, num_bodies]``."""

    def initialize(self):
        """Allocate the per-(env, body) parameter tensors and the per-contact state buffers."""
        art = self._articulation
        shape = (art.num_instances, art.num_bodies)
        dev = art.device

        # Table-S3 parameters, seeded from the config (randomization events may overwrite).
        self.sigma_flat = torch.full(shape, self.cfg.sigma_flat_init, device=dev)
        self.sigma_cone = torch.full(shape, self.cfg.sigma_cone_init, device=dev)
        self.friction_coeff = torch.full(shape, self.cfg.friction_coeff_init, device=dev)
        self.volume_fraction = torch.full(shape, self.cfg.volume_fraction_init, device=dev)
        self.shear_band_angle = torch.full(shape, self.cfg.shear_band_angle_init, device=dev)
        self.surrounding_mass_scaling = torch.full(shape, self.cfg.surrounding_mass_scaling_init, device=dev)
        self.inertial_drag_scaling = torch.full(shape, self.cfg.inertial_drag_scaling_init, device=dev)
        self.hsr_stiffness = torch.full(shape, self.cfg.hsr_stiffness_init, device=dev)
        self.hsr_damping = torch.full(shape, self.cfg.hsr_damping_init, device=dev)

        # Per-contact state (plastic deformation, HSR stroke, EMA filter).
        self.max_depth = torch.zeros(shape, device=dev)
        """Deepest penetration since the start of the current intrusion [m]."""
        self.crater_center = torch.zeros((*shape, 2), device=dev)
        """Planar (xy) crater center: where the deepest penetration occurred [m]."""
        self.hsr_max_distance = torch.zeros(shape, device=dev)
        """Running maximum of the HSR stroke distance since the intrusion started [m]."""
        self.transition_coeff = torch.zeros(shape, device=dev)
        """Adaptive EMA transition coefficient ``tau_r`` in [0, 1] [-]."""
        self.filtered_normal_force = torch.zeros(shape, device=dev)
        """EMA-filtered normal force actually applied [N]."""
        self._prev_pen_rate = torch.zeros(shape, device=dev)
        self._prev_buried = torch.zeros(shape, dtype=torch.bool, device=dev)
        self._sim_dt: float | None = None

    def reset(self, env_ids: torch.Tensor | slice | None = None):
        """Reset the per-contact state (terrain memory, EMA filter) of the given environments.

        The parameter tensors are left untouched — they belong to the randomization events.

        Args:
            env_ids: Environment indices to reset, or ``None`` for all environments.
        """
        ids = slice(None) if env_ids is None else env_ids
        self.max_depth[ids] = 0.0
        self.crater_center[ids] = 0.0
        self.hsr_max_distance[ids] = 0.0
        self.transition_coeff[ids] = 0.0
        self.filtered_normal_force[ids] = 0.0
        self._prev_pen_rate[ids] = 0.0
        self._prev_buried[ids] = False

    def _get_dt(self) -> float:
        """Return the (cached) physics time step [s] used for finite differences and the EMA rate."""
        if self._sim_dt is None:
            self._sim_dt = float(sim_utils.SimulationContext.instance().get_physics_dt())
        return self._sim_dt

    def compute_wrench(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the per-body external wrench from the granular-cone contact model.

        Returns:
            ``(forces_w, torques_w)`` net force and torque per body in the WORLD frame, each of
            shape ``[num_envs, num_bodies, 3]`` (zero for non-soft-contact bodies).
        """
        art = self._articulation
        num_envs = art.num_instances
        forces_w = torch.zeros((num_envs, art.num_bodies, 3), device=art.device)
        torques_w = torch.zeros((num_envs, art.num_bodies, 3), device=art.device)
        art.contact_forces.zero_()

        dt = self._get_dt()
        # EMA transition-coefficient increment: c_r = 100 / f (paper section S12).
        c_r = 100.0 * dt

        for body_idx, center_local in art.rft_foot_center_local.items():
            pos = art.data.body_link_pos_w.torch[:, body_idx, :]  # (E, 3) link origin
            ori = art.data.body_link_quat_w.torch[:, body_idx, :]  # (E, 4)
            rel = quat_apply(ori, center_local.unsqueeze(0).expand(num_envs, -1))  # (E, 3)

            # Point contact at the foot's deepest spot: the lowest point of the (spherical) foot.
            radius = art.rft_foot_radius[body_idx]
            rel_contact = rel.clone()
            rel_contact[:, 2] -= radius
            contact_w = pos + rel_contact  # (E, 3)

            # contact-point velocity: v = v_lin + omega x r
            lin_vel = art.data.body_link_lin_vel_w.torch[:, body_idx, :]
            ang_vel = art.data.body_link_ang_vel_w.torch[:, body_idx, :]
            vel_c = lin_vel + torch.cross(ang_vel, rel_contact, dim=1)  # (E, 3)

            # Penetration depth: ray-cast up from the contact point (inf => above ground).
            up = torch.zeros_like(contact_w)
            up[:, 2] = 1.0
            _, distance, _, _ = raycast_mesh(
                contact_w.unsqueeze(1), up.unsqueeze(1), art.ground_mesh, return_distance=True, return_normal=True
            )
            depth = distance.squeeze(1)  # (E,)
            buried = torch.isfinite(depth)
            depth = torch.where(buried, depth, torch.zeros_like(depth))
            art.current_depth[:, body_idx] = depth

            # this body's per-env parameters
            sig_flat = self.sigma_flat[:, body_idx]
            sig_cone = self.sigma_cone[:, body_idx]
            mu = self.friction_coeff[:, body_idx]
            phi = self.volume_fraction[:, body_idx]
            theta = self.shear_band_angle[:, body_idx]
            c_g = self.surrounding_mass_scaling[:, body_idx]
            c_d = self.inertial_drag_scaling[:, body_idx]
            k_h = self.hsr_stiffness[:, body_idx]
            b_h = self.hsr_damping[:, body_idx]

            # Penetration rate/acceleration; z is positive down, so zdot = -v_z.
            pen_rate = -vel_c[:, 2]
            prev_rate = self._prev_pen_rate[:, body_idx]
            prev_buried = self._prev_buried[:, body_idx]
            pen_acc = torch.where(buried & prev_buried, (pen_rate - prev_rate) / dt, torch.zeros_like(pen_rate))

            # Plastic-deformation memory: deepest depth + crater center of this intrusion.
            z_max = self.max_depth[:, body_idx]
            deeper = buried & (depth > z_max)
            self.crater_center[:, body_idx] = torch.where(
                deeper.unsqueeze(1), contact_w[:, :2], self.crater_center[:, body_idx]
            )
            z_max = torch.where(buried, torch.maximum(z_max, depth), torch.zeros_like(z_max))
            self.max_depth[:, body_idx] = z_max

            # Adaptive EMA coefficient: grows while the vertical contact velocity oscillates.
            tau = self.transition_coeff[:, body_idx]
            flip = buried & prev_buried & (pen_rate * prev_rate < 0.0)
            tau = torch.where(buried, (tau + c_r * flip.float()).clamp(max=1.0), torch.zeros_like(tau))
            self.transition_coeff[:, body_idx] = tau

            # Granular-cone reaction (eqs. S11-S15), closed-form depth integrals.
            z_f = self._clamp_depth(depth)
            tan_t = torch.tan(theta)
            nu = self.cfg.recruitment_rate
            # depth at which the cone tip closes (A_flat -> 0); integrals saturate beyond it
            z_close = radius * tan_t / nu
            ze = torch.minimum(z_f, z_close)
            ia_flat = math.pi * (radius**2 * ze - radius * nu * ze**2 / tan_t + nu**2 * ze**3 / (3.0 * tan_t**2))
            a_flat = math.pi * (radius - nu * z_f / tan_t).clamp(min=0.0) ** 2
            ia_cone = (math.pi * radius**2 * z_f - ia_flat) / torch.cos(theta)
            grain_column = c_g * phi * self.cfg.grain_density * nu  # (E,)
            added_mass = grain_column * ia_flat  # m_a [kg]
            dm_dz = grain_column * a_flat  # dm_a/dz [kg/m]
            f_gm = sig_flat * ia_flat + sig_cone * ia_cone
            if self.cfg.include_inertial_forces:
                f_gm = f_gm + c_d * dm_dz * pen_rate.clamp(min=0.0) ** 2 + added_mass * pen_acc
            # force only while penetrating at the deformation front; granular media cannot pull
            gate = buried & (pen_rate > 0.0) & (depth >= z_max - self.cfg.deformation_offset)
            f_gm = f_gm.clamp(min=0.0) * gate.float()

            # EMA filter on the normal force (eq. S16); zero the instant the foot exits the media.
            blend = 0.8 * tau
            f_normal = torch.where(
                buried, (1.0 - blend) * f_gm + blend * self.filtered_normal_force[:, body_idx], torch.zeros_like(f_gm)
            )
            self.filtered_normal_force[:, body_idx] = f_normal

            # Kinetic Coulomb friction against the planar contact-point velocity (no stiction).
            v_t = vel_c.clone()
            v_t[:, 2] = 0.0
            speed_t = v_t.norm(dim=1)
            v_t_unit = v_t / (speed_t.unsqueeze(1) + 1e-6)
            fric_mag = mu * f_normal * torch.tanh(speed_t / self.cfg.friction_transition_speed)

            # Horizontal stroke resistance (eqs. 1-2): engages beyond the crater-cone boundary,
            # only while the stroke distance exceeds its running maximum (plastic crater wall).
            gamma_c = self.cfg.crater_incline_angle
            d_hsr = (
                (contact_w[:, :2] - self.crater_center[:, body_idx]).norm(dim=1)
                + radius / math.sin(gamma_c)
                - self.cfg.crater_radius
                - (z_max - depth + radius) / math.tan(gamma_c)
            )
            hsr_max = self.hsr_max_distance[:, body_idx]
            hsr_active = buried & (d_hsr > 0.0) & (d_hsr > hsr_max) & (speed_t > 1e-5)
            hsr_mag = (k_h * (d_hsr + self.cfg.hsr_depth_scaling * depth) + b_h * speed_t).clamp(min=0.0)
            self.hsr_max_distance[:, body_idx] = torch.where(
                buried, torch.maximum(hsr_max, d_hsr), torch.zeros_like(hsr_max)
            )

            self._prev_pen_rate[:, body_idx] = pen_rate
            self._prev_buried[:, body_idx] = buried

            # Assemble the world-frame force: normal up, friction + HSR against the planar motion.
            force_w = -(fric_mag + hsr_mag * hsr_active.float()).unsqueeze(1) * v_t_unit
            force_w[:, 2] += f_normal

            torque_w = torch.zeros_like(force_w)
            if self.cfg.apply_torque:
                torque_w = torch.cross(rel_contact, force_w, dim=1)

            forces_w[:, body_idx, :] = force_w
            torques_w[:, body_idx, :] = torque_w
            art.contact_forces[:, body_idx, :] = force_w

            # deepest-penetration bookkeeping (reset by the articulation on take-off)
            deepest = art.deepest_penetration_during_contact
            new_record = depth > deepest[:, body_idx, 3]
            deepest[new_record, body_idx, :3] = contact_w[new_record]
            deepest[new_record, body_idx, 3] = depth[new_record]

        return forces_w, torques_w


@configclass
class GranularConeModelCfg(SoftContactModelCfg):
    """Configuration for :class:`GranularConeModel` (Choi et al. 2023 granular-media model).

    Defaults follow Table S3 of the paper (which already includes the ``s_p = 2.0`` stiffness
    scaling used for the Raibo robot); the noted ranges are the paper's domain-randomization
    ranges, applied there per environment at episode reset.
    """

    class_type: type[SoftContactModel] = GranularConeModel

    sigma_flat_init: float = 1.0e6
    """Flat-surface resistive stress ``sigma_flat`` [N/m^3] (paper range: 1.0–10.0 MN/m^3).

    Together with :attr:`sigma_cone_init` this sets the depth-dependency of the ground
    stiffness — the dominant factor for how deep the feet sink."""

    sigma_cone_init: float = 0.5e6
    """Conical-surface resistive stress ``sigma_cone`` [N/m^3] (paper range: 0.15–0.6 MN/m^3)."""

    friction_coeff_init: float = 0.8
    """Kinetic Coulomb friction coefficient ``mu`` [-] (paper range: 0.3–1.0)."""

    volume_fraction_init: float = 0.57
    """Granular packing fraction ``phi`` [-] (paper range: 0.55–0.64); scales the added mass."""

    shear_band_angle_init: float = math.radians(60.0)
    """Shear band angle ``theta`` of the jammed cone [rad] (paper range: 50°–80°)."""

    surrounding_mass_scaling_init: float = 2.7
    """Surrounding mass scaling ``c_g`` [-] (paper range: 1.0–5.0); scales the added mass."""

    inertial_drag_scaling_init: float = 17.2
    """Inertial drag scaling ``c_d`` [-] (paper range: 5.0–35.0); scales the ``zdot^2`` drag."""

    hsr_stiffness_init: float = 160.0
    """Horizontal stroke resistive stiffness ``k_h`` [N/m] (paper range: 160–1600)."""

    hsr_damping_init: float = 1.0
    """Horizontal stroke resistive damping ``b_h`` [N·s/m] (paper range: 1.0–6.0)."""

    grain_density: float = 1000.0
    """Grain density ``rho`` [kg/m^3]; not randomized in the paper (same effect as the scalings)."""

    recruitment_rate: float = 2.0
    """Cone recruitment rate ``nu`` [-]: how fast the jammed cone narrows with depth."""

    crater_radius: float = 0.05
    """Impact-crater bottom radius ``r_c`` [m] for the HSR geometry."""

    crater_incline_angle: float = math.radians(45.0)
    """Impact-crater incline angle ``gamma_c`` [rad] for the HSR geometry."""

    hsr_depth_scaling: float = 1.0
    """HSR depth-dependency scaling ``beta_d`` [-] (``F_HSR = k_h * (d_HSR + beta_d * z) + ...``).

    The paper introduces this factor but does not publish its value; ``1.0`` makes the
    depth term enter the stroke distance one-to-one."""

    deformation_offset: float = 1.0e-4
    """Plastic-deformation offset ``epsilon_f`` [m].

    The reaction is exerted while ``z >= z_max - epsilon_f``; without this relaxation the foot
    only ever feels force strictly below its deepest point and sinks indefinitely (paper S11)."""

    friction_transition_speed: float = 0.05
    """Tangential speed [m/s] over which the smoothed kinetic friction ramps to full Coulomb.

    Regularizes the friction direction near zero slip (this implementation applies explicit
    forces instead of solving the paper's impulse-level friction cone)."""

    include_inertial_forces: bool = True
    """Whether to include the inertial drag (``c_d * dm_a/dz * zdot^2``) and added-mass
    (``m_a * zddot``) terms. ``False`` reproduces the paper's quasistatic ablation (Env-Quasistatic)."""


class MixedModel(SoftContactModel):
    """Composite that runs several soft-contact models side by side, one per env partition.

    The **soft** environments (those selected by
    :attr:`~lunarleaper_isaaclab.assets.soft_contact.SoftContactArticulationCfg.soft_env_fraction`
    / ``soft_env_ids``) are partitioned among the configured sub-models by :attr:`MixedModelCfg.fractions`;
    rigid environments are excluded from the partition (their :attr:`model_env_index` is ``-1``),
    so the fractions hold exactly over the envs that actually feel soft contact. Each soft env is
    permanently assigned one sub-model for the run, every sub-model computes its wrench, and the
    results — including the contact bookkeeping (:attr:`contact_forces`, :attr:`current_depth`,
    :attr:`deepest_penetration_during_contact`) — are blended by the per-env assignment masks.
    This lets a single policy train against several ground models at once (e.g. rigid + 3D
    granular + 2D granular + cohesive powder in one run).

    Each sub-model's parameter-init scalars (``soil_scaling_factor_init``, ``rho_init``,
    ``lateral_anchor_init``, ``spring_stiffness``/``spring_damping``) are seeded into the articulation's per-(env, body)
    tensors **for that model's envs only**. Note that a reset-mode randomization event (e.g.
    ``randomize_rft_soil_scaling``) overwrites these seeds with its own range for every env it
    touches, regardless of the assigned model.

    When every sub-model is an RFT model the mix runs as one :class:`RFTSurfaceBatch` launch with
    the per-env model selector, so each environment evaluates only its own model. Otherwise the
    sub-models run one after another over all environments and are masked afterwards, at the sum
    of their costs.
    """

    cfg: MixedModelCfg

    model_env_index: torch.Tensor
    """Which sub-model each environment is assigned to; shape ``[num_envs]``, long.

    ``-1`` for rigid environments (outside the soft partition)."""

    def initialize(self):
        """Instantiate the sub-models, build the env partition and seed per-model parameters."""
        art = self._articulation
        if not self.cfg.models:
            raise ValueError("MixedModelCfg.models must contain at least one model cfg.")
        for sub_cfg in self.cfg.models:
            if sub_cfg.class_type is None or isinstance(sub_cfg, MixedModelCfg):
                raise ValueError(f"MixedModelCfg.models entries must be concrete model cfgs, got {sub_cfg!r}.")

        num_models = len(self.cfg.models)
        fractions = self.cfg.fractions
        if fractions is None:
            fractions = [1.0 / num_models] * num_models
        if len(fractions) != num_models or any(f < 0.0 for f in fractions) or sum(fractions) <= 0.0:
            raise ValueError(f"MixedModelCfg.fractions must be {num_models} non-negative weights, got {fractions}.")
        total = sum(fractions)
        cum = torch.tensor([sum(fractions[: i + 1]) / total for i in range(num_models)], device=art.device)

        # Low-discrepancy (golden-ratio) assignment over the SOFT envs only: deterministic,
        # spreads every model evenly across the env indices — and therefore the terrain grid —
        # for any fractions, and keeps the fractions exact among the envs that actually feel
        # soft contact. Rigid envs stay at -1.
        num_envs = art.num_instances
        soft_ids = torch.nonzero(art.soft_env_mask, as_tuple=False).squeeze(-1)
        self.model_env_index = torch.full((num_envs,), -1, dtype=torch.long, device=art.device)
        if len(soft_ids) > 0:
            u = torch.frac(torch.arange(len(soft_ids), device=art.device, dtype=torch.float64) * 0.6180339887498949)
            self.model_env_index[soft_ids] = torch.searchsorted(cum.double(), u, right=True).clamp(max=num_models - 1)
        self._model_masks = [
            (self.model_env_index == m).float().view(-1, 1, 1) for m in range(num_models)
        ]  # (E, 1, 1) each

        # Instantiate sub-models and seed their parameter-init scalars into the model's envs.
        self._models = []
        for m, sub_cfg in enumerate(self.cfg.models):
            if isinstance(sub_cfg, RFT3DModelCfg):
                if not self.cfg.anchoring:
                    sub_cfg = sub_cfg.replace(
                        static_bearing=False, unloading_rebound=0.0, lookahead_time=0.0, lateral_anchor_init=0.0
                    )
                if not self.cfg.slope_weakening:
                    sub_cfg = sub_cfg.replace(repose_angle=0.0)
            env_mask = self.model_env_index == m
            if hasattr(sub_cfg, "soil_scaling_factor_init"):
                art.soil_scaling_factor[env_mask] = sub_cfg.soil_scaling_factor_init
            if hasattr(sub_cfg, "rho_init"):
                art.rho[env_mask] = sub_cfg.rho_init
            art.lateral_anchor[env_mask] = getattr(sub_cfg, "lateral_anchor_init", 0.0)
            if hasattr(sub_cfg, "spring_stiffness"):
                art.spring_stiffness[env_mask] = sub_cfg.spring_stiffness
            if hasattr(sub_cfg, "spring_damping"):
                art.spring_damping[env_mask] = sub_cfg.spring_damping
            model = sub_cfg.class_type(sub_cfg, art)
            model.initialize()
            if hasattr(model, "_model_kind_t"):
                model._model_kind_t[~env_mask] = rft_fused_kernel.KIND_SKIP
            self._models.append(model)

        counts = [int((self.model_env_index == m).sum()) for m in range(num_models)]
        names = [type(c).__name__ for c in self.cfg.models]
        print(
            f"[SoftContactArticulation] Mixed contact models: {dict(zip(names, counts))} over"
            f" {len(soft_ids)} soft envs ({num_envs - len(soft_ids)} rigid)."
        )

        self._batch = None
        if art.num_rft_bodies > 0 and all(isinstance(m, RFT3DModel) for m in self._models):
            self._batch = RFTSurfaceBatch(art)
            kind = torch.full((num_envs,), rft_fused_kernel.KIND_SKIP, dtype=torch.int32, device=art.device)
            torque = torch.zeros((num_envs,), dtype=torch.int32, device=art.device)
            for m, model in enumerate(self._models):
                env_mask = self.model_env_index == m
                kind[env_mask] = model._fused_kind
                torque[env_mask] = int(model.cfg.apply_torque)
            self._model_kind_t, self._model_kind = _per_env_int32(kind)
            self._apply_torque_t, self._apply_torque = _per_env_int32(torque)
            self._lookahead_time = max(float(getattr(model.cfg, "lookahead_time", 0.0)) for model in self._models)
            self._unload_rebound = max(float(getattr(model.cfg, "unloading_rebound", 0.0)) for model in self._models)
            self._static_bearing = any(getattr(model.cfg, "static_bearing", False) for model in self._models)
            self._repose_angle = max(float(getattr(model.cfg, "repose_angle", 0.0)) for model in self._models)
            for model in self._models:
                model._batch = self._batch  # one soil memory for the fused and the per-body paths

    def reset(self, env_ids: torch.Tensor | slice | None = None):
        """Forward the reset to every sub-model.

        Args:
            env_ids: Environment indices to reset, or ``None`` for all environments.
        """
        for model in self._models:
            model.reset(env_ids)
        if getattr(self, "_batch", None) is not None:
            self._batch.reset(slice(None) if env_ids is None else env_ids)

    def compute_wrench(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the wrench of every environment's own sub-model.

        RFT-only mixes go through one fused launch. Otherwise each sub-model writes the
        articulation's bookkeeping buffers for **all** envs; the per-env-correct rows are captured
        after each sub-model runs and written back once at the end, so downstream consumers
        (``ground_time`` update, terminations) see each env's own model.

        Returns:
            ``(forces_w, torques_w)`` net force and torque per body in the WORLD frame, each of
            shape ``[num_envs, num_bodies, 3]``.
        """
        art = self._articulation
        if self._batch is not None and not art.cfg.uses_penetration_grid and not art.cfg.debug_mode:
            return self._batch.launch(
                self._model_kind,
                self._apply_torque,
                self._static_bearing,
                self._lookahead_time,
                self._unload_rebound,
                self._repose_angle,
            )
        forces_w = torch.zeros((art.num_instances, art.num_bodies, 3), device=art.device)
        torques_w = torch.zeros((art.num_instances, art.num_bodies, 3), device=art.device)
        contact_forces = torch.zeros_like(art.contact_forces)
        current_depth = torch.zeros_like(art.current_depth)
        deepest = torch.zeros_like(art.deepest_penetration_during_contact)

        for model, mask in zip(self._models, self._model_masks):
            f, t = model.compute_wrench()
            forces_w += f * mask
            torques_w += t * mask
            contact_forces += art.contact_forces * mask
            current_depth += art.current_depth * mask.view(-1, 1)
            deepest += art.deepest_penetration_during_contact * mask

        art.contact_forces.copy_(contact_forces)
        art.current_depth.copy_(current_depth)
        art.deepest_penetration_during_contact.copy_(deepest)
        return forces_w, torques_w


@configclass
class MixedModelCfg(SoftContactModelCfg):
    """Configuration for :class:`MixedModel` (per-env mix of several soft-contact models)."""

    class_type: type[SoftContactModel] = MixedModel

    models: list[SoftContactModelCfg] = []
    """The sub-model configurations to mix (concrete cfgs; nesting another mix is not allowed)."""

    fractions: list[float] | None = None
    """Relative fraction of environments assigned to each sub-model.

    Same length as :attr:`models`; weights are normalized. ``None`` (default) splits evenly. The
    assignment is deterministic and evenly strided across the env indices (and therefore the
    terrain grid), and is static for the run."""

    anchoring: bool = True
    """Give the RFT sub-models their static branch (bearing fade, lateral anchor, look-ahead);
    ``False`` zeroes it for every RFT sub-model."""

    slope_weakening: bool = True
    """Keep the RFT sub-models' Coulomb slope weakening (:attr:`RFT3DModelCfg.repose_angle`);
    ``False`` makes them blind to the slope."""
