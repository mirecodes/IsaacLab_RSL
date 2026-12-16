# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Left-right mirror data augmentation for the A2 walking tasks (RSL-RL ``RslRlSymmetryCfg``).

Mirror = reflection across the base x-z plane (y -> -y). Front-back mirroring is not used: A2 is not front-back
symmetric and the forward command range is asymmetric. Every transform is a signed permutation of one observation
term, ``out[i] = sign[i] * in[perm[i]]``, and is built at the first call from names, never from index lists:

* legs: ``FL <-> FR`` and ``RL <-> RR`` in every joint, body, sensor and ray-scanner name (:func:`mirror_name`);
* joints ``<leg>_hip_joint`` (abduction, axis +x on both sides in ``a2.urdf``): angle, velocity and target change
  sign (rotation about x is a pseudo-vector component, x does not move under the reflection but the sense of the
  rotation reverses); ``thigh`` and ``calf`` (axis +y, the reflection normal) keep their sign;
* vectors ``(x, y, z) -> (x, -y, z)``: base linear velocity, projected gravity, contact forces and normals, the force
  of the external wrench; pseudo-vectors ``(x, y, z) -> (-x, y, -z)``: base angular velocity, the torque of the wrench;
  commands ``(v_x, v_y, w_z) -> (v_x, -v_y, -w_z)``;
* per-foot / per-leg scalars (contact, friction, time since touch-down) are only swapped;
* foot rays: the foot blocks swap and the rays inside a block are permuted to the ray at the mirrored offset
  ``(x, -y)`` (from the scanners' pattern offsets).

A term without a handler, a group the observation manager does not know, or a term config that would break the
mirror (an offset-like modifier, asymmetric noise or clip on a sign-flipped term, a per-element scale) raises.

World-frame terms (``foot_contact_forces``, ``foot_contact_normals``): the augmentation is the reflection of the whole
world across the world x-z plane. A robot at yaw ``psi`` becomes its mirror image at yaw ``-psi``; its base-frame
terms transform by the body mirror above (they do not depend on yaw) and world-frame vectors flip y. Yaw is not
observed, so the y-flip is exact at every yaw; ``check_symmetry.py`` tests it with yaw ``psi`` against ``-psi``.

Use as ``RslRlSymmetryCfg(use_data_augmentation=True, data_augmentation_func=compute_symmetric_states)``.
"""

from __future__ import annotations

import re
import weakref
from collections.abc import Callable, Sequence
from typing import Any

import torch

__all__ = ["compute_symmetric_states", "mirror_name"]

_LEG_TOKEN = re.compile(r"(?<![A-Za-z])(FL|FR|RL|RR)(?![A-Za-z])")
_SWAP = {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"}
_JOINT = re.compile(r"^(FL|FR|RL|RR)_(hip|thigh|calf)_joint$")

# per-component signs under the reflection y -> -y
_VECTOR = (1.0, -1.0, 1.0)
_PSEUDO_VECTOR = (-1.0, 1.0, -1.0)
_COMMAND = (1.0, -1.0, -1.0)  # (v_x, v_y, w_z)

Map = tuple[list[int], list[float]]
"""A signed permutation: ``out[i] = sign[i] * in[perm[i]]``."""


def mirror_name(name: str) -> str:
    """Name of the left-right counterpart: the one leg token (FL, FR, RL, RR) of ``name`` is swapped."""
    tokens = _LEG_TOKEN.findall(name)
    if len(tokens) != 1:
        raise ValueError(f"'{name}' must contain exactly one leg token (FL, FR, RL, RR), found {tokens}.")
    return _LEG_TOKEN.sub(lambda m: _SWAP[m.group(1)], name)


def _t(x: Any) -> torch.Tensor:
    """Torch view of an asset or sensor data buffer (some expose ``.torch``)."""
    return getattr(x, "torch", x)


"""
Signed-permutation builders.
"""


def _entity_map(names: Sequence[str], signs: Sequence[float]) -> Map:
    """Map of a term laid out as ``[entity][component]``: entities swap with their mirror, components get ``signs``."""
    if len(set(names)) != len(names):
        raise ValueError(f"Entity names must be unique, got {list(names)}.")
    width = len(signs)
    perm, sign = [], []
    for name in names:
        source = list(names).index(mirror_name(name)) if mirror_name(name) in names else None
        if source is None:
            raise ValueError(f"'{name}' has no mirrored partner '{mirror_name(name)}' in {list(names)}.")
        perm += [source * width + c for c in range(width)]
        sign += list(signs)
    return perm, sign


def _fixed_map(signs: Sequence[float]) -> Map:
    """Map of a term that keeps its entry order and only flips signs."""
    return list(range(len(signs))), list(signs)


def _joint_map(joint_names: Sequence[str]) -> Map:
    """Joint map: swap left/right, negate the hip (abduction) joints."""
    for name in joint_names:
        if _JOINT.match(name) is None:
            raise ValueError(f"Unknown joint name '{name}': expected <FL|FR|RL|RR>_<hip|thigh|calf>_joint.")
    perm, _ = _entity_map(joint_names, (1.0,))
    sign = [-1.0 if _JOINT.match(name).group(2) == "hip" else 1.0 for name in joint_names]
    return perm, sign


def _ray_offsets(sensor: Any) -> torch.Tensor:
    """Ray start offsets (x, y) [m] in the scanner's (yaw-aligned) frame, including the sensor offset."""
    pattern = sensor.cfg.pattern_cfg
    starts, _ = pattern.func(pattern, "cpu")
    return starts[:, :2].double() + torch.tensor(sensor.cfg.offset.pos[:2], dtype=torch.float64)


def _ray_maps(env: Any, sensor_names: Sequence[str]) -> Map:
    """Map of foot-ray heights laid out as ``[foot scanner][ray]``.

    ``out[S][r] = in[mirror(S)][p]`` where ray ``p`` of the mirrored scanner sits at the offset ``(x, -y)`` of ray
    ``r`` of ``S``. Raises if a ray has no (or no unique) partner, i.e. if the pattern is not y-symmetric.
    """
    sensors = {name: env.scene.sensors[name] for name in sensor_names}
    offsets = {name: _ray_offsets(sensor) for name, sensor in sensors.items()}
    for name, sensor in sensors.items():
        if sensor.cfg.ray_alignment == "world":
            raise ValueError(f"Ray scanner '{name}' is world-aligned: a body-frame mirror says nothing about it.")
    perm: list[int] = []
    sizes = {name: len(offsets[name]) for name in sensor_names}
    starts, total = {}, 0
    for name in sensor_names:
        starts[name] = total
        total += sizes[name]
    for name in sensor_names:
        partner = mirror_name(name)
        if partner not in sensors:
            raise ValueError(f"Scanner '{name}' has no mirrored partner '{partner}' in {list(sensor_names)}.")
        for x, y in offsets[name].tolist():
            hit = ((offsets[partner] - torch.tensor([x, -y], dtype=torch.float64)).abs().sum(1) < 1e-6).nonzero()
            if len(hit) != 1:
                raise ValueError(
                    f"Ray at offset ({x:.4f}, {y:.4f}) of '{name}' has {len(hit)} partners at ({x:.4f}, {-y:.4f})"
                    f" in '{partner}': the pattern is not y-symmetric."
                )
            perm.append(starts[partner] + int(hit))
    return perm, [1.0] * len(perm)


def _body_names(env: Any, sensor_cfg: Any) -> list[str]:
    """Body names of a resolved ``SceneEntityCfg`` on a contact sensor, in the order of the observation."""
    names = list(env.scene.sensors[sensor_cfg.name].body_names)
    ids = sensor_cfg.body_ids
    return [names[i] for i in range(len(names))[ids]] if isinstance(ids, slice) else [names[i] for i in ids]


"""
Handlers: one per observation term name, returning the map of one block of the term.
"""


def _contact_scalar(env, cfg):
    return _entity_map(_body_names(env, cfg.params["sensor_cfg"]), (1.0,))


def _contact_world_vector(env, cfg):
    return _entity_map(_body_names(env, cfg.params["sensor_cfg"]), _VECTOR)


def _foot_friction(env, cfg):
    term_cfg = env.event_manager.get_term_cfg(cfg.params.get("event_name", "foot_friction"))
    asset_cfg = term_cfg.params["asset_cfg"]
    body_names = env.scene[asset_cfg.name].body_names
    return _entity_map([body_names[i] for i in asset_cfg.body_ids], (1.0,))


def _external_wrench(env, cfg):
    asset_cfg = cfg.params["asset_cfg"]
    if len(asset_cfg.body_ids) != 1:
        raise ValueError("external_wrench_b: expected one body (force 3 + torque 3).")
    # [force (vector), torque (pseudo-vector)]
    return _fixed_map(_VECTOR + _PSEUDO_VECTOR)


def _robot_joints(env, cfg):
    return _joint_map(list(env.scene["robot"].joint_names))


def _action_joints(env, cfg):
    terms = env.action_manager.active_terms
    if len(terms) != 1:
        raise ValueError(f"Expected one joint action term, found {terms}.")
    action_cfg = env.action_manager.get_term(terms[0]).cfg
    _, names = env.scene[action_cfg.asset_name].find_joints(action_cfg.joint_names, preserve_order=action_cfg.preserve_order)
    return _joint_map(list(names))


def _foot_rays(env, cfg):
    return _ray_maps(env, list(cfg.params["sensor_names"]))


_HANDLERS: dict[str, Callable[[Any, Any], Map]] = {
    # -- policy
    "base_lin_vel": lambda env, cfg: _fixed_map(_VECTOR),
    "base_ang_vel": lambda env, cfg: _fixed_map(_PSEUDO_VECTOR),
    "projected_gravity": lambda env, cfg: _fixed_map(_VECTOR),
    "velocity_commands": lambda env, cfg: _fixed_map(_COMMAND),
    "joint_pos": _robot_joints,
    "joint_vel": _robot_joints,
    "actions": _action_joints,
    # -- privileged
    "foot_contact": _contact_scalar,
    "foot_contact_forces": _contact_world_vector,
    "foot_contact_normals": _contact_world_vector,
    "foot_friction": _foot_friction,
    "leg_contact": _contact_scalar,
    "external_wrench": _external_wrench,
    # -- terrain (critic only)
    "foot_heights": _foot_rays,
    "time_since_touchdown": _contact_scalar,
    "joint_pos_history": _robot_joints,
}


"""
Tables.
"""


def _check_term_cfg(group: str, term: str, cfg: Any, sign: Sequence[float]) -> None:
    """Raise if the term's post-processing would not commute with the mirror."""
    where = f"observation term '{group}/{term}'"
    if getattr(cfg, "modifiers", None):
        raise ValueError(f"{where} has modifiers; they may not commute with the mirror.")
    noise = getattr(cfg, "noise", None)
    if noise is not None and not (
        getattr(noise, "operation", "add") == "add"
        and hasattr(noise, "n_min")
        and float(noise.n_min) == -float(noise.n_max)
    ):
        raise ValueError(f"{where} has noise that is not additive and symmetric about zero.")
    flips = any(s < 0 for s in sign)
    clip = getattr(cfg, "clip", None)
    if flips and clip and clip[0] != -clip[1]:
        raise ValueError(f"{where} flips signs but has an asymmetric clip {clip}.")
    scale = getattr(cfg, "scale", None)
    if scale is not None and torch.as_tensor(scale).numel() != 1:
        raise ValueError(f"{where} has a per-element scale; only a scalar scale commutes with the mirror.")


def _group_table(env: Any, group: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Signed permutation of a whole (concatenated) observation group, from the observation manager's layout."""
    manager = env.observation_manager
    if group not in manager.active_terms:
        raise KeyError(f"Observation group '{group}' is not in the observation manager {list(manager.active_terms)}.")
    perm: list[int] = []
    sign: list[float] = []
    for term, cfg, dim in zip(
        manager.active_terms[group], manager._group_obs_term_cfgs[group], manager.group_obs_term_dim[group]
    ):
        if term not in _HANDLERS:
            raise NotImplementedError(f"No mirror rule for observation term '{group}/{term}' ({tuple(dim)}).")
        if len(dim) != 1:
            raise ValueError(f"Observation term '{group}/{term}' must be flat, got shape {tuple(dim)}.")
        block_perm, block_sign = _HANDLERS[term](env, cfg)
        history = max(int(getattr(cfg, "history_length", 0) or 0), 1)
        if len(block_perm) * history != dim[0]:
            raise ValueError(
                f"Mirror rule of '{group}/{term}' covers {len(block_perm)} x {history} entries, term has {dim[0]}."
            )
        _check_term_cfg(group, term, cfg, block_sign)
        # history terms are [t-1 ... t] blocks of the same term: the map repeats per block
        offset = len(perm)
        for h in range(history):
            perm += [offset + h * len(block_perm) + p for p in block_perm]
            sign += block_sign
    if not manager._group_obs_concatenate[group]:
        raise ValueError(f"Observation group '{group}' is not concatenated; the augmentation needs flat groups.")
    device = env.device
    return torch.tensor(perm, dtype=torch.long, device=device), torch.tensor(sign, dtype=torch.float, device=device)


_TABLES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
"""Per-environment cache ``{"actions": (perm, sign), group: (perm, sign), ...}``; layouts do not change in a run."""


def _tables(env: Any, groups: Sequence[str]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    tables = _TABLES.setdefault(env, {})
    if "actions" not in tables:
        perm, sign = _action_joints(env, None)
        tables["actions"] = (
            torch.tensor(perm, dtype=torch.long, device=env.device),
            torch.tensor(sign, dtype=torch.float, device=env.device),
        )
        # the default pose must itself be mirror symmetric (hips +-0.1 rad), else q - q_default does not mirror
        default = _t(env.scene["robot"].data.default_joint_pos)
        jperm, jsign = _robot_joints(env, None)
        mirrored = default[:, jperm] * torch.tensor(jsign, device=default.device)
        if not torch.allclose(mirrored, default, atol=1e-6):
            raise ValueError("The default joint pose is not left-right symmetric; joint_pos_rel would not mirror.")
    for group in groups:
        if group not in tables:
            tables[group] = _group_table(env, group)
    return tables


def _apply(x: torch.Tensor, table: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    perm, sign = table
    if x.dim() != 2 or x.shape[1] != len(perm):
        raise ValueError(f"Expected a (batch, {len(perm)}) tensor, got {tuple(x.shape)}.")
    return x[:, perm] * sign


@torch.no_grad()
def compute_symmetric_states(env: Any, obs: Any = None, actions: torch.Tensor | None = None):
    """Original plus left-right mirrored observations and actions (batch size x2, originals first).

    Args:
        env: The environment (or its wrapper).
        obs: Observation groups (``TensorDict`` or dict of ``(batch, dim)`` tensors), or None.
        actions: Actions ``(batch, 12)``, or None.

    Returns:
        ``(obs_aug, actions_aug)``; an output is None when its input is None.
    """
    if obs is None and actions is None:
        return None, None
    env = getattr(env, "unwrapped", env)
    tables = _tables(env, list(obs.keys()) if obs is not None else [])

    obs_aug = None
    if obs is not None:
        groups = {g: torch.cat((obs[g], _apply(obs[g], tables[g])), dim=0) for g in obs.keys()}
        if hasattr(obs, "batch_size"):
            from tensordict import TensorDict

            obs_aug = TensorDict(groups, batch_size=[2 * obs.batch_size[0]], device=obs.device)
        else:
            obs_aug = groups
    actions_aug = None
    if actions is not None:
        actions_aug = torch.cat((actions, _apply(actions, tables["actions"])), dim=0)
    return obs_aug, actions_aug
