# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Waypoint steering of ``collect_falls.py`` (torch only, no simulator), so that robots cross the middle of their tile
instead of drifting along its border strips.

All positions are relative to the tile centre (x, y). A robot walks spawn -> via -> rim -> via -> rim ...: a *via* point
is uniform in the centre square of half width ``centre_half``; a *rim* point lies on the boundary of the inset square of
half width ``half`` (the tile minus its margin), in the direction of travel +-``jitter`` seen from the via point (on an
incline: along +-x, up or down the slope). Every leg therefore passes the centre, and the robot turns around inside the
inset square. The forward speed ``v`` comes from the caller's schedule; this file only steers.
"""

import math

import torch


def inset_half(tile_size: float, margin: float | None = None) -> float:
    """Half side [m] of the inset square: the tile minus ``margin`` (default max(1 m, 0.15 x tile size)) per side."""
    return tile_size / 2.0 - (max(1.0, 0.15 * tile_size) if margin is None else margin)


def draw_via(n: int, centre_half: float, device, gen=None) -> torch.Tensor:
    """``n`` via points uniform in the centre square [n, 2]."""
    return (torch.rand(n, 2, device=device, generator=gen) * 2.0 - 1.0) * centre_half


def rim_point(frm: torch.Tensor, direction: torch.Tensor, half: float) -> torch.Tensor:
    """Where the ray from ``frm`` (inside the square of half width ``half``) along ``direction`` leaves it [n, 2]."""
    safe = torch.where(direction.abs() < 1e-6, torch.full_like(direction, 1e-6), direction)
    t = (torch.sign(safe) * half - frm) / safe
    return frm + direction * t.amin(dim=1, keepdim=True)


def far_rim(prev, via, half: float, jitter: float, gen=None, along_x: bool = False) -> torch.Tensor:
    """The next rim point from ``via``, arrived from ``prev``: the travel direction +-``jitter`` [rad] (``along_x``: the
    direction is +x or -x by the sign of the travel's x part, on an incline)."""
    travel = via - prev
    angle = torch.atan2(travel[:, 1], travel[:, 0])
    if along_x:
        angle = torch.where(travel[:, 0] >= 0, torch.zeros_like(angle), torch.full_like(angle, math.pi))
    angle = angle + (torch.rand(angle.shape, device=angle.device, generator=gen) * 2.0 - 1.0) * jitter
    return rim_point(via, torch.stack([angle.cos(), angle.sin()], dim=1), half)


def init_state(rel: torch.Tensor, centre_half: float, gen=None) -> dict:
    """Start: from the spawn point ``rel`` [n, 2] to a first via point."""
    return {
        "wp": draw_via(len(rel), centre_half, rel.device, gen),
        "prev": rel.clone(),
        "stage": torch.zeros(len(rel), dtype=torch.long, device=rel.device),  # 0: heading to a via, 1: to a rim
    }


def step_waypoints(state: dict, rel, radius, centre_half, half, jitter=math.radians(30.0), gen=None, along_x=False):
    """The state after the robots at ``rel`` [n, 2] have (or have not) reached their waypoint (within ``radius``)."""
    reached = (state["wp"] - rel).norm(dim=1) < radius
    to_rim = (reached & (state["stage"] == 0)).unsqueeze(1)
    to_via = (reached & (state["stage"] == 1)).unsqueeze(1)
    rim = far_rim(state["prev"], state["wp"], half, jitter, gen, along_x)
    via = draw_via(len(rel), centre_half, rel.device, gen)
    return {
        "wp": torch.where(to_rim, rim, torch.where(to_via, via, state["wp"])),
        "prev": torch.where(reached.unsqueeze(1), state["wp"], state["prev"]),
        "stage": torch.where(reached, 1 - state["stage"], state["stage"]),
    }


def command(rel, heading, wp, v, k_yaw: float, wz_max: float, slow_deg: float = 60.0, slow: float = 0.3):
    """Forward speed and yaw rate towards the waypoint: yaw rate = clip(``k_yaw`` x heading error, +-``wz_max``); the
    speed ``v`` is scaled by ``slow`` while the error is above ``slow_deg``; a robot with ``v`` = 0 stands (yaw 0)."""
    to_wp = wp - rel
    error = torch.atan2(to_wp[:, 1], to_wp[:, 0]) - heading
    error = torch.atan2(error.sin(), error.cos())
    wz = (k_yaw * error).clamp(-wz_max, wz_max)
    vx = v * torch.where(error.abs() > math.radians(slow_deg), torch.full_like(error, slow), torch.ones_like(error))
    return vx, torch.where(v > 0, wz, torch.zeros_like(wz))
