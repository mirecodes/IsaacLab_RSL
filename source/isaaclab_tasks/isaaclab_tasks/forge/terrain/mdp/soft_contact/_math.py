# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pure numpy kinematics helpers for the Chrono CRM co-simulation client.

Deliberately free of torch / Isaac Sim imports so the math is unit-testable in a bare Python
environment (numpy only). All functions take and return ``numpy.ndarray`` (float64) and are
vectorized over a leading batch axis (e.g. the foot axis ``F``).
"""

from __future__ import annotations

import numpy as np


def quat_rotate_xyzw(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate vectors by quaternions given in ``(x, y, z, w)`` order.

    Args:
        quat: Unit quaternions in ``(x, y, z, w)``, shape ``[..., 4]``.
        vec: Vectors to rotate, shape ``[..., 3]``.

    Returns:
        The rotated vectors, shape ``[..., 3]``.
    """
    quat = np.asarray(quat, dtype=np.float64)
    vec = np.asarray(vec, dtype=np.float64)
    q_vec = quat[..., :3]
    q_w = quat[..., 3:4]
    # v' = v + w * t + q_vec x t, with t = 2 * (q_vec x v)
    t = 2.0 * np.cross(q_vec, vec)
    return vec + q_w * t + np.cross(q_vec, t)


def quat_xyzw_to_wxyz(quat: np.ndarray) -> np.ndarray:
    """Reorder quaternions from ``(x, y, z, w)`` to ``(w, x, y, z)``.

    Args:
        quat: Quaternions in ``(x, y, z, w)``, shape ``[..., 4]``.

    Returns:
        The same quaternions in ``(w, x, y, z)``, shape ``[..., 4]``.
    """
    quat = np.asarray(quat, dtype=np.float64)
    return quat[..., [3, 0, 1, 2]]


def foot_center_kinematics(
    link_pos: np.ndarray,
    link_quat_xyzw: np.ndarray,
    link_lin_vel: np.ndarray,
    link_ang_vel: np.ndarray,
    center_local: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the foot-center position and linear velocity from the link state.

    The foot center is a point rigidly attached to the link at ``center_local`` (link frame), so
    ``p_f = p_l + R @ r_local`` and ``v_f = v_l + omega x (R @ r_local)``.

    Args:
        link_pos: Link origin positions in world frame [m], shape ``[F, 3]``.
        link_quat_xyzw: Link orientations in ``(x, y, z, w)``, shape ``[F, 4]``.
        link_lin_vel: Link origin linear velocities in world frame [m/s], shape ``[F, 3]``.
        link_ang_vel: Link angular velocities in world frame [rad/s], shape ``[F, 3]``.
        center_local: Foot-center offsets in the link frame [m], shape ``[F, 3]``.

    Returns:
        ``(foot_pos, foot_lin_vel)`` world-frame foot-center positions [m] and linear velocities
        [m/s], each of shape ``[F, 3]``.
    """
    link_pos = np.asarray(link_pos, dtype=np.float64)
    link_lin_vel = np.asarray(link_lin_vel, dtype=np.float64)
    link_ang_vel = np.asarray(link_ang_vel, dtype=np.float64)
    rel = quat_rotate_xyzw(link_quat_xyzw, center_local)
    foot_pos = link_pos + rel
    foot_lin_vel = link_lin_vel + np.cross(link_ang_vel, rel)
    return foot_pos, foot_lin_vel


def shift_torque_to_link(
    force: np.ndarray,
    torque_about_foot: np.ndarray,
    foot_pos: np.ndarray,
    link_pos: np.ndarray,
) -> np.ndarray:
    """Shift a wrench's torque from the foot center to the link origin.

    The net force is application-point independent; the moment picks up the lever arm of the
    force: ``tau_link = tau_foot + (p_foot - p_link) x force``.

    Args:
        force: Net contact forces in world frame [N], shape ``[F, 3]``.
        torque_about_foot: Torques about the foot centers in world frame [N·m], shape ``[F, 3]``.
        foot_pos: Foot-center positions in world frame [m], shape ``[F, 3]``.
        link_pos: Link origin positions in world frame [m], shape ``[F, 3]``.

    Returns:
        The torques about the link origins in world frame [N·m], shape ``[F, 3]``.
    """
    force = np.asarray(force, dtype=np.float64)
    torque_about_foot = np.asarray(torque_about_foot, dtype=np.float64)
    lever = np.asarray(foot_pos, dtype=np.float64) - np.asarray(link_pos, dtype=np.float64)
    return torque_about_foot + np.cross(lever, force)
