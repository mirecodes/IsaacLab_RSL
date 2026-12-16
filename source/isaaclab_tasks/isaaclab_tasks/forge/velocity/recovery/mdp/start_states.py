# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Start every episode mid-walk: a state recorded from the base robust policy (the user, 2026-11-30: the recovery
policy takes over from whatever pose the walking robot is in).

The bank (``scripts/forge/recovery/record_states.py``) is a ``torch.save`` dict of tensors over :math:`M` states::

    joint_names  list[str]          articulation order, checked against the robot
    joint_pos    (M, J)             [rad]
    joint_vel    (M, J)             [rad/s]
    roll, pitch  (M,)               base orientation without its yaw [rad]
    lin_vel_b    (M, 3)             base linear velocity, base frame [m/s]
    ang_vel_b    (M, 3)             base angular velocity, base frame [rad/s]
    height       (M,)               base z above the lowest foot origin [m]
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import EventTermCfg


class reset_from_state_bank(ManagerTermBase):
    """Reset event, after the stock root and joint resets: with probability ``p_bank`` overwrite them with a random
    bank state.

    Placement: the env origin plus ``U(-xy_range, xy_range)`` in x and y, a random yaw, and the base at the recorded
    height above the lowest foot origin plus ``height_margin`` above the origin's ground (the margin covers the foot
    radius and uneven tiles; the robot drops at most that far). Velocities are rotated from the base frame with the
    new orientation. Without a bank file the event does nothing (stock resets), and says so once.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        path = cfg.params["bank_path"]
        self.bank = None
        if path and os.path.isfile(path):
            bank = torch.load(path, map_location=env.device, weights_only=False)
            robot = env.scene[cfg.params.get("asset_cfg", SceneEntityCfg("robot")).name]
            assert list(bank["joint_names"]) == list(robot.joint_names), (
                f"bank joints {bank['joint_names']} differ from the robot's {robot.joint_names}"
            )
            self.bank = {k: v.to(env.device).float() for k, v in bank.items() if torch.is_tensor(v)}
            print(f"[recovery] start-state bank {path}: {len(self.bank['height'])} states", flush=True)
        else:
            print(f"[recovery] no start-state bank at '{path}': stock resets", flush=True)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor,
        bank_path: str,
        p_bank: float = 0.9,
        xy_range: float = 0.5,
        height_margin: float = 0.05,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> None:
        if self.bank is None:
            return
        # the first reset passes a slice over all envs
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=self.device)[env_ids if env_ids is not None else slice(None)]
        if len(env_ids) == 0:
            return
        ids = env_ids[torch.rand(len(env_ids), device=self.device) < p_bank]
        k = len(ids)
        if k == 0:
            return
        b = self.bank
        pick = torch.randint(len(b["height"]), (k,), device=self.device)
        yaw = (2.0 * torch.rand(k, device=self.device) - 1.0) * torch.pi
        quat = math_utils.quat_from_euler_xyz(b["roll"][pick], b["pitch"][pick], yaw)
        pos = env.scene.env_origins[ids].clone()
        pos[:, :2] += (2.0 * torch.rand(k, 2, device=self.device) - 1.0) * xy_range
        pos[:, 2] += b["height"][pick] + height_margin
        lin = math_utils.quat_apply(quat, b["lin_vel_b"][pick])
        ang = math_utils.quat_apply(quat, b["ang_vel_b"][pick])
        robot = env.scene[asset_cfg.name]
        robot.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=-1), env_ids=ids)
        robot.write_root_velocity_to_sim_index(root_velocity=torch.cat([lin, ang], dim=-1), env_ids=ids)
        robot.write_joint_position_to_sim_index(position=b["joint_pos"][pick], joint_ids=slice(None), env_ids=ids)
        robot.write_joint_velocity_to_sim_index(velocity=b["joint_vel"][pick], joint_ids=slice(None), env_ids=ids)
