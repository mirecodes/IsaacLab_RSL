# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity command of Unitree's A2 velocity task (``src/tasks/velocity/mdp/velocity_command.py`` of
unitree_rl_mjlab, commit 9a8e131)."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass


class DeadbandVelocityCommand(UniformVelocityCommand):
    """Uniform velocity command whose small samples become a zero command.

    A sample with ``|v_xy| + |w_z| <= deadband`` is set to zero, so no command falls between standing and the
    threshold at which the gait terms switch on. With a heading command the yaw rate is recomputed every step from
    the heading error, as in the parent class.
    """

    cfg: DeadbandVelocityCommandCfg

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        cmd = self.vel_command_b[env_ids]
        active = torch.linalg.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2]) > self.cfg.deadband
        self.vel_command_b[env_ids] = cmd * active.unsqueeze(1)


@configclass
class DeadbandVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for :class:`DeadbandVelocityCommand`."""

    class_type: type = DeadbandVelocityCommand

    deadband: float = 0.1
    """Largest ``|v_xy| + |w_z|`` [m/s + rad/s] of a sample that is replaced by a zero command."""
