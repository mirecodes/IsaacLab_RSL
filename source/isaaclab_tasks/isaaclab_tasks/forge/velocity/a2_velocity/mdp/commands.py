# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity commands: speed capped while turning (steering environment) or by the terrain difficulty."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass


class SteeringVelocityCommand(UniformVelocityCommand):
    """Uniform velocity command whose planar speed is capped while turning.

    Walking an arc of radius ``|v| / |w_z|`` needs the centripetal acceleration ``|v_xy| |w_z|``. Commands above
    ``max_centripetal_acc`` are scaled down in ``v_xy`` (keeping ``w_z``), so fast turns come with slow walking.
    """

    cfg: SteeringVelocityCommandCfg

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        cmd = self.vel_command_b[env_ids]
        # scale = min(1, a_max / (|v_xy| |w_z|))
        demand = cmd[:, :2].norm(dim=1) * cmd[:, 2].abs()
        scale = (self.cfg.max_centripetal_acc / demand.clamp(min=1e-6)).clamp(max=1.0)
        cmd[:, :2] *= scale.unsqueeze(1)
        self.vel_command_b[env_ids] = cmd


@configclass
class SteeringVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for :class:`SteeringVelocityCommand`."""

    class_type: type = SteeringVelocityCommand

    max_centripetal_acc: float = 0.5
    """Upper bound on ``|v_xy| |w_z|`` [m/s^2] of a sampled command."""


class TerrainCappedVelocityCommand(UniformVelocityCommand):
    """Uniform velocity command whose forward speed is capped by the difficulty of the robot's tile (user's design,
    2026-11-29).

    The forward speed is drawn from ``[lin_vel_x[0], min(lin_vel_x[1], cap)]`` with
    ``cap = max_lin_vel_x_easy + level * (max_lin_vel_x_hard - max_lin_vel_x_easy)``, where ``level`` (0 easiest, 1
    hardest) is the ``env_level`` of the particle-filter curriculum term ``curriculum_term``. The curriculum manager
    assigns the tile before the command manager resamples at a reset, so the cap matches the new tile.

    For the speed curriculum it also pools, every step, the tracking kernel ``exp(-|v_cmd,xy - v_xy|^2 / std^2)`` of
    the robots commanded near the top of the range (``v_cmd,x >= fast_fraction * lin_vel_x[1]``) on easy tiles
    (``env_level <= easy_level``) into :attr:`fast_sum` / :attr:`fast_steps`; the curriculum reads and clears them.
    """

    cfg: TerrainCappedVelocityCommandCfg

    def __init__(self, cfg: TerrainCappedVelocityCommandCfg, env):
        super().__init__(cfg, env)
        self.fast_sum = torch.zeros((), device=self.device)
        self.fast_steps = torch.zeros((), device=self.device)

    def _level(self) -> torch.Tensor:
        manager = self._env.curriculum_manager
        return manager._term_cfgs[manager.active_terms.index(self.cfg.curriculum_term)].func.env_level

    def _update_metrics(self):
        super()._update_metrics()
        fast = (self.vel_command_b[:, 0] >= self.cfg.fast_fraction * self.cfg.ranges.lin_vel_x[1]) & (
            self._level() <= self.cfg.easy_level
        )
        error = (self.vel_command_b[:, :2] - self.robot.data.root_lin_vel_b.torch[:, :2]).square().sum(1)
        self.fast_sum += (torch.exp(-error / self.cfg.tracking_std**2) * fast).sum()
        self.fast_steps += fast.sum()

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        level = self._level()[ids]
        cap = self.cfg.max_lin_vel_x_easy + level * (self.cfg.max_lin_vel_x_hard - self.cfg.max_lin_vel_x_easy)
        low, high = self.cfg.ranges.lin_vel_x
        high = torch.minimum(cap, torch.full_like(cap, high))
        self.vel_command_b[ids, 0] = low + torch.rand_like(cap) * (high - low)
        if self.cfg.rel_slow_envs > 0.0:
            # slow walk: planar speed U(0, slow_speed_max) in a uniform direction (yaw command as drawn above)
            slow = ids[torch.rand_like(cap) < self.cfg.rel_slow_envs]
            speed = torch.rand(len(slow), device=self.device) * self.cfg.slow_speed_max
            angle = torch.rand(len(slow), device=self.device) * 2.0 * torch.pi
            self.vel_command_b[slow, 0] = speed * torch.cos(angle)
            self.vel_command_b[slow, 1] = speed * torch.sin(angle)


@configclass
class TerrainCappedVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for :class:`TerrainCappedVelocityCommand`."""

    class_type: type = TerrainCappedVelocityCommand

    curriculum_term: str = "terrain_particle_filter"
    """Name of the particle-filter curriculum term that holds each env's tile difficulty."""

    max_lin_vel_x_easy: float = 2.5
    """Forward-speed cap [m/s] on the easiest tiles."""

    max_lin_vel_x_hard: float = 1.5
    """Forward-speed cap [m/s] on the hardest tiles."""

    rel_slow_envs: float = 0.0
    """Share of the resampled commands drawn as a slow walk instead (2026-12-16): a uniform box puts only ~4 % of the
    planar commands below 0.3 m/s, where the default walker fell most. Standing robots stay ``rel_standing_envs``."""

    slow_speed_max: float = 0.4
    """Upper end [m/s] of the planar speed of a slow-walk command."""

    fast_fraction: float = 0.8
    """Commands at or above this share of ``lin_vel_x[1]`` count as fast for the speed curriculum."""

    easy_level: float = 0.3
    """Tiles up to this difficulty count as easy for the speed curriculum (the terrain is not the limit there)."""

    tracking_std: float = 0.5
    """Width [m/s] of the tracking kernel, the stock ``track_lin_vel_xy_exp`` std."""
