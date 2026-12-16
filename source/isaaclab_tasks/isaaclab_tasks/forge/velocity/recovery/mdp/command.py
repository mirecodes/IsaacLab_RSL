# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity command scaled down by the danger level.

:attr:`RiskScaledVelocityCommand.command` returns :math:`v_{eff} = (1 - d)\\, v_{cmd}`, so every term that reads the
command through ``get_command`` (velocity tracking, the ``feet_air_time`` gate, the joint-pose fade, the terrain
particle filter) uses the reduced command. The stored command :math:`v_{cmd}` itself is never written, so the scale
does not compound between resamples. The policy observes :math:`v_{cmd}` (:func:`raw_command`) and the signals, and
has to learn the reduction itself.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass

from .signals import EVENT

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class RiskScaledVelocityCommand(UniformVelocityCommand):
    """:class:`UniformVelocityCommand` whose :attr:`command` is scaled by :math:`1 - d`."""

    cfg: RiskScaledVelocityCommandCfg

    @property
    def raw_command(self) -> torch.Tensor:
        """The sampled command :math:`v_{cmd}` (base frame), shape ``(N, 3)``."""
        return self.vel_command_b

    @property
    def command(self) -> torch.Tensor:
        """:math:`v_{eff} = (1 - d)\\, v_{cmd}`; :math:`v_{cmd}` before the signal event exists."""
        try:
            signals = self._env.event_manager.get_term_cfg(self.cfg.signal_event).func
        except (AttributeError, KeyError, ValueError):
            return self.vel_command_b
        return self.vel_command_b * (1.0 - signals.danger()).unsqueeze(1)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        if self.cfg.rehearsal_share <= 0.0:
            return
        # rehearsal robots (the first share of the env indices, as ``rehearsal.rehearsal_envs``): the base walker's
        # commands instead of this task's narrow forward range
        ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        ids = ids[ids < round(self.cfg.rehearsal_share * self.num_envs)]
        for column, (low, high) in enumerate(self.cfg.rehearsal_ranges):
            self.vel_command_b[ids, column] = low + torch.rand(len(ids), device=self.device) * (high - low)


@configclass
class RiskScaledVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = RiskScaledVelocityCommand

    signal_event: str = EVENT
    """Name of the :class:`~.signals.recovery_signals` event term."""

    rehearsal_share: float = 0.0
    """Share of the robots that rehearse the base walking task (no faults, :attr:`rehearsal_ranges`)."""

    rehearsal_ranges: tuple = ((-1.0, 1.5), (-1.0, 1.0), (-1.0, 1.0))
    """(v_x [m/s], v_y [m/s], w_z [rad/s]) ranges of the rehearsal robots: the blind walker's task, forward up to its
    cap on the hardest tiles."""


def raw_command(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """Observation: the unscaled command :math:`v_{cmd}`, shape ``(N, 3)`` (replaces ``generated_commands``)."""
    return env.command_manager.get_term(command_name).raw_command
