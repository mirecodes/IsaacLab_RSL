# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Ray-cast pattern of the foot-height sensor (mjlab's ``RingPatternCfg.single_ring``)."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from isaaclab.sensors.ray_caster.patterns import PatternBaseCfg
from isaaclab.utils import configclass


def ring_pattern(cfg: RingPatternCfg, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Downward rays evenly spaced on one circle. Copied from ``a2_velocity/mdp/patterns.py`` and cut to one ring."""
    angles = torch.arange(cfg.num_points, device=device) * (2.0 * math.pi / cfg.num_points)
    ray_starts = torch.stack((cfg.radius * torch.cos(angles), cfg.radius * torch.sin(angles), 0.0 * angles), dim=-1)
    ray_directions = torch.zeros_like(ray_starts)
    ray_directions[:, 2] = -1.0
    return ray_starts, ray_directions


@configclass
class RingPatternCfg(PatternBaseCfg):
    """Configuration for :func:`ring_pattern`."""

    func: Callable = ring_pattern

    radius: float = 0.03
    """Circle radius [m]."""

    num_points: int = 6
    """Number of rays on the circle."""
