# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Curriculum on the observed-signal noise: it grows with training (the user, 2026-11-30)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .signals import EVENT

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def signal_noise(
    env: ManagerBasedRLEnv,
    env_ids,
    start: float = 0.3,
    end: float = 1.0,
    ramp_steps: int = 4800,
    event_name: str = EVENT,
) -> float:
    """Noise scale :math:`c = s + (e - s) \\min(t / T, 1)`, :math:`t` the policy steps of this process
    (``common_step_counter``), :math:`T` = ``ramp_steps``; written to the signal event's ``noise_scale``. Logged."""
    progress = min(env.common_step_counter / max(ramp_steps, 1), 1.0)
    scale = start + (end - start) * progress
    env.event_manager.get_term_cfg(event_name).params["noise_scale"] = scale
    return scale
