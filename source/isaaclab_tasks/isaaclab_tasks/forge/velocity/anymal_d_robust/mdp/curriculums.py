# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Curriculum terms for the Miki et al. 2022 teacher environment."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.managers import CurriculumTermCfg, ManagerTermBase

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class exponential_curriculum_factor(ManagerTermBase):
    """Scale selected reward weights and event ranges by ``c_k = c_0^(d^k)`` (Miki et al. 2022, Sec. S3).

    As in the paper, ``k`` counts training episodes: the number of completed episodes per environment,
    averaged over environments. ``c_k`` rises from ``c_0`` towards 1. Reward weights and event ranges
    are read from the config at construction and treated as the values at ``c = 1``.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._reward_weights = {
            name: env.reward_manager.get_term_cfg(name).weight for name in cfg.params["reward_terms"]
        }
        self._event_ranges = {
            (event, param): tuple(env.event_manager.get_term_cfg(event).params[param])
            for event, params in cfg.params["event_ranges"].items()
            for param in params
        }
        self._episodes_per_env = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        initial_factor: float,
        decay: float,
        reward_terms: list[str],
        event_ranges: dict[str, list[str]],
    ) -> float:
        # the curriculum manager runs on reset, once per finished episode of each env in env_ids
        if env.common_step_counter > 0:
            num_reset = env.num_envs if env_ids is None else len(env_ids)
            self._episodes_per_env += num_reset / env.num_envs
        factor = initial_factor ** (decay**self._episodes_per_env)
        for name, weight in self._reward_weights.items():
            term_cfg = env.reward_manager.get_term_cfg(name)
            term_cfg.weight = weight * factor
            env.reward_manager.set_term_cfg(name, term_cfg)
        for (event, param), (low, high) in self._event_ranges.items():
            env.event_manager.get_term_cfg(event).params[param] = (low * factor, high * factor)
        return factor


class lin_vel_x_curriculum(ManagerTermBase):
    """Raise the upper end of the forward-speed command range by ``step`` up to ``max_lin_vel_x`` [m/s] while the
    robots track the fastest commands well (Rudin et al. 2022's command curriculum; user's design, 2026-11-29,
    gate fixed 2026-11-30). Copied from
    ``forge/velocity/a2_velocity/mdp/curriculums.py``.

    The command term (a ``TerrainCappedVelocityCommand``) pools the per-step tracking kernel of robots commanded
    near the top of the range on easy tiles. Once per maximum episode length its mean is compared with ``threshold``;
    above it, the range grows. Judging only the fast commands keeps the range from growing while the robots stop at
    the top speed (the 2026-11-29 gate pooled all commands, mostly slow and well tracked, and grew ANYmal D's range to
    2 m/s where it stood still). Returns the current upper end (logged as ``Curriculum/<term>``).
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._last_check = 0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        command_name: str,
        max_lin_vel_x: float,
        step: float,
        threshold: float,
    ) -> float:
        command = env.command_manager.get_term(command_name)
        ranges = command.cfg.ranges
        if env.common_step_counter - self._last_check >= env.max_episode_length:
            steps = float(command.fast_steps)
            if steps > 0 and float(command.fast_sum) / steps > threshold:
                ranges.lin_vel_x = (ranges.lin_vel_x[0], min(ranges.lin_vel_x[1] + step, max_lin_vel_x))
            command.fast_sum.zero_()
            command.fast_steps.zero_()
            self._last_check = env.common_step_counter
        return ranges.lin_vel_x[1]
