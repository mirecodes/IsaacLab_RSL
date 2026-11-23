# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The second-order smoothness penalty must punish step-to-step jitter and not a steady action."""

from types import SimpleNamespace

import torch

from isaaclab.managers import RewardTermCfg

from isaaclab_tasks.forge.velocity.anymal_d_robust.mdp.rewards import action_second_difference_l2


def _run(actions: list[float], reset_after: int | None = None) -> list[float]:
    """Penalty per step for a one-env, one-joint action sequence (the action manager's history is mimicked)."""
    manager = SimpleNamespace(action=torch.zeros(1, 1), prev_action=torch.zeros(1, 1))
    env = SimpleNamespace(action_manager=manager, num_envs=1, device="cpu")
    term = action_second_difference_l2(RewardTermCfg(func=action_second_difference_l2, weight=-1.0), env)
    out = []
    for i, a in enumerate(actions):
        manager.prev_action, manager.action = manager.action, torch.tensor([[a]])
        out.append(term(env).item())
        if reset_after == i:
            term.reset([0])
            manager.action = torch.zeros(1, 1)
    return out


def test_jitter_is_penalized_and_steady_action_is_not():
    # a: 1, -1, 1 -> second differences 1, -3, 4
    assert _run([1.0, -1.0, 1.0]) == [1.0, 9.0, 16.0]
    # a steady action costs only while the history fills (c, then -c), then nothing
    assert _run([0.5, 0.5, 0.5, 0.5]) == [0.25, 0.25, 0.0, 0.0]


def test_reset_after_inference_mode_steps():
    # a rollout under torch.inference_mode() followed by an env.reset() outside it (as terrain_eval.py does)
    manager = SimpleNamespace(action=torch.ones(1, 1), prev_action=torch.zeros(1, 1))
    env = SimpleNamespace(action_manager=manager, num_envs=1, device="cpu")
    term = action_second_difference_l2(RewardTermCfg(func=action_second_difference_l2, weight=-1.0), env)
    with torch.inference_mode():
        term(env)
    term.reset([0])


def test_reset_clears_the_history():
    # after a reset at step 1 the next step sees a zero history, like the first step of an episode
    assert _run([1.0, 1.0, 1.0], reset_after=1)[2] == 1.0
