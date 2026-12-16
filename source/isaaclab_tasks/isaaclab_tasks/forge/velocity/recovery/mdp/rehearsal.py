# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Keeping the base walker's behaviour while fine-tuning (``-Blind-Retreat-Anchor``, 2026-12-16).

* :class:`action_anchor`: reward for acting like the frozen base walker while the risk is low.
* Rehearsal: a fixed share of the robots (:func:`rehearsal_envs`) never gets a fault (:func:`no_faults_in_rehearsal`)
  and draws the base task's commands (:class:`~.command.RiskScaledVelocityCommand`), on the whole terrain curriculum.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase

from .signals import EVENT, danger

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg


def rehearsal_envs(env: ManagerBasedRLEnv, command_name: str = "base_velocity") -> torch.Tensor:
    """Mask of the rehearsal robots: the first ``rehearsal_share`` of the env indices (fixed for the whole run; the
    terrain curriculum still moves every robot over the tiles)."""
    share = env.command_manager.get_term(command_name).cfg.rehearsal_share
    return torch.arange(env.num_envs, device=env.device) < round(share * env.num_envs)


def no_faults_in_rehearsal(
    env: ManagerBasedRLEnv,
    env_ids,
    command_name: str = "base_velocity",
    motor_event: str = "motor_fault",
    stuck_event: str | None = "foot_stuck",
    slip_event: str = "slip",
) -> None:
    """Interval event, every step: cancel the faults the injectors drew at the reset for the rehearsal robots. Every
    onset is at least 1 s after the reset, so a fault is cancelled before it can start."""
    mask = rehearsal_envs(env, command_name)
    events = env.event_manager
    events.get_term_cfg(motor_event).func.fault_type[mask] = 0
    if stuck_event is not None:
        events.get_term_cfg(stuck_event).func.mode[mask] = 0
    slip = events.get_term_cfg(slip_event).func
    slip.start_step[mask] = -1
    slip.end_step[mask] = -1


class action_anchor(ManagerTermBase):
    """``(1 - d) exp(-mean_j (a_j - a_base,j)^2 / sigma)``: 1 when the action equals the frozen base walker's mean
    action for the observation the policy just acted on, fading with the danger ``d`` so the reaction to a fault is
    free (the user, 2026-12-16: keep the walking style where the risk is low).

    The base walker is the checkpoint the fine-tune starts from: an MLP on the first inputs of the actor's
    observation (the groups ``base_groups``; the fine-tune's extra groups come after them, as in
    ``scripts/forge/train_widen.py``). Layers and sizes are read from the checkpoint (``mlp.<i>.weight`` / ``.bias``,
    ELU between them, no input normalizer: the runners of the blind defaults).
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        path = cfg.params["checkpoint"]
        if not os.path.isfile(path):
            raise FileNotFoundError(f"action_anchor: no base walker checkpoint at '{path}'")
        state = torch.load(path, map_location=env.device, weights_only=False)["actor_state_dict"]
        unknown = [k for k in state if not k.startswith(("mlp.", "distribution."))]
        assert not unknown, f"action_anchor: actor entries this term does not model: {unknown}"
        indices = sorted({int(k.split(".")[1]) for k in state if k.startswith("mlp.")})
        self.layers = [(state[f"mlp.{i}.weight"].float(), state[f"mlp.{i}.bias"].float()) for i in indices]
        self.num_inputs = self.layers[0][0].shape[1]
        print(f"[recovery] action anchor: {path}, {self.num_inputs} inputs, {len(self.layers)} layers", flush=True)

    def base_action(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs
        for i, (weight, bias) in enumerate(self.layers):
            x = torch.nn.functional.linear(x, weight, bias)
            if i < len(self.layers) - 1:
                x = torch.nn.functional.elu(x)
        return x

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        checkpoint: str,
        sigma: float,
        base_groups: tuple[str, ...] = ("policy", "privileged"),
        event_name: str = EVENT,
    ) -> torch.Tensor:
        # rewards are computed before the next observation: obs_buf still holds what the policy acted on
        buf = getattr(env, "obs_buf", None)
        if not buf:
            return torch.zeros(env.num_envs, device=env.device)
        obs = torch.cat([buf[g] for g in base_groups], dim=1)
        assert obs.shape[1] == self.num_inputs, f"action_anchor: {obs.shape[1]} inputs, the walker takes {self.num_inputs}"
        error = torch.square(env.action_manager.action - self.base_action(obs)).mean(dim=1)
        return (1.0 - danger(env, event_name)) * torch.exp(-error / sigma)
