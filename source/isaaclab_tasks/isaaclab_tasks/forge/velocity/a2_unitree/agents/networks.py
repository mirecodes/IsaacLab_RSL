# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Networks and distillation loop of the Lee et al. 2020 scheme (Science Robotics, "Learning quadrupedal locomotion
over challenging terrain") on the A2 Unitree task.

rsl_rl resolves ``class_name`` strings of the form ``"module.path:Class"``, so these classes are named in the runner
cfgs (``rsl_rl_latent_cfg.py``) and live here, not in the rsl_rl package.

- :class:`EncoderMLPModel` (teacher actor): ``policy`` group = proprioception (first ``proprio_dim`` values) + height
  scan (rest). ``scan -> encoder -> latent``; ``head(proprio, latent) -> actions``.
- :class:`GRUStudentModel` (student): single-step proprioception -> GRU -> linear -> latent estimate;
  ``head(proprio, latent estimate) -> actions``, the same head as the teacher's.
- :class:`LeeDistillation`: loss = MSE(action) + MSE(latent), truncated backpropagation through time over
  ``gradient_length`` steps.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from rsl_rl.algorithms import Distillation
from rsl_rl.models import MLPModel, RNNModel
from rsl_rl.modules import MLP
from tensordict import TensorDict


class EncoderMLPModel(MLPModel):
    """Actor with a height-scan encoder: ``concat(proprio, encoder(scan)) -> MLP``.

    The observation normalizer runs on the whole concatenated group (as in the plain MLP actor); the split happens
    after it. Its state dict is not compatible with a plain :class:`MLPModel`.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        proprio_dim: int = 47,
        encoder_dims: tuple[int, ...] | list[int] = (128, 64),
        latent_dim: int = 32,
    ) -> None:
        """Set the split before the parent builds the head (its input is ``proprio_dim + latent_dim``)."""
        self.proprio_dim = proprio_dim
        self.latent_dim = latent_dim
        super().__init__(
            obs, obs_groups, obs_set, output_dim, hidden_dims, activation, obs_normalization, distribution_cfg
        )
        self.encoder = MLP(self.obs_dim - proprio_dim, latent_dim, encoder_dims, activation)

    def encode(self, obs: TensorDict) -> torch.Tensor:
        """Latent of the height scan (normalized)."""
        return self.encoder(super().get_latent(obs)[..., self.proprio_dim :])

    def get_latent(self, obs, masks=None, hidden_state=None) -> torch.Tensor:
        """Head input: normalized proprioception and the scan latent."""
        x = super().get_latent(obs)
        return torch.cat([x[..., : self.proprio_dim], self.encoder(x[..., self.proprio_dim :])], dim=-1)

    def _get_latent_dim(self) -> int:
        return self.proprio_dim + self.latent_dim

    def as_jit(self):
        raise NotImplementedError("Export of the encoder model is not implemented.")

    def as_onnx(self, verbose: bool = False):
        raise NotImplementedError("Export of the encoder model is not implemented.")


class GRUStudentModel(RNNModel):
    """Student: ``concat(proprio, linear(GRU(proprio))) -> MLP``, the latent estimate kept in ``self.z``."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        rnn_type: str = "gru",
        rnn_hidden_dim: int = 256,
        rnn_num_layers: int = 1,
        latent_dim: int = 32,
    ) -> None:
        """Set the latent size before the parent builds the head (its input is ``obs_dim + latent_dim``)."""
        self.z_dim = latent_dim
        super().__init__(
            obs,
            obs_groups,
            obs_set,
            output_dim,
            hidden_dims,
            activation,
            obs_normalization,
            distribution_cfg,
            rnn_type,
            rnn_hidden_dim,
            rnn_num_layers,
        )
        self.to_z = nn.Linear(rnn_hidden_dim, latent_dim)
        self.z: torch.Tensor | None = None

    def get_latent(self, obs, masks=None, hidden_state=None) -> torch.Tensor:
        """Head input: normalized proprioception and the latent estimate of the last call."""
        x = MLPModel.get_latent(self, obs)
        self.z = self.to_z(self.rnn(x, masks, hidden_state).squeeze(0))
        return torch.cat([x, self.z], dim=-1)

    def _get_latent_dim(self) -> int:
        return self.obs_dim + self.z_dim

    def as_jit(self):
        raise NotImplementedError("Export of the GRU student is not implemented.")

    def as_onnx(self, verbose: bool = False):
        raise NotImplementedError("Export of the GRU student is not implemented.")


class LeeDistillation(Distillation):
    """Distillation with ``MSE(action) + MSE(latent)``; teacher is an :class:`EncoderMLPModel`.

    ``gradient_length`` is the number of consecutive rollout steps summed into one loss before ``backward`` (then the
    hidden state is detached): the truncated-BPTT window. It must not exceed ``num_steps_per_env``, because every
    learning epoch restarts the hidden state at the beginning of the rollout.
    """

    _head_from_teacher = False

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        super().process_env_step(obs, rewards, dones, extras)
        # the one runnable self-check: right after an episode ended, its hidden state is zero
        if dones.any():
            h = self.student.get_hidden_state()
            assert (h[..., dones.bool(), :] == 0).all(), "student hidden state not reset on episode end"

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        """As the parent; a fresh student additionally copies the teacher's head and proprioception statistics."""
        it = super().load(loaded_dict, load_cfg, strict)
        if "student_state_dict" not in loaded_dict:
            t, s = self.teacher, self.student
            assert s.obs_dim == t.proprio_dim, (s.obs_dim, t.proprio_dim)
            s.mlp.load_state_dict(t.mlp.state_dict())
            tn, sn = t.obs_normalizer, s.obs_normalizer
            for name in ("_mean", "_var", "_std"):
                getattr(sn, name).copy_(getattr(tn, name)[:, : s.obs_dim])
            sn.count.copy_(tn.count)
            self._head_from_teacher = True
        return it

    def update(self) -> dict[str, float]:
        """Replay the rollout with gradients; the parent's loop plus the latent term."""
        if self._head_from_teacher and self.num_updates == 0:
            diff = max(
                (a - b).abs().max().item() for a, b in zip(self.student.mlp.parameters(), self.teacher.mlp.parameters())
            )
            print(f"[LeeDistillation] max |student head - teacher head| before the first update: {diff}")
            assert diff == 0.0
        self.num_updates += 1
        sums = {"behavior": 0.0, "latent": 0.0}
        cnt = 0
        loss = 0
        for _ in range(self.num_learning_epochs):
            self.student.reset(hidden_state=self.last_hidden_states[0])
            self.student.detach_hidden_state()
            for batch in self.storage.generator():
                with torch.no_grad():
                    z_teacher = self.teacher.encode(batch.observations)
                actions = self.student(batch.observations)
                behavior = self.loss_fn(actions, batch.privileged_actions)
                latent = self.loss_fn(self.student.z, z_teacher)
                loss = loss + (behavior + latent) / self.gradient_length
                sums["behavior"] += behavior.item()
                sums["latent"] += latent.item()
                cnt += 1
                if cnt % self.gradient_length == 0:
                    self.optimizer.zero_grad()
                    loss.backward()
                    if self.is_multi_gpu:
                        self.reduce_parameters()
                    if self.max_grad_norm:
                        nn.utils.clip_grad_norm_(self.student.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    self.student.detach_hidden_state()
                    loss = 0
                # episode ended after this step: zero the hidden state of those envs
                self.student.reset(batch.dones.view(-1))
                self.student.detach_hidden_state(batch.dones.view(-1))
        self.last_hidden_states = (self.student.get_hidden_state(), None)
        self.student.detach_hidden_state()
        self.student.update_normalization(self.storage.observations.flatten(0, 1))
        self.storage.clear()
        return {k: v / cnt for k, v in sums.items()}
