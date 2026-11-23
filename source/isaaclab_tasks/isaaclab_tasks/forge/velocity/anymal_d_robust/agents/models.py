# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Teacher actor of Miki et al. 2022 (Sec. S6): encoders for selected observation groups before the main MLP.

Copied from ``contrib/keyboard/agents/models.py`` (``SharedEncoderMLPModel`` and its export classes). New here:
an encoder can split its group into ``num_chunks`` equal chunks and apply one shared MLP to each, as the
paper's height encoder does per foot.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP, EmpiricalNormalization, HiddenState
from tensordict import TensorDict


class ChunkEncoderMLPModel(MLPModel):
    """Encode selected 1-D observation groups, chunk by chunk, before the MLP head.

    Groups without an encoder are concatenated and normalized as in :class:`MLPModel`. With
    ``obs_normalization``, each encoded group is normalized too (by its own running mean and std) before its
    encoder, as Miki et al. 2022 (Sec. S3) normalize all observations.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        encoder_cfg: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        if not encoder_cfg:
            raise ValueError("At least one encoder configuration must be provided.")

        active_obs_groups = obs_groups[obs_set]
        encoder_keys = set(encoder_cfg)
        if not encoder_keys.issubset(active_obs_groups):
            invalid_groups = sorted(encoder_keys - set(active_obs_groups))
            raise ValueError(
                f"The encoder observation groups {invalid_groups} are not part of the '{obs_set}' observation groups"
                f" {active_obs_groups}."
            )

        self.encoder_obs_groups = [group for group in active_obs_groups if group in encoder_keys]
        self.encoder_input_dims = []
        self.encoder_num_chunks = []
        encoders = {}
        self.encoder_latent_dim = 0
        for obs_group in self.encoder_obs_groups:
            if len(obs[obs_group].shape) != 2:
                raise ValueError(
                    f"The MLP encoders only support 1D observations, got shape {obs[obs_group].shape} for"
                    f" '{obs_group}'."
                )
            input_dim = obs[obs_group].shape[-1]
            group_cfg = dict(encoder_cfg[obs_group])
            num_chunks = group_cfg.get("num_chunks", 1)
            if input_dim % num_chunks != 0:
                raise ValueError(f"'{obs_group}' has {input_dim} values, which do not split into {num_chunks} chunks.")
            encoders[obs_group] = MLP(
                input_dim=input_dim // num_chunks,
                output_dim=group_cfg["latent_dim"],
                hidden_dims=group_cfg["hidden_dims"],
                activation=group_cfg.get("activation", "elu"),
                last_activation=group_cfg.get("last_activation"),
            )
            self.encoder_input_dims.append(input_dim)
            self.encoder_num_chunks.append(num_chunks)
            self.encoder_latent_dim += num_chunks * group_cfg["latent_dim"]

        super().__init__(
            obs,
            obs_groups,
            obs_set,
            output_dim,
            hidden_dims,
            activation,
            obs_normalization,
            distribution_cfg,
        )
        self.encoders = nn.ModuleDict(encoders)
        self.encoder_normalizers = nn.ModuleDict(
            {
                group: EmpiricalNormalization(dim) if obs_normalization else nn.Identity()
                for group, dim in zip(self.encoder_obs_groups, self.encoder_input_dims)
            }
        )

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Build the model latent from the normalized raw groups and the encoded groups."""
        latents = [
            self.encoders[group](self.encoder_normalizers[group](obs[group]).unflatten(-1, (n, -1))).flatten(-2)
            for group, n in zip(self.encoder_obs_groups, self.encoder_num_chunks)
        ]
        if self.obs_groups:
            latents.insert(0, super().get_latent(obs))
        return torch.cat(latents, dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        """Update normalization statistics of all observation groups."""
        if self.obs_groups:
            super().update_normalization(obs)
        if self.obs_normalization:
            for group in self.encoder_obs_groups:
                self.encoder_normalizers[group].update(obs[group])  # type: ignore

    def as_jit(self) -> nn.Module:
        """Return a version of the model compatible with Torch JIT export."""
        return _TorchChunkEncoderModel(self)

    def as_onnx(self, verbose: bool = False) -> nn.Module:
        """Return a version of the model compatible with ONNX export."""
        return _OnnxChunkEncoderModel(self, verbose)

    def _get_obs_dim(self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str) -> tuple[list[str], int]:
        """Select non-encoded observation groups and compute their total dimension."""
        raw_obs_groups = []
        obs_dim = 0
        for obs_group in obs_groups[obs_set]:
            if len(obs[obs_group].shape) != 2:
                raise ValueError(
                    f"The MLP model only supports 1D observations, got shape {obs[obs_group].shape} for '{obs_group}'."
                )
            if obs_group not in self.encoder_obs_groups:
                raw_obs_groups.append(obs_group)
                obs_dim += obs[obs_group].shape[-1]
        return raw_obs_groups, obs_dim

    def _get_latent_dim(self) -> int:
        """Return the latent dimensionality consumed by the MLP head."""
        return self.obs_dim + self.encoder_latent_dim


class _TorchChunkEncoderModel(nn.Module):
    """Exportable chunk-encoder model for TorchScript."""

    def __init__(self, model: ChunkEncoderMLPModel) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.encoders = nn.ModuleList([copy.deepcopy(model.encoders[g]) for g in model.encoder_obs_groups])
        self.encoder_normalizers = nn.ModuleList(
            [copy.deepcopy(model.encoder_normalizers[g]) for g in model.encoder_obs_groups]
        )
        self.num_chunks = list(model.encoder_num_chunks)
        self.mlp = copy.deepcopy(model.mlp)
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()

    def forward(self, obs_raw: torch.Tensor, obs_encoded: list[torch.Tensor]) -> torch.Tensor:
        """Run deterministic inference from raw and encoded-group inputs."""
        latents = [self.obs_normalizer(obs_raw)]
        for i, (encoder, normalizer) in enumerate(zip(self.encoders, self.encoder_normalizers)):
            chunks = normalizer(obs_encoded[i]).reshape(obs_encoded[i].shape[0], self.num_chunks[i], -1)
            latents.append(encoder(chunks).flatten(1))
        return self.deterministic_output(self.mlp(torch.cat(latents, dim=-1)))

    @torch.jit.export
    def reset(self) -> None:
        """Reset recurrent export state."""
        pass


class _OnnxChunkEncoderModel(_TorchChunkEncoderModel):
    """Exportable chunk-encoder model for ONNX."""

    is_recurrent: bool = False

    def __init__(self, model: ChunkEncoderMLPModel, verbose: bool) -> None:
        super().__init__(model)
        self.verbose = verbose
        self.encoder_obs_groups = list(model.encoder_obs_groups)
        self.encoder_input_dims = list(model.encoder_input_dims)
        self.obs_dim_raw = model.obs_dim

    def forward(self, obs: torch.Tensor, *obs_encoded: torch.Tensor) -> torch.Tensor:
        """Run deterministic inference for ONNX export."""
        return super().forward(obs, list(obs_encoded))

    def get_dummy_inputs(self) -> tuple[torch.Tensor, ...]:
        """Return representative dummy inputs for ONNX tracing."""
        dummy_raw = torch.zeros(1, self.obs_dim_raw)
        dummy_encoded = [torch.zeros(1, dim) for dim in self.encoder_input_dims]
        return (dummy_raw, *dummy_encoded)

    @property
    def input_names(self) -> list[str]:
        """Return ONNX input tensor names."""
        return ["obs", *self.encoder_obs_groups]

    @property
    def output_names(self) -> list[str]:
        """Return ONNX output tensor names."""
        return ["actions"]
