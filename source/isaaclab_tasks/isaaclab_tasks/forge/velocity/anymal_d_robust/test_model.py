# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The teacher actor must encode each foot's 52 height samples with one shared encoder."""

import torch
from tensordict import TensorDict

from isaaclab_tasks.forge.velocity.anymal_d_robust.agents.models import ChunkEncoderMLPModel


def _teacher(obs: TensorDict) -> ChunkEncoderMLPModel:
    return ChunkEncoderMLPModel(
        obs,
        {"actor": ["proprio", "height", "privileged"]},
        "actor",
        16,
        [256, 160, 128],
        "lrelu",
        True,
        {"class_name": "GaussianDistribution", "init_std": 1.0},
        {
            "height": {"hidden_dims": [80, 60], "latent_dim": 24, "activation": "lrelu", "num_chunks": 4},
            "privileged": {"hidden_dims": [64, 32], "latent_dim": 24, "activation": "lrelu"},
        },
    )


def test_teacher_latent_has_paper_size():
    obs = TensorDict(
        {"proprio": torch.randn(8, 133), "height": torch.randn(8, 208), "privileged": torch.randn(8, 50)},
        batch_size=[8],
    )
    assert _teacher(obs).get_latent(obs).shape == (8, 133 + 4 * 24 + 24)


def test_height_encoder_is_shared_per_foot():
    obs = TensorDict(
        {"proprio": torch.randn(8, 133), "height": torch.randn(8, 208), "privileged": torch.randn(8, 50)},
        batch_size=[8],
    )
    model = _teacher(obs)
    swapped = obs.clone()
    swapped["height"] = obs["height"].view(8, 4, 52)[:, [1, 0, 2, 3]].reshape(8, 208)
    a = model.get_latent(obs)[:, 133 : 133 + 96]
    b = model.get_latent(swapped)[:, 133 : 133 + 96]
    # swapping the first two feet swaps their latents and leaves the other feet unchanged
    assert torch.allclose(a[:, :24], b[:, 24:48])
    assert torch.allclose(a[:, 24:48], b[:, :24])
    assert torch.allclose(a[:, 48:], b[:, 48:])


def test_chunks_must_divide_the_group():
    obs = TensorDict({"proprio": torch.randn(2, 133), "height": torch.randn(2, 207)}, batch_size=[2])
    try:
        ChunkEncoderMLPModel(
            obs,
            {"actor": ["proprio", "height"]},
            "actor",
            16,
            [32],
            "lrelu",
            False,
            None,
            {"height": {"hidden_dims": [8], "latent_dim": 4, "num_chunks": 4}},
        )
    except ValueError:
        return
    raise AssertionError("207 height samples must not split into 4 chunks")


def test_encoded_groups_are_normalized():
    """Sec. S3 normalizes all observations: a constant offset on the heights must vanish after normalization."""
    torch.manual_seed(0)
    obs = TensorDict(
        {"proprio": torch.randn(64, 133), "height": torch.randn(64, 208), "privileged": torch.randn(64, 50)},
        batch_size=[64],
    )
    shifted = obs.clone()
    shifted["height"] = obs["height"] + 5.0
    shifted["privileged"] = obs["privileged"] - 3.0
    model = _teacher(obs)
    twin = _teacher(obs)
    twin.load_state_dict(model.state_dict())
    model.update_normalization(obs)
    twin.update_normalization(shifted)
    a = model.get_latent(obs)[:, 133:]
    b = twin.get_latent(shifted)[:, 133:]
    assert torch.allclose(a, b, atol=1e-3)
