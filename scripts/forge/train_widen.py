# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fine-tune a checkpoint whose networks had fewer inputs: ``scripts/forge/train_nan_guard.py`` with a widening load.

Every tensor of the checkpoint's actor and critic whose shape differs from the new model's is zero-padded at the end
of each dimension (``_var`` / ``_std`` of the observation normalizer padded with ones). New observation groups
appended last (the ``recovery`` task's signal groups) therefore start with zero weights: the fine-tune begins with the
old policy and value exactly. Pass ``--no-resume_optimizer_state`` (Adam's moments do not fit the new shapes)::

    euler enqueue <run> -- python scripts/forge/train_widen.py --rl_library rsl_rl --logger wandb \\
        --task IsaacContrib-Velocity-Recovery-A2-Blind-Hidden --checkpoint <old model .pt> \\
        --no-resume_optimizer_state --run_name <run>

The evaluation and render scripts in ``scripts/forge/recovery`` borrow ``_load`` to play such a checkpoint.
"""

import os
import runpy
import tempfile

import rsl_rl.runners.on_policy_runner as opr
import torch

_original_load = opr.OnPolicyRunner.load


def widen(old: torch.Tensor, new_shape: torch.Size, fill: float) -> torch.Tensor:
    """``old`` placed at the start of a tensor of ``new_shape`` filled with ``fill``."""
    out = torch.full(new_shape, fill, dtype=old.dtype, device=old.device)
    out[tuple(slice(0, s) for s in old.shape)] = old
    return out


def _load(self, path, load_cfg=None, strict=True, map_location=None):
    saved = torch.load(path, weights_only=False, map_location=map_location)
    models = {"actor_state_dict": self.alg.get_policy(), "critic_state_dict": getattr(self.alg, "_raw_critic", None)}
    for key, model in models.items():
        if model is None or key not in saved:
            continue
        current = model.state_dict()
        for name, value in saved[key].items():
            target = current.get(name)
            if target is None or target.shape == value.shape:
                continue
            assert value.dim() == target.dim() and all(a <= b for a, b in zip(value.shape, target.shape)), name
            fill = 1.0 if name.endswith(("_var", "_std")) else 0.0
            saved[key][name] = widen(value, target.shape, fill)
            print(f"[widen] {key}.{name}: {tuple(value.shape)} -> {tuple(target.shape)}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        widened = os.path.join(tmp, os.path.basename(path))
        torch.save(saved, widened)
        return _original_load(self, widened, load_cfg=load_cfg, strict=strict, map_location=map_location)


if __name__ == "__main__":
    opr.OnPolicyRunner.load = _load
    runpy.run_path("scripts/forge/train_nan_guard.py", run_name="__main__")
