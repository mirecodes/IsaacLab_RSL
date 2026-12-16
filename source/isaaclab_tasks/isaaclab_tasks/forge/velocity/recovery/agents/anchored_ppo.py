# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO with two retention losses towards the frozen base walker (``-Blind-Retreat-Kickstart``, 2026-12-16).

Loaded lazily through the ``class_name`` string of :class:`AnchoredPpoAlgorithmCfg`; never import it from an
``__init__.py`` (it needs ``rsl_rl``, which only exists inside the Euler container).
"""

from __future__ import annotations

import importlib.metadata
import os

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.algorithms import PPO


class AnchoredPPO(PPO):
    """``rsl_rl`` 5.5.1 :meth:`PPO.update` (a verbatim copy) with two added loss terms, after the PPO loss::

        loss += kickstart_coef * mean_i[(1 - d_i) KL(pi_base(.|s_i) || pi(.|s_i))]       (kickstarting)
        loss += bc_coef * mean_k ||mu(s_k) - a_base(s_k)||^2                              (behaviour-cloning replay)

    ``s_i`` are the states of the current rollout, ``d`` the ``risk_group`` (first column, clamped to [0, 1]): the
    fault reaction is free where the risk is high. ``s_k`` are ``bc_batch_size`` states drawn from ``bc_dataset``
    (states the base walker visited, from ``scripts/forge/recovery/collect_bc.py``); the groups the dataset does not
    hold (the fine-tune's fault signals) are zero there, i.e. "no fault". The KL is the diagonal Gaussian one, summed
    over the actions. Kickstarting: Schmitt et al. 2018 (distilling the teacher's policy on the student's own
    states as an auxiliary loss); replay of the old behaviour against forgetting in fine-tuning: Wolczyk et al. 2024
    (arXiv 2402.02868).

    The base walker is the checkpoint the fine-tune starts from: an MLP on the concatenated ``base_groups`` (layers
    read from the checkpoint, ELU between them, no input normalizer) with the std of its ``distribution``.
    """

    def __init__(
        self,
        *args,
        base_checkpoint: str,
        kickstart_coef: float = 0.1,
        bc_coef: float = 0.0,
        bc_dataset: str | None = None,
        bc_batch_size: int = 4096,
        base_groups: tuple[str, ...] = ("policy", "privileged"),
        risk_group: str = "risk",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        version = importlib.metadata.version("rsl-rl-lib")
        assert version.startswith("5.5"), f"AnchoredPPO.update is a copy of rsl_rl 5.5.1, installed is {version}"
        self.kickstart_coef, self.bc_coef, self.bc_batch_size = kickstart_coef, bc_coef, bc_batch_size
        self.base_groups, self.risk_group = tuple(base_groups), risk_group
        if not os.path.isfile(base_checkpoint):
            raise FileNotFoundError(f"AnchoredPPO: no base walker checkpoint at '{base_checkpoint}'")
        state = torch.load(base_checkpoint, map_location=self.device, weights_only=False)["actor_state_dict"]
        indices = sorted({int(k.split(".")[1]) for k in state if k.startswith("mlp.")})
        self.base_layers = [(state[f"mlp.{i}.weight"].float(), state[f"mlp.{i}.bias"].float()) for i in indices]
        # GaussianDistribution(std_type="log") stores log std and uses exp(clamp(log_std, log_std_range))
        distribution = self.actor.distribution
        assert distribution.std_type == "log", "AnchoredPPO: the base std is read as a log std"
        low, high = distribution.log_std_range
        self.base_std = torch.exp(state["distribution.log_std_param"].float().clamp(low, high))
        self.bc_data = None
        self._first_update_printed = False
        if bc_coef > 0.0:
            if bc_dataset is None or not os.path.isfile(bc_dataset):
                raise FileNotFoundError(f"AnchoredPPO: bc_coef > 0 but no BC dataset at '{bc_dataset}'")
            data = torch.load(bc_dataset, map_location=self.device, weights_only=False)
            self.bc_data = {k: v.float().to(self.device) for k, v in data.items()}
            missing = [k for k in (*self.base_groups, "action") if k not in self.bc_data]
            assert not missing, f"AnchoredPPO: BC dataset lacks {missing}"
        print(
            f"[anchored_ppo] base {base_checkpoint}, kickstart {kickstart_coef}, bc {bc_coef}"
            f" ({0 if self.bc_data is None else len(self.bc_data['action'])} samples)",
            flush=True,
        )

    def base_mean(self, obs: torch.Tensor) -> torch.Tensor:
        """The frozen base walker's mean action."""
        x = obs
        for i, (weight, bias) in enumerate(self.base_layers):
            x = torch.nn.functional.linear(x, weight, bias)
            if i < len(self.base_layers) - 1:
                x = torch.nn.functional.elu(x)
        return x

    def update(self) -> dict[str, float]:
        """Run optimization epochs over stored batches and return mean losses."""
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        mean_kickstart_loss = 0
        mean_bc_loss = 0
        # RND loss
        mean_rnd_loss = 0 if self.rnd else None
        # Symmetry loss
        mean_symmetry_loss = 0 if self.symmetry else None

        # Get mini-batch generator
        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # Iterate over mini-batches
        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]

            # Check if we should normalize advantages per mini-batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)  # type: ignore

            # Perform symmetric augmentation if enabled
            if self.symmetry:
                self.symmetry.augment_batch(batch, original_batch_size)

            # Optionally use mixed precision for the forward pass and loss computation
            with torch.amp.autocast(  # type: ignore
                device_type=torch.device(self.device).type, enabled=self.use_mixed_precision, dtype=torch.bfloat16
            ):
                # Recompute actions log prob and entropy for current batch of transitions
                # Note: We need to do this because we updated the policy with new parameters
                self.actor(
                    batch.observations,
                    masks=batch.masks,
                    hidden_state=batch.hidden_states[0],
                    stochastic_output=True,
                )
                actions_log_prob = self.actor.get_output_log_prob(batch.actions)  # type: ignore
                values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
                # Note: We only keep the following tensors for the original samples in case of symmetry augmentation
                distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
                entropy = self.actor.output_entropy[:original_batch_size]

                # Compute KL divergence and adapt the learning rate
                if self.desired_kl is not None and self.schedule == "adaptive":
                    with torch.inference_mode():
                        kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)  # type: ignore
                        kl_mean = torch.mean(kl)

                        # Reduce the KL divergence across all GPUs
                        if self.is_multi_gpu:
                            torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                            kl_mean /= self.gpu_world_size

                        # Update the learning rate only on the main process
                        if self.gpu_global_rank == 0:
                            if kl_mean > self.desired_kl * 2.0:
                                self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                            elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                                self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                        # Update the learning rate for all GPUs
                        if self.is_multi_gpu:
                            lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                            torch.distributed.broadcast(lr_tensor, src=0)
                            self.learning_rate = lr_tensor.item()

                        # Update the learning rate for all parameter groups
                        for param_group in self.optimizer.param_groups:
                            param_group["lr"] = self.learning_rate

                # Surrogate loss
                ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))  # type: ignore
                surrogate = -torch.squeeze(batch.advantages) * ratio  # type: ignore
                surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(  # type: ignore
                    ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
                )
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

                # Value function loss
                if self.use_clipped_value_loss:
                    value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                    value_losses = (values - batch.returns).pow(2)
                    value_losses_clipped = (value_clipped - batch.returns).pow(2)
                    value_loss = torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = (batch.returns - values).pow(2).mean()

                loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

                # Kickstarting: KL(base || current) on the rollout states, weighted by (1 - risk)
                kickstart_loss = torch.zeros((), device=self.device)
                if self.kickstart_coef != 0.0:
                    obs_b = torch.cat([batch.observations[g][:original_batch_size] for g in self.base_groups], dim=-1)
                    with torch.no_grad():
                        mu_b = self.base_mean(obs_b.float())
                    sigma_b = self.base_std
                    mu, sigma = (p.float() for p in distribution_params)  # (mean, std) of the Gaussian
                    kl_base = (
                        torch.log(sigma / sigma_b) + (sigma_b.square() + (mu_b - mu).square()) / (2.0 * sigma.square()) - 0.5
                    ).sum(dim=-1)
                    risk = batch.observations[self.risk_group][:original_batch_size].reshape(original_batch_size, -1)[:, 0]
                    kickstart_loss = ((1.0 - risk.float().clamp(0.0, 1.0)) * kl_base).mean()
                    loss = loss + self.kickstart_coef * kickstart_loss

                # Behaviour-cloning replay: the current mean action on stored base-walker states, no fault signal
                bc_loss = torch.zeros((), device=self.device)
                if self.bc_data is not None:
                    idx = torch.randint(len(self.bc_data["action"]), (self.bc_batch_size,), device=self.device)
                    groups = {}
                    for g in self.actor.obs_groups:
                        if g in self.bc_data:
                            groups[g] = self.bc_data[g][idx]
                        else:
                            shape = batch.observations[g].shape[1:]
                            groups[g] = torch.zeros(self.bc_batch_size, *shape, device=self.device)
                    # deterministic forward: does not touch the distribution captured above
                    mu_bc = self.actor(TensorDict(groups, batch_size=[self.bc_batch_size]))
                    bc_loss = (mu_bc.float() - self.bc_data["action"][idx]).square().mean()
                    loss = loss + self.bc_coef * bc_loss

                # RND loss
                rnd_loss = self.rnd.compute_loss(batch.observations[:original_batch_size]) if self.rnd else None  # type: ignore

                # Symmetry loss
                if self.symmetry:
                    symmetry_loss = self.symmetry.compute_loss(self.actor, batch, original_batch_size)
                    if self.symmetry.use_mirror_loss:
                        loss = loss + self.symmetry.mirror_loss_coeff * symmetry_loss

            # sanity check, once: a fine-tune that starts from the base walker begins at ~0 on both terms
            if not self._first_update_printed:
                self._first_update_printed = True
                print(
                    f"[anchored_ppo] first mini-batch, before any step: kickstart {kickstart_loss.item():.5f}"
                    f" bc {bc_loss.item():.5f}",
                    flush=True,
                )

            # Compute the gradients for PPO
            self.optimizer.zero_grad()
            loss.backward()
            # Compute the gradients for RND
            if self.rnd:
                self.rnd.optimizer.zero_grad()
                rnd_loss.backward()

            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()

            # Apply the gradients for PPO
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            # Apply the gradients for RND
            if self.rnd:
                self.rnd.optimizer.step()

            # Store the losses
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            mean_kickstart_loss += kickstart_loss.item()
            mean_bc_loss += bc_loss.item()
            # RND loss
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            # Symmetry loss
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        # Update the normalizers
        obs = self.storage.observations.flatten(0, 1)
        self.actor.update_normalization(obs)  # type: ignore
        self.critic.update_normalization(obs)  # type: ignore
        if self.rnd:
            self.rnd.update_normalization(obs)  # type: ignore

        # Divide the losses by the number of updates
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        mean_kickstart_loss /= num_updates
        mean_bc_loss /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates

        # Construct the loss dictionary
        loss_dict = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
        }
        if self.kickstart_coef != 0.0:
            loss_dict["kickstart"] = mean_kickstart_loss
        if self.bc_data is not None:
            loss_dict["bc"] = mean_bc_loss
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss

        # Clear the storage
        self.storage.clear()

        return loss_dict
