# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO with the exponential learning-rate decay of Miki et al. 2022 (Table S1; RSLGym's ``ExponentialLR``)."""

from __future__ import annotations

from rsl_rl.algorithms import PPO


class ExponentialDecayPPO(PPO):
    """rsl_rl PPO whose learning rate is multiplied by ``learning_rate_decay`` after every update (iteration)."""

    def __init__(self, *args, learning_rate_decay: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.learning_rate_decay = learning_rate_decay

    def update(self):
        loss_dict = super().update()
        self.learning_rate *= self.learning_rate_decay
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.learning_rate
        return loss_dict
