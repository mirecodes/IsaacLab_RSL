# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The CPG's sagittal IK must invert the leg's forward kinematics for both knee directions."""

import torch

from isaaclab_tasks.forge.velocity.anymal_d_robust.mdp.actions import CPGJointPositionAction


def _fk(thigh: torch.Tensor, calf: torch.Tensor, l1: float, l2: float) -> tuple[torch.Tensor, torch.Tensor]:
    x = -l1 * torch.sin(thigh) - l2 * torch.sin(thigh + calf)
    z = -l1 * torch.cos(thigh) - l2 * torch.cos(thigh + calf)
    return x, z


def test_ik_round_trip_both_knee_directions():
    l1, l2 = 0.3, 0.33
    # ANYmal default stance: front leg (knee bends backward), hind leg (knee bends forward)
    thigh = torch.tensor([0.4, -0.4])
    calf = torch.tensor([-0.8, 0.8])
    knee_sign = torch.tensor([-1.0, 1.0])
    x, z = _fk(thigh, calf, l1, l2)
    ik_thigh, ik_calf = CPGJointPositionAction.sagittal_ik(x, z, l1, l2, knee_sign)
    assert torch.allclose(ik_thigh, thigh, atol=1e-5)
    assert torch.allclose(ik_calf, calf, atol=1e-5)
