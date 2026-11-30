# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The joint-pose pull must leave a free band and fade with speed; the forward-speed range must grow only while
the tracking is good, in steps, up to its maximum."""

from types import SimpleNamespace
from unittest import mock

import torch

from isaaclab.managers import CurriculumTermCfg, SceneEntityCfg

from isaaclab_tasks.forge.velocity.a2_velocity.mdp import joint_deviation_l1_slow, lin_vel_x_curriculum


def test_joint_deviation_deadband():
    q0 = torch.zeros(3, 2)
    q = torch.tensor([[0.2, -0.2], [1.0, 0.0], [1.0, 0.0]])
    command = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    env = SimpleNamespace(
        scene={
            "robot": SimpleNamespace(
                data=SimpleNamespace(joint_pos=SimpleNamespace(torch=q), default_joint_pos=SimpleNamespace(torch=q0))
            )
        },
        command_manager=SimpleNamespace(get_command=lambda name: command),
    )
    r = joint_deviation_l1_slow(env, "base_velocity", 1.0, 0.3, SceneEntityCfg("robot", joint_ids=slice(None)))
    # inside the band: free; 0.7 rad beyond it at a zero command; half of that at 0.5 m/s
    assert torch.allclose(r, torch.tensor([0.0, 0.7, 0.35]))


def _run(kernel: float | None, steps: int) -> float:
    """Each step the command term pools one fast command tracked with ``kernel`` (None: no fast command)."""
    command = SimpleNamespace(
        cfg=SimpleNamespace(ranges=SimpleNamespace(lin_vel_x=(-1.0, 1.0))),
        fast_sum=torch.zeros(()),
        fast_steps=torch.zeros(()),
    )
    env = SimpleNamespace(
        common_step_counter=0, max_episode_length=1000, command_manager=SimpleNamespace(get_term=lambda name: command)
    )
    params = {"command_name": "c", "max_lin_vel_x": 2.5, "step": 0.5, "threshold": 0.7}
    term = lin_vel_x_curriculum(CurriculumTermCfg(func=lin_vel_x_curriculum, params=params), env)
    top = None
    for _ in range(steps):
        env.common_step_counter += 1
        if kernel is not None:
            command.fast_sum += kernel
            command.fast_steps += 1
        top = term(env, torch.arange(4), **params)
    return top


def test_lin_vel_x_curriculum():
    # fast commands tracked well: one 0.5 m/s step per 1000 steps, capped at 2.5 m/s
    assert _run(0.75, 999) == 1.0
    assert _run(0.75, 2000) == 2.0
    assert _run(0.75, 20000) == 2.5
    # fast commands tracked poorly, or none seen: the range stays
    assert _run(0.6, 5000) == 1.0
    assert _run(None, 5000) == 1.0


def test_fast_tracking_pool():
    from isaaclab_tasks.forge.velocity.a2_velocity.mdp import TerrainCappedVelocityCommand

    # env 0: fast, easy, tracked exactly; env 1: fast, easy, 0.5 m/s short; env 2: fast on a hard tile;
    # env 3: slow command (below 0.8 x 2.0 m/s)
    command = torch.tensor([[2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    velocity = torch.tensor([[2.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    cfg = SimpleNamespace(
        curriculum_term="pf",
        ranges=SimpleNamespace(lin_vel_x=(-1.0, 2.0)),
        fast_fraction=0.8,
        easy_level=0.3,
        tracking_std=0.5,
    )
    level = torch.tensor([0.0, 0.2, 0.8, 0.0])
    cmd = object.__new__(TerrainCappedVelocityCommand)
    cmd.cfg, cmd.vel_command_b = cfg, command
    cmd._env = SimpleNamespace(
        curriculum_manager=SimpleNamespace(
            active_terms=["pf"], _term_cfgs=[SimpleNamespace(func=SimpleNamespace(env_level=level))]
        )
    )
    cmd.robot = SimpleNamespace(data=SimpleNamespace(root_lin_vel_b=SimpleNamespace(torch=velocity)))
    cmd.fast_sum, cmd.fast_steps = torch.zeros(()), torch.zeros(())
    with mock.patch.object(TerrainCappedVelocityCommand.__mro__[1], "_update_metrics", lambda self: None):
        TerrainCappedVelocityCommand._update_metrics(cmd)
    assert float(cmd.fast_steps) == 2.0
    assert abs(float(cmd.fast_sum) - (1.0 + torch.exp(torch.tensor(-1.0)).item())) < 1e-6


def test_terrain_capped_command():
    from isaaclab_tasks.forge.velocity.a2_velocity.mdp import TerrainCappedVelocityCommand

    n = 4000
    level = torch.tensor([0.0, 0.5, 1.0, 0.0]).repeat(n // 4)
    cfg = SimpleNamespace(
        curriculum_term="pf",
        max_lin_vel_x_easy=2.5,
        max_lin_vel_x_hard=1.5,
        ranges=SimpleNamespace(lin_vel_x=(-1.0, 2.5)),
    )
    env = SimpleNamespace(
        num_envs=n,
        device="cpu",
        curriculum_manager=SimpleNamespace(
            active_terms=["pf"], _term_cfgs=[SimpleNamespace(func=SimpleNamespace(env_level=level))]
        ),
    )
    # a bare instance: the manager machinery is not needed for the cap
    cmd = object.__new__(TerrainCappedVelocityCommand)
    cmd.cfg, cmd._env, cmd.vel_command_b = cfg, env, torch.zeros(n, 3)
    torch.manual_seed(0)
    # the stock sampling is skipped (only the cap is tested)
    with mock.patch.object(TerrainCappedVelocityCommand.__mro__[1], "_resample_command", lambda self, ids: None):
        TerrainCappedVelocityCommand._resample_command(cmd, torch.arange(n))
        vx = cmd.vel_command_b[:, 0].view(-1, 4)
        # caps 2.5 / 2.0 / 1.5 by difficulty; never below the lower end
        for col, cap in enumerate((2.5, 2.0, 1.5, 2.5)):
            assert vx[:, col].max() <= cap and vx[:, col].max() > cap - 0.05 and vx[:, col].min() >= -1.0
        # with the curriculum still at 1 m/s, every tile is capped by it
        cfg.ranges.lin_vel_x = (-1.0, 1.0)
        TerrainCappedVelocityCommand._resample_command(cmd, torch.arange(n))
        assert cmd.vel_command_b[:, 0].max() <= 1.0
