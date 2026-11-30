# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Short random pushes must alternate with gaps and stay within their limits; the joint range must be logged."""

from types import SimpleNamespace

import torch

from isaaclab.managers import EventTermCfg, SceneEntityCfg

from isaaclab_tasks.forge.velocity.anymal_d_robust.mdp.events import joint_range_logger, random_push_pulses


class _Composer:
    def __init__(self, num_envs: int):
        self.force = torch.zeros(num_envs, 3)
        self.torque = torch.zeros(num_envs, 3)

    def set_forces_and_torques_index(self, forces, torques, body_ids, env_ids):
        self.force[env_ids] = forces[:, 0]
        self.torque[env_ids] = torques[:, 0]


def _env(num_envs: int, num_joints: int = 2) -> SimpleNamespace:
    robot = SimpleNamespace(
        permanent_wrench_composer=_Composer(num_envs),
        data=SimpleNamespace(joint_pos=SimpleNamespace(torch=torch.zeros(num_envs, num_joints))),
        num_joints=num_joints,
        find_joints=lambda regex: ([0, 1], None),
    )
    return SimpleNamespace(
        num_envs=num_envs, device="cpu", step_dt=0.02, scene={"robot": robot}, extras={"log": {}}, robot=robot
    )


def test_random_push_pulses():
    torch.manual_seed(0)
    env = _env(64)
    params = {
        "force_max": 50.0,
        "torque_max": 7.5,
        "duration_range_s": (0.2, 1.0),
        "gap_range_s": (1.0, 4.0),
        "asset_cfg": SceneEntityCfg("robot", body_ids=[0]),
    }
    term = random_push_pulses(EventTermCfg(func=random_push_pulses, params=params), env)
    term.reset(None)
    on = []
    for _ in range(1000):  # 20 s
        term(env, None, **params)
        force = env.robot.permanent_wrench_composer.force.norm(dim=-1)
        torque = env.robot.permanent_wrench_composer.torque.norm(dim=-1)
        assert (force <= 50.0 + 1e-4).all() and (torque <= 7.5 + 1e-4).all()
        on.append(force > 0)
    on = torch.stack(on)
    # no push in the first second (every episode starts with a gap of at least 1 s)
    assert not on[:49].any()
    # pushes are on for 0.6 / (0.6 + 2.5) of the time on average, ~20 %
    assert 0.12 < on.float().mean() < 0.28
    # every env was pushed, and each push ended within 1 s (50 steps)
    assert on.any(dim=0).all()
    longest = max(len(run) for run in "".join("1" if x else "0" for x in on[:, 0]).split("0"))
    assert longest <= 51
    # reset clears the push
    term.reset(torch.arange(64))
    assert (env.robot.permanent_wrench_composer.force == 0).all()


def test_joint_range_logger():
    env = _env(2)
    params = {"joint_groups": {"knee": ".*"}, "min_episode_s": 0.05}
    term = joint_range_logger(EventTermCfg(func=joint_range_logger, params=params), env)
    for q in (0.0, 0.3, -0.2, 0.1):
        env.robot.data.joint_pos.torch[:] = q
        term(env, None, **params)
    term.reset(torch.tensor([0, 1]))
    assert abs(env.extras["log"]["Gait/range_knee"] - 0.5) < 1e-6
    # episodes shorter than min_episode_s are not logged
    env.extras["log"].clear()
    term(env, None, **params)
    term.reset(torch.tensor([0]))
    assert "Gait/range_knee" not in env.extras["log"]
