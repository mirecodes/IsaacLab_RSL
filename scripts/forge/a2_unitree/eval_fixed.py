# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fixed-condition evaluation of an A2 Unitree walking policy: same command and same terrain for every checkpoint.

Training logs of different checkpoints are not comparable (command ranges and terrain levels follow the curricula).
Here both curricula are off, robots are spread evenly over all terrain levels and columns (each keeps its tile),
and for every ``--vx`` all robots hold the command (vx, 0, 0) for ``--seconds``. Training events (pushes,
randomization) stay on and the episode is longer than the rollout, so only terminations end it. Each robot's first
episode is scored, with deterministic actions. Columns, per vx and terrain level (plus an ``all`` row)::

    fall     share of robots ended by fell_over or illegal_contact
    v        mean base-frame forward speed of robots while alive [m/s]
    err      mean |v - vx| of robots while alive [m/s]
    n        robots

Writes ``<out>/eval_fixed.txt``::

    euler enqueue <name> -- python scripts/forge/a2_unitree/eval_fixed.py --task <task> \\
        --checkpoint <model .pt> --out logs/eval_fixed/<name>
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import os  # noqa: E402

import torch  # noqa: E402


def _t(x):
    """Torch view of a sensor or asset data buffer (some expose ``.torch``)."""
    return getattr(x, "torch", x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--vx", type=float, nargs="+", default=(0.5, 1.0, 1.5, 2.0), help="Forward commands [m/s].")
    parser.add_argument("--seconds", type=float, default=10.0, help="Rollout per command [s].")
    args, argv = parser.parse_known_args()

    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.app import launch_simulation
    from isaaclab.utils import to_dict

    from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
    from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args, _resolve_checkpoint
    from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from isaaclab_tasks.utils import resolve_task_config

    args_cli = _parse_args(argv)
    if args_cli.num_envs is None:
        args_cli.num_envs = 2000
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)
    with launch_simulation(env_cfg, args_cli):
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        env_cfg.events.video_camera = None
        env_cfg.episode_length_s = args.seconds + 5.0
        env_cfg.curriculum.terrain_levels = None
        env_cfg.curriculum.command_vel = None
        # the command is only set by us: no heading control, no standing envs, no resampling during the rollout
        cmd_cfg = env_cfg.commands.base_velocity
        cmd_cfg.heading_command = False
        cmd_cfg.rel_standing_envs = 0.0
        cmd_cfg.resampling_time_range = (1.0e6, 1.0e6)
        log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        resume_path = _resolve_checkpoint(args_cli, agent_cfg, env_cfg, log_root_path)
        if resume_path is None:
            return
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        try:
            env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            runner = OnPolicyRunner(env, to_dict(agent_cfg), log_dir=None, device=agent_cfg.device)
            runner.load(resume_path)
            policy = runner.get_inference_policy(device=env.unwrapped.device)
            evaluate(args, env, policy, resume_path)
        finally:
            close_env(env)


def evaluate(args, env, policy, resume_path) -> None:
    base = env.unwrapped
    robot = base.scene["robot"]
    terrain = base.scene.terrain
    command = base.command_manager.get_term("base_velocity").vel_command_b
    n, dt, device = base.num_envs, base.step_dt, base.device
    steps = round(args.seconds / dt)
    # robot i keeps tile (level, column): columns fastest, then levels, so any multiple of rows x cols is even
    rows, cols = terrain.terrain_origins.shape[:2]
    idx = torch.arange(n, device=device)
    level, column = (idx // cols) % rows, idx % cols
    terrain.terrain_levels[:] = level
    terrain.terrain_types[:] = column
    terrain.env_origins[:] = terrain.terrain_origins[level, column]
    lines = [f"policy {resume_path}", f"{n} robots, {args.seconds:g} s per command (vx, 0, 0)"]
    lines.append(f"{'vx':>5s} {'level':>5s} {'fall':>7s} {'v':>7s} {'err':>7s} {'n':>6s}")
    os.makedirs(args.out, exist_ok=True)
    for vx in args.vx:
        fixed = torch.tensor((vx, 0.0, 0.0), device=device)
        with torch.inference_mode():
            env.reset()
            policy.reset()  # recurrent policies: zero hidden state for every robot (no-op for MLPs)
            command[:] = fixed
            obs = env.get_observations()  # recomputed: the reset obs holds the sampled command
        alive = torch.ones(n, dtype=torch.bool, device=device)
        fell = torch.zeros(n, dtype=torch.bool, device=device)
        v_sum, err_sum, count = (torch.zeros(n, device=device) for _ in range(3))
        with torch.inference_mode():
            for step in range(steps):
                command[:] = fixed
                obs, _, dones, _ = env.step(policy(obs))
                policy.reset(dones)
                if step == 0:  # the check: nothing resampled or rotated the command during the step
                    ok = ~dones.bool()
                    assert ok.any() and torch.allclose(command[ok], fixed.expand_as(command[ok])), command[ok][:3]
                fell |= alive & base.termination_manager.terminated
                alive &= ~dones.bool()
                w = alive.float()
                v = _t(robot.data.root_lin_vel_b)[:, 0]
                v_sum += w * v
                err_sum += w * (v - vx).abs()
                count += w
        for lv in (*range(rows), None):
            m = torch.ones(n, dtype=torch.bool, device=device) if lv is None else level == lv
            c = count[m].sum().clamp(min=1.0)
            label = "all" if lv is None else str(lv)
            line = (
                f"{vx:5.2f} {label:>5s} {float(fell[m].float().mean()):7.3f} {float(v_sum[m].sum() / c):7.3f}"
                f" {float(err_sum[m].sum() / c):7.3f} {int(m.sum()):6d}"
            )
            lines.append(line)
            print(line, flush=True)
    with open(os.path.join(args.out, "eval_fixed.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
