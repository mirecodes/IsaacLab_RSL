# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terrain ability of a lattice-task policy at fixed difficulty: one row per terrain type and level.

The particle-filter curriculum keeps every policy on tiles it can just traverse, so training metrics do not compare
policies on the same ground. Here the filter is frozen and every particle of every type is pinned to the lattice
point at ``--levels`` (each parameter at round(level x (values - 1)), 0 easiest, 1 hardest). All robots reset
there, hold a forward command of ``--vx`` for ``--seconds``, and each robot's first episode is scored (training
events such as pushes stay on; the episode is longer than the rollout, so only terminations end it)::

    fall     share of robots terminated (not timed out) within the rollout
    trav     share of on-tile steps moving faster than 0.2 m/s along the command (the filter's own label)
    v        mean base speed along the command [m/s]
    angvel   rms roll-pitch rate [rad/s]
    vz       rms vertical base speed [m/s]

Writes ``<out>/eval_level.txt``::

    euler enqueue <name> -- python scripts/forge/blind_locomotion/eval_level.py --task <task> \\
        --checkpoint <model .pt> --out logs/eval_level/<name>
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import os  # noqa: E402

import torch  # noqa: E402

COLUMNS = ("fall", "trav", "v", "angvel", "vz")


def _t(x):
    """Torch view of a sensor or asset data buffer (some expose ``.torch``)."""
    return getattr(x, "torch", x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--levels", type=float, nargs="+", default=(0.0, 0.25, 0.5, 0.75, 1.0))
    parser.add_argument("--vx", type=float, default=1.0, help="Forward command [m/s].")
    parser.add_argument("--seconds", type=float, default=8.0, help="Rollout per level [s].")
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
        args_cli.num_envs = 1024
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)
    with launch_simulation(env_cfg, args_cli):
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        env_cfg.events.video_camera = None
        env_cfg.episode_length_s = args.seconds + 5.0
        env_cfg.commands.base_velocity.heading_command = False
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
        # frozen filter: no warm start, no update during the evaluation
        pf_params = env_cfg.curriculum.terrain_particle_filter.params
        pf_params["warmup_iterations"] = 0
        pf_params["update_every"] = 10**9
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
    manager = base.curriculum_manager
    pf = manager._term_cfgs[manager.active_terms.index("terrain_particle_filter")].func
    command = base.command_manager.get_term("base_velocity").vel_command_b
    n, dt, device = base.num_envs, base.step_dt, base.device
    types = pf.type_names
    steps = round(args.seconds / dt)
    lines = [f"policy {resume_path}", f"{n} robots, {args.seconds:g} s at vx {args.vx:g} m/s per level"]
    lines.append(f"{'type':16s} {'level':>5s} {'robots':>6s} " + " ".join(f"{c:>7s}" for c in COLUMNS))
    os.makedirs(args.out, exist_ok=True)
    for level in args.levels:
        for t, shape in enumerate(pf.filter.shapes):
            pf.filter.particles[t][:] = torch.round(level * (shape - 1)).long()
        with torch.inference_mode():
            env.reset()
            obs = env.get_observations()
        env_type = pf.env_type.clone()
        alive = torch.ones(n, dtype=torch.bool, device=device)
        fell = torch.zeros(n, dtype=torch.bool, device=device)
        acc = {k: torch.zeros(n, device=device) for k in ("trav", "v", "angvel", "vz", "count", "on_tile")}
        with torch.inference_mode():
            for _ in range(steps):
                command[:] = torch.tensor((args.vx, 0.0, 0.0), device=device)
                obs, _, dones, _ = env.step(policy(obs))
                policy.reset(dones)
                terminated = base.termination_manager.terminated
                fell |= alive & terminated
                alive &= ~dones.bool()
                w = alive.float()
                lin = _t(robot.data.root_lin_vel_b)
                along = lin[:, 0]
                offset = _t(robot.data.root_pos_w)[:, :2] - pf.tile_center[:, :2]
                on_tile = w * (offset.abs().amax(dim=1) < pf.tile_half_size).float()
                acc["trav"] += on_tile * (along > 0.2).float()
                acc["on_tile"] += on_tile
                acc["v"] += w * along
                acc["angvel"] += w * (_t(robot.data.root_ang_vel_b)[:, :2] ** 2).sum(dim=1)
                acc["vz"] += w * lin[:, 2] ** 2
                acc["count"] += w
        for t, name in enumerate(types):
            m = env_type == t
            if not m.any():
                continue
            count = acc["count"][m].sum().clamp(min=1.0)
            row = {
                "fall": float(fell[m].float().mean()),
                "trav": float(acc["trav"][m].sum() / acc["on_tile"][m].sum().clamp(min=1.0)),
                "v": float(acc["v"][m].sum() / count),
                "angvel": float((acc["angvel"][m].sum() / count).sqrt()),
                "vz": float((acc["vz"][m].sum() / count).sqrt()),
            }
            line = f"{name:16s} {level:5.2f} {int(m.sum()):6d} " + " ".join(f"{row[c]:7.3f}" for c in COLUMNS)
            lines.append(line)
            print(line, flush=True)
    with open(os.path.join(args.out, "eval_level.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
