# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Find where the first non-finite value appears in a training env: physics state, sensors, our action term, or an
observation term.

Runs the task's training env (all envs, training terrain, events and curriculum) with a checkpoint's policy plus the
checkpoint's action noise, as during PPO rollouts. After every step it checks each quantity below for NaN/Inf and
keeps the last ``--history`` steps of all of them. At the first non-finite value it writes, for the first bad env,
which quantities went bad and their values over the kept steps, then stops::

    euler enqueue nan_hunt -- python scripts/forge/amble/nan_hunt.py --task IsaacContrib-Velocity-A2Amble-Wrench2 \\
        --checkpoint logs/rsl_rl/<experiment>/<run>/model_100.pt --out logs/amble/nan_hunt
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import collections  # noqa: E402
import os  # noqa: E402

import torch  # noqa: E402


def _t(x):
    return getattr(x, "torch", x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--max_steps", type=int, default=20000, help="Policy steps before giving up.")
    parser.add_argument("--history", type=int, default=10, help="Steps kept before the first non-finite value.")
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
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)
    with launch_simulation(env_cfg, args_cli):
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        resume_path = _resolve_checkpoint(args_cli, agent_cfg, env_cfg, log_root_path)
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        try:
            env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            runner = OnPolicyRunner(env, to_dict(agent_cfg), log_dir=None, device=agent_cfg.device)
            runner.load(resume_path)
            policy = runner.get_inference_policy(device=env.unwrapped.device)
            ckpt = torch.load(resume_path, map_location=env.unwrapped.device, weights_only=False)
            std = ckpt["actor_state_dict"]["distribution.std_param"].abs()
            base = env.unwrapped
            robot = base.scene["robot"]
            sensor = base.scene["contact_forces"]
            term = base.action_manager.get_term("joint_pos")
            obs_names = base.observation_manager._group_obs_term_names["policy"]
            obs_cfgs = base.observation_manager._group_obs_term_cfgs["policy"]
            wrench = robot.permanent_wrench_composer

            def snapshot(actions: torch.Tensor) -> dict[str, torch.Tensor]:
                """Everything that feeds or comes out of one step, (num_envs, k) each."""
                n = base.num_envs
                d = robot.data
                s = {
                    "action": actions,
                    "joint_target": term.processed_actions,
                    "cpg_phase": getattr(term, "phase", torch.zeros(n, 1, device=base.device)),
                    "ext_force_b": _t(wrench.out_force_b).reshape(n, -1),
                    "ext_torque_b": _t(wrench.out_torque_b).reshape(n, -1),
                    "root_pos_w": _t(d.root_pos_w),
                    "root_quat_w": _t(d.root_quat_w),
                    "root_lin_vel_w": _t(d.root_lin_vel_w),
                    "root_ang_vel_w": _t(d.root_ang_vel_w),
                    "joint_pos": _t(d.joint_pos),
                    "joint_vel": _t(d.joint_vel),
                    "applied_torque": _t(d.applied_torque),
                    "body_pos_w": _t(d.body_pos_w).reshape(n, -1),
                    "contact_force_w": _t(sensor.data.net_forces_w).reshape(n, -1),
                }
                for name, cfg in zip(obs_names, obs_cfgs):
                    s[f"obs/{name}"] = _t(cfg.func(base, **cfg.params)).reshape(n, -1)
                return {k: v.detach().clone().float() for k, v in s.items()}

            ring = collections.deque(maxlen=args.history)
            os.makedirs(args.out, exist_ok=True)
            obs = env.get_observations()
            lines = [f"policy {resume_path}", f"task {args_cli.task}, {base.num_envs} envs, action std {std.tolist()}"]
            with torch.inference_mode():
                for step in range(args.max_steps):
                    actions = policy(obs)
                    actions = actions + torch.randn_like(actions) * std
                    obs, _, dones, _ = env.step(actions)
                    snap = snapshot(actions)
                    snap["done"] = dones.float().unsqueeze(1)
                    ring.append(snap)
                    bad = {k: ~torch.isfinite(v).all(dim=1) for k, v in snap.items()}
                    any_bad = torch.stack(list(bad.values())).any(dim=0)
                    if step % 1000 == 0:
                        print(f"[nan_hunt] step {step}: all finite", flush=True)
                    if not any_bad.any():
                        continue
                    envs = torch.nonzero(any_bad).flatten()
                    e = int(envs[0])
                    lines.append(f"first non-finite value at step {step}; bad envs {envs[:16].tolist()} ({len(envs)})")
                    lines.append(f"bad quantities in env {e}: {[k for k, v in bad.items() if v[e]]}")
                    for k in bad:
                        lines.append(f"  {k}: {int(bad[k].sum())} envs non-finite")
                    lines.append(f"history of env {e}, oldest first (step {step - len(ring) + 1} .. {step}):")
                    for k in ring[-1]:
                        lines.append(f"== {k}")
                        for i, h in enumerate(ring):
                            vals = ", ".join(f"{x:.4g}" for x in h[k][e].tolist())
                            lines.append(f"  t{i - len(ring) + 1:+d}: {vals}")
                    torch.save({k: [h[k][e].cpu() for h in ring] for k in ring[-1]}, os.path.join(args.out, "env.pt"))
                    break
                else:
                    lines.append(f"no non-finite value in {args.max_steps} steps")
            text = "\n".join(lines)
            print(text, flush=True)
            with open(os.path.join(args.out, "nan_hunt.txt"), "w") as f:
                f.write(text + "\n")
        finally:
            close_env(env)


if __name__ == "__main__":
    main()
