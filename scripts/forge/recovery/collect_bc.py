# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""States and mean actions of the base walker on its own task, for the replay loss of ``AnchoredPPO`` (2026-12-16).

The walker runs the training task (training commands, pushes, the whole terrain, no play mode). Every step, after the
first 100, the ``policy`` and ``privileged`` observation groups and the walker's mean action of all robots are stored;
``--keep`` random samples are saved as ``{"policy", "privileged", "action"}`` float32 CPU tensors::

    euler enqueue bc_collect_a2 -- python scripts/forge/recovery/collect_bc.py \\
        --task IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Fast-Blind-Hip \\
        --checkpoint logs/rsl_rl/a2_blind/<run dir>/model_<N>.pt --out logs/recovery/bc/a2_blind.pt
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import os  # noqa: E402

import torch  # noqa: E402

GROUPS = ("policy", "privileged")
"""Observation groups of the base walker's actor."""
SKIP_STEPS = 100
"""Steps before the first sample [steps]: the robots leave their reset pose."""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="logs/recovery/bc/a2_blind.pt", help="Output file.")
    parser.add_argument("--steps", type=int, default=600, help="Environment steps, the skipped ones included.")
    parser.add_argument("--keep", type=int, default=500_000, help="Random samples kept.")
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
    # the training task: commands, pushes and the terrain curriculum as in training
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)
    with launch_simulation(env_cfg, args_cli):
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        # robots on all tiles from the start (as recovery/env_cfg.py)
        terrain_curriculum = getattr(env_cfg.curriculum, "terrain_particle_filter", None)
        if terrain_curriculum is not None:
            terrain_curriculum.params["warmup_iterations"] = 0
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
            store = {name: [] for name in (*GROUPS, "action")}
            obs, _ = env.reset()
            with torch.inference_mode():
                for step in range(args.steps):
                    action = policy(obs)  # the mean action
                    if step >= SKIP_STEPS:
                        for g in GROUPS:
                            store[g].append(obs[g].float().cpu())
                        store["action"].append(action.float().cpu())
                    obs, _, dones, _ = env.step(action)
                    policy.reset(dones)
            data = {k: torch.cat(v) for k, v in store.items()}
            total = len(data["action"])
            keep = torch.randperm(total)[: args.keep]
            data = {k: v[keep].clone() for k, v in data.items()}
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            torch.save(data, args.out)
            print(f"[collect_bc] policy {resume_path}", flush=True)
            print(f"[collect_bc] {total} samples collected, {len(keep)} kept -> {args.out}", flush=True)
            for k, v in data.items():
                print(f"[collect_bc] {k}: shape {tuple(v.shape)}", flush=True)
            fmt = lambda x: " ".join(f"{float(i):+.2f}" for i in x)  # noqa: E731
            print(f"[collect_bc] action mean per dimension: {fmt(data['action'].mean(0))}", flush=True)
            print(f"[collect_bc] action std per dimension: {fmt(data['action'].std(0))}", flush=True)
        finally:
            close_env(env)


if __name__ == "__main__":
    main()
