# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check the foot ray scanners of a task: rays hang under each foot and read the ground near the foot height.

Runs the task's env with zero actions on the easiest tiles and prints, per foot scanner, the horizontal distance of
the first (center) ray to the foot, the center ray's height (hit minus foot) and the spread of the other rays::

    euler exec -- python scripts/forge/a2_velocity/check_foot_rays.py \\
        --task IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Privileged --scanners foot_scanner_FL ...
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402

import torch  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scanners", nargs="+", required=True, help="Foot scanner sensor names.")
    parser.add_argument("--steps", type=int, default=50, help="Zero-action steps before measuring.")
    args, argv = parser.parse_known_args()

    from isaaclab.app import launch_simulation

    from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args
    from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env

    from isaaclab_tasks.utils import resolve_task_config

    args_cli = _parse_args(argv)
    if args_cli.num_envs is None:
        args_cli.num_envs = 64
    env_cfg, _ = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)
    with launch_simulation(env_cfg, args_cli):
        apply_env_overrides(args_cli, env_cfg)
        # the warm start (easiest tile of every type) for the whole check
        env_cfg.curriculum.terrain_particle_filter.params["warmup_iterations"] = 10**9
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        try:
            base = env.unwrapped
            base.reset()
            zeros = torch.zeros(base.num_envs, base.action_manager.total_action_dim, device=base.device)
            for _ in range(args.steps):
                base.step(zeros)
            for name in args.scanners:
                sensor = base.scene.sensors[name]
                hits = sensor.data.ray_hits_w.torch
                foot = sensor.data.pos_w.torch
                off_xy = (hits[:, 0, :2] - foot[:, :2]).norm(dim=-1)
                height = hits[..., 2] - foot[:, 2:3]
                print(
                    f"{name}: {hits.shape[1]} rays | center ray xy offset to foot [m] mean {off_xy.mean():.4f}"
                    f" max {off_xy.max():.4f} | center height [m] mean {height[:, 0].mean():.3f}"
                    f" | other rays height [m] mean {height[:, 1:].mean():.3f} std {height[:, 1:].std():.3f}"
                    f" | nan {torch.isnan(height).sum().item()}"
                )
        finally:
            close_env(env)


if __name__ == "__main__":
    main()
