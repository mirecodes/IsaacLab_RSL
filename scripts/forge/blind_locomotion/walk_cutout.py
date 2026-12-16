# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Transparent-background PNG stills of one robot walking straight on a flat plane under its policy (for slides).

The terrain is hidden in the viewer and every still is rendered twice, once on a black and once on a white
background; the difference gives the alpha (difference matting), so anti-aliased edges stay clean. Each still is
cropped to the robot plus ``--pad`` pixels::

    euler enqueue cutout_a2 -- python scripts/forge/blind_locomotion/walk_cutout.py \\
        --task IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Fast-Blind-Hip \\
        --checkpoint $PWD/logs/rsl_rl/a2_blind/<run dir>/model_<N>.pt --out logs/walk_cutout/a2

Writes ``<out>/walk_<i>.png`` (``--frames`` stills, ``--every`` policy steps apart, after ``--settle`` seconds).
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402


def cutout(black: np.ndarray, white: np.ndarray, pad: int):
    """RGBA from two renders of the same scene on a black and a white background, cropped to alpha > 0."""
    k, w = black.astype(np.float32), white.astype(np.float32)
    alpha = np.clip(1.0 - (w - k).mean(axis=2) / 255.0, 0.0, 1.0)
    rgb = np.clip(k / np.maximum(alpha, 1e-3)[..., None], 0, 255)  # un-premultiply (the black render is rgb * alpha)
    rgba = np.dstack([rgb, alpha * 255.0]).round().astype(np.uint8)
    rgba[alpha < 1.0 / 255.0] = 0
    ys, xs = np.nonzero(alpha >= 1.0 / 255.0)
    if len(ys) == 0:
        return rgba
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, rgba.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, rgba.shape[1])
    return rgba[y0:y1, x0:x1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--vx", type=float, default=0.8, help="Forward command [m/s].")
    parser.add_argument("--settle", type=float, default=3.0, help="Walking time before the first still [s].")
    parser.add_argument("--frames", type=int, default=12, help="Number of stills.")
    parser.add_argument("--every", type=int, default=2, help="Policy steps between stills.")
    parser.add_argument("--eye", type=float, nargs=3, default=(0.0, -2.0, 0.0), help="Camera offset from base in the heading frame [m] (default: right side).")
    parser.add_argument("--pad", type=int, default=8, help="Margin around the robot [px].")
    args, argv = parser.parse_known_args(sys.argv[1:])

    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.app import launch_simulation
    from isaaclab.envs.utils.video_recorder_cfg import CAPTURE_VISUALIZER_TYPES
    from isaaclab.utils import to_dict

    from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
    from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args
    from isaaclab_rl.entrypoints.common import (
        apply_env_overrides,
        close_env,
        create_isaaclab_env,
        pre_launch_video_config,
    )
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from isaaclab_tasks.utils import resolve_task_config

    args_cli = _parse_args(argv)
    args_cli.num_envs = 1
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)
    args_cli.video = "viz"
    pre_launch_video_config(env_cfg, args_cli)
    with launch_simulation(env_cfg, args_cli):
        env_cfg.video_recorders = []
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        # flat plane, straight walk at a fixed command, no pushes, no command arrows (as fault_signal/signal_step.py)
        env_cfg.scene.terrain.terrain_type = "plane"
        env_cfg.scene.terrain.terrain_generator = None
        env_cfg.curriculum.terrain_particle_filter = None
        if hasattr(env_cfg.events, "terrain_traversability"):
            env_cfg.events.terrain_traversability = None
        if hasattr(env_cfg.curriculum, "lin_vel_x"):
            env_cfg.curriculum.lin_vel_x = None
        command = env_cfg.commands.base_velocity
        if hasattr(command, "max_lin_vel_x_easy"):
            from isaaclab.envs.mdp import UniformVelocityCommand

            command.class_type = UniformVelocityCommand
        command.ranges.lin_vel_x, command.ranges.lin_vel_y = (args.vx, args.vx), (0.0, 0.0)
        command.ranges.ang_vel_z = (0.0, 0.0)
        if hasattr(command.ranges, "heading"):
            command.ranges.heading = (0.0, 0.0)
        command.rel_standing_envs = 0.0
        command.resampling_time_range = (1.0e6, 1.0e6)
        command.debug_vis = False
        env_cfg.events.push_robot = None
        if hasattr(env_cfg.events, "base_external_force_torque"):
            env_cfg.events.base_external_force_torque = None
        env_cfg.episode_length_s = args.settle + args.frames * args.every * 0.1 + 5.0
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        try:
            env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            base = env.unwrapped
            robot = base.scene["robot"]
            viz = next(v for v in base.sim.visualizers if v.cfg.backend.visualizer_type in CAPTURE_VISUALIZER_TYPES)
            viewer = viz._viewer
            # hide the ground: static shapes (no body) are drawn only through their VISIBLE flag
            for batch in viewer._shape_instances.values():
                if batch.static:
                    batch.flags = 0
            viewer.show_ground = False
            renderer = viewer.renderer

            def shot(color: float) -> np.ndarray:
                renderer.draw_sky = False
                renderer.sky_upper = renderer.sky_lower = (color, color, color)
                viz._render_frame()
                return viewer.get_frame().numpy().copy()

            runner = OnPolicyRunner(env, to_dict(agent_cfg), log_dir=None, device=agent_cfg.device)
            runner.load(args_cli.checkpoint)
            policy = runner.get_inference_policy(device=base.device)
            from PIL import Image

            os.makedirs(args.out, exist_ok=True)
            obs, _ = env.reset()
            eye = torch.tensor(args.eye, device=base.device)
            with torch.inference_mode():
                for _ in range(round(args.settle / base.step_dt)):
                    obs, _, _, _ = env.step(policy(obs))
                for i in range(args.frames):
                    for _ in range(args.every):
                        obs, _, _, _ = env.step(policy(obs))
                    target = robot.data.root_pos_w.torch[0].clone()
                    target[2] -= 0.15  # aim a little below the base, so the feet are centred too
                    # the eye offset is in the heading frame (x forward, y left), since the reset yaw is random
                    yaw = robot.data.heading_w.torch[0]
                    c, s = torch.cos(yaw), torch.sin(yaw)
                    offset = torch.stack([c * eye[0] - s * eye[1], s * eye[0] + c * eye[1], eye[2]])
                    base.sim.set_camera_view(tuple((target + offset).tolist()), tuple(target.tolist()))
                    shot(0.0)  # let the camera settle
                    black, white = shot(0.0), shot(1.0)
                    path = os.path.join(args.out, f"walk_{i:02d}.png")
                    Image.fromarray(cutout(black, white, args.pad), "RGBA").save(path)
                    print(path, flush=True)
        finally:
            close_env(env)


if __name__ == "__main__":
    main()
