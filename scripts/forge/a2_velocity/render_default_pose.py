# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Side-view stills of one robot on the easiest tile: held at its default joint pose (zero actions, so the PD
targets are the default joint positions), then, with ``--checkpoint``, standing under the policy at a zero command.

Each still is overlaid with the base height above the feet and the mean joint angles (target and actual)::

    euler enqueue a2_default_pose -- python scripts/forge/a2_velocity/render_default_pose.py \\
        --task IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Privileged \\
        --checkpoint logs/rsl_rl/<experiment>/<run dir>/model_<N>.pt --out logs/default_pose/a2

Writes ``<out>/default_pose.png``, ``<out>/policy_stand.png`` and ``<out>/pose.txt``.
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402


def overlay(frame, lines: list[str], font):
    """Text lines on a dark box in the top-left corner (as ``fault_injector/render_foot_stuck.py``)."""
    from PIL import Image, ImageDraw

    img = Image.fromarray(np.ascontiguousarray(np.asarray(frame)[..., :3]))
    d = ImageDraw.Draw(img, "RGBA")
    row = 36
    width = max(d.textlength(text, font=font) for text in lines)
    d.rectangle([12, 12, 40 + width, 24 + row * len(lines)], fill=(0, 0, 0, 170))
    for i, text in enumerate(lines):
        d.text((26, 18 + row * i), text, fill=(235, 235, 235), font=font)
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--feet", nargs=4, default=["FL_foot", "FR_foot", "RL_foot", "RR_foot"], help="Foot bodies.")
    parser.add_argument("--groups", nargs="+", default=["hip", "thigh", "calf"], help="Joint name parts to average.")
    parser.add_argument("--seconds", type=float, default=3.0, help="Settling time before each still [s].")
    parser.add_argument("--eye", type=float, nargs=3, default=(0.0, -1.4, 0.05), help="Camera offset [m].")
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
        # easiest tile, no pushes, zero command
        env_cfg.curriculum.terrain_particle_filter.params["warmup_iterations"] = 10**9
        env_cfg.events.push_robot = None
        env_cfg.events.base_external_force_torque = None
        env_cfg.commands.base_velocity.rel_standing_envs = 1.0
        env_cfg.episode_length_s = 2 * args.seconds + 5.0
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        try:
            env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            base = env.unwrapped
            robot = base.scene["robot"]
            feet = [robot.body_names.index(f) for f in args.feet]
            viz = next(v for v in base.sim.visualizers if v.cfg.backend.visualizer_type in CAPTURE_VISUALIZER_TYPES)
            from PIL import ImageFont

            try:
                font = ImageFont.load_default(size=28)
            except TypeError:  # Pillow < 10.1
                font = ImageFont.load_default()
            os.makedirs(args.out, exist_ok=True)
            report = []

            def still(name: str, title: str, act) -> None:
                obs, _ = env.reset()
                with torch.inference_mode():
                    for _ in range(round(args.seconds / base.step_dt)):
                        obs, _, _, _ = env.step(act(obs))
                root = robot.data.root_pos_w.torch[0]
                foot = robot.data.body_link_pos_w.torch[0, feet]
                height = (root[2] - foot[:, 2]).tolist()
                q = robot.data.joint_pos.torch[0]
                q0 = robot.data.default_joint_pos.torch[0]
                lines = [title, "base above foot [m]: " + " ".join(f"{h:.3f}" for h in height)]
                for g in args.groups:
                    ids = [i for i, n in enumerate(robot.joint_names) if g in n]
                    lines.append(
                        f"{g} [rad]: default {' '.join(f'{q0[i]:+.2f}' for i in ids)}"
                        f" | actual {' '.join(f'{q[i]:+.2f}' for i in ids)}"
                    )
                target = 0.5 * (root + foot.mean(dim=0))
                eye = torch.tensor(args.eye, device=base.device)
                base.sim.set_camera_view(tuple((target + eye).tolist()), tuple(target.tolist()))
                for _ in range(3):  # let the renderer catch up with the camera
                    base.sim.render()
                overlay(viz.render_rgb_array(), lines, font).save(os.path.join(args.out, f"{name}.png"))
                report.extend(lines + [""])
                print("\n".join(lines), flush=True)

            zeros = torch.zeros(1, base.action_manager.total_action_dim, device=base.device)
            still("default_pose", "default joint pose (zero actions = PD targets at the default)", lambda obs: zeros)
            if args_cli.checkpoint:
                runner = OnPolicyRunner(env, to_dict(agent_cfg), log_dir=None, device=agent_cfg.device)
                runner.load(args_cli.checkpoint)
                policy = runner.get_inference_policy(device=base.device)
                still("policy_stand", f"policy at command 0: {os.path.basename(args_cli.checkpoint)}", policy)
            with open(os.path.join(args.out, "pose.txt"), "w") as f:
                f.write("\n".join(report))
        finally:
            close_env(env)


if __name__ == "__main__":
    main()
