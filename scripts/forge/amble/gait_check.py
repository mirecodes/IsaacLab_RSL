# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check that an amble policy's feet follow its clock, and optionally record robot 0 from a following camera.

Runs the training env on the easiest terrain level with a fixed forward command, and prints per leg:

* ``liftoff``: circular mean of the RL clock phase / 2 pi at the leg's lift-offs (amble: RL 0, FL 0.25, RR 0.5,
  FR 0.75) and the mean resultant length R (1 = every lift-off at the same phase);
* ``duty``: share of steps in contact (clock: the action's ``duty_factor``, 0.5 if it has none);
* ``match``: share of steps where contact equals the clock's stance (phase > 2 pi (1 - duty));

plus the forward velocity, its command and the number of falls. Writes ``<out>/gait_check.txt`` and, with
``--video``, ``<out>/amble.mp4``::

    euler enqueue amble_check -- python scripts/forge/amble/gait_check.py --task IsaacContrib-Velocity-A2Amble \\
        --checkpoint logs/rsl_rl/a2_amble/<run dir>/model_<N>.pt --out logs/amble/check --video
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

LEGS = ("FL", "FR", "RL", "RR")


def _t(x):
    """Torch view of a sensor or asset data buffer (some expose ``.torch``)."""
    return getattr(x, "torch", x)


def support_stats(history) -> list[str]:
    """Stance width and measured static margin from per-step (feet xy (n, 4, 2), contact (n, 4), alive (n,)).

    Width: mean |y| [m] of each foot while in contact (nominal 0.203 m from the URDF). Margin: signed distance [m] from
    the base origin (proxy for the center of mass) to the nearest edge of the convex hull of the feet in contact, on
    steps with at least three feet in contact (``crawl_margin.py``'s definition).
    """
    from crawl_margin import hull, margin  # same folder as this script

    feet = np.stack([h[0] for h in history])  # (T, n, 4, 2)
    contact = np.stack([h[1] for h in history]) & np.stack([h[2] for h in history])[..., None]
    alive = np.stack([h[2] for h in history])
    width = [np.abs(feet[..., i, 1][contact[..., i]]).mean() for i in range(len(LEGS))]
    n_contact = contact.sum(-1)[alive]
    margins = [
        margin(hull([tuple(p) for p in feet[t, e][contact[t, e]]])) for t, e in zip(*np.nonzero(contact.sum(-1) >= 3))
    ]
    m = np.array(margins) if margins else np.array([np.nan])
    share = [(n_contact == k).mean() for k in range(5)]
    return [
        "stance width |y| [m] (A2 nominal 0.203): " + ", ".join(f"{leg} {w:.3f}" for leg, w in zip(LEGS, width)),
        "feet in contact, share of steps: " + ", ".join(f"{k}: {s:.2f}" for k, s in enumerate(share)),
        f"margin with >= 3 feet [m]: mean {np.nanmean(m):+.3f}, p5 {np.nanpercentile(m, 5):+.3f}, "
        f"share < 0 {np.mean(m < 0):.2f}",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--seconds", type=float, default=20.0, help="Rollout length [s].")
    parser.add_argument("--vx", type=float, default=0.5, help="Forward velocity command [m/s].")
    parser.add_argument("--vy", type=float, default=0.0, help="Lateral velocity command [m/s] (left positive).")
    parser.add_argument("--contact_force", type=float, default=5.0, help="Foot contact threshold [N].")
    parser.add_argument("--video", action="store_true", help="Also record robot 0 from a following camera.")
    parser.add_argument("--eye", type=float, nargs=3, default=(-1.2, -1.8, 0.8), help="Camera offset [m].")
    parser.add_argument(
        "--push_y",
        type=float,
        default=None,
        help="Push test: every --push_interval s, add exactly this lateral velocity [m/s] to the base (to the left),"
        " and turn off the sustained external wrench. Default: the training pushes.",
    )
    parser.add_argument(
        "--feet",
        nargs=4,
        default=[f"{leg}_foot" for leg in LEGS],
        help="Foot bodies: front left, front right, hind left, hind right (ANYmal D: LF_FOOT RF_FOOT LH_FOOT RH_FOOT).",
    )
    parser.add_argument("--push_interval", type=float, default=4.0, help="Push period [s] for --push_y.")
    args, argv = parser.parse_known_args()

    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.app import launch_simulation
    from isaaclab.envs.utils.video_recorder_cfg import CAPTURE_VISUALIZER_TYPES
    from isaaclab.utils import to_dict
    from isaaclab.utils.math import quat_apply_inverse, yaw_quat

    from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
    from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args, _resolve_checkpoint
    from isaaclab_rl.entrypoints.common import (
        apply_env_overrides,
        close_env,
        create_isaaclab_env,
        pre_launch_video_config,
    )
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from isaaclab_tasks.utils import resolve_task_config

    args_cli = _parse_args(argv)
    if args_cli.num_envs is None:
        args_cli.num_envs = 64
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)
    if args.video:
        args_cli.video = "viz"
        pre_launch_video_config(env_cfg, args_cli)
    with launch_simulation(env_cfg, args_cli):
        env_cfg.video_recorders = []  # frames are captured here
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        # easiest terrain, fixed forward command, no resampling within the rollout
        env_cfg.scene.terrain.max_init_terrain_level = 0
        env_cfg.curriculum.terrain_levels = None
        ranges = env_cfg.commands.base_velocity.ranges
        ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z = (args.vx, args.vx), (args.vy, args.vy), (0.0, 0.0)
        env_cfg.commands.base_velocity.heading_command = False
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
        env_cfg.commands.base_velocity.resampling_time_range = (1.0e6, 1.0e6)
        if args.push_y is not None:
            # fixed-size lateral pushes only, so falls can be read against push size
            push = env_cfg.events.push_robot
            push.interval_range_s = (args.push_interval, args.push_interval)
            push.params["velocity_range"] = {"y": (args.push_y, args.push_y)}
            wrench = env_cfg.events.base_external_force_torque.params
            wrench["force_range"], wrench["torque_range"] = (0.0, 0.0), (0.0, 0.0)
            # start facing +x, so a push along world y hits the robot from the side
            env_cfg.events.reset_base.params["pose_range"]["yaw"] = (0.0, 0.0)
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
            base = env.unwrapped
            robot = base.scene["robot"]
            sensor = base.scene["contact_forces"]
            feet = sensor.find_bodies(args.feet, preserve_order=True)[0]
            foot_bodies = robot.find_bodies(args.feet, preserve_order=True)[0]
            term = base.action_manager.get_term("joint_pos")
            if hasattr(term, "phase"):
                # CPG tasks: the action term's leg phases (the teacher's CPG has no duty_factor: swing is phi <= pi)
                duty = getattr(term.cfg, "duty_factor", 0.5)

                def leg_phase():
                    return term.phase

            else:
                # clock tasks (Walk These Ways): the clock of the gait_contact_force reward, phase 0 at lift-off
                gait = base.reward_manager.get_term_cfg("gait_contact_force").params
                duty = gait["duty"]
                liftoff_times = torch.tensor(gait["liftoff"], device=base.device)

                def leg_phase():
                    t = (base.episode_length_buf.float() * base.step_dt).unsqueeze(1)
                    return 2.0 * math.pi * torch.remainder(gait["frequency"] * t - liftoff_times, 1.0)

            swing_end = 2.0 * math.pi * (1.0 - duty)
            os.makedirs(args.out, exist_ok=True)

            writer = viz = None
            if args.video:
                import imageio_ffmpeg

                viz = next(v for v in base.sim.visualizers if v.cfg.backend.visualizer_type in CAPTURE_VISUALIZER_TYPES)
                eye = torch.tensor(args.eye, device=base.device)

            n, legs = base.num_envs, len(LEGS)
            prev_contact = torch.ones(n, legs, dtype=torch.bool, device=base.device)
            alive = torch.ones(n, dtype=torch.bool, device=base.device)  # stats stop at an env's first reset
            liftoff_sum = torch.zeros(legs, dtype=torch.complex64, device=base.device)
            liftoff_count = torch.zeros(legs, device=base.device)
            contact_steps = torch.zeros(legs, device=base.device)
            match_steps = torch.zeros(legs, device=base.device)
            alive_steps = 0.0
            vx_sum, falls = 0.0, 0
            history = []  # (foot xy in the yaw frame, contact, alive) per step, for width and margin
            obs = env.get_observations()
            with torch.inference_mode():
                for _ in range(round(args.seconds / base.step_dt)):
                    obs, _, dones, extras = env.step(policy(obs))
                    policy.reset(dones)
                    time_outs = extras.get("time_outs", torch.zeros_like(dones))
                    falls += int((dones.bool() & ~time_outs.bool() & alive).sum())
                    alive &= ~dones.bool()
                    a = alive.float().unsqueeze(1)

                    fz = _t(sensor.data.net_forces_w)[:, feet, 2]
                    contact = fz > args.contact_force
                    phase = leg_phase()
                    stance = phase > swing_end
                    contact_steps += (contact.float() * a).sum(0)
                    match_steps += ((contact == stance).float() * a).sum(0)
                    alive_steps += float(alive.sum())
                    vx_sum += float((_t(robot.data.root_lin_vel_b)[:, 0] * alive).sum())
                    liftoff = prev_contact & ~contact & alive.unsqueeze(1)
                    ref = torch.polar(torch.ones_like(phase[:, 2]), phase[:, 2])  # hind-left leg's clock
                    liftoff_sum += (liftoff.to(torch.complex64) * ref.unsqueeze(1)).sum(0)
                    liftoff_count += liftoff.float().sum(0)
                    prev_contact = contact
                    # foot positions relative to the base origin, in the base's yaw frame (x forward, y left)
                    rel = _t(robot.data.body_pos_w)[:, foot_bodies] - _t(robot.data.root_pos_w).unsqueeze(1)
                    yaw = yaw_quat(_t(robot.data.root_quat_w)).repeat_interleave(legs, 0)
                    feet_b = quat_apply_inverse(yaw, rel.reshape(-1, 3)).view(n, legs, 3)
                    history.append((feet_b[..., :2].cpu().numpy(), contact.cpu().numpy(), alive.cpu().numpy()))

                    if args.video:
                        target = _t(robot.data.root_pos_w)[0]
                        base.sim.set_camera_view(tuple((target + eye).tolist()), tuple(target.tolist()))
                        base.sim.render()
                        frame = np.ascontiguousarray(np.asarray(viz.render_rgb_array())[..., :3])
                        if writer is None:
                            path = os.path.join(args.out, "amble.mp4")
                            size = (frame.shape[1], frame.shape[0])
                            writer = imageio_ffmpeg.write_frames(path, size, fps=round(1.0 / base.step_dt))
                            writer.send(None)
                        writer.send(frame)
            if writer is not None:
                writer.close()

            mean = liftoff_sum / liftoff_count.clamp(min=1)
            timing = (torch.angle(mean) / (2.0 * math.pi)) % 1.0
            lines = [
                f"policy {resume_path}",
                f"{n} envs, {args.seconds} s, cmd vx {args.vx} vy {args.vy} m/s, contact > {args.contact_force} N, "
                f"push_y {args.push_y} m/s every {args.push_interval} s",
                f"vx {vx_sum / max(alive_steps, 1):.3f} m/s, falls {falls}",
                "leg  liftoff (RL clock)  R     lift-offs  duty   match",
            ]
            for i, leg in enumerate(LEGS):
                lines.append(
                    f"{leg}   {timing[i]:.3f}              {mean[i].abs():.2f}  {int(liftoff_count[i]):9d}  "
                    f"{contact_steps[i] / max(alive_steps, 1):.2f}   {match_steps[i] / max(alive_steps, 1):.2f}"
                )
            lines.append(f"expected amble/crawl: liftoff FL 0.25, FR 0.75, RL 0.00, RR 0.50; duty {duty:.2f}")
            lines += support_stats(history)
            text = "\n".join(lines)
            print(text, flush=True)
            with open(os.path.join(args.out, "gait_check.txt"), "w") as f:
                f.write(text + "\n")
        finally:
            close_env(env)


if __name__ == "__main__":
    main()
