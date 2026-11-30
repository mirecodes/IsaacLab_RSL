# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Step the fault signal of a ``fault_signal`` policy while it walks a fixed command, and record the reaction.

Every robot gets the same command (``--vx``, ``--wz``, never resampled). The signal is held at each value of
``--signals`` for ``--hold`` seconds in turn (default 0, 0.5, 1, 0: walk, warn, stop, recover). Per policy step,
averaged over the robots that have not fallen, writes ``<out>/signal_step.csv``::

    t, s, vx, vy, wz, tilt [deg], angvel [rad/s, rms roll-pitch rate], height [m, base above mean foot], stance
    [feet in contact], qvel [rad/s, rms joint velocity], alive [share]

and, with ``--video``, ``<out>/signal_step.mp4`` of robot 0 from a following camera::

    python scripts/forge/fault_signal/signal_step.py --task IsaacContrib-Velocity-FaultSignal-AnymalD-Calm \\
        --checkpoint <model .pt> --vx 1.0 --wz 0.3 --video --out logs/fault_signal/step_anymal_turn
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

COLUMNS = ("t", "s", "vx", "vy", "wz", "tilt", "angvel", "height", "stance", "qvel", "alive")


def _t(x):
    return getattr(x, "torch", x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--vx", type=float, default=1.0, help="Forward velocity command [m/s].")
    parser.add_argument("--wz", type=float, default=0.0, help="Yaw rate command [rad/s].")
    parser.add_argument("--signals", type=float, nargs="+", default=(0.0, 0.5, 1.0, 0.0), help="Signal stages.")
    parser.add_argument("--hold", type=float, default=5.0, help="Seconds per signal stage.")
    parser.add_argument("--feet", default=".*(foot|FOOT)", help="Foot body regex of the contact sensor.")
    parser.add_argument("--contact_force", type=float, default=5.0, help="Foot contact threshold [N].")
    parser.add_argument("--flat", action="store_true", help="Flat plane instead of the training terrain.")
    parser.add_argument("--video", action="store_true", help="Also record robot 0 from a following camera.")
    parser.add_argument("--eye", type=float, nargs=3, default=(-2.0, -2.8, 1.2), help="Camera offset [m].")
    args, argv = parser.parse_known_args()

    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.app import launch_simulation
    from isaaclab.envs.utils.video_recorder_cfg import CAPTURE_VISUALIZER_TYPES
    from isaaclab.utils import to_dict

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
        env_cfg.events.video_camera = None
        command = env_cfg.commands.base_velocity
        ranges = command.ranges
        ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z = (args.vx, args.vx), (0.0, 0.0), (args.wz, args.wz)
        command.resampling_time_range = (1.0e6, 1.0e6)
        if args.flat:
            # a flat plane; the particle-filter curriculum and its labels need the generated tiles
            env_cfg.scene.terrain.terrain_type = "plane"
            env_cfg.scene.terrain.terrain_generator = None
            env_cfg.curriculum.terrain_particle_filter = None
            env_cfg.events.terrain_traversability = None
        seconds = args.hold * len(args.signals)
        env_cfg.episode_length_s = seconds + 5.0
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
            run(args, env, policy, resume_path, seconds, CAPTURE_VISUALIZER_TYPES)
        finally:
            close_env(env)


def run(args, env, policy, resume_path, seconds, capture_types) -> None:
    base = env.unwrapped
    robot = base.scene["robot"]
    sensor = base.scene.sensors["contact_forces"]
    n, dt, device = base.num_envs, base.step_dt, base.device
    feet = sensor.find_bodies(args.feet)[0]
    feet_robot = robot.find_bodies(args.feet)[0]
    signal_params = base.event_manager.get_term_cfg("fault_signal").params
    stage_steps = round(args.hold / dt)
    os.makedirs(args.out, exist_ok=True)
    writer = viz = None
    if args.video:
        import imageio_ffmpeg

        viz = next(v for v in base.sim.visualizers if v.cfg.backend.visualizer_type in capture_types)
        eye = torch.tensor(args.eye, device=device)

    signal_params["fixed"] = float(args.signals[0])
    env.reset()
    obs = env.get_observations()
    alive = torch.ones(n, dtype=torch.bool, device=device)
    rows = []
    with torch.inference_mode():
        for step in range(round(seconds / dt)):
            s = float(args.signals[min(step // stage_steps, len(args.signals) - 1)])
            signal_params["fixed"] = s
            obs, _, dones, extras = env.step(policy(obs))
            alive &= ~dones.bool()
            d = robot.data
            lin, ang, grav = _t(d.root_lin_vel_b), _t(d.root_ang_vel_b), _t(d.projected_gravity_b)
            contact = _t(sensor.data.net_forces_w)[:, feet].norm(dim=-1) > args.contact_force
            foot_z = _t(d.body_pos_w)[:, feet_robot, 2].mean(dim=1)
            w = alive.float() / alive.float().sum().clamp(min=1.0)
            q = {
                "vx": lin[:, 0],
                "vy": lin[:, 1],
                "wz": ang[:, 2],
                "tilt": torch.rad2deg(torch.acos((-grav[:, 2]).clamp(-1.0, 1.0))),
                "angvel": (ang[:, :2] ** 2).sum(dim=1).sqrt(),
                "height": _t(d.root_pos_w)[:, 2] - foot_z,
                "stance": contact.float().sum(dim=1),
                "qvel": (_t(d.joint_vel) ** 2).mean(dim=1).sqrt(),
            }
            row = {"t": (step + 1) * dt, "s": s, "alive": float(alive.float().mean())}
            row.update({k: float((w * v).sum()) for k, v in q.items()})
            rows.append(row)
            if args.video:
                target = _t(d.root_pos_w)[0]
                base.sim.set_camera_view(tuple((target + eye).tolist()), tuple(target.tolist()))
                base.sim.render()
                frame = np.ascontiguousarray(np.asarray(viz.render_rgb_array())[..., :3])
                if writer is None:
                    size = (frame.shape[1], frame.shape[0])
                    writer = imageio_ffmpeg.write_frames(
                        os.path.join(args.out, "signal_step.mp4"), size, fps=round(1.0 / dt)
                    )
                    writer.send(None)
                writer.send(frame)
    if writer is not None:
        writer.close()
    with open(os.path.join(args.out, "signal_step.csv"), "w") as f:
        f.write(f"# policy {resume_path}, {n} robots, cmd vx {args.vx} wz {args.wz}\n")
        f.write(",".join(COLUMNS) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.4f}" for k in COLUMNS) + "\n")
    # per-stage summary, last half of each stage (after the reaction)
    for i, s in enumerate(args.signals):
        part = rows[i * stage_steps + stage_steps // 2 : (i + 1) * stage_steps]
        mean = {k: sum(r[k] for r in part) / max(len(part), 1) for k in COLUMNS}
        print(
            f"stage {i} s {s}: " + ", ".join(f"{k} {mean[k]:.3f}" for k in COLUMNS if k not in ("t", "s")), flush=True
        )


if __name__ == "__main__":
    main()
