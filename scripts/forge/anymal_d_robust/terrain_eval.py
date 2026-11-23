# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate an ``anymal_d_robust`` policy on every lattice tile, and optionally record one clip per terrain type.

Runs the task in play mode (no observation noise, no pushes) with the particle filter turned off: ``--per_tile`` robots
start at random spawn points of every tile, each facing a random yaw, with a fixed forward command ``--vx``. Each
robot's outcome is the first of:

* ``cross``: it leaves its 8 m tile (success: it walked off the tile without falling);
* ``fall``: a termination (body contact) while on the tile;
* ``stuck``: neither within ``--seconds``.

``speed`` is the mean velocity along the command while on the tile. Jitter, averaged over the same steps:
``action_d1`` and ``action_d2`` (squared first and second differences of the policy's action, summed over joints),
``joint_acc_rms`` (joint acceleration at the policy rate [rad/s^2]) and ``reversals_per_s`` (sign changes of a joint's
velocity per second, mean over joints; a 1-2 Hz gait gives a few, trembling legs many more).

Writes ``<out>/tiles.csv`` (one row per tile: type, lattice values, level 0-1 as in the particle filter, rates,
jitter) and ``<out>/summary.txt`` (success per type by level band and by each lattice parameter, jitter per type).
With ``--video``, it then records ``<out>/<type>.mp4``: the hardest tile
of each type with a success rate of at least 0.5 (else its easiest), following one of its robots::

    euler enqueue terrain_eval -- python scripts/forge/anymal_d_robust/terrain_eval.py \\
        --task IsaacContrib-Velocity-AnymalDRobust-Stock \\
        --checkpoint logs/rsl_rl/anymal_d_robust_stock/<run dir>/model_<N>.pt --out logs/anymal_d_robust/eval --video
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import csv  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

OUTCOMES = ("cross", "fall", "stuck")
JITTER = ("action_d1", "action_d2", "joint_acc_rms", "reversals_per_s")
REVERSAL_MIN_SPEED = 0.1
"""Joint speed [rad/s] both steps must exceed for a sign change of the joint velocity to count as a reversal."""


def _t(x):
    """Torch view of an asset data buffer (some expose ``.torch``)."""
    return getattr(x, "torch", x)


def summarize(rows: list[dict], lattices: dict[str, dict[str, tuple]]) -> list[str]:
    """Success rate per type: by level band and by each lattice parameter (averaged over the others)."""
    bands = ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01))
    lines = ["success (cross) rate per type; level 0 = easiest tile, 1 = hardest", ""]
    lines.append(f"{'type':16s} {'all':>5s} " + " ".join(f"L{lo:.2f}-{min(hi, 1.0):.2f}" for lo, hi in bands))
    for name in lattices:
        tiles = [r for r in rows if r["type"] == name]
        cells = []
        for lo, hi in bands:
            band = [r["cross"] for r in tiles if lo <= r["level"] < hi]
            cells.append(f"{np.mean(band):10.2f}" if band else f"{'-':>10s}")
        lines.append(f"{name:16s} {np.mean([r['cross'] for r in tiles]):5.2f} " + " ".join(cells))
    lines.append("")
    for name, lattice in lattices.items():
        tiles = [r for r in rows if r["type"] == name]
        for key, values in lattice.items():
            rates = [np.mean([r["cross"] for r in tiles if r[key] == v]) for v in values]
            lines.append(f"{name:16s} {key:10s} " + ", ".join(f"{v:g}: {s:.2f}" for v, s in zip(values, rates)))
    lines += ["", "jitter per type (mean over its tiles)"]
    for name in lattices:
        tiles = [r for r in rows if r["type"] == name]
        lines.append(f"{name:16s} " + ", ".join(f"{k} {np.mean([r[k] for r in tiles]):.3g}" for k in JITTER))
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--per_tile", type=int, default=4, help="Robots per tile.")
    parser.add_argument("--seconds", type=float, default=20.0, help="Rollout length [s].")
    parser.add_argument("--vx", type=float, default=0.6, help="Forward velocity command [m/s].")
    parser.add_argument("--video", action="store_true", help="Also record one clip per terrain type.")
    parser.add_argument("--video_seconds", type=float, default=12.0, help="Clip length [s].")
    parser.add_argument("--eye", type=float, nargs=3, default=(-2.5, -2.5, 1.8), help="Camera offset [m].")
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

    from isaaclab_tasks.forge.velocity.anymal_d_robust.mdp.terrains import lattice_tiles
    from isaaclab_tasks.utils import resolve_task_config

    args_cli = _parse_args(argv)
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=True)
    sub_terrains = env_cfg.scene.terrain.terrain_generator.sub_terrains
    tiles = lattice_tiles(sub_terrains)
    lattices = {name: dict(cfg.lattice) for name, cfg in sub_terrains.items()}
    args_cli.num_envs = len(tiles) * args.per_tile
    if args.video:
        # the task draws env 0 only (for its training videos); the clips follow other envs
        env_cfg.sim.visualizer_cfgs.visible_env_indices = None
        args_cli.video = "viz"
        pre_launch_video_config(env_cfg, args_cli)
    with launch_simulation(env_cfg, args_cli):
        env_cfg.video_recorders = []  # frames are captured here
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        # tiles are fixed here, not picked by the particle filter
        env_cfg.curriculum.terrain_particle_filter = None
        env_cfg.events.terrain_traversability = None
        env_cfg.events.video_camera = None
        ranges = env_cfg.commands.base_velocity.ranges
        ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z = (args.vx, args.vx), (0.0, 0.0), (0.0, 0.0)
        env_cfg.commands.base_velocity.heading_command = False
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
        env_cfg.commands.base_velocity.resampling_time_range = (1.0e6, 1.0e6)
        env_cfg.episode_length_s = max(env_cfg.episode_length_s, max(args.seconds, args.video_seconds) + 1.0)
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
            terrain = base.scene.terrain
            device, n = base.device, base.num_envs
            os.makedirs(args.out, exist_ok=True)

            # env i -> tile i // per_tile, at a random spawn point of that tile (as the particle filter does)
            env_tile = torch.arange(n, device=device) // args.per_tile
            spawn = terrain.flat_patches["spawn"].flatten(0, 1)
            points = torch.randint(spawn.shape[1], (n,), device=device)
            terrain.env_origins[:] = spawn[env_tile, points]
            center = terrain.terrain_origins.reshape(-1, 3)[env_tile, :2]
            half = 0.5 * env_cfg.scene.terrain.terrain_generator.size[0]

            def rollout(seconds: float, follow: int | None = None, path: str | None = None):
                """Run all robots from a reset; returns per-env outcome index and per-env means of the metrics."""
                env.reset()
                obs = env.get_observations()
                outcome = torch.full((n,), 2, dtype=torch.long, device=device)  # stuck unless decided
                open_ = torch.ones(n, dtype=torch.bool, device=device)
                speed_sum = torch.zeros(n, device=device)
                steps = torch.zeros(n, device=device)
                # jitter: action differences, joint acceleration at the policy rate, joint velocity reversals
                sums = {k: torch.zeros(n, device=device) for k in JITTER}
                prev_a = prev_prev_a = torch.zeros_like(base.action_manager.action)
                prev_v = _t(robot.data.joint_vel).clone()
                writer = viz = None
                if path is not None:
                    import imageio_ffmpeg

                    viz = next(
                        v for v in base.sim.visualizers if v.cfg.backend.visualizer_type in CAPTURE_VISUALIZER_TYPES
                    )
                    eye = torch.tensor(args.eye, device=device)
                with torch.inference_mode():
                    for _ in range(round(seconds / base.step_dt)):
                        obs, _, dones, extras = env.step(policy(obs))
                        policy.reset(dones)
                        time_outs = extras.get("time_outs", torch.zeros_like(dones)).bool()
                        pos = _t(robot.data.root_pos_w)[:, :2]
                        on_tile = (pos - center).abs().amax(dim=1) < half
                        fell = dones.bool() & ~time_outs & open_
                        crossed = ~on_tile & open_ & ~fell
                        speed_sum += _t(robot.data.root_lin_vel_b)[:, 0] * open_
                        steps += open_.float()
                        a = base.action_manager.action
                        v = _t(robot.data.joint_vel)
                        moving = (v.abs() > REVERSAL_MIN_SPEED) & (prev_v.abs() > REVERSAL_MIN_SPEED)
                        reversal = (moving & (v * prev_v < 0)).float().mean(dim=1) / base.step_dt
                        step = {
                            "action_d1": torch.square(a - prev_a).sum(dim=1),
                            "action_d2": torch.square(a - 2.0 * prev_a + prev_prev_a).sum(dim=1),
                            "joint_acc_rms": torch.square((v - prev_v) / base.step_dt).mean(dim=1).sqrt(),
                            "reversals_per_s": reversal,
                        }
                        for k in JITTER:
                            sums[k] += step[k] * open_
                        prev_prev_a, prev_a, prev_v = prev_a, a.clone(), v.clone()
                        outcome[fell] = 1
                        outcome[crossed] = 0
                        open_ &= ~(fell | crossed | dones.bool())
                        if path is not None:
                            target = _t(robot.data.root_pos_w)[follow]
                            base.sim.set_camera_view(tuple((target + eye).tolist()), tuple(target.tolist()))
                            base.sim.render()
                            frame = np.ascontiguousarray(np.asarray(viz.render_rgb_array())[..., :3])
                            if writer is None:
                                size = (frame.shape[1], frame.shape[0])
                                writer = imageio_ffmpeg.write_frames(path, size, fps=round(1.0 / base.step_dt))
                                writer.send(None)
                            writer.send(frame)
                if writer is not None:
                    writer.close()
                means = {k: s / steps.clamp(min=1.0) for k, s in sums.items()}
                means["speed"] = speed_sum / steps.clamp(min=1.0)
                return outcome, means

            outcome, means = rollout(args.seconds)
            outcome = outcome.view(len(tiles), args.per_tile).cpu()
            means = {k: m.view(len(tiles), args.per_tile).cpu() for k, m in means.items()}

            rows = []
            for t, (name, idx) in enumerate(tiles):
                lattice = lattices[name]
                row = {"tile": t, "type": name}
                row.update({key: values[i] for (key, values), i in zip(lattice.items(), idx)})
                row["level"] = float(np.mean([i / max(len(v) - 1, 1) for v, i in zip(lattice.values(), idx)]))
                for k, label in enumerate(OUTCOMES):
                    row[label] = float((outcome[t] == k).float().mean())
                for k, m in means.items():
                    row[k] = float(m[t].mean())
                rows.append(row)
            keys = ["tile", "type", "level", *OUTCOMES, "speed", *JITTER]
            keys += sorted({k for r in rows for k in r} - set(keys))
            with open(os.path.join(args.out, "tiles.csv"), "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                writer.writerows(rows)

            header = [
                f"policy {resume_path}",
                f"{len(tiles)} tiles x {args.per_tile} robots, {args.seconds} s, cmd vx {args.vx} m/s, play mode",
                "overall: "
                + ", ".join(f"{label} {np.mean([r[label] for r in rows]):.2f}" for label in OUTCOMES)
                + f", speed on tile {np.mean([r['speed'] for r in rows]):.2f} m/s",
                "jitter (mean over tiles): " + ", ".join(f"{k} {np.mean([r[k] for r in rows]):.3g}" for k in JITTER),
                "",
            ]
            text = "\n".join(header + summarize(rows, lattices))
            print(text, flush=True)
            with open(os.path.join(args.out, "summary.txt"), "w") as f:
                f.write(text + "\n")

            if args.video:
                for name in lattices:
                    typed = [r for r in rows if r["type"] == name]
                    good = [r for r in typed if r["cross"] >= 0.5]
                    pick = max(good, key=lambda r: r["level"]) if good else min(typed, key=lambda r: r["level"])
                    first = pick["tile"] * args.per_tile
                    crossed = (outcome[pick["tile"]] == 0).nonzero()
                    follow = first + (int(crossed[0]) if len(crossed) else 0)
                    print(f"video {name}: tile {pick['tile']} level {pick['level']:.2f} env {follow}", flush=True)
                    rollout(args.video_seconds, follow, os.path.join(args.out, f"{name}.mp4"))
        finally:
            close_env(env)


if __name__ == "__main__":
    main()
