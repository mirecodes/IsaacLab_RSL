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

Per-difficulty mode (``--levels L``): each type's tiles are split into L equal bands of its main parameter (height
of steps, boxes and stairs; amplitude of the rough types), the other parameters spread within each band, and one
rollout per type puts ``--robots`` robots in every band, spread over its tiles. Writes ``<out>/levels.csv`` and
``<out>/levels.txt`` (success and fall rate per type and band, each band's tiles and parameter ranges). With
``--video`` and ``--robots 1``, it records ``<out>/<type>_L<band>.mp4``, one robot alone on each band's middle tile.
With ``--failures``, it records every robot's pose and joint positions during the rollout and replays, per type, one
fall (after ``SETTLE_S``, further than ``EDGE_M`` from the tile edge) from the lowest band with one, and one stuck
robot likewise (kinematically, the other robots
moved under the terrain): ``<out>/<type>_<fall|stuck>_L<band>.mp4`` (the last ``--video_seconds`` before the fall or
of the rollout), listed in ``<out>/failures.txt``.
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
DIFFICULTY_KEYS = ("height", "amplitude")
"""Main parameter of a type in the per-difficulty mode: step, box or stair height, else the rough amplitude."""
SETTLE_S = 2.0
"""``--failures`` replays only falls after this time [s]; earlier ones follow from the spawn."""
EDGE_M = 1.0
"""``--failures``: a robot that failed within this distance [m] of its tile's edge counts as at the edge (its legs may
be on the neighboring tile, of another type); only failures further inside are replayed."""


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


def difficulty(lattice: dict[str, tuple], idx: tuple[int, ...]) -> float:
    """Lattice position 0-1 of the type's main parameter (``DIFFICULTY_KEYS``, first one the lattice has)."""
    keys = list(lattice)
    key = next(k for k in DIFFICULTY_KEYS if k in lattice)
    return idx[keys.index(key)] / max(len(lattice[key]) - 1, 1)


def level_bands(tiles: list, lattices: dict, levels: int) -> dict[str, list[list[int]]]:
    """Tile indices of each type in ``levels`` equal bands of its main parameter.

    The band's middle tile comes first: the middle (by index) of the tiles whose main parameter is nearest the band's
    center, so its other parameters are middling too. A band no value falls into stays empty.
    """
    bands = {name: [[] for _ in range(levels)] for name in lattices}
    for t, (name, idx) in enumerate(tiles):
        d = difficulty(lattices[name], idx)
        b = min(int(d * levels + 1e-9), levels - 1)
        bands[name][b].append((round(abs(d - (b + 0.5) / levels), 9), t))
    out = {}
    for name, type_bands in bands.items():
        out[name] = []
        for band in type_bands:
            band = sorted(band)
            nearest = [t for dist, t in band if dist == band[0][0]] if band else []
            middle = nearest[len(nearest) // 2] if nearest else None
            out[name].append(([middle] if band else []) + [t for _, t in band if t != middle])
    return out


def evaluate_levels(args, tiles, lattices, n, device, place, rollout, replay, resume_path) -> None:
    """Per-difficulty mode: one rollout per type, ``args.robots`` robots per band spread over the band's tiles.

    With ``--video``, then one clip per type and band, following a robot on the band's middle tile (run it with
    ``--robots 1`` so that robot is alone on its tile). Writes ``levels.csv``, ``levels.txt`` and
    ``<type>_L<band>.mp4``.
    """
    bands = level_bands(tiles, lattices, args.levels)
    r = args.robots
    rows, failures = [], []
    for name, type_bands in bands.items():
        env_tile = torch.zeros(n, dtype=torch.long)
        for b, band in enumerate(type_bands):
            if band:
                env_tile[b * r : (b + 1) * r] = torch.tensor(band)[torch.arange(r) % len(band)]
        place(env_tile.to(device))
        record = {} if args.failures else None
        outcome, means = rollout(args.seconds, record=record)
        outcome, means = outcome.cpu(), {k: m.cpu() for k, m in means.items()}
        keys = list(lattices[name])
        if record is not None:
            clip = round(args.video_seconds / args.step_dt)
            settle = round(SETTLE_S / args.step_dt)
            end = record["end"].cpu()
            # distance of each robot's last pose on its tile to the tile's edge
            final = record["pose"][(record["end"] - 1).clamp(min=0), torch.arange(n, device=device), :2]
            edge = (args.half - (final - record["center"]).abs().amax(dim=1)).cpu()
            early, at_edge = end < settle, edge < EDGE_M
            counts = []
            for b, band in enumerate(type_bands):
                if band:
                    sl = slice(b * r, (b + 1) * r)
                    fell, stuck = outcome[sl] == 1, outcome[sl] == 2
                    counts.append(
                        f"L{b + 1} fall {int(fell.sum())} ({int((fell & early[sl]).sum())} early, "
                        f"{int((fell & ~early[sl] & at_edge[sl]).sum())} at edge), "
                        f"stuck {int(stuck.sum())} ({int((stuck & at_edge[sl]).sum())} at edge)"
                    )
            failures.append(f"{name:16s} " + "; ".join(counts))
            for k, label in ((1, "fall"), (2, "stuck")):
                # falls right after the spawn follow from it; at the edge the robot may be on the neighbor's terrain
                hit = (outcome == k) & ~early & ~at_edge
                if not hit.any():
                    continue
                e = int(hit.nonzero()[0])  # lowest band first (bands are contiguous env blocks)
                b, last = e // r, int(end[e])
                t = int(env_tile[e])
                params = ", ".join(f"{key} {lattices[name][key][i]:g}" for key, i in zip(keys, tiles[t][1]))
                in_band = int(hit[b * r : (b + 1) * r].sum())
                path = os.path.join(args.out, f"{name}_{label}_L{b + 1}.mp4")
                failures.append(
                    f"{name:16s} replay {label:5s} L{b + 1}: {in_band}/{r} inside the tile; env {e}, tile {t} "
                    f"({params}), {label} at {last * args.step_dt:.1f} s, {float(edge[e]):.1f} m from the edge"
                )
                print(failures[-1], flush=True)
                replay(record, e, max(last - clip, 0), last, path)
            del record
        for b, band in enumerate(type_bands):
            row = {"type": name, "level": b + 1, "tiles": len(band), "robots": r if band else 0}
            if band:
                for key, values in lattices[name].items():
                    used = [values[tiles[t][1][keys.index(key)]] for t in band]
                    if len(values) > 1:
                        row[key] = f"{min(used):g}" + (f"-{max(used):g}" if max(used) != min(used) else "")
                sl = slice(b * r, (b + 1) * r)
                for k, label in enumerate(OUTCOMES):
                    row[label] = float((outcome[sl] == k).float().mean())
                for k, m in means.items():
                    row[k] = float(m[sl].mean())
            rows.append(row)
        print(
            f"{name}: " + ", ".join(f"L{x['level']} {x.get('cross', float('nan')):.2f}" for x in rows[-args.levels :])
        )
        if args.video:
            for b, band in enumerate(type_bands):
                if not band:
                    continue
                on_middle = [b * r + i for i in range(r) if int(env_tile[b * r + i]) == band[0]]
                crossed = [e for e in on_middle if int(outcome[e]) == 0]
                follow = crossed[0] if crossed else on_middle[0]
                print(f"video {name} L{b + 1}: tile {band[0]} env {follow}", flush=True)
                rollout(args.video_seconds, follow, os.path.join(args.out, f"{name}_L{b + 1}.mp4"))

    keys = ["type", "level", "tiles", "robots", *OUTCOMES, "speed", *JITTER]
    keys += sorted({k for row in rows for k in row} - set(keys))
    with open(os.path.join(args.out, "levels.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

    def table(label: str) -> list[str]:
        lines = [
            f"{label} rate by difficulty band (L1 easiest)",
            f"{'type':16s} " + " ".join(f"{'L' + str(b + 1):>5s}" for b in range(args.levels)),
        ]
        for name in lattices:
            cells = [x.get(label) for x in rows if x["type"] == name]
            lines.append(f"{name:16s} " + " ".join(f"{c:5.2f}" if c is not None else f"{'-':>5s}" for c in cells))
        return lines + [""]

    lines = [
        f"policy {resume_path}",
        f"{args.levels} difficulty bands x {r} robots per type, {args.seconds} s, cmd vx {args.vx} m/s, play mode",
        "",
        *table("cross"),
        *table("fall"),
        "band contents: tiles, parameter range",
    ]
    for x in rows:
        params = [k for k in lattices[x["type"]] if k in x]
        lines.append(
            f"{x['type']:16s} L{x['level']}: {x['tiles']:2d} tiles; " + ", ".join(f"{k} {x[k]}" for k in params)
        )
    text = "\n".join(lines)
    print(text, flush=True)
    with open(os.path.join(args.out, "levels.txt"), "w") as f:
        f.write(text + "\n")
    if failures:
        with open(os.path.join(args.out, "failures.txt"), "w") as f:
            head = (
                f"failures per band (early: fall before {SETTLE_S:g} s; at edge: within {EDGE_M:g} m of the tile "
                "edge), and the replayed robot: first of the lowest band with a failure neither early nor at the edge"
            )
            f.write("\n".join([head, *failures]) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--per_tile", type=int, default=4, help="Robots per tile.")
    parser.add_argument("--seconds", type=float, default=20.0, help="Rollout length [s].")
    parser.add_argument("--vx", type=float, default=0.6, help="Forward velocity command [m/s].")
    parser.add_argument("--video", action="store_true", help="Also record one clip per terrain type.")
    parser.add_argument("--video_seconds", type=float, default=12.0, help="Clip length [s].")
    parser.add_argument("--eye", type=float, nargs=3, default=(-2.5, -2.5, 1.8), help="Camera offset [m].")
    parser.add_argument(
        "--levels", type=int, default=0, help="Per-difficulty mode: number of difficulty bands per type (0: per tile)."
    )
    parser.add_argument("--robots", type=int, default=1000, help="Per-difficulty mode: robots per type and band.")
    parser.add_argument(
        "--failures", action="store_true", help="Per-difficulty mode: replay one fall and one stuck robot per type."
    )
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
    args_cli.num_envs = args.levels * args.robots if args.levels else len(tiles) * args.per_tile
    if args.video or args.failures:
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

            spawn = terrain.flat_patches["spawn"].flatten(0, 1)
            tile_centers = terrain.terrain_origins.reshape(-1, 3)[:, :2]
            half = 0.5 * env_cfg.scene.terrain.terrain_generator.size[0]
            placed = {}

            def place(env_tile: torch.Tensor) -> None:
                """Put env i at a random spawn point of tile ``env_tile[i]`` (as the particle filter does)."""
                points = torch.randint(spawn.shape[1], (n,), device=device)
                terrain.env_origins[:] = spawn[env_tile, points]
                placed["center"] = tile_centers[env_tile]

            def rollout(seconds: float, follow: int | None = None, path: str | None = None, record: dict | None = None):
                """Run all robots from a reset; returns per-env outcome index and per-env means of the metrics.

                ``record`` (a dict) is filled with every step's ``pose`` [steps, n, 7] and ``joint_pos``, and ``end``:
                the step each env fell (its pose there is already the reset one), else the number of steps.
                """
                center = placed["center"]
                num_steps = round(seconds / base.step_dt)
                if record is not None:
                    record["pose"] = torch.empty(num_steps, n, 7, device=device)
                    record["joint_pos"] = torch.empty(num_steps, n, robot.num_joints, device=device)
                    record["end"] = torch.full((n,), num_steps, dtype=torch.long, device=device)
                    record["center"] = center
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
                    for step_i in range(num_steps):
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
                        if record is not None:
                            record["pose"][step_i] = torch.cat(
                                (_t(robot.data.root_pos_w), _t(robot.data.root_quat_w)), dim=1
                            )
                            record["joint_pos"][step_i] = _t(robot.data.joint_pos)
                            record["end"][fell] = step_i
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

            def replay(record: dict, e: int, first: int, last: int, path: str) -> None:
                """Write env ``e``'s recorded steps [first, last) back into the sim and film them (no physics), the
                other robots moved 50 m down; the last frame is held for 1 s."""
                import imageio_ffmpeg

                viz = next(v for v in base.sim.visualizers if v.cfg.backend.visualizer_type in CAPTURE_VISUALIZER_TYPES)
                eye = torch.tensor(args.eye, device=device)
                ids = torch.tensor([e], device=device)
                with torch.inference_mode():
                    park = record["pose"][first].clone()
                    park[:, 2] -= 50.0
                    robot.write_root_pose_to_sim_index(root_pose=park)
                    robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=device))
                    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros(n, robot.num_joints, device=device))
                    writer = None
                    for k in list(range(first, last)) + [last - 1] * round(1.0 / base.step_dt):
                        robot.write_root_pose_to_sim_index(root_pose=record["pose"][k, e : e + 1], env_ids=ids)
                        robot.write_joint_position_to_sim_index(position=record["joint_pos"][k, e : e + 1], env_ids=ids)
                        base.sim.forward()
                        target = record["pose"][k, e, :3]
                        base.sim.set_camera_view(tuple((target + eye).tolist()), tuple(target.tolist()))
                        base.sim.render()
                        frame = np.ascontiguousarray(np.asarray(viz.render_rgb_array())[..., :3])
                        if writer is None:
                            writer = imageio_ffmpeg.write_frames(
                                path, (frame.shape[1], frame.shape[0]), fps=round(1.0 / base.step_dt)
                            )
                            writer.send(None)
                        writer.send(frame)
                    writer.close()

            if args.levels:
                args.step_dt, args.half = base.step_dt, half
                evaluate_levels(args, tiles, lattices, n, device, place, rollout, replay, resume_path)
                return

            place(torch.arange(n, device=device) // args.per_tile)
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
