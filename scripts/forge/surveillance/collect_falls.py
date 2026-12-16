# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fall sequences of a trained policy on one surveillance terrain map, evenly over its difficulty levels.

Port of the ``--survey`` path of ``scripts/forge/state_est/collect_v5.py`` (fault ``none``), which this file replaces
for fall collection; the output format is the same (see below). Differences:

* **Failure = fall only**: tilt above ``--tilt_deg`` with base contact. A robot that stops is not a failure.
* **Cells**: (this task's terrain map, difficulty level). Every cell has the quota ``--target / levels``. Robots spawn
  on all levels evenly at first; after every ``--stage_minutes`` of rounds a cell that would miss its quota at its
  measured fall rate hands the missing part to the next harder level (``falls_quota.py``), and robots spawn in
  proportion to the quota still missing (plus a floor ``--min_share``, so that every level keeps being measured).
* **Tracking guard**: per level ``track_ratio`` = sum of the speed along the command / sum of the commanded forward
  speed over the walking steps with a commanded forward speed above 0.1 m/s. A level below ``--min_track`` (after
  ``falls_quota.MIN_TRACK_EXPOSURE_S`` of exposure) is one where the policy does not walk: it gets no handed-over
  quota and no extra spawn share (only the ``--min_share`` floor), and its unfilled quota is a reported
  ``quota_shortfall``, not passed on.
* **Difficulty range**: ``--d_range LO HI`` makes the map's rows span LO..HI instead of the terrain template's range
  (the range actually built is in the h5 attrs and the summary as ``difficulty_range``).
* **Exposure**: robot-seconds walking (settled, not yet fallen) per cell and falls seen per cell, kept or not, so an
  empty easy level is a measured fall rate. ``falls_summary.json`` and ``none_summary.txt``.
* **Level-matched controls**: at most one non-fall window per kept fall of the same cell.
* **Dropped windows**: the robot leaves its tile's difficulty level (or the map) during the window, or its base z goes
  below -10 m (it fell through a mesh); both are counted.

Terminations of the task are all removed; this script alone decides what a fall is. The map is the task's (use a
``...-Unitree`` task: all difficulty rows). Writes ``<out>/none.h5`` (``data`` [N, T, fields] float16, ``extra``
[N, T, extra_fields] float16, ``root_pos_w`` float32, rows ``outcome`` (1 fall, 0 control), ``group``, ``level``,
``tile``, ``env``, ``round``, ``event_time``, ...; the window is ``--pre`` s before and ``--post`` s after the fall, or
after a random step for a control), so ``results/reports/state_est/20261215_terrain_events/scripts/events.py`` runs
on it. Per foot (front feet first) ``extra`` holds the position relative to the base, velocity, calf and thigh
contact force, 9 foot rays (ray 0 under the foot) and the terrain event's flags ``event_*``; ``push_active`` is 1 at
the step a velocity kick lands (the kick is applied at the end of the policy step in which it fires)::

    python scripts/forge/surveillance/collect_falls.py --task IsaacContrib-Surveillance-SandField-Unitree \\
        --checkpoint <model.pt> --out logs/falls/sand_field --target 500
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import falls_waypoints as wpts  # noqa: E402
from falls_quota import blocked_levels, done, level_quotas, shortfall, spawn_shares, track_ratios  # noqa: E402

FEET = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
CALVES = ["FL_calf", "FR_calf", "RL_calf", "RR_calf"]
THIGHS = ["FL_thigh", "FR_thigh", "RL_thigh", "RR_thigh"]
BASE = "base_link"
FAULTS = ("motor", "slip", "stuck")
"""Fault channels of ``collect_v5.py``'s ``fault_<foot>_<type>`` fields; always 0 here (no fault is injected)."""
SETTLE_S = 1.0
"""[s] After the reset the robot drops and settles; a kept window starts after it."""
FELL_THROUGH_Z = -10.0
"""[m] A base below this fell through the terrain mesh."""
OFF_TILE_M = 0.5
"""[m] A window is dropped (``off_tile``) when the robot goes farther than this beyond the inset square, or leaves its
spawn tile."""
EVENT_FLAGS = ("low_mu", "on_ice", "in_sand", "collapse_event", "foot_mu")
"""Per-foot state of ``forge/terrain``'s terrain event written as ``event_<name>_<foot>`` (``collapse_event`` as
``event_collapse_<foot>``)."""


def _t(x):
    return getattr(x, "torch", x)


def append_h5(h5, name: str, arr: np.ndarray) -> None:
    """Append ``arr`` along axis 0 to dataset ``name`` (created resizable on first use; sequences chunked one each)."""
    if name not in h5:
        chunks = (1,) + arr.shape[1:] if arr.ndim == 3 else None
        h5.create_dataset(
            name,
            data=arr,
            maxshape=(None,) + arr.shape[1:],
            chunks=chunks or True,
            compression="gzip" if arr.ndim == 3 else None,
            compression_opts=1 if arr.ndim == 3 else None,
            shuffle=arr.ndim == 3,
        )
        return
    ds = h5[name]
    ds.resize(ds.shape[0] + len(arr), axis=0)
    ds[-len(arr) :] = arr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--target", type=int, default=500, help="Falls per map (quota per level: target / levels).")
    parser.add_argument("--pre", type=float, default=15.0, help="Window before the fall [s].")
    parser.add_argument("--post", type=float, default=5.0, help="Window after the fall [s].")
    parser.add_argument("--seconds", type=float, default=60.0, help="Round length [s].")
    parser.add_argument("--vx", type=float, nargs=2, default=(0.0, 1.5))
    parser.add_argument("--edge_margin", type=float, default=None, help="Tile margin [m] (default max(1, 0.15 tile)).")
    parser.add_argument("--centre_frac", type=float, default=0.2, help="Half width of the centre region / tile size.")
    parser.add_argument("--wp_radius", type=float, default=0.3, help="A waypoint is reached within this [m].")
    parser.add_argument("--k_yaw", type=float, default=1.5, help="Yaw rate command per rad of heading error [1/s].")
    parser.add_argument("--wz_max", type=float, default=None, help="Yaw rate limit [rad/s] (default: the task's).")
    parser.add_argument("--tiles_per_level", type=int, default=None, help="Tiles per level (smaller maps need less memory).")
    parser.add_argument("--p_zero", type=float, default=0.25, help="Share of zero commands in the schedule.")
    parser.add_argument("--hold", type=float, nargs=2, default=(3.0, 6.0), help="Command hold time range [s].")
    parser.add_argument("--tilt_deg", type=float, default=45.0)
    parser.add_argument("--max_minutes", type=float, default=170.0)
    parser.add_argument("--stage_minutes", type=float, default=5.0, help="Rounds between quota updates [min].")
    parser.add_argument("--min_share", type=float, default=0.05, help="Spawn share kept evenly over all levels.")
    parser.add_argument(
        "--min_track", type=float, default=0.5,
        help="A level whose tracking ratio (actual / commanded forward speed) is below this gets no handed-over quota "
        "and no extra spawn share.",
    )  # fmt: skip
    parser.add_argument(
        "--d_range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
        help="Difficulty of the first and the last row (default: the terrain template's range).",
    )  # fmt: skip
    parser.add_argument("--no_push", action="store_true", help="Remove the task's velocity kick (no push_active).")
    # --task, --checkpoint, --num_envs, --seed and the launcher arguments are the play parser's
    args, argv = parser.parse_known_args()
    if args.d_range and args.d_range[0] > args.d_range[1]:
        parser.error("--d_range LO HI needs LO <= HI (level 0 is the easiest)")

    from rsl_rl.runners import DistillationRunner, OnPolicyRunner

    from isaaclab.app import launch_simulation
    from isaaclab.utils import to_dict

    from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
    from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args, _resolve_checkpoint
    from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from isaaclab_tasks.utils import resolve_task_config

    args_cli = _parse_args(argv)
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=True)
    if args_cli.num_envs is None:
        args_cli.num_envs = 512  # the 11 GB 2080 Ti holders
    with launch_simulation(env_cfg, args_cli):
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        # the collector alone decides falls, commands and spawn tiles
        for name, term in list(vars(env_cfg.terminations).items()):
            if term is not None:
                setattr(env_cfg.terminations, name, None)
        env_cfg.curriculum = None
        if args.tiles_per_level:
            env_cfg.terrain_world.tiles_per_level = args.tiles_per_level
            env_cfg.scene.terrain.terrain_generator.num_cols = args.tiles_per_level
            env_cfg.scene.terrain.settings["tiles_per_level"] = args.tiles_per_level
        if args.d_range:
            # row i gets LO + (HI - LO) i / (rows - 1): the generator's range, and the template's, which fed it
            env_cfg.scene.terrain.terrain_generator.difficulty_range = tuple(args.d_range)
            env_cfg.terrain_world.terrains[env_cfg.terrain_world.terrain].difficulty_range = tuple(args.d_range)
        for name in ("terrain_traversability", "video_camera") + (("push_robot",) if args.no_push else ()):
            if hasattr(env_cfg.events, name):
                setattr(env_cfg.events, name, None)
        command = env_cfg.commands.base_velocity
        # the yaw-rate limit the task's command was trained with (read before the ranges are replaced)
        args.wz_max = args.wz_max or float(command.ranges.ang_vel_z[1])
        print(f"yaw rate limit {args.wz_max} rad/s, command heading_command={command.heading_command}", flush=True)
        command.ranges.lin_vel_x, command.ranges.lin_vel_y = tuple(args.vx), (0.0, 0.0)
        command.ranges.ang_vel_z = (-args.wz_max, args.wz_max)
        command.heading_command = False  # the waypoint steering writes the yaw rate itself
        command.rel_standing_envs = 0.0
        command.resampling_time_range = (1.0e6, 1.0e6)  # the schedule below sets it
        env_cfg.episode_length_s = args.seconds + 5.0
        log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        resume_path = _resolve_checkpoint(args_cli, agent_cfg, env_cfg, log_root_path)
        if resume_path is None:
            return
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        try:
            env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            runner_class = {"OnPolicyRunner": OnPolicyRunner, "DistillationRunner": DistillationRunner}[
                agent_cfg.class_name
            ]
            runner = runner_class(env, to_dict(agent_cfg), log_dir=None, device=agent_cfg.device)
            runner.load(resume_path)
            policy = runner.get_inference_policy(device=env.unwrapped.device)
            collect(args, args_cli, env, policy, resume_path, agent_cfg.class_name)
        finally:
            close_env(env)


def collect(args, args_cli, env, policy, resume_path, runner_name) -> None:  # noqa: C901
    from isaaclab_tasks.forge.surveillance.env_cfg import INCLINES

    base = env.unwrapped
    robot, terrain = base.scene["robot"], base.scene.terrain
    sensor = base.scene.sensors["contact_forces"]
    device, n, dt = base.device, base.num_envs, base.step_dt
    os.makedirs(args.out, exist_ok=True)
    tmap = terrain.terrain_map
    L, C = tmap.num_rows, tmap.num_cols
    origins = terrain.terrain_origins  # [L, C, 3]
    terrain_name = base.cfg.terrain_world.terrain

    base_id = sensor.find_bodies(BASE)[0]
    foot_ids = sensor.find_bodies(FEET, preserve_order=True)[0]
    calf_ids = sensor.find_bodies(CALVES, preserve_order=True)[0]
    thigh_ids = sensor.find_bodies(THIGHS, preserve_order=True)[0]
    foot_body = robot.find_bodies(FEET, preserve_order=True)[0]
    scanners = [base.scene.sensors[f"foot_ray_{f[:2]}"] for f in FEET]
    active = sum(base.event_manager.active_terms.values(), [])
    flags = base.event_manager.get_term_cfg("terrain").func  # privileged per-foot state of the terrain event
    push = base.event_manager.get_term_cfg("push_robot").func if "push_robot" in active else None
    assert push is None or hasattr(push, "fired"), "the task's push event is not a surveillance push_kick"
    trigger = base.cfg.event_trigger
    # tile geometry: tile (row, col) of a point is floor((xy - corner) / size), row along x
    tile_size = float(torch.as_tensor(tmap.size).flatten()[0])
    inset = wpts.inset_half(tile_size, args.edge_margin)
    centre_half = args.centre_frac * tile_size
    along_x = terrain_name in INCLINES
    tile_centre = lambda lv, col: tmap.corner + (torch.stack([lv, col], dim=1).float() + 0.5) * tmap.size  # noqa: E731

    pre, post = round(args.pre / dt), round(args.post / dt)
    num_steps = round(args.seconds / dt)
    settle = round(SETTLE_S / dt)
    first_ok = round((args.pre + SETTLE_S) / dt)
    after = round(2.0 / dt)
    cos_tilt = math.cos(math.radians(args.tilt_deg))
    hold_lo, hold_hi = (round(h / dt) for h in args.hold)
    window = round(2.0 / dt)

    fields = (
        [f"pos_{a}" for a in "xyz"]
        + [f"quat_w_{a}" for a in "wxyz"]
        + [f"lin_vel_b_{a}" for a in "xyz"]
        + [f"ang_vel_b_{a}" for a in "xyz"]
        + [f"gravity_b_{a}" for a in "xyz"]
        + [f"joint_pos_{j}" for j in robot.joint_names]
        + [f"joint_vel_{j}" for j in robot.joint_names]
        + [f"torque_{j}" for j in robot.joint_names]
        + [f"action_{j}" for j in robot.joint_names]
        + [f"command_{a}" for a in ("vx", "vy", "wz")]
        + [f"foot_force_w_{f}_{a}" for f in FEET for a in "xyz"]
        + [f"contact_{f}" for f in FEET]
        + ["base_contact", "tilt_deg", "speed_along_cmd"]
        + [f"fault_{f}_{k}" for f in FEET for k in FAULTS]
    )
    dim = len(fields)
    extra_fields = (
        [f"foot_pos_rel_{f}_{a}" for f in FEET for a in "xyz"]
        + [f"foot_vel_w_{f}_{a}" for f in FEET for a in "xyz"]
        + [f"calf_force_{f}" for f in FEET]
        + [f"thigh_force_{f}" for f in FEET]
        + [f"foot_ray_{f}_{i}" for f in FEET for i in range(9)]
        + [f"event_{'collapse' if name == 'collapse_event' else name}_{f}" for name in EVENT_FLAGS for f in FEET]
        + ["event_trigger", "wp_rel_x", "wp_rel_y", "tile_rel_x", "tile_rel_y"]
        + (["push_active"] if push is not None else [])
    )
    xdim = len(extra_fields)

    import h5py  # noqa: PLC0415

    h5 = h5py.File(os.path.join(args.out, "none.h5"), "w")
    h5.attrs.update(
        fields=list(fields),
        extra_fields=list(extra_fields),
        groups=[terrain_name],
        feet=list(FEET),
        joint_names=list(robot.joint_names),
        default_joint_pos=_t(robot.data.default_joint_pos)[0].cpu().numpy(),
        dt=dt,
        pre_steps=pre,
        robot="a2",
        case="none",
        task=args_cli.task,
        terrain=terrain_name,
        levels=L,
        difficulty_range=[float(tmap.difficulty[0, 0]), float(tmap.difficulty[-1, 0])],  # as built, not as asked
        tiles_per_level=C,
        runner=runner_name,
        tile_size=tile_size,
        inset_half=inset,
        centre_half=centre_half,
        foot_ray_note="9 rays per foot: ray 0 under the foot, rays 1-8 on a circle (foot_scanner of surveillance)",
        policy=str(resume_path),
        args=json.dumps({**vars(args), "task": args_cli.task, "num_envs": n}),
        complete=False,
    )
    h5.create_dataset("terrain_origins", data=origins.reshape(-1, 3).cpu().numpy())

    base_quota = args.target / L
    quota = [base_quota] * L
    share = [1.0 / L] * L
    falls = np.zeros(L, dtype=np.int64)  # kept
    nones = np.zeros(L, dtype=np.int64)
    seen = np.zeros(L, dtype=np.int64)  # all falls by the level of the tile under the fall
    exposure = np.zeros(L)  # robot-seconds walking (settled, not fallen) by the level of the tile under the robot
    cmd_sum = np.zeros(L)  # over the walking steps with a commanded forward speed > 0.1 m/s: sum of the command [m/s]
    act_sum = np.zeros(L)  # ... and of the speed along the command direction [m/s]
    cap = lambda lv: math.ceil(max(quota[lv], base_quota) - 1e-9)  # noqa: E731
    stats = dict.fromkeys(
        (
            "rounds", "robots", "falls_seen", "fall_off_map", "fall_too_early", "fall_too_late", "fall_candidates",
            "dropped_off_tile", "dropped_fell_through", "over_quota", "kept_fall", "kept_none",
            "control_candidates", "controls_off_tile", "walking_steps", "centre_steps",
        ),
        0,
    )  # fmt: skip
    stats["min_border_dist_m"] = None  # over the kept windows: tile half width - largest |offset| from the centre
    history = []  # (round, quotas, shares) at each stage
    stage_start = time.time()
    start = time.time()
    rng = torch.Generator(device=device).manual_seed(int(base.cfg.seed or 0))

    def rand(*size):
        return torch.rand(*size, device=device, generator=rng)

    rows = torch.arange(n, device=device)
    cmd_term = base.command_manager.get_term("base_velocity")
    steps_window = torch.arange(-pre, post, device=device).unsqueeze(0)

    def write_summary() -> None:
        elapsed = (time.time() - start) / 60.0
        track = track_ratios(cmd_sum.tolist(), act_sum.tolist())
        blocked = blocked_levels(track, exposure.tolist(), args.min_track)
        per_level = [
            {
                "level": lv,
                "difficulty": float(tmap.difficulty[lv, 0]),
                "quota": quota[lv],
                "spawn_share": share[lv],
                "track_ratio": track[lv],
                "handover_blocked": blocked[lv],
                "robot_s": float(exposure[lv]),
                "falls_seen": int(seen[lv]),
                "falls_kept": int(falls[lv]),
                "controls_kept": int(nones[lv]),
                "fall_rate_per_robot_hour": float(seen[lv] / exposure[lv] * 3600.0) if exposure[lv] > 0 else None,
            }
            for lv in range(L)
        ]
        summary = {
            "task": args_cli.task,
            "terrain": terrain_name,
            "policy": str(resume_path),
            "target": args.target,
            "levels": L,
            "difficulty_range": [float(x) for x in h5.attrs["difficulty_range"]],
            "min_track": args.min_track,
            "quota_shortfall": shortfall(args.target, quota),
            "elapsed_min": elapsed,
            "stats": stats,
            "centre_share": stats["centre_steps"] / max(stats["walking_steps"], 1),
            "off_tile_share_falls": stats["dropped_off_tile"] / max(stats["fall_candidates"], 1),
            "cells": per_level,
            "history": history,
            "complete": bool(h5.attrs["complete"]),
        }
        with open(os.path.join(args.out, "falls_summary.json"), "w") as f:
            json.dump(summary, f, indent=1)
        lines = [
            f"task {args_cli.task}, policy {resume_path}",
            f"{stats['kept_fall']} falls + {stats['kept_none']} controls in none.h5 ({args.pre:g} s + {args.post:g} s "
            f"windows), target {args.target} falls on {terrain_name} ({L} levels, quota {base_quota:g} each), "
            f"{elapsed:.1f} min, difficulty {summary['difficulty_range'][0]:g}..{summary['difficulty_range'][1]:g}, "
            f"quota shortfall {summary['quota_shortfall']:g}",
            "per level: robot-s walking, falls seen / kept / quota, fall rate per robot-hour, controls, spawn share, "
            f"track ratio (actual / commanded forward speed; below {args.min_track:g}: no hand-over)",
        ]
        for c in per_level:
            rate = "-" if c["fall_rate_per_robot_hour"] is None else f"{c['fall_rate_per_robot_hour']:.1f}"
            tr = "-" if c["track_ratio"] is None else f"{c['track_ratio']:.2f}"
            lines.append(
                f"  L{c['level']} (d {c['difficulty']:.2f}): {c['robot_s']:.0f} s, {c['falls_seen']} / "
                f"{c['falls_kept']} / {c['quota']:.1f}, {rate} per h, {c['controls_kept']} controls, "
                f"share {c['spawn_share']:.2f}, track {tr}{' BLOCKED' if c['handover_blocked'] else ''}"
            )
        lines.append(
            f"centre share of walking time {stats['centre_steps'] / max(stats['walking_steps'], 1):.3f} (centre square "
            f"+-{centre_half:.1f} m), off_tile share of fall windows "
            f"{stats['dropped_off_tile'] / max(stats['fall_candidates'], 1):.3f}, of control windows "
            f"{stats['controls_off_tile'] / max(stats['control_candidates'], 1):.3f}, min distance to the tile border "
            f"over kept windows {stats['min_border_dist_m']}"
        )
        lines.append("stats " + json.dumps(stats))
        with open(os.path.join(args.out, "none_summary.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")

    while True:
        elapsed = (time.time() - start) / 60.0
        finished = done(quota, falls.tolist())
        if finished or elapsed > args.max_minutes:
            print("done" if finished else "time limit reached", flush=True)
            break
        # spawn: every robot on a random tile of a level drawn by the spawn shares
        lv_env = torch.multinomial(torch.tensor(share, device=device), n, replacement=True, generator=rng)
        col_env = torch.randint(C, (n,), device=device, generator=rng)
        terrain.terrain_levels[:], terrain.terrain_types[:] = lv_env, col_env
        terrain.env_origins[:] = origins[lv_env, col_env]
        with torch.inference_mode():  # the terrain events re-create tensors inside the stepping loop's inference mode
            env.reset()
            obs = env.get_observations()
        if push is not None:
            push.fired[:] = False

        record = torch.empty(num_steps, n, dim, dtype=torch.float16, device=device)
        record_x = torch.empty(num_steps, n, xdim, dtype=torch.float16, device=device)
        pos_w = torch.empty(num_steps, n, 3, device=device)
        origin = terrain.env_origins.clone()
        fail_step = torch.full((n,), -1, dtype=torch.long, device=device)
        v_hist = torch.zeros(window, n, device=device)
        next_change = torch.zeros(n, dtype=torch.long, device=device)
        walking = torch.zeros(L + 1, dtype=torch.long, device=device)  # steps per level (index 0: off the map)
        cmd_round = torch.zeros(L + 1, dtype=torch.float64, device=device)  # as cmd_sum / act_sum, this round
        act_round = torch.zeros(L + 1, dtype=torch.float64, device=device)
        spawn_tile = torch.stack([lv_env, col_env], dim=1)
        centre = tile_centre(lv_env, col_env)  # [n, 2] world xy of each robot's tile centre (its tile all round)
        speed = torch.zeros(n, device=device)  # the schedule's forward speed; the steering scales a copy
        walking_steps = centre_steps = torch.zeros((), dtype=torch.long, device=device)
        with torch.inference_mode():
            wps = wpts.init_state(_t(robot.data.root_pos_w)[:, :2] - centre, centre_half, rng)
            for k in range(num_steps):
                due = (next_change <= k).nonzero().squeeze(1)
                if len(due):
                    zero = rand(len(due)) < args.p_zero
                    vx = args.vx[0] + (args.vx[1] - args.vx[0]) * rand(len(due))
                    speed[due] = vx * (~zero).float()
                    hold = torch.randint(hold_lo, hold_hi + 1, (len(due),), device=device, generator=rng)
                    next_change[due] = k + hold
                # waypoint steering: yaw rate to the current waypoint, speed from the schedule (set every step)
                rel = _t(robot.data.root_pos_w)[:, :2] - centre
                # rim points on the inset boundary pulled in by the waypoint radius (the U-turn swings out by that much)
                wps = wpts.step_waypoints(
                    wps, rel, args.wp_radius, centre_half, inset - args.wp_radius, gen=rng, along_x=along_x
                )
                cmd_vx, cmd_wz = wpts.command(rel, _t(robot.data.heading_w), wps["wp"], speed, args.k_yaw, args.wz_max)
                cmd_term.vel_command_b[:, 0] = cmd_vx
                cmd_term.vel_command_b[:, 1] = 0.0
                cmd_term.vel_command_b[:, 2] = cmd_wz
                obs, _, dones, _ = env.step(policy(obs))
                policy.reset(dones)
                d = robot.data
                gravity = _t(d.projected_gravity_b)
                lin_vel = _t(d.root_lin_vel_b)
                root_pos = _t(d.root_pos_w)
                normal = _t(sensor.data.net_normal_forces_w_history)[:, :, base_id].norm(dim=-1).amax(dim=1).amax(dim=1)
                contact = normal > 1.0
                forces = sensor.data.net_forces_w
                all_forces = _t(forces if forces is not None else sensor.data.net_normal_forces_w)
                foot_force = all_forces[:, foot_ids]
                foot_pos = _t(d.body_pos_w)[:, foot_body]
                hits = torch.stack([_t(s.data.ray_hits_w)[..., 2] for s in scanners], dim=1)  # [n, feet, rays]
                ray = (foot_pos[:, :, 2:3] - hits).nan_to_num(nan=2.0, posinf=2.0, neginf=-2.0).clamp(-2.0, 2.0)
                assert ray.shape[2] == 9, f"{ray.shape[2]} foot rays per foot, expected 9"
                pushed = push.fired.float().unsqueeze(1) if push is not None else None
                if push is not None:
                    push.fired[:] = False
                record_x[k] = torch.cat(
                    [
                        (foot_pos - root_pos.unsqueeze(1)).flatten(1),
                        _t(d.body_lin_vel_w)[:, foot_body].flatten(1),
                        all_forces[:, calf_ids].norm(dim=-1),
                        all_forces[:, thigh_ids].norm(dim=-1),
                        ray.flatten(1),
                    ]
                    + [getattr(flags, name).float().flatten(1) for name in EVENT_FLAGS]
                    + [trigger(base).float().unsqueeze(1)]
                    + [centre + wps["wp"] - root_pos[:, :2], root_pos[:, :2] - centre]
                    + ([pushed] if pushed is not None else []),
                    dim=1,
                ).to(torch.float16)
                pos_w[k] = root_pos
                cmd = base.command_manager.get_command("base_velocity")
                cmd_speed = cmd[:, :2].norm(dim=1)
                along = (lin_vel[:, :2] * cmd[:, :2]).sum(dim=1) / cmd_speed.clamp(min=1e-6)  # speed along the command
                v_hist[k % window] = along
                zeros = torch.zeros(n, len(FEET) * len(FAULTS), device=device)
                record[k] = torch.cat(
                    [
                        root_pos - origin,
                        _t(d.root_quat_w),
                        lin_vel,
                        _t(d.root_ang_vel_b),
                        gravity,
                        _t(d.joint_pos),
                        _t(d.joint_vel),
                        _t(d.applied_torque),
                        base.action_manager.action,
                        cmd,
                        foot_force.flatten(1),
                        (foot_force.norm(dim=-1) > 1.0).float(),
                        contact.float().unsqueeze(1),
                        torch.rad2deg(torch.acos((-gravity[:, 2]).clamp(-1.0, 1.0))).unsqueeze(1),
                        v_hist.mean(dim=0).unsqueeze(1),
                        zeros,
                    ],
                    dim=1,
                ).to(torch.float16)
                # exposure: robots that are settled and have not fallen, by the level of the tile under them
                if k >= settle:
                    level = tmap.tile(root_pos[:, :2])[:, 0] + 1
                    alive = fail_step < 0
                    walking += torch.bincount(level[alive], minlength=L + 1)
                    walking_steps = walking_steps + alive.sum()
                    # tracking: the same steps, restricted to a commanded forward speed above 0.1 m/s
                    fwd = alive & (cmd[:, 0] > 0.1)
                    cmd_round += torch.bincount(level[fwd], weights=cmd_speed[fwd].double(), minlength=L + 1)
                    act_round += torch.bincount(level[fwd], weights=along[fwd].double(), minlength=L + 1)
                    in_centre = (root_pos[:, :2] - centre).abs().amax(dim=1) <= centre_half
                    centre_steps = centre_steps + (alive & in_centre).sum()
                fall = (-gravity[:, 2] < cos_tilt) & contact
                fail_step[(fail_step < 0) & fall] = k
        exposure += walking[1:].cpu().numpy() * dt
        cmd_sum += cmd_round[1:].cpu().numpy()
        act_sum += act_round[1:].cpu().numpy()
        stats["walking_steps"] += int(walking_steps)
        stats["centre_steps"] += int(centre_steps)

        stats["rounds"] += 1
        stats["robots"] += n
        failed = fail_step >= 0
        rand_event = torch.randint(first_ok, num_steps - post + 1, (n,), device=device, generator=rng)
        fall_row = tmap.tile(pos_w[fail_step.clamp(min=0), rows][:, :2])[:, 0]
        for lv in fall_row[failed & (fall_row >= 0)].tolist():
            seen[lv] += 1
        stats["falls_seen"] += int(failed.sum())
        stats["fall_off_map"] += int((failed & (fall_row < 0)).sum())
        stats["fall_too_early"] += int((failed & (fail_step < first_ok)).sum())
        stats["fall_too_late"] += int((failed & (fail_step >= first_ok) & (fail_step + post > num_steps)).sum())
        is_fall = failed & (fail_step >= first_ok) & (fail_step + post <= num_steps)
        is_none = ~is_fall & (~failed | (fail_step >= rand_event + post + after))
        event = torch.where(is_fall, fail_step, rand_event)
        cand = (is_fall | is_none).nonzero().squeeze(1)
        stats["fall_candidates"] += int(is_fall.sum())
        # window checks: the robot stays on its spawn tile, inside the inset square (+ 0.5 m), and does not drop through
        ev_tile = spawn_tile[cand]
        win = (event[cand].unsqueeze(1) + steps_window).clamp(0, num_steps - 1)
        path = pos_w[win, cand.unsqueeze(1)]  # [K, T, 3]
        path_rel = path[..., :2] - centre[cand].unsqueeze(1)
        through = path[..., 2].amin(dim=1) < FELL_THROUGH_Z
        on_tile = (tmap.tile(path[..., :2]) == ev_tile.unsqueeze(1)).all(dim=2).all(dim=1)
        same_level = on_tile & (path_rel.abs().amax(dim=2).amax(dim=1) <= inset + OFF_TILE_M)
        ok = ~through & same_level
        dropped_fall = is_fall[cand]
        stats["dropped_fell_through"] += int((through & dropped_fall).sum())
        stats["dropped_off_tile"] += int((~through & ~same_level & dropped_fall).sum())
        stats["control_candidates"] += int((~dropped_fall).sum())
        stats["controls_off_tile"] += int((~through & ~same_level & ~dropped_fall).sum())
        border = tile_size / 2.0 - path_rel.abs().amax(dim=2).amax(dim=1)  # distance to the tile border [K]
        cand_level = ev_tile[:, 0].cpu().numpy()
        cand_fall, cand_ok = dropped_fall.cpu().numpy(), ok.cpu().numpy()

        keep, outcome = [], []
        for i in np.nonzero(cand_fall & cand_ok)[0]:
            lv = cand_level[i]
            if falls[lv] < cap(lv):
                falls[lv] += 1
                keep.append(i)
                outcome.append(1)
            else:
                stats["over_quota"] += 1
        for i in np.random.default_rng(stats["rounds"]).permutation(np.nonzero(~cand_fall & cand_ok)[0]):
            lv = cand_level[i]
            if nones[lv] < falls[lv]:
                nones[lv] += 1
                keep.append(i)
                outcome.append(0)
        if keep:
            sel = torch.tensor(keep, device=device)
            ids = cand[sel]
            ev = event[ids]
            steps = ev.unsqueeze(1) + steps_window
            row, col = ev_tile[sel, 0], ev_tile[sel, 1]
            low = float(border[sel].min())
            previous = stats["min_border_dist_m"]
            stats["min_border_dist_m"] = low if previous is None else min(low, previous)
            meta = {
                "outcome": np.array(outcome, dtype=np.int8),
                "group": np.zeros(len(keep), dtype=np.int64),
                "level": row.cpu().numpy(),
                "tile": (row * C + col).cpu().numpy(),
                "spawn_level": lv_env[ids].cpu().numpy(),
                "env": ids.cpu().numpy(),
                "round": np.full(len(keep), stats["rounds"] - 1),
                "event_time": ((ev + 1) * dt).cpu().numpy(),
                "fail_time": torch.where(fail_step[ids] >= 0, (fail_step[ids] + 1) * dt, -1.0).cpu().numpy(),
            }
            out = {
                "data": record[steps, ids.unsqueeze(1)].cpu().numpy(),
                "extra": record_x[steps, ids.unsqueeze(1)].cpu().numpy(),
                "root_pos_w": pos_w[steps, ids.unsqueeze(1)].cpu().numpy(),
            }
            for key, arr in {**out, **meta}.items():
                append_h5(h5, key, np.asarray(arr))
            h5.flush()
            stats["kept_fall"] += outcome.count(1)
            stats["kept_none"] += outcome.count(0)
        del record, record_x, pos_w, path

        # stage: quotas from the measured fall rates, and the spawn shares from the quota still missing
        if (time.time() - stage_start) / 60.0 >= args.stage_minutes:
            wall = max(time.time() - start, 1e-6)
            remaining = exposure.sum() / wall * max(args.max_minutes * 60.0 - wall, 0.0)
            track = track_ratios(cmd_sum.tolist(), act_sum.tolist())
            blocked = blocked_levels(track, exposure.tolist(), args.min_track)
            quota = level_quotas(args.target, falls.tolist(), exposure.tolist(), share, float(remaining), blocked)
            share = spawn_shares(quota, falls.tolist(), args.min_share)
            history.append(
                {"round": stats["rounds"], "quota": quota, "share": share, "track_ratio": track, "blocked": blocked,
                 "quota_shortfall": shortfall(args.target, quota)}
            )  # fmt: skip
            stage_start = time.time()
        print(
            f"round {stats['rounds']}: falls kept {falls.tolist()} seen {seen.tolist()} quota "
            f"{[round(q, 1) for q in quota]}, {json.dumps(stats)}, {(time.time() - start) / 60.0:.1f} min",
            flush=True,
        )
        write_summary()
    h5.attrs["complete"] = True
    write_summary()
    h5.close()


if __name__ == "__main__":
    main()
