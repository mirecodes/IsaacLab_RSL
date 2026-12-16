# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terrain failure survey videos (2026-12-10, results/reports/state_est/20261210_terrain_failure_survey): 4x4 mosaics
of the sequences that ``collect_v5.py --survey`` recorded, per terrain group and kind of clip.

The motion is replayed kinematically on the regenerated map (the recorded base pose and joint positions are written
every frame, physics is not stepped), so a clip shows exactly the recorded motion. The map is checked against the
tile origins saved by the collection.

Kinds (``--count`` clips each, 16 per mosaic, the mosaics of one group and kind joined into one video):

    none    sequences without a failure, ``--clip_s`` from the start of the window, even over the levels
    fall    falls, the fall at 15 s of the clip, even over the levels
    stall   stalls, the stall at 15 s of the clip, even over the levels
    shake   sequences without a failure with the largest roll / pitch rate of the base, the peak inside the clip
    swing   sequences without a failure with the largest foot speed, the peak inside the clip

``shake`` and ``swing`` only choose which sequences are shown; they are not labels. Each tile shows robot, group,
level, kind, the row of the HDF5 file, the time to the event (red frame after it) and the commanded and measured
forward speed, which are also drawn as arrows over the base (green = command, blue = measured).
``<out>/clips_<robot>_<groups>.csv`` has one row per tile::

    euler enqueue sv_render_a2 -- python scripts/forge/state_est/render_survey.py --robot a2 \\
        --data logs/state_est/survey_v1/a2/none.h5 --out logs/state_est/survey_v1/a2/videos \\
        --task IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Fast-Blind-Hip
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import csv  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collect import ROBOTS  # noqa: E402
from collect_v5 import GROUPS, difficulty_layout  # noqa: E402

KINDS = {"none": 0, "fall": 1, "stall": 2, "shake": 0, "swing": 0}
"""Kind of clip -> outcome of the sequences it is drawn from."""
TILE = (480, 270)
"""[px] Width and height of one tile of the mosaic."""
GRID = 4


def smooth(x: np.ndarray, width: int) -> np.ndarray:
    """Moving average of ``x`` [T, D] over ``width`` (odd) frames, edges held."""
    pad = np.pad(x, ((width // 2, width // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, i], np.ones(width) / width, "valid") for i in range(x.shape[1])], axis=1)


def choose(h5, group: int, kind: str, count: int, clip_steps: int, rng) -> list[tuple[int, int, int, float]]:
    """Clips of one group and kind: (row, first step, step of the event or peak, score)."""
    # a robot that drops through the terrain mesh keeps falling (seen on rough, down to -17 km): not a terrain failure
    # ponytail: fixed floor, the deepest terrain is -3.6 m; use the map's own minimum if a deeper map appears
    on_map = h5["root_pos_w"][:, :, 2].min(axis=1) > -10.0
    rows = np.nonzero((h5["group"][:] == group) & (h5["outcome"][:] == KINDS[kind]) & on_map)[0]
    pre, total = int(h5.attrs["pre_steps"]), h5["data"].shape[1]
    if kind in ("shake", "swing"):
        fields, extra = list(h5.attrs["fields"]), list(h5.attrs["extra_fields"])
        rate = [fields.index("ang_vel_b_x"), fields.index("ang_vel_b_y")]
        foot_vel = [i for i, f in enumerate(extra) if f.startswith("foot_vel_w_")]
        scored = []
        for r in rows:
            if kind == "shake":  # roll / pitch rate, 0.2 s mean
                s = smooth(np.linalg.norm(h5["data"][r][:, rate].astype(np.float32), axis=1)[:, None], 11)[:, 0]
            else:  # fastest foot, 0.1 s mean
                v = h5["extra"][r][:, foot_vel].astype(np.float32).reshape(total, -1, 3)
                s = smooth(np.linalg.norm(v, axis=2).max(axis=1)[:, None], 5)[:, 0]
            scored.append((float(s.max()), int(r), int(s.argmax())))
        scored.sort(reverse=True)
        return [(r, int(np.clip(i - pre, 0, total - clip_steps)), i, v) for v, r, i in scored[:count]]
    levels = h5["level"][:][rows]
    pools = [list(rng.permutation(rows[levels == lv])) for lv in np.unique(levels)]
    picked = []
    while len(picked) < count and any(pools):
        for pool in pools:
            if pool and len(picked) < count:
                picked.append(int(pool.pop()))
    levels = h5["level"][:]
    return [(r, 0, pre, 0.0) for r in sorted(picked, key=lambda r: (levels[r], r))]


def render(args, h5, env, viz) -> None:
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    import isaaclab.utils.math as math_utils
    from isaaclab.markers import VisualizationMarkers

    check_map(h5, env)
    robot, device = env.scene["robot"], env.device
    fields, dt = list(h5.attrs["fields"]), float(h5.attrs["dt"])
    quat = [fields.index(f"quat_w_{a}") for a in "wxyz"]
    joints = [fields.index(f"joint_pos_{j}") for j in h5.attrs["joint_names"]]
    # arrows over the base, as the command term draws them, but from the recorded values: green = commanded velocity,
    # blue (0.15 m higher) = measured velocity, both in the base frame and 1.5 m long per m/s
    command_cfg = env.command_manager.get_term("base_velocity").cfg
    arrows = [
        (VisualizationMarkers(command_cfg.goal_vel_visualizer_cfg), ("command_vx", "command_vy"), 0.0),
        (VisualizationMarkers(command_cfg.current_vel_visualizer_cfg), ("lin_vel_b_x", "lin_vel_b_y"), 0.15),
    ]
    arrows = [(m, [fields.index(c) for c in cols], lift) for m, cols, lift in arrows]
    arrow_at = torch.tensor(command_cfg.marker_pos_offset, device=device)
    clip_steps, fps = round(args.clip_s / dt), round(1.0 / (dt * args.stride))
    num_frames = len(range(0, clip_steps, args.stride))
    env_ids = torch.tensor([0], device=device)
    zeros_root = torch.zeros(1, 6, device=device)
    zeros_joint = torch.zeros(1, robot.num_joints, device=device)
    eye = np.array(args.eye)
    try:
        font = ImageFont.load_default(size=15)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    width, height = TILE
    rng = np.random.default_rng(args.seed)
    levels, fail_time = h5["level"][:], h5["fail_time"][:]
    os.makedirs(args.out, exist_ok=True)
    # one index per call, so calls for different groups can run side by side
    with open(os.path.join(args.out, f"clips_{args.robot}_{'-'.join(args.groups)}.csv"), "w", newline="") as index:
        writer = csv.writer(index)
        writer.writerow(
            ["video", "part", "tile_row", "tile_col", "h5_row", "robot", "group", "level", "kind"]
            + ["clip_start_s", "event_in_clip_s", "score", "fail_time_s"]
        )
        for group in args.groups:
            for kind in args.kinds:
                clips = choose(h5, GROUPS.index(group), kind, args.count, clip_steps, rng)
                name = f"{args.robot}_{group}_{kind}.mp4"
                if not clips:
                    print(f"[survey] {name}: no sequences", flush=True)
                    continue
                out = imageio_ffmpeg.write_frames(
                    os.path.join(args.out, name), (GRID * width, GRID * height), fps=fps, macro_block_size=1
                )
                out.send(None)
                t0 = time.time()
                for part in range(0, len(clips), GRID * GRID):
                    tiles = np.zeros((GRID * GRID, num_frames, height, width, 3), dtype=np.uint8)
                    for slot, (row, start, mark, score) in enumerate(clips[part : part + GRID * GRID]):
                        seq = h5["data"][row][start : start + clip_steps : args.stride].astype(np.float32)
                        pos = h5["root_pos_w"][row][start : start + clip_steps : args.stride].astype(np.float32)
                        q = seq[:, quat] / np.linalg.norm(seq[:, quat], axis=1, keepdims=True)  # stored as float16
                        pose = torch.as_tensor(np.concatenate([pos, q], axis=1), device=device)
                        joint_pos = torch.as_tensor(seq[:, joints], device=device)
                        # the camera follows the 1 s mean of the base, so the bouncing of the base stays visible
                        target = smooth(pos, 2 * round(0.5 * fps) + 1)
                        label = f"{group} L{levels[row]} {kind} #{row}"  # the robot is in the file name
                        for f in range(len(pose)):
                            robot.write_root_pose_to_sim_index(root_pose=pose[f : f + 1], env_ids=env_ids)
                            robot.write_root_velocity_to_sim_index(root_velocity=zeros_root, env_ids=env_ids)
                            robot.write_joint_position_to_sim_index(position=joint_pos[f : f + 1], env_ids=env_ids)
                            robot.write_joint_velocity_to_sim_index(velocity=zeros_joint, env_ids=env_ids)
                            for marker, cols, lift in arrows:
                                v = torch.as_tensor(seq[f : f + 1, cols], device=device)
                                scale = torch.tensor([marker.cfg.markers["arrow"].scale], device=device)
                                scale[:, 0] *= 3.0 * v.norm(dim=1).clamp(min=0.02)  # zero length renders black
                                zero = torch.zeros(1, device=device)
                                yaw = math_utils.quat_from_euler_xyz(zero, zero, torch.atan2(v[:, 1], v[:, 0]))
                                at = pose[f : f + 1, :3] + arrow_at
                                at[:, 2] += lift
                                marker.visualize(at, math_utils.quat_mul(pose[f : f + 1, 3:], yaw), scale)
                            env.sim.forward()
                            env.sim.set_camera_view(tuple((target[f] + eye).tolist()), tuple(target[f].tolist()))
                            env.sim.render()
                            frame = np.ascontiguousarray(np.asarray(viz.render_rgb_array())[..., :3])
                            image = Image.fromarray(frame).resize(TILE)
                            draw = ImageDraw.Draw(image)
                            t = (start + f * args.stride - mark) * dt
                            draw.rectangle((0, 0, width, 19), fill=(0, 0, 0))
                            speeds = f"cmd {seq[f, arrows[0][1][0]]:.2f} v {seq[f, arrows[1][1][0]]:.2f}"  # forward, m/s
                            draw.text((4, 2), f"{label}  t={t:+.1f}s  {speeds}", fill=(255, 255, 255), font=font)
                            if kind != "none" and t >= 0.0:
                                draw.rectangle((0, 0, width - 1, height - 1), outline=(255, 60, 60), width=3)
                            tiles[slot, f] = np.asarray(image)
                        writer.writerow(
                            [name, part // (GRID * GRID), slot // GRID, slot % GRID, row, args.robot, group]
                            + [int(levels[row]), kind, f"{start * dt:.2f}", f"{(mark - start) * dt:.2f}"]
                            + [f"{score:.3f}", f"{fail_time[row]:.2f}"]
                        )
                    for f in range(num_frames):
                        mosaic = tiles[:, f].reshape(GRID, GRID, height, width, 3).transpose(0, 2, 1, 3, 4)
                        out.send(np.ascontiguousarray(mosaic.reshape(GRID * height, GRID * width, 3)))
                    index.flush()
                out.close()
                rate = len(clips) * num_frames / (time.time() - t0)
                print(f"[survey] {name}: {len(clips)} clips, {rate:.1f} frames/s", flush=True)


def check_map(h5, env) -> None:
    saved, now = h5["terrain_origins"][:], env.scene.terrain.terrain_origins.reshape(-1, 3).cpu().numpy()
    if saved.shape != now.shape or not np.allclose(saved, now, atol=1e-4):
        raise RuntimeError("The regenerated map differs from the collection's: was the task code changed?")


def render_tracked(args, h5, env, viz) -> None:
    """``--tracked``: one full-frame video per clip of ``--kinds`` (``none`` or ``fall``), the camera following the
    robot from the side and above.

    Per group and kind, ``--count`` clips spread from the easiest to the hardest level that has one (2026-12-11, the
    midterm videos: one easy, one middle, one hard). The robot stays at the centre of the right half of the frame,
    and the frame is ``--fit`` robot heights tall (``--robot_h``), so the robot takes at most 1 / ``--fit`` of the
    height. A ``fall`` clip starts ``--pre_s`` before the fall, a ``none`` clip at the window start; both last
    ``--clip_s``. ``none`` clips whose forward command stays below 0.3 m/s are skipped (a standing robot). The camera
    direction is fixed per clip in the robot's heading at the clip start.
    """
    import imageio_ffmpeg

    check_map(h5, env)
    robot, device = env.scene["robot"], env.device
    fields, dt = list(h5.attrs["fields"]), float(h5.attrs["dt"])
    quat = [fields.index(f"quat_w_{a}") for a in "wxyz"]
    joints = [fields.index(f"joint_pos_{j}") for j in h5.attrs["joint_names"]]
    command_vx = fields.index("command_vx")
    clip_steps, fps = round(args.clip_s / dt), round(1.0 / (dt * args.stride))
    env_ids = torch.tensor([0], device=device)
    zeros_root = torch.zeros(1, 6, device=device)
    zeros_joint = torch.zeros(1, robot.num_joints, device=device)
    camera = viz._viewer.camera
    width, height = np.asarray(viz.render_rgb_array()).shape[1::-1]
    half_h = np.tan(np.radians(camera.fov) / 2.0)  # vertical half-height per metre of depth (fov is vertical)
    dist = args.fit * args.robot_h / (2.0 * half_h)
    print(f"[tracked] fov {camera.fov} deg, {width}x{height}, camera {dist:.2f} m from the robot", flush=True)
    levels = h5["level"][:]
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    for group, kind in [(g, k) for g in args.groups for k in args.kinds]:
        clips = choose(h5, GROUPS.index(group), kind, 10**6, clip_steps, rng)  # sorted by level, random inside one
        if kind == "none":
            clips = [c for c in clips if h5["data"][c[0]][:clip_steps, command_vx].astype(np.float32).min() > 0.3]
        if not clips:
            print(f"[tracked] {group} {kind}: no sequences", flush=True)
            continue
        # one clip per level slot, from the easiest to the hardest level present (the easy end may lack falls)
        lv = np.unique([levels[r] for r, *_ in clips])
        targets = lv[np.round(np.linspace(0, len(lv) - 1, args.count)).astype(int)]
        picked = [next(c for c in clips if levels[c[0]] == t) for t in targets]
        print(f"[tracked] {group} {kind}: levels {lv.tolist()} present, filmed {targets.tolist()}", flush=True)
        for row, _, mark, _ in picked:
            start = 0 if kind == "none" else max(mark - round(args.pre_s / dt), 0)
            seq = h5["data"][row][start : start + clip_steps : args.stride].astype(np.float32)
            pos = h5["root_pos_w"][row][start : start + clip_steps : args.stride].astype(np.float32)
            q = seq[:, quat] / np.linalg.norm(seq[:, quat], axis=1, keepdims=True)  # stored as float16
            pose = torch.as_tensor(np.concatenate([pos, q], axis=1), device=device)
            joint_pos = torch.as_tensor(seq[:, joints], device=device)
            w, x, y, z = q[0]
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            fwd, left = np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])
            view = -(args.view[0] * fwd + args.view[1] * left + np.array([0.0, 0.0, args.view[2]]))
            view /= np.linalg.norm(view)  # camera -> robot
            right = np.cross(view, [0.0, 0.0, 1.0])
            right /= np.linalg.norm(right)
            shift = right * dist * half_h * (width / height) / 2.0  # a quarter of the frame width at the robot
            track = smooth(pos, 2 * round(0.5 * fps) + 1)  # 1 s mean, so the bouncing of the base stays visible
            name = f"{args.robot}_{group}_L{levels[row]}_{kind}_{row}.mp4"
            out = imageio_ffmpeg.write_frames(os.path.join(args.out, name), (width, height), fps=fps, quality=8)
            out.send(None)
            for f in range(len(pose)):
                robot.write_root_pose_to_sim_index(root_pose=pose[f : f + 1], env_ids=env_ids)
                robot.write_root_velocity_to_sim_index(root_velocity=zeros_root, env_ids=env_ids)
                robot.write_joint_position_to_sim_index(position=joint_pos[f : f + 1], env_ids=env_ids)
                robot.write_joint_velocity_to_sim_index(velocity=zeros_joint, env_ids=env_ids)
                env.sim.forward()
                target = track[f] - shift
                env.sim.set_camera_view(tuple((target - dist * view).tolist()), tuple(target.tolist()))
                env.sim.render()
                out.send(np.ascontiguousarray(np.asarray(viz.render_rgb_array())[..., :3]))
            out.close()
            print(f"[tracked] {name}: event at {(mark - start) * dt:.1f} s of {args.clip_s:.0f} s", flush=True)


def render_strip(args, h5, env, viz) -> None:
    """``--strip``: per group, ``--count`` falls side by side (1 x count square tiles), the robot centred in each.

    Camera direction and distance as ``--tracked`` (frame ``--fit`` robot heights tall); each tile is the square
    centre of the render. The fall comes at a random time in ``--fall_at`` [s] of the ``--clip_s`` clip, per tile,
    so the robots do not fall together.
    """
    import imageio_ffmpeg
    from PIL import Image

    robot, device = env.scene["robot"], env.device
    fields, dt = list(h5.attrs["fields"]), float(h5.attrs["dt"])
    quat = [fields.index(f"quat_w_{a}") for a in "wxyz"]
    joints = [fields.index(f"joint_pos_{j}") for j in h5.attrs["joint_names"]]
    clip_steps, fps = round(args.clip_s / dt), round(1.0 / (dt * args.stride))
    num_frames = len(range(0, clip_steps, args.stride))
    env_ids = torch.tensor([0], device=device)
    zeros_root = torch.zeros(1, 6, device=device)
    zeros_joint = torch.zeros(1, robot.num_joints, device=device)
    half_h = np.tan(np.radians(viz._viewer.camera.fov) / 2.0)  # fov is vertical
    dist = args.fit * args.robot_h / (2.0 * half_h)
    width, height = np.asarray(viz.render_rgb_array()).shape[1::-1]
    x0, side = (width - height) // 2, args.tile
    levels = h5["level"][:]
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    for group in args.groups:
        clips = choose(h5, GROUPS.index(group), "fall", 10**6, clip_steps, rng)
        clips = [c for c in clips if levels[c[0]] >= np.median([levels[r] for r, *_ in clips])]  # harder half
        picked = [clips[i] for i in rng.choice(len(clips), args.count, replace=False)]
        tiles = np.zeros((args.count, num_frames, side, side, 3), dtype=np.uint8)
        for slot, (row, _, mark, _) in enumerate(picked):
            start = max(mark - round(rng.uniform(*args.fall_at) / dt), 0)
            seq = h5["data"][row][start : start + clip_steps : args.stride].astype(np.float32)
            pos = h5["root_pos_w"][row][start : start + clip_steps : args.stride].astype(np.float32)
            q = seq[:, quat] / np.linalg.norm(seq[:, quat], axis=1, keepdims=True)  # stored as float16
            pose = torch.as_tensor(np.concatenate([pos, q], axis=1), device=device)
            joint_pos = torch.as_tensor(seq[:, joints], device=device)
            w, x, y, z = q[0]
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            fwd, left = np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])
            view = -(args.view[0] * fwd + args.view[1] * left + np.array([0.0, 0.0, args.view[2]]))
            view /= np.linalg.norm(view)  # camera -> robot
            track = smooth(pos, 2 * round(0.5 * fps) + 1)
            for f in range(len(pose)):
                robot.write_root_pose_to_sim_index(root_pose=pose[f : f + 1], env_ids=env_ids)
                robot.write_root_velocity_to_sim_index(root_velocity=zeros_root, env_ids=env_ids)
                robot.write_joint_position_to_sim_index(position=joint_pos[f : f + 1], env_ids=env_ids)
                robot.write_joint_velocity_to_sim_index(velocity=zeros_joint, env_ids=env_ids)
                env.sim.forward()
                env.sim.set_camera_view(tuple((track[f] - dist * view).tolist()), tuple(track[f].tolist()))
                env.sim.render()
                frame = np.asarray(viz.render_rgb_array())[:, x0 : x0 + height, :3]
                tiles[slot, f] = np.asarray(Image.fromarray(np.ascontiguousarray(frame)).resize((side, side)))
            print(f"[strip] {group} #{row} L{levels[row]}: fall at {(mark - start) * dt:.1f} s", flush=True)
        name = os.path.join(args.out, f"{args.robot}_{group}_strip.mp4")
        out = imageio_ffmpeg.write_frames(name, (args.count * side, side), fps=fps, quality=8, macro_block_size=1)
        out.send(None)
        for f in range(num_frames):
            out.send(np.ascontiguousarray(np.concatenate(list(tiles[:, f]), axis=1)))
        out.close()
        print(f"[strip] {name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", required=True, choices=tuple(ROBOTS))
    parser.add_argument("--data", required=True, help="HDF5 file written by collect_v5.py --survey.")
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--groups", nargs="*", default=GROUPS, choices=GROUPS)
    parser.add_argument("--kinds", nargs="*", default=tuple(KINDS), choices=tuple(KINDS))
    parser.add_argument("--count", type=int, default=64, help="Clips per group and kind.")
    parser.add_argument("--clip_s", type=float, default=20.0, help="Clip length [s].")
    parser.add_argument("--stride", type=int, default=2, help="Render every n-th recorded step.")
    parser.add_argument("--eye", type=float, nargs=3, default=(-1.0, -1.2, 1.1), help="Camera offset [m].")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the clip choice.")
    parser.add_argument("--ground", type=float, nargs=3, default=(0.3, 0.3, 0.3), help="Terrain colour (RGB, 0-1).")
    parser.add_argument("--tracked", action="store_true", help="One full-frame tracked video per fall clip.")
    parser.add_argument("--pre_s", type=float, default=7.0, help="--tracked: clip start before the fall [s].")
    parser.add_argument("--fit", type=float, default=4.0, help="--tracked: frame height in robot heights.")
    parser.add_argument("--robot_h", type=float, default=1.0, help="--tracked: robot size on screen [m] (with margin).")
    parser.add_argument("--view", type=float, nargs=3, default=(-0.3, -1.0, 0.8), help="--tracked: camera direction "
                        "from the robot in its heading frame (x forward, y left, z up).")
    parser.add_argument("--strip", action="store_true", help="1 x --count square tiles of falls, robot centred.")
    parser.add_argument("--tile", type=int, default=540, help="--strip: tile side [px].")
    parser.add_argument("--fall_at", type=float, nargs=2, default=(4.0, 8.0), help="--strip: fall time range [s].")
    args, argv = parser.parse_known_args()

    import h5py

    from isaaclab.app import launch_simulation
    from isaaclab.envs.utils.video_recorder_cfg import CAPTURE_VISUALIZER_TYPES

    from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
    from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args
    from isaaclab_rl.entrypoints.common import (
        apply_env_overrides,
        close_env,
        create_isaaclab_env,
        pre_launch_video_config,
    )

    from isaaclab_tasks.utils import resolve_task_config

    h5 = h5py.File(args.data, "r")
    assert h5.attrs["complete"], "the collection is still running"
    terrains = importlib.import_module(ROBOTS[args.robot]["terrains"])
    args_cli = _parse_args(["--num_envs", "1", *argv])
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=True)
    # the same map as the collection: same layout, same seed
    collected = json.loads(h5.attrs["args"])
    difficulty_layout(terrains, env_cfg.scene.terrain.terrain_generator, collected["extend"], collected.get("group"))
    args_cli.video = "viz"
    pre_launch_video_config(env_cfg, args_cli)
    with launch_simulation(env_cfg, args_cli):
        env_cfg.video_recorders = []  # frames are captured in render()
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        env_cfg.curriculum.terrain_particle_filter = None
        if hasattr(env_cfg.curriculum, "lin_vel_x"):
            env_cfg.curriculum.lin_vel_x = None
        if hasattr(env_cfg.commands.base_velocity, "max_lin_vel_x_easy"):  # its curriculum is off, as in the collection
            from isaaclab.envs.mdp import UniformVelocityCommand

            env_cfg.commands.base_velocity.class_type = UniformVelocityCommand
        for term in vars(env_cfg.commands).values():  # no command markers over the robot
            if hasattr(term, "debug_vis"):
                term.debug_vis = False
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        try:
            env.reset()
            base = env.unwrapped
            viz = next(v for v in base.sim.visualizers if v.cfg.backend.visualizer_type in CAPTURE_VISUALIZER_TYPES)
            # a grey ground, so the white A2 stands out: the viewer draws the model's shape colours, and the terrain
            # is every shape without a body
            model = viz.backend.model
            colors = model.shape_color.numpy()
            colors[model.shape_body.numpy() < 0] = args.ground
            model.shape_color.assign(colors)
            viz._viewer.set_model(model)
            (render_strip if args.strip else render_tracked if args.tracked else render)(args, h5, base, viz)
        finally:
            close_env(env)


if __name__ == "__main__":
    main()
