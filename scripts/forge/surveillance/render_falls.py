# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fall sequences of ``collect_falls.py`` as one 4x4 mosaic video (16 sequences side by side).

Every tile shows one recorded window (``--pre`` 15 s before and ``--post`` 5 s after the fall) of the robot on its
terrain. The motion is replayed kinematically: every frame writes the logged base pose and joint positions and renders
without stepping physics, so a tile shows the recorded motion. The map is regenerated from the task, the seed and the
``--tiles_per_level`` / ``--d_range`` of the collection (``args`` attribute of the file) and checked against the
``terrain_origins`` saved in it. Not replayed (not in the file): terrain state that changes at run time (sand, crust
collapse, gravel stones, slip patches).

The camera follows the 1 s mean of the base from behind and the side (``--view``: offset in the heading frame, x
forward, y left, z up; the heading is frozen at the fall). Each tile has a label (terrain, level, row of the file,
time to the fall) and a red frame with ``FALL`` from the fall on. ``--select`` is 16 rows of the file or a json file
with a list of them (default: ``--count`` falls spread evenly over the levels)::

    euler enqueue sfv_stairs -- python scripts/forge/surveillance/render_falls.py \\
        --h5 logs/surveillance/student_falls_v1/main/stairs/none.h5 --out logs/surveillance/student_falls_v1/videos/stairs.mp4
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

TILE = (480, 270)
"""[px] Width and height of one tile of the mosaic."""
GRID = 4


def smooth(x: np.ndarray, width: int) -> np.ndarray:
    """Moving average of ``x`` [T, D] over ``width`` (odd) frames, edges held."""
    pad = np.pad(x, ((width // 2, width // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, i], np.ones(width) / width, "valid") for i in range(x.shape[1])], axis=1)


def rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate ``v`` [T, 3] by the unit quaternions ``q`` [T, 4] (w, x, y, z)."""
    u, w = q[:, 1:], q[:, :1]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def project(p: np.ndarray, eye: np.ndarray, target: np.ndarray, fov: float, size: tuple[int, int]):
    """Pixel (x, y) of the world points ``p`` [K, 3] seen from ``eye`` looking at ``target`` (z up, vertical ``fov``
    [deg]) in an image of ``size`` (width, height); None for a point behind the camera."""
    f = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(f, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, f)
    d = p - eye
    depth = d @ f
    if (depth < 0.05).any():
        return None
    focal = size[1] / 2.0 / np.tan(np.radians(fov) / 2.0)
    return np.stack([size[0] / 2.0 + focal * (d @ right) / depth, size[1] / 2.0 - focal * (d @ up) / depth], axis=1)


def arrow(draw, px, colour, width: int = 2) -> None:
    """Line from px[0] to px[1] with a small head."""
    (x0, y0), (x1, y1) = px
    draw.line((x0, y0, x1, y1), fill=colour, width=width)
    n = np.hypot(x1 - x0, y1 - y0)
    if n > 4:
        ux, uy = (x1 - x0) / n, (y1 - y0) / n
        for s in (1, -1):
            draw.line((x1, y1, x1 - 6 * ux + s * 3 * uy, y1 - 6 * uy - s * 3 * ux), fill=colour, width=width)


def choose(h5, select, count: int) -> list[int]:
    """Rows to show: ``select`` (list of rows or path of a json list), else ``count`` falls spread over the levels."""
    if isinstance(select, str):
        with open(select) as f:
            select = json.load(f)
    if select:
        return [int(r) for r in select]
    rows = np.nonzero(h5["outcome"][:] == 1)[0]
    rows = rows[np.argsort(h5["level"][:][rows], kind="stable")]  # easiest level first
    return [int(rows[i]) for i in np.unique(np.linspace(0, len(rows) - 1, min(count, len(rows))).round().astype(int))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--h5", required=True, help="none.h5 written by collect_falls.py.")
    parser.add_argument("--out", required=True, help="Output mp4.")
    parser.add_argument("--select", nargs="*", default=None, help="Rows of the file, or one json file with a list.")
    parser.add_argument("--count", type=int, default=GRID * GRID, help="Without --select: falls to show.")
    parser.add_argument("--stride", type=int, default=2, help="Render every n-th recorded step.")
    parser.add_argument("--view", type=float, nargs=3, default=(-0.9, -1.1, 0.7), help="Camera offset [m], heading frame.")
    parser.add_argument("--ground", type=float, nargs=3, default=(0.3, 0.3, 0.3), help="Terrain colour (RGB, 0-1).")
    args, argv = parser.parse_known_args()
    select = args.select[0] if args.select and len(args.select) == 1 and not args.select[0].isdigit() else args.select

    import h5py

    h5 = h5py.File(args.h5, "r")
    assert h5.attrs["complete"], "the collection is still running"
    collected = json.loads(h5.attrs["args"])
    rows = choose(h5, select, args.count)
    assert 0 < len(rows) <= GRID * GRID, f"need 1 to {GRID * GRID} rows, got {len(rows)}"

    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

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

    args_cli = _parse_args(["--task", str(h5.attrs["task"]), "--num_envs", "1", *argv])
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=True)
    args_cli.video = "viz"
    pre_launch_video_config(env_cfg, args_cli)
    with launch_simulation(env_cfg, args_cli):
        env_cfg.video_recorders = []  # frames are captured below
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        # the same map as the collection (collect_falls.py)
        env_cfg.curriculum = None
        if collected.get("tiles_per_level"):
            env_cfg.terrain_world.tiles_per_level = collected["tiles_per_level"]
            env_cfg.scene.terrain.terrain_generator.num_cols = collected["tiles_per_level"]
            env_cfg.scene.terrain.settings["tiles_per_level"] = collected["tiles_per_level"]
        if collected.get("d_range"):
            env_cfg.scene.terrain.terrain_generator.difficulty_range = tuple(collected["d_range"])
            env_cfg.terrain_world.terrains[env_cfg.terrain_world.terrain].difficulty_range = tuple(collected["d_range"])
        for name in ("terrain_traversability", "video_camera"):
            if hasattr(env_cfg.events, name):
                setattr(env_cfg.events, name, None)
        for term in vars(env_cfg.commands).values():  # no command markers over the robot
            if hasattr(term, "debug_vis"):
                term.debug_vis = False
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        try:
            env.reset()
            base = env.unwrapped
            saved, now = h5["terrain_origins"][:], base.scene.terrain.terrain_origins.reshape(-1, 3).cpu().numpy()
            if saved.shape != now.shape or not np.allclose(saved, now, atol=1e-4):
                raise RuntimeError("The regenerated map differs from the collection's: was the task code changed?")
            viz = next(v for v in base.sim.visualizers if v.cfg.backend.visualizer_type in CAPTURE_VISUALIZER_TYPES)
            # a grey ground, so the white A2 stands out: the terrain is every shape without a body
            model = viz.backend.model
            colors = model.shape_color.numpy()
            colors[model.shape_body.numpy() < 0] = args.ground
            model.shape_color.assign(colors)
            viz._viewer.set_model(model)
            render(args, h5, rows, base, viz, (imageio_ffmpeg, Image, ImageDraw, ImageFont))
        finally:
            close_env(env)


def render(args, h5, rows, env, viz, libs) -> None:
    imageio_ffmpeg, Image, ImageDraw, ImageFont = libs
    robot, device = env.scene["robot"], env.device
    fields, dt, pre = list(h5.attrs["fields"]), float(h5.attrs["dt"]), int(h5.attrs["pre_steps"])
    quat = [fields.index(f"quat_w_{a}") for a in "wxyz"]
    joints = [fields.index(f"joint_pos_{j}") for j in h5.attrs["joint_names"]]
    steps = list(range(0, h5["data"].shape[1], args.stride))
    fps = round(1.0 / (dt * args.stride))
    env_ids = torch.tensor([0], device=device)
    zeros_root = torch.zeros(1, 6, device=device)
    zeros_joint = torch.zeros(1, robot.num_joints, device=device)
    try:
        font = ImageFont.load_default(size=15)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    width, height = TILE
    levels, outcome, terrain = h5["level"][:], h5["outcome"][:], str(h5.attrs["terrain"])
    tiles = np.zeros((GRID * GRID, len(steps), height, width, 3), dtype=np.uint8)
    # recorded quantities: world force on each foot (net contact force, world frame), foot offset from the base
    # (world axes), commands (base frame), base velocities
    feet = [str(f) for f in h5.attrs["feet"]]
    force_cols = [[fields.index(f"foot_force_w_{f}_{a}") for a in "xyz"] for f in feet]
    foot_cols = [[list(h5.attrs["extra_fields"]).index(f"foot_pos_rel_{f}_{a}") for a in "xyz"] for f in feet]
    contact_cols = [fields.index(f"contact_{f}") for f in feet]
    cmd_cols = [fields.index(c) for c in ("command_vx", "command_vy", "command_wz")]
    vel_cols, wz_col, tilt_col = [fields.index(f"lin_vel_b_{a}") for a in "xyz"], fields.index("ang_vel_b_z"), fields.index("tilt_deg")
    # body weight [N]: median total vertical foot force while all four feet touch and the base is level. The sign
    # check: it must be positive (the ground pushes the foot up), printed below.
    totals = []
    for row in rows:
        d = h5["data"][row].astype(np.float32)
        ok = (d[:, contact_cols] > 0.5).all(axis=1) & (d[:, tilt_col] < 15.0)
        totals += list(sum(d[ok, c[2]] for c in force_cols))
    weight = float(np.median(totals))
    assert weight > 0.0, f"median total vertical foot force {weight:.1f} N: the force frame is not as assumed"
    print(f"[falls] body weight from the recorded foot forces: {weight:.1f} N ({weight / 9.81:.1f} kg)", flush=True)
    fov = float(viz._viewer.camera.fov)
    ground = env.scene.terrain.terrain_map
    t0 = time.time()
    for slot, row in enumerate(rows):
        fall = outcome[row] == 1
        seq = h5["data"][row][steps].astype(np.float32)
        pos = h5["root_pos_w"][row][steps].astype(np.float32)
        q = seq[:, quat] / np.linalg.norm(seq[:, quat], axis=1, keepdims=True)  # stored as float16
        pose = torch.as_tensor(np.concatenate([pos, q], axis=1), device=device)
        joint_pos = torch.as_tensor(seq[:, joints], device=device)
        # heading frame of the camera: the yaw, frozen at the fall (the fallen body has no meaningful heading)
        w, x, y, z = q.T
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        yaw_raw = yaw.copy()
        extra = h5["extra"][row][steps].astype(np.float32)
        if fall:
            yaw[pre // args.stride :] = yaw[pre // args.stride - 1]
        width_s = 2 * round(0.5 * fps) + 1  # 1 s mean, so the bouncing of the base stays visible
        fwd = smooth(np.stack([np.cos(yaw), np.sin(yaw)], axis=1), width_s)
        fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
        track = smooth(pos, width_s)
        label = f"{terrain} L{levels[row]} #{row}"
        for f in range(len(steps)):
            robot.write_root_pose_to_sim_index(root_pose=pose[f : f + 1], env_ids=env_ids)
            robot.write_root_velocity_to_sim_index(root_velocity=zeros_root, env_ids=env_ids)
            robot.write_joint_position_to_sim_index(position=joint_pos[f : f + 1], env_ids=env_ids)
            robot.write_joint_velocity_to_sim_index(velocity=zeros_joint, env_ids=env_ids)
            env.sim.forward()
            fx, fy = fwd[f]
            eye = track[f] + np.array([args.view[0] * fx - args.view[1] * fy, args.view[0] * fy + args.view[1] * fx, args.view[2]])
            # the camera stays at least 0.5 m above the terrain under the eye and along the line to the robot
            line = eye[None, :2] + np.linspace(0.0, 1.0, 5)[:, None] * (track[f, :2] - eye[:2])
            line_h = ground.height(torch.as_tensor(line, dtype=torch.float32, device=device)).max().item()
            eye[2] = max(eye[2], line_h + 0.5)
            env.sim.set_camera_view(tuple(eye.tolist()), tuple(track[f].tolist()))
            env.sim.render()
            frame = np.ascontiguousarray(np.asarray(viz.render_rgb_array())[..., :3])
            image = Image.fromarray(frame).resize(TILE)
            draw = ImageDraw.Draw(image)
            size = (frame.shape[1], frame.shape[0])
            to_tile = np.array([width / size[0], height / size[1]])

            def line_px(a, b, colour, w=2):
                px = project(np.stack([a, b]), eye, track[f], fov, size)
                if px is not None:
                    arrow(draw, px * to_tile, colour, w)

            # velocity arrows over the base, 1 m per m/s: command (base frame vx, vy turned by the yaw) and actual
            cmd = seq[f, cmd_cols]
            c, s = np.cos(yaw_raw[f]), np.sin(yaw_raw[f])
            v_cmd = np.array([c * cmd[0] - s * cmd[1], s * cmd[0] + c * cmd[1], 0.0])
            v_act = rotate(q[f : f + 1], seq[f : f + 1, vel_cols])[0]
            v_act[2] = 0.0
            line_px(pos[f] + [0, 0, 0.3], pos[f] + [0, 0, 0.3] + v_cmd, (60, 220, 60), 3)
            line_px(pos[f] + [0, 0, 0.4], pos[f] + [0, 0, 0.4] + v_act, (80, 160, 255), 3)
            # one arrow per foot from the foot along the force on it, 0.5 m per body weight, none below 5 N
            for k in range(len(feet)):
                force = seq[f, force_cols[k]]
                dot = project((pos[f] + extra[f, foot_cols[k]])[None], eye, track[f], fov, size)  # foot marker
                if dot is not None:
                    x0, y0 = (dot * to_tile)[0]
                    draw.ellipse((x0 - 2, y0 - 2, x0 + 2, y0 + 2), outline=(255, 255, 255))
                if np.linalg.norm(force) >= 5.0:
                    foot = pos[f] + extra[f, foot_cols[k]]
                    line_px(foot, foot + force / weight * 0.5, (255, 150, 30))
            t = (steps[f] - pre) * dt  # seconds from the fall (controls: from the window's middle, no mark)
            draw.rectangle((0, 0, width, 33), fill=(0, 0, 0))
            when = ("control " if not fall else "") + (f"fall in {-t:.1f}s" if t < 0 else f"{t:.1f}s after fall")
            draw.text((4, 2), f"{label}  {when}", fill=(255, 255, 255), font=font)
            speeds = f"cmd {np.hypot(*cmd[:2]):.2f}  act {np.hypot(*v_act[:2]):.2f} m/s  yaw cmd {cmd[2]:.2f} act {seq[f, wz_col]:.2f} rad/s"
            draw.text((4, 18), speeds, fill=(255, 255, 255), font=font)
            draw.text((4, height - 21), "green cmd, blue act: 1 m per m/s; orange foot force: 0.5 m per weight", fill=(255, 255, 255), font=font)
            if fall and t >= 0.0:
                draw.rectangle((0, 0, width - 1, height - 1), outline=(255, 60, 60), width=4)
                draw.text((width - 50, 38), "FALL", fill=(255, 60, 60), font=font)
            tiles[slot, f] = np.asarray(image)
        print(f"[falls] #{row} L{levels[row]} done, {(time.time() - t0) / (slot + 1):.0f} s per tile", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out = imageio_ffmpeg.write_frames(args.out, (GRID * width, GRID * height), fps=fps, macro_block_size=1)
    out.send(None)
    for f in range(len(steps)):
        mosaic = tiles[:, f].reshape(GRID, GRID, height, width, 3).transpose(0, 2, 1, 3, 4)
        out.send(np.ascontiguousarray(mosaic.reshape(GRID * height, GRID * width, 3)))
    out.close()
    print(f"[falls] {args.out}: {len(rows)} tiles, rows {rows}", flush=True)


if __name__ == "__main__":
    main()
