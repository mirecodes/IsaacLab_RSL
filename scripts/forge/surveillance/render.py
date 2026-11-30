# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Render events saved by ``collect.py`` as videos that follow the robot over the terrain.

The motion is replayed kinematically: every frame writes the logged base pose and joint positions and renders
without stepping physics. The terrain is regenerated from the task and seed in ``meta.json`` and checked
against the saved ``terrain.npz``. Videos land in ``<collection>/videos/<event>.mp4`` (with ``--triggers``: the
event-trigger windows, ``<collection>/triggers/videos/``)::

    euler enqueue fault_render -- python scripts/forge/surveillance/render.py \\
        /workspace/isaaclab/logs/surveillance/<experiment>/<collection> --events 0 3 17
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from collect import configure_terrain, terrain_mesh  # noqa: E402
from moviepy.video.io.ImageSequenceClip import ImageSequenceClip  # noqa: E402

from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab.envs.utils.video_recorder_cfg import CAPTURE_VISUALIZER_TYPES  # noqa: E402

from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args  # noqa: E402
from isaaclab_rl.entrypoints.common import (  # noqa: E402
    apply_env_overrides,
    close_env,
    create_isaaclab_env,
    pre_launch_video_config,
)

from isaaclab_tasks.utils import resolve_task_config  # noqa: E402


def stream_segment(collection: str, meta: dict, spec: str) -> dict:
    """Base pose and joint positions of one robot, frames [START, END) of the stream chunks (``NAME:ROBOT:START:END``).

    The chunks hold ``num_frames`` frames each (``collect.py --stream_s``), so a segment may span two of them.
    """
    _, robot, start, end = spec.split(":")
    robot, start, end = int(robot), int(start), int(end)
    n = meta["num_frames"]
    parts = {"root_pos_w": [], "root_quat_w": [], "joint_pos": []}
    for chunk in range(start // n, (end - 1) // n + 1):
        z = np.load(os.path.join(collection, "stream", f"{chunk:05d}.npz"))
        a, b = max(start - chunk * n, 0), min(end - chunk * n, n)
        for k in parts:
            parts[k].append(z[k][robot, a:b].astype(np.float32))
    data = {k: np.concatenate(v) for k, v in parts.items()}
    # stored quaternions are float16: renormalize
    data["root_quat_w"] /= np.linalg.norm(data["root_quat_w"], axis=-1, keepdims=True)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Render events saved by collect.py.")
    parser.add_argument("collection", help="Collection directory written by collect.py.")
    parser.add_argument("--events", type=int, nargs="*", default=None, help="Event ids (default: all).")
    parser.add_argument("--count", type=int, default=None, help="Without --events: the first N full-window events.")
    parser.add_argument(
        "--pick", type=int, default=None, help="Without --events: N full-window failures evenly spread over sim time."
    )
    parser.add_argument("--eye", type=float, nargs=3, default=(-1.0, -1.0, 0.6), help="Camera offset [m].")
    parser.add_argument("--triggers", action="store_true", help="The event-trigger windows (triggers/) instead.")
    parser.add_argument(
        "--segments",
        nargs="*",
        default=None,
        help="Stream collections (collect.py --stream_s): NAME:ROBOT:START:END frame ranges of stream/, written to"
        " <collection>/stream_videos/NAME.mp4.",
    )
    render_args, argv = parser.parse_known_args(sys.argv[1:])
    collection = os.path.abspath(render_args.collection)
    with open(os.path.join(collection, "meta.json")) as f:
        meta = json.load(f)
    # events, index.csv and videos of the failures, or of the trigger windows
    root = os.path.join(collection, "triggers") if render_args.triggers else collection
    events = render_args.events
    if render_args.segments is not None:
        events = render_args.segments
    elif events is None:
        with open(os.path.join(root, "index.csv")) as f:
            rows = list(csv.DictReader(f))
        full = [r for r in rows if int(r["num_frames"]) == meta["num_frames"]]
        if render_args.pick is not None:
            if not render_args.triggers:
                full = [r for r in full if r["terminal"] == "True"]
            times = np.array([float(r["sim_time_s"]) for r in full])
            targets = np.linspace(times.min(), times.max(), render_args.pick) if len(full) else []
            rows = [full[i] for i in sorted({int(np.abs(times - t).argmin()) for t in targets})]
        elif render_args.count is not None:
            rows = full[: render_args.count]
        events = [int(r["event"]) for r in rows]

    args_cli = _parse_args(["--task", meta["task"], "--num_envs", "1", "--seed", str(meta["seed"]), *argv])
    # a capture-capable visualizer (headless Newton GL unless --viz picks one)
    args_cli.video = args_cli.video or "viz"
    env_cfg, _ = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)
    pre_launch_video_config(env_cfg, args_cli)
    with launch_simulation(env_cfg, args_cli):
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = meta["seed"]
        configure_terrain(env_cfg, meta["seed"], meta["args"].get("sub_terrains"))
        # no command markers over the robot
        for term in vars(env_cfg.commands).values():
            if hasattr(term, "debug_vis"):
                term.debug_vis = False
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False).unwrapped
        try:
            saved = np.load(os.path.join(collection, "terrain.npz"))
            mesh = terrain_mesh()
            same = mesh is not None and mesh[0].shape == saved["vertices"].shape
            if "vertices" in saved and not (same and np.allclose(mesh[0], saved["vertices"], atol=1e-4)):
                raise RuntimeError("Regenerated terrain differs from terrain.npz: was the task code changed?")

            viz = next(v for v in env.sim.visualizers if v.cfg.backend.visualizer_type in CAPTURE_VISUALIZER_TYPES)
            robot = env.scene["robot"]
            # gravel_field: the robot's stones, replayed from their logged poses (collections since 2026-10-31)
            rocks = env.scene.rigid_object_collections.get("rocks")
            env_ids = torch.tensor([0], device=env.device)
            zeros_root = torch.zeros(1, 6, device=env.device)
            zeros_joint = torch.zeros(1, robot.num_joints, device=env.device)
            eye = np.array(render_args.eye)
            out_dir = os.path.join(root, "stream_videos" if render_args.segments is not None else "videos")
            os.makedirs(out_dir, exist_ok=True)
            for event in events:
                data = stream_segment(root, meta, event) if render_args.segments is not None else \
                    np.load(os.path.join(root, "events", f"{event:06d}.npz"))  # fmt: skip
                pose = torch.as_tensor(np.concatenate([data["root_pos_w"], data["root_quat_w"]], -1), device=env.device)
                joint_pos = torch.as_tensor(data["joint_pos"], device=env.device)
                rock_pose = None
                if rocks is not None and "rock_pose_w" in data:
                    rock_pose = torch.as_tensor(data["rock_pose_w"], device=env.device)  # [T, K, 7]
                    rock_ids, rock_vel = list(range(rock_pose.shape[1])), torch.zeros(1, rock_pose.shape[1], 6,
                                                                                      device=env.device)  # fmt: skip
                frames = []
                for t in range(len(pose)):
                    if rock_pose is not None:
                        rocks.write_body_link_pose_to_sim_index(body_poses=rock_pose[t : t + 1], body_ids=rock_ids,
                                                                env_ids=env_ids)  # fmt: skip
                        rocks.write_body_com_velocity_to_sim_index(body_velocities=rock_vel, body_ids=rock_ids,
                                                                   env_ids=env_ids)  # fmt: skip
                    robot.write_root_pose_to_sim_index(root_pose=pose[t : t + 1], env_ids=env_ids)
                    robot.write_root_velocity_to_sim_index(root_velocity=zeros_root, env_ids=env_ids)
                    robot.write_joint_position_to_sim_index(position=joint_pos[t : t + 1], env_ids=env_ids)
                    robot.write_joint_velocity_to_sim_index(velocity=zeros_joint, env_ids=env_ids)
                    env.sim.forward()
                    base = data["root_pos_w"][t]
                    env.sim.set_camera_view(tuple(base + eye), tuple(base))
                    env.sim.render()
                    frames.append(viz.render_rgb_array())
                    if args_cli.real_time:
                        time.sleep(meta["step_dt"])
                name = event.split(":")[0] if isinstance(event, str) else f"{event:06d}"
                path = os.path.join(out_dir, f"{name}.mp4")
                ImageSequenceClip(frames, fps=round(1.0 / meta["step_dt"])).write_videofile(path, logger=None)
                print(f"[fault] {path}: {len(frames)} frames", flush=True)
        finally:
            close_env(env)


if __name__ == "__main__":
    main()
