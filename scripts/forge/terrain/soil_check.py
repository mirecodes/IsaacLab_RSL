# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Does a walking policy stand and walk on the granular soil of a soil terrain (``sand_dunes``, 3D-RFT)?

Two phases, every robot from rest on its tile's platform: stand at a zero command for ``--stand_s``, then walk
forward at ``--vx`` for ``--walk_s`` (no command resampling, no time-out). Per difficulty row (soil from firm to loose
sand), prints the feet's sinkage, the creep of a standing robot (how fast its feet keep sinking or sliding in the
second half of the stand: zero on a soil with a working static branch), base height, forward speed, the share of
robots fallen, and non-finite states::

    euler enqueue soil_check -- python scripts/forge/terrain/soil_check.py \\
        --task IsaacContrib-Terrain-SandDunes-A2Blind \\
        --checkpoint logs/rsl_rl/a2_blind/<run dir>/model_<N>.pt --out logs/soil_check/<name> --headless
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import os  # noqa: E402

import torch  # noqa: E402

FEET = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]


def _t(x):
    """Torch view of an asset data buffer (some expose ``.torch``)."""
    return getattr(x, "torch", x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--stand_s", type=float, default=10.0, help="Standing time at a zero command [s].")
    parser.add_argument("--walk_s", type=float, default=20.0, help="Walking time after the stand [s].")
    parser.add_argument("--vx", type=float, default=0.5, help="Forward command of the walk [m/s].")
    args, argv = parser.parse_known_args()

    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.app import launch_simulation
    from isaaclab.utils import to_dict

    from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
    from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args, _resolve_checkpoint
    from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from isaaclab_tasks.utils import resolve_task_config

    args_cli = _parse_args(argv)
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=True)
    with launch_simulation(env_cfg, args_cli):
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        # this script owns the command (as stand_check.py)
        cmd_cfg = env_cfg.commands.base_velocity
        cmd_cfg.ranges.lin_vel_x = cmd_cfg.ranges.lin_vel_y = cmd_cfg.ranges.ang_vel_z = (0.0, 0.0)
        cmd_cfg.ranges.heading = None
        cmd_cfg.heading_command = False
        cmd_cfg.rel_standing_envs = 0.0
        cmd_cfg.resampling_time_range = (1e6, 1e6)
        env_cfg.episode_length_s = 3600.0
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
            feet = robot.find_bodies(FEET, preserve_order=True)[0]
            # the soil force and depth sit on the calves, whose colliders include the foot spheres (``SoilCfg``)
            calves = robot.find_bodies([f.replace("_foot", "_calf") for f in FEET], preserve_order=True)[0]
            row = base.scene.terrain.terrain_levels.clone()
            rows = int(row.max()) + 1
            difficulty = base.scene.terrain.terrain_map.difficulty[:, 0].tolist()
            xi_lo, xi_hi = base.cfg.terrain_world.soil.xi
            command = base.command_manager.get_term("base_velocity").vel_command_b
            dt = base.step_dt
            n_stand, n_walk = round(args.stand_s / dt), round(args.walk_s / dt)
            n, dev = base.num_envs, base.device

            obs, _ = env.reset()
            up = torch.ones(n, dtype=torch.bool, device=dev)
            fell_stand = torch.zeros(n, dtype=torch.bool, device=dev)
            nonfinite = torch.zeros(n, dtype=torch.bool, device=dev)
            # per robot: stand-end sinkage [m], walk sums of sinkage, height, speed and steps up
            acc = {k: torch.zeros(n, device=dev) for k in ("walk_depth", "walk_height", "walk_vx", "walk_steps")}
            with torch.inference_mode():
                for step in range(n_stand + n_walk):
                    walking = step >= n_stand
                    command[:] = torch.tensor((args.vx if walking else 0.0, 0.0, 0.0), device=dev)
                    obs, _, dones, _ = env.step(policy(obs))
                    policy.reset(dones)
                    pos = _t(robot.data.body_link_pos_w)[:, feet]
                    nonfinite |= ~torch.isfinite(pos).all(dim=(1, 2))
                    if not walking:
                        fell_stand |= up & dones.bool()
                    up &= ~dones.bool()
                    depth = robot.current_depth[:, calves].mean(1)
                    if step == n_stand // 2:
                        # second half of the stand: creep of the feet, vertical (sinking) and horizontal (sliding)
                        depth_mid, xy_mid = depth.clone(), pos[..., :2].clone()
                    if step == n_stand - 1:
                        half = (n_stand - 1 - n_stand // 2) * dt
                        sink_rate = (depth - depth_mid) / half
                        slide_rate = (pos[..., :2] - xy_mid).norm(dim=-1).mean(1) / half
                        depth_stand = depth.clone()
                        height_stand = _t(robot.data.root_pos_w)[:, 2] - base.scene.env_origins[:, 2]
                    if walking:
                        acc["walk_depth"] += torch.where(up, depth, 0.0)
                        acc["walk_height"] += torch.where(
                            up, _t(robot.data.root_pos_w)[:, 2] - base.scene.env_origins[:, 2], 0.0
                        )
                        acc["walk_vx"] += torch.where(up, _t(robot.data.root_lin_vel_b)[:, 0], 0.0)
                        acc["walk_steps"] += up.float()

            lines = [
                f"policy {resume_path}",
                f"task {args_cli.task}; {n} robots; stand {args.stand_s} s at 0, then walk {args.walk_s} s at"
                f" {args.vx} m/s; dt {dt} s; a robot counts until its first fall",
                "row | xi [Pa/m] | robots | stand: fallen | sinkage [mm] | sink [mm/s] | slide [mm/s] | height [m]"
                " | walk: fallen | sinkage [mm] | height [m] | vx [m/s] | non-finite",
            ]
            for r in range(rows):
                sel = row == r
                ok = sel & ~fell_stand
                d = difficulty[r] if r < len(difficulty) else float("nan")
                steps = acc["walk_steps"][sel].sum().clamp(min=1)

                def mean(x, m=ok):
                    return float(x[m].mean()) if m.any() else float("nan")

                lines.append(
                    f"{r:3d} | {xi_lo * (xi_hi / xi_lo) ** d:9.3g} | {int(sel.sum()):6d} |"
                    f" {float(fell_stand[sel].float().mean()):13.3f} | {1e3 * mean(depth_stand):12.1f} |"
                    f" {1e3 * mean(sink_rate):11.2f} | {1e3 * mean(slide_rate):12.2f} | {mean(height_stand):10.3f} |"
                    f" {float((~up[ok]).float().mean()) if ok.any() else float('nan'):13.3f} |"
                    f" {1e3 * float(acc['walk_depth'][sel].sum() / steps):12.1f} |"
                    f" {float(acc['walk_height'][sel].sum() / steps):10.3f} |"
                    f" {float(acc['walk_vx'][sel].sum() / steps):8.3f} | {int(nonfinite[sel].sum()):10d}"
                )
            text = "\n".join(lines)
            print(text, flush=True)
            os.makedirs(args.out, exist_ok=True)
            with open(os.path.join(args.out, "soil_check.txt"), "w") as f:
                f.write(text + "\n")
        finally:
            close_env(env)


if __name__ == "__main__":
    main()
