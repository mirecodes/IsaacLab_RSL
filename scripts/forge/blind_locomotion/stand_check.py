# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Does a velocity policy stay upright when a small or zero command is held for a long time?

Per ``--vx`` command: every robot is reset onto the easiest tile, walks at ``--walk_vx`` for ``--walk_s``, then the
command is held at ``--vx`` for ``--seconds`` (no pushes, no command resampling, no time-out; training holds a zero
command for 10 s at most). A robot counts until its first termination (base contact = fall). Prints, per command, the
share of robots fallen by 10 / 20 / 30 / 60 s, and per time window the forward tilt (nose down positive), base height,
forward speed and lift-offs per foot of the robots still up; writes the per-second series to ``stand_check.npz``::

    euler enqueue stand_check -- python scripts/forge/blind_locomotion/stand_check.py \\
        --task IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Fast-Blind-Hip \\
        --checkpoint logs/rsl_rl/a2_blind/<run dir>/model_<N>.pt --out logs/stand_check/<name> --headless
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

FEET = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
WINDOWS = ((0, 2), (2, 5), (5, 10), (10, 20), (20, 30), (30, 60))
"""[s] after the command switch; 10 s is the longest a training robot holds one command."""


def _t(x):
    """Torch view of a sensor or asset data buffer (some expose ``.torch``)."""
    return getattr(x, "torch", x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--feet", nargs=4, default=FEET, help="Foot bodies in the order FL FR RL RR.")
    parser.add_argument("--vx", type=float, nargs="+", default=(0.0, 0.1, 0.2, 0.3), help="Held commands [m/s].")
    parser.add_argument("--seconds", type=float, default=60.0, help="Hold per command [s].")
    parser.add_argument("--walk_vx", type=float, default=1.0, help="Forward command before the hold [m/s].")
    parser.add_argument("--walk_s", type=float, default=3.0, help="Walking time before the hold [s]; 0: from rest.")
    parser.add_argument("--contact_force", type=float, default=5.0, help="Foot contact threshold [N].")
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
    if args_cli.num_envs is None:
        args_cli.num_envs = 256
    # play mode: no pushes
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=True)
    with launch_simulation(env_cfg, args_cli):
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        # this script owns the command (as play_keyboard.py): nothing resamples it, no heading or standing envs
        cmd_cfg = env_cfg.commands.base_velocity
        cmd_cfg.ranges.lin_vel_x = cmd_cfg.ranges.lin_vel_y = cmd_cfg.ranges.ang_vel_z = (0.0, 0.0)
        cmd_cfg.ranges.heading = None
        cmd_cfg.heading_command = False
        cmd_cfg.rel_standing_envs = 0.0
        cmd_cfg.resampling_time_range = (1e6, 1e6)
        env_cfg.episode_length_s = 3600.0
        # every reset on the easiest tile of a random type
        terrain_curriculum = getattr(env_cfg.curriculum, "terrain_particle_filter", None)
        if terrain_curriculum is not None:
            terrain_curriculum.params["warmup_iterations"] = 10**9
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
            body_feet = robot.find_bodies(args.feet, preserve_order=True)[0]
            command = base.command_manager.get_term("base_velocity").vel_command_b
            dt = base.step_dt
            n_walk, n_hold, per_s = round(args.walk_s / dt), round(args.seconds / dt), round(1.0 / dt)
            n_s = n_hold // per_s

            lines = [
                f"policy {resume_path}",
                f"{base.num_envs} envs; walk {args.walk_vx} m/s for {args.walk_s} s, then hold for {args.seconds} s;"
                f" dt {dt} s; no pushes; a robot counts until its first fall",
            ]
            series = {}
            for vx in args.vx:
                obs, _ = env.reset()
                up = torch.ones(base.num_envs, dtype=torch.bool, device=base.device)  # no termination yet
                fall_t = torch.full((base.num_envs,), float("inf"), device=base.device)  # [s] after the switch
                prev = torch.ones(base.num_envs, 4, dtype=torch.bool, device=base.device)
                # per second of the hold, over the robots still up: sums of tilt [deg], height [m], speed [m/s],
                # lift-offs per foot, and robot-steps
                acc = torch.zeros(n_s, 8, device=base.device)
                with torch.inference_mode():
                    for step in range(n_walk + n_hold):
                        hold = step - n_walk
                        command[:] = torch.tensor((args.walk_vx if hold < 0 else vx, 0.0, 0.0), device=base.device)
                        obs, _, dones, _ = env.step(policy(obs))
                        policy.reset(dones)
                        fell = up & dones.bool()
                        fall_t[fell] = hold * dt
                        up &= ~dones.bool()
                        contact = _t(sensor.data.net_forces_w)[:, feet, 2] > args.contact_force
                        lift = prev & ~contact
                        prev = contact
                        if hold == 0:
                            # ground under the front feet minus under the hind feet [m] (foot heights, world frame)
                            z = _t(robot.data.body_pos_w)[:, body_feet, 2]
                            front_drop = (z[:, :2].mean(1) - z[:, 2:].mean(1)).cpu()
                        if hold < 0 or hold >= n_s * per_s:
                            continue
                        # gravity in the base frame: x > 0 when the nose points down
                        g = _t(robot.data.projected_gravity_b)
                        tilt = torch.rad2deg(torch.atan2(g[:, 0], -g[:, 2]))
                        height = _t(robot.data.root_pos_w)[:, 2] - base.scene.env_origins[:, 2]
                        speed = _t(robot.data.root_lin_vel_b)[:, 0]
                        row = torch.stack((tilt, height, speed), dim=1)
                        acc[hold // per_s, :3] += row[up].sum(0)
                        acc[hold // per_s, 3:7] += lift[up].float().sum(0)
                        acc[hold // per_s, 7] += up.sum()
                fall_t = fall_t.cpu()
                # a robot that fell while still walking (before the switch) is left out of the shares
                counted = fall_t >= 0
                lines.append(f"\ncmd vx {vx:.2f}: {int(counted.sum())} robots up at the switch")
                lines.append(
                    "  fallen by "
                    + ", ".join(f"{t} s: {float((fall_t[counted] < t).float().mean()):.3f}" for t in (10, 20, 30, 60))
                )
                # the terrain survey (2026-12-15): A2 falls over its front feet where the ground ahead is lower
                for name, sel in (
                    ("front feet lower by > 3 cm", front_drop < -0.03),
                    ("level within 3 cm", front_drop.abs() <= 0.03),
                    ("front feet higher by > 3 cm", front_drop > 0.03),
                ):
                    sel = sel & counted
                    share = float((fall_t[sel] < args.seconds).float().mean()) if sel.any() else float("nan")
                    lines.append(f"  at the switch, {name}: {int(sel.sum())} robots, fallen by the end {share:.3f}")
                lines.append("  window [s] | robots up | tilt [deg] | height [m] | vx [m/s] | lift-offs/s FL FR RL RR")
                for lo, hi in WINDOWS:
                    w = acc[lo : min(hi, n_s)].sum(0)
                    if hi > n_s + (hi - lo) or w[7] == 0:
                        continue
                    lines.append(
                        f"  {lo:3d}-{hi:<3d}    | {w[7] / ((min(hi, n_s) - lo) * per_s):9.1f} | {w[0] / w[7]:+10.2f} |"
                        f" {w[1] / w[7]:10.3f} | {w[2] / w[7]:+8.3f} | "
                        + " ".join(f"{v:.2f}" for v in (w[3:7] / (w[7] * dt)).tolist())
                    )
                series[f"vx{vx:.2f}_per_second"] = acc.cpu().numpy()
                series[f"vx{vx:.2f}_fall_t"] = fall_t.numpy()
                series[f"vx{vx:.2f}_front_drop"] = front_drop.numpy()

            text = "\n".join(lines)
            print(text, flush=True)
            os.makedirs(args.out, exist_ok=True)
            with open(os.path.join(args.out, "stand_check.txt"), "w") as f:
                f.write(text + "\n")
            # per-second columns: tilt, height, vx sums, lift-offs FL FR RL RR, robot-steps (divide by the last)
            np.savez(os.path.join(args.out, "stand_check.npz"), **series)
        finally:
            close_env(env)


if __name__ == "__main__":
    main()
