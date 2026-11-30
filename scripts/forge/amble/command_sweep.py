# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""How an amble (CPG) policy responds to its velocity command: one rollout, one fixed command per group of robots.

Commands (training range +-1 m/s, +-1 rad/s; 1.25 and 1.5 m/s are beyond it): forward ``vx`` alone, lateral ``vy``
alone, yaw rate ``wz`` alone. Easiest terrain, no pushes, no external wrench, no command resampling. Per command,
averaged over robots and the steps after ``--settle`` seconds (robots counted until their first reset)::

    vx, vy, wz   measured base velocity (base frame) [m/s, m/s, rad/s]
    fall         share of robots reset before the end (not by time-out)
    f_cpg        CPG frequency, base + the policy's shared phase offset [Hz] (f_0 1.34)
    f_step       lift-offs per second per foot [Hz]
    duty         share of steps a foot is in contact
    match        share of steps where contact equals the CPG's stance
    stance       mean number of feet in contact
    height       base height above the mean foot height [m]
    res          rms residual joint action (actions 1-12)

Writes ``<out>/command_sweep.txt`` and ``.json``::

    python scripts/forge/amble/command_sweep.py --task IsaacContrib-Velocity-A2Amble --checkpoint <model .pt> \\
        --out logs/amble/command_sweep
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402

import torch  # noqa: E402

FORWARD = (-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
SIDE = (-1.0, -0.5, 0.5, 1.0)
COMMANDS = [(v, 0.0, 0.0) for v in FORWARD] + [(0.0, v, 0.0) for v in SIDE] + [(0.0, 0.0, v) for v in SIDE]
COLUMNS = ("vx", "vy", "wz", "fall", "f_cpg", "f_step", "duty", "match", "stance", "height", "res")


def _t(x):
    return getattr(x, "torch", x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--per_command", type=int, default=32, help="Robots per command.")
    parser.add_argument("--seconds", type=float, default=20.0, help="Rollout length [s].")
    parser.add_argument("--settle", type=float, default=3.0, help="Seconds left out at the start.")
    parser.add_argument("--contact_force", type=float, default=5.0, help="Foot contact threshold [N].")
    parser.add_argument("--feet", default=".*_foot", help="Foot body regex.")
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
    args_cli.num_envs = args.per_command * len(COMMANDS)
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)
    with launch_simulation(env_cfg, args_cli):
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        # easiest terrain, no disturbances, the command set here and never resampled
        env_cfg.scene.terrain.max_init_terrain_level = 0
        env_cfg.curriculum.terrain_levels = None
        env_cfg.events.push_robot = None
        # zeroed, not removed: the curriculum factor scales this term's ranges
        wrench = env_cfg.events.base_external_force_torque.params
        wrench["force_range"], wrench["torque_range"] = (0.0, 0.0), (0.0, 0.0)
        command = env_cfg.commands.base_velocity
        command.heading_command = False
        command.rel_standing_envs = 0.0
        command.resampling_time_range = (1.0e6, 1.0e6)
        env_cfg.episode_length_s = args.seconds + 5.0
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
            sweep(args, env, policy, resume_path)
        finally:
            close_env(env)


def sweep(args, env, policy, resume_path) -> None:
    base = env.unwrapped
    robot = base.scene["robot"]
    sensor = base.scene.sensors["contact_forces"]
    n, dt, device = base.num_envs, base.step_dt, base.device
    feet = sensor.find_bodies(args.feet)[0]
    feet_robot = robot.find_bodies(args.feet)[0]
    term = base.action_manager.get_term("joint_pos")
    swing_end = 2.0 * math.pi * (1.0 - getattr(term.cfg, "duty_factor", 0.5))
    # interleaved: consecutive envs share terrain tiles, so a block per command would also be a terrain per command
    group = torch.arange(n, device=device) % len(COMMANDS)
    cmd = torch.tensor(COMMANDS, device=device)[group]
    vel_cmd = base.command_manager.get_term("base_velocity").vel_command_b

    env.reset()
    vel_cmd[:] = cmd
    obs = env.get_observations()
    alive = torch.ones(n, dtype=torch.bool, device=device)
    fell = torch.zeros(n, dtype=torch.bool, device=device)
    acc = {k: torch.zeros(n, device=device) for k in COLUMNS if k != "fall"}
    count = torch.zeros(n, device=device)
    prev_contact = None
    settle = round(args.settle / dt)
    with torch.inference_mode():
        for step in range(round(args.seconds / dt)):
            vel_cmd[:] = cmd
            action = policy(obs)
            obs, _, dones, extras = env.step(action)
            time_outs = extras.get("time_outs", torch.zeros_like(dones)).bool()
            fell |= alive & dones.bool() & ~time_outs
            alive &= ~dones.bool()
            d = robot.data
            contact = _t(sensor.data.net_forces_w)[:, feet].norm(dim=-1) > args.contact_force
            if step >= settle and prev_contact is not None:
                w = alive.float()
                lin, ang = _t(d.root_lin_vel_b), _t(d.root_ang_vel_b)
                foot_z = _t(d.body_pos_w)[:, feet_robot, 2].mean(dim=1)
                q = {
                    "vx": lin[:, 0],
                    "vy": lin[:, 1],
                    "wz": ang[:, 2],
                    "f_cpg": (term._base_delta_phase + term.delta_phase[:, 0]) / (2.0 * math.pi * dt),
                    "f_step": (prev_contact & ~contact).float().mean(dim=1) / dt,
                    "duty": contact.float().mean(dim=1),
                    "match": (contact == (term.phase > swing_end)).float().mean(dim=1),
                    "stance": contact.float().sum(dim=1),
                    "height": _t(d.root_pos_w)[:, 2] - foot_z,
                    "res": (action[:, 1:] ** 2).mean(dim=1),
                }
                for k, v in q.items():
                    acc[k] += w * v
                count += w
            prev_contact = contact

    rows = []
    for g, c in enumerate(COMMANDS):
        m = group == g
        total = count[m].sum().clamp(min=1.0)
        row = {k: float(acc[k][m].sum() / total) for k in acc}
        row["res"] = math.sqrt(row["res"])
        row["fall"] = float(fell[m].float().mean())
        rows.append({"cmd": c, **row})
    lines = [
        f"policy {resume_path}, {args.per_command} robots per command, {args.seconds:g} s, first {args.settle:g} s out",
        "cmd vx   vy    wz  | " + " ".join(f"{k:>7s}" for k in COLUMNS),
    ]
    lines += [
        f"{r['cmd'][0]:5.2f} {r['cmd'][1]:5.2f} {r['cmd'][2]:5.2f} | " + " ".join(f"{r[k]:7.3f}" for k in COLUMNS)
        for r in rows
    ]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "command_sweep.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.out, "command_sweep.json"), "w") as f:
        json.dump({"policy": resume_path, "rows": rows}, f, indent=1)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
