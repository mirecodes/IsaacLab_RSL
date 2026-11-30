# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sweep the fault signal of a ``fault_signal`` policy: hold ``s`` fixed and measure how conservatively it moves.

For every ``s`` in ``--signals``: reset all robots (training randomization: pushes, friction, the task's command
distribution; particle filter frozen at its start), hold the signal at ``s``, roll out ``--seconds`` and report per
``s``, averaged over robots and steps (robots that fell are counted until their fall)::

    fall      share of robots that fell (tilt > 45 deg with base contact)
    v_ratio   forward speed along the command / commanded forward speed
    v_abs     mean |base velocity| in the horizontal plane [m/s]
    yaw_err   mean |yaw rate - command| [rad/s]
    tilt      rms roll-pitch tilt [deg]
    angvel    rms base roll-pitch angular velocity [rad/s]
    height    mean base height above the mean foot height [m]
    stance    mean number of feet in contact
    liftoff   lift-offs per second per foot
    qvel      rms joint velocity [rad/s]
    act_rate  rms action change per step
    signal    mean signal s
    qacc      rms joint acceleration [rad/s^2]

``--signals real`` on a ``-Real`` task leaves the signal to the real fault; ``--p_fault`` / ``--p_stuck`` set the
fault shares (e.g. ``--p_fault 1 --p_stuck 0``: every robot gets a motor fault, onset 2-8 s). The fault schedule is
reseeded for every signal value, so the rows compare the same faults.

Writes ``<out>/signal_sweep.txt`` and ``.json``::

    euler enqueue <run> -- python scripts/forge/fault_signal/eval_signal.py \\
        --task IsaacContrib-Velocity-FaultSignal-AnymalD --checkpoint <model .pt> --out logs/fault_signal/<name>
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402

import torch  # noqa: E402

COLUMNS = (
    "fall",
    "v_ratio",
    "v_abs",
    "yaw_err",
    "tilt",
    "angvel",
    "height",
    "stance",
    "liftoff",
    "qvel",
    "act_rate",
    "signal",
    "qacc",
)


def _t(x):
    return getattr(x, "torch", x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument(
        "--signals",
        nargs="+",
        default=("0", "0.25", "0.5", "0.75", "1"),
        help="Signal values; 'real' leaves the signal to the task (-Real tasks: driven by the real fault).",
    )
    parser.add_argument("--p_fault", type=float, default=None, help="-Real tasks: motor-fault share of the episodes.")
    parser.add_argument("--p_stuck", type=float, default=None, help="-Real tasks: stuck-foot share of the episodes.")
    parser.add_argument("--seconds", type=float, default=15.0, help="Rollout per signal value [s].")
    parser.add_argument("--feet", default=".*(foot|FOOT)", help="Foot body regex of the contact sensor.")
    parser.add_argument("--base", default="base", help="Base body name of the contact sensor.")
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
        args_cli.num_envs = 512
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)
    with launch_simulation(env_cfg, args_cli):
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        env_cfg.events.video_camera = None
        for event, attr, p in (("motor_fault", "p_fault", args.p_fault), ("foot_stuck", "p_stuck", args.p_stuck)):
            if p is not None:
                setattr(getattr(env_cfg.events, event).params["cfg"], attr, p)
        # terminations stay on; a robot is counted until it falls (time-out is longer than the rollout)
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
    base_id = sensor.find_bodies(args.base)[0]
    signal_cfg = base.event_manager.get_term_cfg("fault_signal")
    cos_tilt = math.cos(math.radians(45.0))
    steps = round(args.seconds / dt)
    rows = {}
    os.makedirs(args.out, exist_ok=True)
    signal = signal_cfg.func
    injectors = [
        base.event_manager.get_term_cfg(name).func
        for names in base.event_manager.active_terms.values()
        for name in names
        if name in ("motor_fault", "foot_stuck")
    ]
    for s in args.signals:
        signal_cfg.params["fixed"] = None if s == "real" else float(s)
        # the same fault schedule for every signal value
        for injector in injectors:
            injector.generator.manual_seed(base.cfg.seed or 0)
        obs, _ = env.reset()
        obs = env.get_observations()
        alive = torch.ones(n, dtype=torch.bool, device=device)
        fell = torch.zeros(n, dtype=torch.bool, device=device)
        acc = {k: torch.zeros(n, device=device) for k in COLUMNS if k != "fall"}
        count = torch.zeros(n, device=device)
        prev_contact = None
        prev_action = None
        with torch.inference_mode():
            for _ in range(steps):
                action = policy(obs)
                obs, _, dones, _ = env.step(action)
                d = robot.data
                cmd = base.command_manager.get_command("base_velocity")
                lin = _t(d.root_lin_vel_b)
                ang = _t(d.root_ang_vel_b)
                grav = _t(d.projected_gravity_b)
                forces = _t(sensor.data.net_forces_w)
                contact = forces[:, feet].norm(dim=-1) > args.contact_force
                base_touch = _t(sensor.data.net_forces_w_history)[:, :, base_id].norm(dim=-1).amax(dim=1).amax(dim=1)
                fall = (-grav[:, 2] < cos_tilt) & (base_touch > 1.0)
                fell |= alive & (fall | dones.bool())
                alive &= ~fell
                w = alive.float()
                speed_cmd = cmd[:, :2].norm(dim=1).clamp(min=1e-3)
                along = (lin[:, :2] * cmd[:, :2]).sum(dim=1) / speed_cmd
                foot_z = _t(d.body_pos_w)[:, feet_robot, 2].mean(dim=1)
                q = {
                    "v_ratio": along / speed_cmd,
                    "v_abs": lin[:, :2].norm(dim=1),
                    "yaw_err": (ang[:, 2] - cmd[:, 2]).abs(),
                    "tilt": torch.rad2deg(torch.acos((-grav[:, 2]).clamp(-1.0, 1.0))) ** 2,
                    "angvel": (ang[:, :2] ** 2).sum(dim=1),
                    "height": _t(d.root_pos_w)[:, 2] - foot_z,
                    "stance": contact.float().sum(dim=1),
                    "liftoff": torch.zeros(n, device=device)
                    if prev_contact is None
                    else (prev_contact & ~contact).float().mean(dim=1) / dt,
                    "qvel": (_t(d.joint_vel) ** 2).mean(dim=1),
                    "act_rate": torch.zeros(n, device=device)
                    if prev_action is None
                    else ((action - prev_action) ** 2).mean(dim=1),
                    "signal": signal.value,
                    "qacc": (_t(d.joint_acc) ** 2).mean(dim=1),
                }
                for k, v in q.items():
                    acc[k] += w * v
                count += w
                prev_contact, prev_action = contact, action.clone()
        total = count.sum().clamp(min=1.0)
        row = {k: float(acc[k].sum() / total) for k in acc}
        for k in ("tilt", "angvel", "qvel", "act_rate", "qacc"):
            row[k] = math.sqrt(row[k])
        row["fall"] = float(fell.float().mean())
        rows[s] = row
        print(f"s {s}: " + ", ".join(f"{k} {row[k]:.3f}" for k in COLUMNS), flush=True)
    lines = [
        f"policy {resume_path}, {n} robots, {args.seconds:g} s per signal value",
        "s      " + " ".join(f"{k:>8s}" for k in COLUMNS),
    ]
    lines += [f"{s:6s} " + " ".join(f"{r[k]:8.3f}" for k in COLUMNS) for s, r in rows.items()]
    with open(os.path.join(args.out, "signal_sweep.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.out, "signal_sweep.json"), "w") as f:
        json.dump({"policy": resume_path, "rows": rows}, f, indent=1)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
