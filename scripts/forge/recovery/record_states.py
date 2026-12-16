# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Record mid-walk states of a base walking policy: the start-state bank of the ``recovery`` task.

Runs ``--task`` (the base task, with its training randomization and commands) with ``--checkpoint``, and every
``--every`` seconds after ``--warmup`` seconds of each episode keeps the state of every robot that walks normally
(tilt below ``--max_tilt_deg``, no base contact, no reset this step). Saves the keys documented in
``forge/velocity/recovery/mdp/start_states.py`` to ``--out``::

    euler enqueue rec_states_a2 -- python scripts/forge/recovery/record_states.py \\
        --task IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Fast-Privileged \\
        --checkpoint <model .pt> --out logs/recovery/start_states/a2.pt
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402

import torch  # noqa: E402


def _t(x):
    return getattr(x, "torch", x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output .pt file.")
    parser.add_argument("--states", type=int, default=20000, help="Number of states to keep.")
    parser.add_argument("--warmup", type=float, default=2.0, help="Seconds into an episode before recording [s].")
    parser.add_argument("--every", type=float, default=0.5, help="Recording period per robot [s].")
    parser.add_argument("--max_tilt_deg", type=float, default=30.0, help="Skip robots tilted more than this.")
    parser.add_argument("--feet", default=".*(foot|FOOT)", help="Foot body regex.")
    parser.add_argument("--base", default="base.*", help="Base body regex of the contact sensor.")
    args, argv = parser.parse_known_args()

    from rsl_rl.runners import OnPolicyRunner

    import isaaclab.utils.math as math_utils
    from isaaclab.app import launch_simulation
    from isaaclab.utils import to_dict

    from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
    from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args, _resolve_checkpoint
    from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from isaaclab_tasks.utils import resolve_task_config

    args_cli = _parse_args(argv)
    if args_cli.num_envs is None:
        args_cli.num_envs = 1024
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)
    with launch_simulation(env_cfg, args_cli):
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        env_cfg.events.video_camera = None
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
            record(args, env, policy, math_utils)
        finally:
            close_env(env)


def record(args, env, policy, math_utils) -> None:
    base = env.unwrapped
    robot = base.scene["robot"]
    sensor = base.scene.sensors["contact_forces"]
    feet = robot.find_bodies(args.feet)[0]
    base_ids = sensor.find_bodies(args.base)[0]
    dt = base.step_dt
    warmup, every = round(args.warmup / dt), max(1, round(args.every / dt))
    cos_tilt = math.cos(math.radians(args.max_tilt_deg))
    keys = ("joint_pos", "joint_vel", "roll", "pitch", "lin_vel_b", "ang_vel_b", "height")
    out = {k: [] for k in keys}
    kept = 0
    obs = env.get_observations()
    with torch.inference_mode():
        while kept < args.states:
            obs, _, dones, _ = env.step(policy(obs))
            step = base.episode_length_buf
            d = robot.data
            grav = _t(d.projected_gravity_b)
            touch = _t(sensor.data.net_forces_w)[:, base_ids].norm(dim=-1).amax(dim=1) > 1.0
            due = (step >= warmup) & ((step - warmup) % every == 0)
            ok = due & ~dones.bool() & ~touch & (-grav[:, 2] > cos_tilt)
            ids = ok.nonzero().squeeze(-1)
            if len(ids) == 0:
                continue
            roll, pitch, _ = math_utils.euler_xyz_from_quat(_t(d.root_quat_w)[ids])
            out["joint_pos"].append(_t(d.joint_pos)[ids].clone())
            out["joint_vel"].append(_t(d.joint_vel)[ids].clone())
            out["roll"].append(roll.clone())
            out["pitch"].append(pitch.clone())
            out["lin_vel_b"].append(_t(d.root_lin_vel_b)[ids].clone())
            out["ang_vel_b"].append(_t(d.root_ang_vel_b)[ids].clone())
            foot_z = _t(d.body_pos_w)[ids][:, feet, 2].amin(dim=1)
            out["height"].append(_t(d.root_pos_w)[ids, 2] - foot_z)
            kept += len(ids)
            print(f"[record] {kept} / {args.states} states", flush=True)
    bank = {k: torch.cat(v)[: args.states].cpu() for k, v in out.items()}
    # euler_xyz_from_quat returns angles in [0, 2 pi); wrap to (-pi, pi]
    for k in ("roll", "pitch"):
        bank[k] = torch.atan2(torch.sin(bank[k]), torch.cos(bank[k]))
    bank["joint_names"] = list(robot.joint_names)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(bank, args.out)
    summary = ", ".join(
        f"{k} mean {bank[k].float().mean():.3f} std {bank[k].float().std():.3f}" for k in ("roll", "pitch", "height")
    )
    print(f"[record] saved {len(bank['height'])} states to {args.out}: {summary}", flush=True)


if __name__ == "__main__":
    main()
