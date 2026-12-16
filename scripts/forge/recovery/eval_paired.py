# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Paired fall share: every policy drives the same robots from the same start state, tile, command and fault onset.

Per difficulty level (every lattice parameter of every terrain type at round(level x (values - 1)), as
``blind_locomotion/eval_level.py``) and scenario (``none``, ``motor``, ``stuck``, ``slip``), each policy in turn:
seed, fault settings, reset, rollout. The start state and tile of every robot must equal the first policy's, or the
script stops. Fixed forward command ``--vx``, no turning, no pushes, no termination; faults on every robot at
``--onset`` s (motor ``--fault_s`` s, stuck until pulled free, slip ``--slip_s`` s). A fall is tilt above 45 deg with
base contact (latched), wherever the robot is: the level is the start tile's, and a robot that walks on meets the
same neighbouring tiles under every policy. Columns::

    fall     share of robots that fell
    ci95     half width of its 95 % binomial interval
    left     share that left the start tile before any fall
    early    share fallen in the first second (should be ~0: else the start states do not fit the tile)
    fault    share that got a fault (scenario rows)
    leg      share whose first faulty leg equals the first policy's (motor, stuck: drawn at reset, should be 1)
    only_ref / only_this   robots where only the first policy / only this one fell (paired counts)

Writes ``<out>/eval_paired.txt``, ``.json`` and ``falls.pt`` (per robot: terrain type, fell per policy)::

    euler enqueue paired_a2 -- python scripts/forge/recovery/eval_paired.py \\
        --task IsaacContrib-Velocity-Recovery-A2-Blind-Retreat --out logs/recovery/paired_a2 \\
        --policies default='logs/rsl_rl/a2_blind/*_a2_blind_hip01_long/model_*.pt' \\
        b1='logs/rsl_rl/recovery_a2_blind_retreat/*_hz_a2_b1/model_*.pt'
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import runpy  # noqa: E402
import types  # noqa: E402

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCENARIOS = {"none": "walk", "motor": "motor", "stuck": "stuck", "slip": "slip"}  # -> render_recovery scenario


def _t(x):
    return getattr(x, "torch", x)


def _latest(pattern: str) -> str:
    """The highest ``model_<N>.pt`` matching a glob."""
    paths = glob.glob(pattern)
    if not paths:
        raise FileNotFoundError(pattern)
    return os.path.abspath(max(paths, key=lambda p: int(re.search(r"model_(\d+)", p).group(1))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--policies", nargs="+", required=True, help="name=checkpoint glob; the first is the reference.")
    parser.add_argument("--levels", type=float, nargs="+", default=(0.0, 0.25, 0.5, 0.75, 1.0))
    parser.add_argument("--scenarios", nargs="+", default=tuple(SCENARIOS), choices=tuple(SCENARIOS))
    parser.add_argument("--vx", type=float, default=0.8, help="Forward command [m/s].")
    parser.add_argument("--seconds", type=float, default=8.0, help="Rollout [s].")
    parser.add_argument("--onset", type=float, default=2.0, help="Fault onset [s].")
    parser.add_argument("--fault_s", type=float, default=3.0, help="Motor fault duration [s].")
    parser.add_argument("--slip_s", type=float, default=4.0, help="Slip duration [s].")
    parser.add_argument("--eval_seed", type=int, default=0, help="Seed of every rollout.")
    args, argv = parser.parse_known_args()

    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.app import launch_simulation
    from isaaclab.utils import to_dict

    from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
    from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args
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
        env_cfg.events.push_robot = None
        env_cfg.episode_length_s = args.seconds + 5.0
        # no termination: a fallen robot stays down (as render_recovery.py --twin)
        for name in list(vars(env_cfg.terminations)):
            if name == "fall":  # kept, a reward reads it, but never true
                env_cfg.terminations.fall.params["tilt_deg"] = 181.0
            elif name != "time_out":
                setattr(env_cfg.terminations, name, None)
        cmd = env_cfg.commands.base_velocity
        cmd.ranges.lin_vel_x, cmd.ranges.lin_vel_y, cmd.ranges.ang_vel_z = (args.vx, args.vx), (0.0, 0.0), (0.0, 0.0)
        cmd.heading_command = False
        cmd.resampling_time_range = (1.0e6, 1.0e6)
        cmd.rel_standing_envs = 0.0
        # frozen filter, tiles set per level below (as eval_level.py)
        pf_params = env_cfg.curriculum.terrain_particle_filter.params
        pf_params["warmup_iterations"] = 0
        pf_params["update_every"] = 10**9
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        try:
            env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            # zero-pads a walking teacher's missing signal inputs; plain load otherwise
            load = runpy.run_path("scripts/forge/train_widen.py")["_load"]
            policies, paths = {}, {}
            for spec in args.policies:
                name, pattern = spec.split("=", 1)
                paths[name] = _latest(pattern)
                runner = OnPolicyRunner(env, to_dict(agent_cfg), log_dir=None, device=agent_cfg.device)
                load(runner, paths[name])
                policies[name] = runner.get_inference_policy(device=env.unwrapped.device)
                print(f"policy {name}: {paths[name]}", flush=True)
            evaluate(args, env, policies, paths)
        finally:
            close_env(env)


def evaluate(args, env, policies, paths) -> None:
    rr = runpy.run_path(os.path.join(HERE, "render_recovery.py"))  # _seed, _configure
    fault_args = types.SimpleNamespace(
        onset=args.onset, fault_s=args.fault_s, slip_s=args.slip_s, mixed_motor=(0, 0), mixed_stuck=0, mixed_slip=(0, 0)
    )
    base = env.unwrapped
    robot = base.scene["robot"]
    sensor = base.scene.sensors["contact_forces"]
    base_id = sensor.find_bodies("base.*")[0]
    signals = base.event_manager.get_term_cfg("recovery_signals").func
    cm = base.curriculum_manager
    pf = cm._term_cfgs[cm.active_terms.index("terrain_particle_filter")].func
    n, dt, device = base.num_envs, base.step_dt, base.device
    cos_tilt = math.cos(math.radians(45.0))
    steps, early_steps = round(args.seconds / dt), round(1.0 / dt)
    names = list(policies)
    rows, falls = [], {}
    os.makedirs(args.out, exist_ok=True)
    for level in args.levels:
        for scenario in args.scenarios:
            ref = None
            for name in names:
                policy = policies[name]
                for t, shape in enumerate(pf.filter.shapes):
                    pf.filter.particles[t][:] = torch.round(level * (shape - 1)).long()
                with torch.inference_mode():
                    rr["_seed"](base, args.eval_seed)
                    rr["_configure"](base, SCENARIOS[scenario], fault_args)
                    env.reset()
                    obs = env.get_observations()
                start = {
                    "pose": _t(robot.data.root_link_pose_w).clone(),
                    "q": _t(robot.data.joint_pos).clone(),
                    "tile": pf.tile_center.clone(),
                    "type": pf.env_type.clone(),
                }
                if ref is None:
                    ref = start
                else:  # the pairing: same robots, same start
                    for key, value in start.items():
                        diff = float((value.float() - ref[key].float()).abs().max())
                        if diff > 1e-4:
                            raise RuntimeError(f"level {level} {scenario} {name}: start {key} differs by {diff}")
                fell = torch.zeros(n, dtype=torch.bool, device=device)
                early = torch.zeros_like(fell)
                left = torch.zeros_like(fell)
                leg = torch.full((n,), -1, dtype=torch.long, device=device)
                with torch.inference_mode():
                    for k in range(steps):
                        obs, _, _, _ = env.step(policy(obs))
                        d = robot.data
                        off = (_t(d.root_pos_w)[:, :2] - pf.tile_center[:, :2]).abs().amax(dim=1)
                        left |= ~fell & (off >= pf.tile_half_size)
                        touch = _t(sensor.data.net_forces_w_history)[:, :, base_id].norm(dim=-1).amax(dim=1).amax(dim=1)
                        now = (-_t(d.projected_gravity_b)[:, 2] < cos_tilt) & (touch > 1.0)
                        fell |= now
                        if k < early_steps:
                            early |= now
                        real = signals.real.any(dim=2)  # (n, legs): any real fault on the leg
                        new = (leg < 0) & real.any(dim=1)
                        leg[new] = real[new].float().argmax(dim=1)
                falls[(level, scenario, name)] = fell.cpu()
                p = float(fell.float().mean())
                row = {
                    "level": level,
                    "scenario": scenario,
                    "policy": name,
                    "fall": p,
                    "ci95": 1.96 * math.sqrt(p * (1.0 - p) / n),
                    "left": float(left.float().mean()),
                    "early": float(early.float().mean()),
                    "fault": float((leg >= 0).float().mean()),
                }
                if name == names[0]:
                    ref["leg"], ref["fell"] = leg, fell
                    falls[(level, scenario, "type")] = ref["type"].cpu()
                    row["leg"], row["only_ref"], row["only_this"] = 1.0, 0, 0
                else:
                    both = (leg >= 0) & (ref["leg"] >= 0)
                    row["leg"] = float((leg[both] == ref["leg"][both]).float().mean()) if both.any() else float("nan")
                    row["only_ref"] = int((ref["fell"] & ~fell).sum())
                    row["only_this"] = int((fell & ~ref["fell"]).sum())
                rows.append(row)
                print(", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
    cols = ("fall", "ci95", "left", "early", "fault", "leg", "only_ref", "only_this")
    lines = [f"{n} robots per row, vx {args.vx:g} m/s, {args.seconds:g} s, onset {args.onset:g} s, seed {args.eval_seed}"]
    lines += [f"{name}: {path}" for name, path in paths.items()]
    lines.append(f"{'level':>5s} {'scenario':8s} {'policy':10s} " + " ".join(f"{c:>9s}" for c in cols))
    for r in rows:
        cells = [f"{r[c]:9.3f}" if isinstance(r[c], float) else f"{r[c]:9d}" for c in cols]
        lines.append(f"{r['level']:5.2f} {r['scenario']:8s} {r['policy']:10s} " + " ".join(cells))
    with open(os.path.join(args.out, "eval_paired.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.out, "eval_paired.json"), "w") as f:
        json.dump({"policies": paths, "args": vars(args), "rows": rows}, f, indent=1)
    torch.save({"type_names": list(pf.type_names), "fell": falls}, os.path.join(args.out, "falls.pt"))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
