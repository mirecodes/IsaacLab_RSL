# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Quick feedback on a ``recovery`` policy: one row per scenario, averaged over robots and steps.

Scenarios (each from a fresh reset with the same seed):

    risk_<p>   no faults, the 0.5 s risk held at p (so d = p), the others 0
    motor      every robot gets a motor fault (onset 1-12 s, 1-4 s), risk 0
    stuck      every robot gets a stuck foot (A2), risk 0
    slip       every robot gets a slip on one foot (onset 1-12 s, 4-20 s), risk 0

Columns::

    fall       share of robots that fell (tilt above 45 deg with base contact)
    still      share of robots that stood below 0.1 m/s along the command for 2 s at some point (not a failure here)
    v_ratio    base speed along the command / commanded speed (risk rows: compare with 1 - d)
    v_abs      mean horizontal base speed [m/s]
    angvel     rms roll-pitch rate [rad/s]
    stance     mean feet in contact
    flag_load  mean load on feet with a fault signal > 0.5, share of the weight (motor, slip rows)
    ended      faults ended without a fall / faults started (motor: healed, stuck: pulled free, slip: over)
    t_end      mean time from a fault's start to its end [s]
    left       share of robots whose feet all left the slip patch while alive (world-fixed patch only, else 0)
    back       of those, share that left it on the side they came from (nearer the safe point than the patch centre)

Writes ``<out>/eval.txt`` and ``.json``::

    euler enqueue <run> -- python scripts/forge/recovery/eval_recovery.py --task IsaacContrib-Velocity-Recovery-A2 \\
        --checkpoint <model .pt> --out logs/recovery/eval_<name>
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402

import torch  # noqa: E402

COLUMNS = ("fall", "still", "v_ratio", "v_abs", "angvel", "stance", "flag_load", "ended", "t_end", "left", "back")


BINS = ((0.0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01))
"""Danger bins: does the policy stay stable as d rises, and how often does a fall follow each level."""
BIN_HORIZON_S = 2.0


def _t(x):
    return getattr(x, "torch", x)


def _danger_bins(hist, fall_step, horizon: int) -> list[dict]:
    """Per danger bin over alive robot-steps: share of steps, share followed by a fall within ``horizon`` steps,
    mean speed ratio, rms roll-pitch rate."""
    steps = hist["d"].shape[0]
    k = torch.arange(steps, device=fall_step.device).unsqueeze(1)
    alive = hist["alive"] > 0.5
    soon = (fall_step.unsqueeze(0) - k >= 0) & (fall_step.unsqueeze(0) - k < horizon)
    total = alive.sum().clamp(min=1)
    out = []
    for lo, hi in BINS:
        m = alive & (hist["d"] >= lo) & (hist["d"] < hi)
        c = m.sum()
        cf = c.clamp(min=1)
        out.append(
            {
                "share": float(c / total),
                "fall": float((soon & m).sum() / cf) if c else float("nan"),
                "v_ratio": float(hist["v"][m].sum() / cf) if c else float("nan"),
                "angvel": math.sqrt(float(hist["av"][m].sum() / cf)) if c else float("nan"),
            }
        )
    return out


UNIFORM_PARTICLES = 256


def _uniform_terrain(base) -> None:
    """Replace each type's particles with UNIFORM_PARTICLES uniform lattice points and stop the filter updates."""
    cm = base.curriculum_manager
    name = "terrain_particle_filter"
    term = cm._term_cfgs[cm.active_terms.index(name)]
    pf, f = term.func, term.func.filter
    f.num_particles = UNIFORM_PARTICLES
    f.particles = [
        torch.stack([torch.randint(int(s), (UNIFORM_PARTICLES,), device=f.device) for s in shape], dim=1)
        for shape in f.shapes
    ]
    pf.episodes = torch.zeros(len(pf.type_names) * UNIFORM_PARTICLES, device=base.device)
    pf.in_band = torch.zeros_like(pf.episodes)
    term.params["update_every"] = 10**9


def _self_check():
    """Two robots, 10 steps; robot 0 falls at step 6 with d 0.8 from step 4, robot 1 never falls at d 0.05."""
    n, steps = 2, 10
    hist = {
        "d": torch.zeros(steps, n),
        "alive": torch.ones(steps, n),
        "v": torch.ones(steps, n),
        "av": torch.zeros(steps, n),
    }
    hist["d"][4:, 0] = 0.8
    hist["d"][:, 1] = 0.05
    hist["alive"][7:, 0] = 0.0
    bins = _danger_bins(hist, torch.tensor([6, 10**6]), horizon=2)
    assert abs(bins[0]["share"] - 14 / 17) < 1e-6 and abs(bins[4]["share"] - 3 / 17) < 1e-6
    assert abs(bins[4]["fall"] - 2 / 3) < 1e-6  # steps 5, 6 are within 2 steps of the fall, step 4 is not
    assert abs(bins[0]["fall"] - 0.0) < 1e-6  # robot 0 steps 0-3 are 3+ steps before the fall
    print("self check ok")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--scenarios", nargs="+", default=("risk_0", "risk_0.5", "risk_1", "motor", "stuck", "slip"))
    parser.add_argument("--seconds", type=float, default=15.0, help="Rollout per scenario [s].")
    parser.add_argument("--base", default="base.*", help="Base body regex of the contact sensor.")
    parser.add_argument("--noise_scale", type=float, default=1.0, help="Observed-signal noise scale.")
    parser.add_argument(
        "--terrain",
        choices=("easy", "curriculum", "uniform"),
        default="easy",
        help="easy: every reset on the easiest tile of a random type (the filter's warm start held); curriculum: the "
        "task's particle filter, which starts near the easiest tiles and moves only with updates; uniform: every "
        "reset on a tile drawn uniformly from each type's lattice (all difficulties), the filter frozen.",
    )
    parser.add_argument(
        "--widen",
        action="store_true",
        help="The checkpoint has fewer inputs (a walking teacher): zero-pad it as the fine-tune does, so the policy "
        "ignores the signals. Gives the 'never react' baseline.",
    )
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
        env_cfg.episode_length_s = args.seconds + 5.0
        # the observed-signal noise at the scale given (the training curriculum would start it at 0.3 here)
        if env_cfg.curriculum.signal_noise is not None:  # -Blind-Clean / -GP have none
            noise = env_cfg.curriculum.signal_noise.params
            noise["start"] = noise["end"] = args.noise_scale
        if args.terrain == "easy":
            env_cfg.curriculum.terrain_particle_filter.params["warmup_iterations"] = 10**9
        if args.widen:
            import runpy  # noqa: PLC0415

            import rsl_rl.runners.on_policy_runner as opr  # noqa: PLC0415

            # the fine-tune's widening load (zero weights on the new inputs)
            opr.OnPolicyRunner.load = runpy.run_path("scripts/forge/train_widen.py")["_load"]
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
            if args.terrain == "uniform":
                _uniform_terrain(env.unwrapped)
            evaluate(args, env, policy, resume_path)
        finally:
            close_env(env)


def _configure(base, scenario: str) -> None:
    """Set the fault shares and the risk for one scenario."""
    ev = base.event_manager
    names = [x for v in ev.active_terms.values() for x in v]
    motor = ev.get_term_cfg("motor_fault").func.fault_cfg
    stuck = ev.get_term_cfg("foot_stuck").func.stuck_cfg if "foot_stuck" in names else None
    slip = ev.get_term_cfg("slip").params
    signals = ev.get_term_cfg("recovery_signals").params
    motor.p_fault = 1.0 if scenario == "motor" else 0.0
    if stuck is not None:
        stuck.p_stuck = 1.0 if scenario == "stuck" else 0.0
    slip["p_slip"] = 1.0 if scenario == "slip" else 0.0
    p = float(scenario.split("_")[1]) if scenario.startswith("risk_") else 0.0
    # with the GP risk (-Blind-GP) only risk_* scenarios pin it; the others ("nominal", faults) read the GP
    gp = bool(signals.get("gp_path")) and not scenario.startswith("risk_")
    signals["fixed_risk"] = None if gp else [p, 0.0, 0.0]
    for name in ("motor_fault", "foot_stuck"):
        if name in names:
            ev.get_term_cfg(name).func.generator.manual_seed(base.cfg.seed or 0)


def evaluate(args, env, policy, resume_path) -> None:
    base = env.unwrapped
    robot = base.scene["robot"]
    sensor = base.scene.sensors["contact_forces"]
    signals = base.event_manager.get_term_cfg("recovery_signals").func
    feet_cfg = base.reward_manager.get_term_cfg("stance").params["sensor_cfg"]
    feet = feet_cfg.body_ids
    base_id = sensor.find_bodies(args.base)[0]
    weight = float(_t(robot.data.body_mass)[0].sum()) * 9.81
    n, dt, device = base.num_envs, base.step_dt, base.device
    cos_tilt = math.cos(math.radians(45.0))
    steps = round(args.seconds / dt)
    rows = {}
    os.makedirs(args.out, exist_ok=True)
    for scenario in args.scenarios:
        # the reset runs in inference mode too: the signal buffers made during the rollout are inference tensors
        with torch.inference_mode():
            _configure(base, scenario)
            obs, _ = env.reset()
            obs = env.get_observations()
        alive = torch.ones(n, dtype=torch.bool, device=device)
        stood = torch.zeros(n, dtype=torch.bool, device=device)
        window = torch.zeros(n, round(2.0 / dt), device=device)
        acc = {k: torch.zeros(n, device=device) for k in ("v_ratio", "v_abs", "angvel", "stance")}
        load_sum = torch.zeros(n, device=device)
        load_count = torch.zeros(n, device=device)
        count = torch.zeros(n, device=device)
        started = torch.zeros(n, device=device)
        ended = torch.zeros(n, device=device)
        t_end, n_end = 0.0, 0
        slip = base.event_manager.get_term_cfg("slip").func
        inside = torch.zeros(n, dtype=torch.bool, device=device)
        left = torch.zeros(n, dtype=torch.bool, device=device)
        back = torch.zeros(n, dtype=torch.bool, device=device)
        start_step =torch.full((n, *signals.real.shape[1:]), -1, dtype=torch.long, device=device)
        # per step and robot, for the danger bins: danger before the step, alive, speed ratio, roll-pitch rate^2
        hist = {k: torch.zeros(steps, n, device=device) for k in ("d", "alive", "v", "av")}
        fall_step = torch.full((n,), steps + 10**6, dtype=torch.long, device=device)
        with torch.inference_mode():
            for k in range(steps):
                hist["d"][k] = signals.danger()
                hist["alive"][k] = alive.float()
                obs, _, dones, _ = env.step(policy(obs))
                d = robot.data
                cmd = base.command_manager.get_term("base_velocity").raw_command
                lin = _t(d.root_lin_vel_b)
                grav = _t(d.projected_gravity_b)
                forces = _t(sensor.data.net_forces_w)
                touch = _t(sensor.data.net_forces_w_history)[:, :, base_id].norm(dim=-1).amax(dim=1).amax(dim=1)
                fell = alive & (((-grav[:, 2] < cos_tilt) & (touch > 1.0)) | dones.bool())
                # faults: count starts and ends of real faults while alive
                real, gone = signals.real, signals.ended
                new = real & (start_step < 0)
                start_step[new] = k
                started += (new.float().sum(dim=(1, 2))) * alive.float()
                fin = gone & (start_step >= 0)
                if fin.any():
                    t_end += float(((k - start_step[fin]).float() * dt).sum())
                    n_end += int(fin.sum())
                ended += fin.float().sum(dim=(1, 2)) * (alive & ~fell).float()
                start_step[fin] = -1
                fall_step[fell] = k
                alive &= ~fell
                # slip patch: the first time all feet are out of it, on which side
                now = slip.active.any(dim=1)
                out = inside & ~now & alive & ~left & slip.placed
                pos = _t(d.root_pos_w)[:, :2]
                back |= out & ((pos - slip.safe).norm(dim=1) < (pos - slip.centre).norm(dim=1))
                left |= out
                inside = now
                w = alive.float()
                speed_cmd = cmd[:, :2].norm(dim=1).clamp(min=1e-3)
                along = (lin[:, :2] * cmd[:, :2]).sum(dim=1) / speed_cmd
                window[:, k % window.shape[1]] = along
                stood |= alive & (k >= window.shape[1]) & (window.mean(dim=1) < 0.1)
                contact = forces[:, feet].norm(dim=-1) > 1.0
                hist["v"][k] = along / speed_cmd
                hist["av"][k] = (_t(d.root_ang_vel_b)[:, :2] ** 2).sum(dim=1)
                acc["v_ratio"] += w * along / speed_cmd
                acc["v_abs"] += w * lin[:, :2].norm(dim=1)
                acc["angvel"] += w * (_t(d.root_ang_vel_b)[:, :2] ** 2).sum(dim=1)
                acc["stance"] += w * contact.float().sum(dim=1)
                flag = signals.flagged() > 0.5
                load = forces[:, feet].norm(dim=-1) / weight
                load_sum += w * (load * flag).sum(dim=1)
                load_count += w * flag.float().sum(dim=1)
                count += w
        total = count.sum().clamp(min=1.0)
        row = {k: float(v.sum() / total) for k, v in acc.items()}
        row["angvel"] = math.sqrt(row["angvel"])
        row["fall"] = float((~alive).float().mean())
        row["still"] = float(stood.float().mean())
        row["flag_load"] = float(load_sum.sum() / load_count.sum().clamp(min=1.0))
        row["ended"] = float(ended.sum() / started.sum().clamp(min=1.0))
        row["t_end"] = t_end / max(n_end, 1)
        row["left"] = float(left.float().mean())
        row["back"] = float(back.sum() / left.sum().clamp(min=1))
        row["bins"] = _danger_bins(hist, fall_step, round(BIN_HORIZON_S / dt))
        rows[scenario] = row
        print(f"{scenario}: " + ", ".join(f"{c} {row[c]:.3f}" for c in COLUMNS), flush=True)
    lines = [f"policy {resume_path}, {n} robots, {args.seconds:g} s per scenario"]
    lines.append("scenario  " + " ".join(f"{c:>9s}" for c in COLUMNS))
    lines += [f"{s:9s} " + " ".join(f"{r[c]:9.3f}" for c in COLUMNS) for s, r in rows.items()]
    lines.append(
        f"\nby danger d at a step (alive robot-steps): share of steps, fall within {BIN_HORIZON_S:g} s, v_ratio, angvel"
    )
    lines.append("scenario  " + " ".join(f"{f'{lo:g}-{hi:g}':>27s}" for lo, hi in BINS))
    for s, r in rows.items():
        cells = [f"{b['share']:.3f} {b['fall']:.3f} {b['v_ratio']:.2f} {b['angvel']:.2f}" for b in r["bins"]]
        lines.append(f"{s:9s} " + " ".join(f"{c:>27s}" for c in cells))
    with open(os.path.join(args.out, "eval.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.out, "eval.json"), "w") as f:
        json.dump({"policy": resume_path, "rows": rows}, f, indent=1)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    import sys

    _self_check() if "--self_check" in sys.argv else main()
