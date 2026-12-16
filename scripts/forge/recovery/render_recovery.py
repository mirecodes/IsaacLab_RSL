# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Video of a ``recovery`` policy: robot 0 from a following camera, with the danger and the faults written on it.

Scenarios (one ``<out>/<scenario>.mp4`` and ``.csv`` each, fixed forward command ``--vx``, no turning):

    risk    no faults; the 0.5 s risk held at each of ``--risks`` for ``--hold`` s in turn (d equals it)
    motor   risk 0; a motor fault on every robot at ``--onset`` s for ``--fault_s`` s (v11: 1-4 s)
    stuck   risk 0; a stuck foot on every robot (A2) from ``--onset`` s until pulled free
    mixed   ``--mixed_s`` s (default 60): the risk runs free (the task's random events), and one fault of each type
            at a fixed time: motor ``--mixed_motor`` (onset, duration), stuck foot ``--mixed_stuck`` (onset, A2
            only, until pulled free), slip ``--mixed_slip`` (onset, duration)
    walk    no faults (``--seconds``)
    slip    a slip on one foot of every robot at ``--onset`` s for ``--slip_s`` s
    random  ``--seconds`` s; every ``--every`` s, ``--onset`` s into the window, one fault of a random type (motor
            ``--fault_s``, stuck foot until pulled free or ``--stuck_s`` with ``--busy``, slip ``--slip_s``)

``--segments type:level:scenario ...`` films one clip per segment (``<out>/<i>_<type>_<scenario>.mp4``) with every
reset on one tile: lattice point ``level`` (0 easiest, 1 hardest) of every parameter of that terrain type, spawn
point 0. Without it, every reset goes to the easiest tile of a random type. ``--risk`` sets the risk input of the
walk / motor / stuck / slip scenarios: ``zero`` holds it at 0, ``task`` leaves it to the task (the GP risk on
``-Blind-GP``, random events otherwise). Same seed, tile and fault timing for every policy, so the clips compare.

``--widen`` plays a walking teacher (the default locomotion) in the same scenes, its signal inputs zero-padded.

``--twin <walking teacher .pt>`` films twin pairs (``--segments`` only): per segment and ``--seeds`` entry, a
``_default`` clip (the walking teacher throughout) and an ``_ours`` clip (the same seed; at 0.1 s before the fault
onset the state of the ``_default`` clip, saved there, is written into the simulation, and ``--checkpoint`` takes
over until the end). No pushes and no fall termination, so a fallen robot stays in view; the CSV marks the fall
(``fell``: tilt above 45 deg with base contact, latched) and the active faults (``faults``). Labels are added later.
A ``walk`` segment (no fault) is a terrain twin: the walking teacher first walks up to ``--search_s`` s without
filming until it falls; its state ``--lead`` s before the fall is written into both clips, which film ``--pre`` s
before that point and end ``--seconds`` s after the clip start (seeds without such a fall are skipped).

CSV columns per policy step
(robot 0): t, d, vx [m/s], tilt [deg], stance [feet in contact], fault [any real fault 0/1]::

    python scripts/forge/recovery/render_recovery.py --task IsaacContrib-Velocity-Recovery-A2 \\
        --checkpoint <model .pt> --scenarios risk motor stuck --out logs/recovery/video_long_a2_v11
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

FAULT_NAMES = ("motor", "stuck", "slip")
SCENARIOS = ("risk", "motor", "stuck", "mixed", "walk", "slip", "random")


class _PinnedTile:
    """Wraps the ``terrain_particle_filter`` term: after its reset, every resetting env goes to one tile."""

    def __init__(self, term, base, type_name: str, level: float):
        self._term = term
        t = term.type_names.index(type_name)
        shape = term.filter.shapes[t]
        point = torch.round(level * (shape - 1).float()).long()
        strides = torch.ones_like(shape)
        for d in range(len(shape) - 2, -1, -1):
            strides[d] = strides[d + 1] * shape[d + 1]
        self.tile = int(term.type_offset[t] + (point * strides).sum())
        self.label = f"{type_name} {level:g}"

    def __call__(self, env, env_ids, **params):
        out = self._term(env, env_ids, **params)
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)
        env.scene.terrain.env_origins[env_ids] = self._term.spawn[self.tile, 0]
        self._term.tile_center[env_ids] = self._term.centers[self.tile]
        return out

    def __getattr__(self, name):
        return getattr(self._term, name)


def _pin(base, type_name: str, level: float) -> str:
    """Send every later reset to one tile; returns its label."""
    cm = base.curriculum_manager
    cfg = cm._term_cfgs[cm.active_terms.index("terrain_particle_filter")]
    term = cfg.func._term if isinstance(cfg.func, _PinnedTile) else cfg.func
    cfg.func = _PinnedTile(term, base, type_name, level)
    return cfg.func.label


def _t(x):
    return getattr(x, "torch", x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument(
        "--scenarios", nargs="+", default=("risk", "motor"), choices=SCENARIOS
    )
    parser.add_argument("--segments", nargs="+", default=None, help="type:level:scenario, one clip each.")
    parser.add_argument("--risk", choices=("zero", "task"), default="zero", help="Risk input of the fault scenarios.")
    parser.add_argument("--slip_s", type=float, default=6.0, help="Slip duration [s] (slip).")
    parser.add_argument("--mixed_s", type=float, default=60.0, help="Length of the mixed scenario [s].")
    parser.add_argument("--mixed_motor", type=float, nargs=2, default=(10.0, 4.0), help="Motor onset, duration [s].")
    parser.add_argument("--mixed_stuck", type=float, default=25.0, help="Stuck-foot onset [s] (A2).")
    parser.add_argument("--mixed_slip", type=float, nargs=2, default=(42.0, 6.0), help="Slip onset, duration [s].")
    parser.add_argument("--vx", type=float, default=1.0, help="Forward velocity command [m/s].")
    parser.add_argument("--risks", type=float, nargs="+", default=(0.0, 0.5, 1.0, 0.0), help="Risk stages (risk).")
    parser.add_argument("--hold", type=float, default=4.0, help="Seconds per risk stage.")
    parser.add_argument("--onset", type=float, default=3.0, help="Fault onset [s] (motor, stuck).")
    parser.add_argument("--fault_s", type=float, default=3.0, help="Motor fault duration [s].")
    parser.add_argument("--seconds", type=float, default=12.0, help="Rollout length of the fault scenarios [s].")
    parser.add_argument("--eye", type=float, nargs=3, default=(-2.0, -2.8, 1.2), help="Camera offset [m].")
    parser.add_argument(
        "--tracked",
        action="store_true",
        help="Framing of state_est/render_survey.py --tracked: camera from the side and above in the heading at the"
        " start, robot at the centre of the right half, frame --fit robot heights tall, no text overlay.",
    )
    parser.add_argument("--fit", type=float, default=4.0, help="--tracked: frame height in robot heights.")
    parser.add_argument("--robot_h", type=float, default=0.7, help="--tracked: robot size on screen [m] (A2).")
    parser.add_argument("--view", type=float, nargs=3, default=(-0.3, -1.0, 0.8), help="--tracked: camera direction "
                        "from the robot in its heading frame (x forward, y left, z up).")
    parser.add_argument(
        "--widen",
        action="store_true",
        help="The checkpoint is a walking teacher (fewer inputs): zero-pad it as the fine-tune does.",
    )
    parser.add_argument("--twin", default=None, help="Walking teacher .pt: film twin pairs (see above).")
    parser.add_argument("--seeds", type=int, nargs="+", default=(0,), help="--twin: one pair per seed and segment.")
    parser.add_argument("--search_s", type=float, default=30.0, help="--twin walk: longest search for a fall [s].")
    parser.add_argument("--lead", type=float, default=2.0, help="--twin walk: branch this long before the fall [s].")
    parser.add_argument("--pre", type=float, default=3.0, help="--twin walk: filmed before the branch [s].")
    parser.add_argument("--no_video", action="store_true", help="CSV only (a fast search for pairs to film).")
    parser.add_argument(
        "--busy",
        action="store_true",
        help="Demo clips (--segments, no --twin): one clip per segment and --seeds entry, no pushes and no resets,"
        " risk input held at 0 in mixed, a stuck foot released after --stuck_s if not pulled free.",
    )
    parser.add_argument("--stuck_s", type=float, default=3.0, help="--busy: longest stuck-foot hold [s].")
    parser.add_argument("--every", type=float, default=10.0, help="random: one fault per this many seconds.")
    parser.add_argument(
        "--stop_on_good",
        type=float,
        default=None,
        help="--twin: end a segment at the first pair where the walker falls and ours does not and walks faster than"
        " this [m/s] over the last 3 s. Film directly: a re-run of the same seed differs on the GPU.",
    )
    args, argv = parser.parse_known_args()

    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.app import launch_simulation
    from isaaclab.envs.utils.video_recorder_cfg import CAPTURE_VISUALIZER_TYPES
    from isaaclab.utils import to_dict

    from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
    from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args, _resolve_checkpoint
    from isaaclab_rl.entrypoints.common import (
        apply_env_overrides,
        close_env,
        create_isaaclab_env,
        pre_launch_video_config,
    )
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from isaaclab_tasks.utils import resolve_task_config

    args_cli = _parse_args(argv)
    if args_cli.num_envs is None:
        args_cli.num_envs = 16
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)
    args_cli.video = "viz"
    pre_launch_video_config(env_cfg, args_cli)
    with launch_simulation(env_cfg, args_cli):
        env_cfg.video_recorders = []  # frames are captured here
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        env_cfg.events.video_camera = None
        cmd = env_cfg.commands.base_velocity
        cmd.ranges.lin_vel_x, cmd.ranges.lin_vel_y, cmd.ranges.ang_vel_z = (args.vx, args.vx), (0.0, 0.0), (0.0, 0.0)
        cmd.resampling_time_range = (1.0e6, 1.0e6)
        cmd.rel_standing_envs = 0.0
        if args.tracked:
            cmd.debug_vis = False  # no command arrows, as render_survey.py --tracked
        if args.twin or args.busy:
            # a fall is the fault's, and a fallen robot stays in view
            env_cfg.events.push_robot = None
            for name in list(vars(env_cfg.terminations)):
                if name == "fall":  # kept, a reward reads it, but never true
                    env_cfg.terminations.fall.params["tilt_deg"] = 181.0
                elif name != "time_out":
                    setattr(env_cfg.terminations, name, None)
        # every reset on the easiest tile of a random type (as eval_recovery.py --terrain easy)
        env_cfg.curriculum.terrain_particle_filter.params["warmup_iterations"] = 10**9
        env_cfg.episode_length_s = max(args.hold * len(args.risks), args.seconds, args.mixed_s) + 5.0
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
            base_policy = None
            if args.twin:
                import runpy  # noqa: PLC0415

                walker = OnPolicyRunner(env, to_dict(agent_cfg), log_dir=None, device=agent_cfg.device)
                runpy.run_path("scripts/forge/train_widen.py")["_load"](walker, args.twin)
                base_policy = walker.get_inference_policy(device=env.unwrapped.device)
            viz = next(
                v for v in env.unwrapped.sim.visualizers if v.cfg.backend.visualizer_type in CAPTURE_VISUALIZER_TYPES
            )
            if args.tracked:
                # a grey ground, so the white A2 stands out (as render_survey.py): the terrain is every shape without
                # a body
                model = viz.backend.model
                colors = model.shape_color.numpy()
                colors[model.shape_body.numpy() < 0] = (0.3, 0.3, 0.3)
                model.shape_color.assign(colors)
                viz._viewer.set_model(model)
            os.makedirs(args.out, exist_ok=True)
            if args.segments:
                for i, segment in enumerate(args.segments):
                    type_name, level, scenario = segment.split(":")
                    label = _pin(env.unwrapped, type_name, float(level))
                    if args.busy:
                        for seed in args.seeds:
                            _seed(env.unwrapped, seed)  # other faulty joints and feet per clip
                            record(args, env, policy, viz, scenario, f"{i}_{type_name}_{scenario}_s{seed}", label)
                        continue
                    if not args.twin:
                        record(args, env, policy, viz, scenario, f"{i}_{type_name}_{scenario}", label)
                        continue
                    for seed in args.seeds:
                        snap, branch = {}, None
                        if scenario == "walk":
                            found = _search(args, env, base_policy, scenario, seed)
                            if found is None:
                                print(f"{i}_{type_name}_walk_s{seed}: no fall in --search_s, skipped", flush=True)
                                continue
                            branch, snap = found
                        out = {}
                        for side in ("default", "ours"):
                            _seed(env.unwrapped, seed)
                            name = f"{i}_{type_name}_{scenario}_s{seed}_{side}"
                            out[side] = record(
                                args, env, policy, viz, scenario, name, label, base_policy, side, snap, branch
                            )
                            if args.stop_on_good and not out["default"][0]:
                                break  # the walker did not fall: no need to run ours from its state
                        # --stop_on_good: the first pair where the walker falls and ours stays up and walks again
                        if args.stop_on_good and "ours" in out and out["default"][0] and not out["ours"][0]:
                            if out["ours"][1] > args.stop_on_good:
                                print(f"{i}_{type_name}_{scenario}_s{seed}: good pair, segment done", flush=True)
                                break
            else:
                for scenario in args.scenarios:
                    record(args, env, policy, viz, scenario, scenario)
        finally:
            close_env(env)


def _seed(base, seed: int) -> None:
    """The same resets, fault legs and noise for both clips of a twin pair."""
    import random  # noqa: PLC0415

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    base.cfg.seed = seed  # the fault generators (see _configure)


def _configure(base, scenario: str, args) -> None:
    """Fault shares, onset and duration for one scenario (risk set per step in :func:`record`)."""
    ev = base.event_manager
    names = [x for v in ev.active_terms.values() for x in v]
    dt = base.step_dt
    mixed = scenario == "mixed"
    motor = ev.get_term_cfg("motor_fault").func
    motor.fault_cfg.p_fault = 1.0 if scenario in ("motor", "mixed") else 0.0
    onset, length = args.mixed_motor if mixed else (args.onset, args.fault_s)
    motor.fault_cfg.duration_s = (length, length)
    motor.onset_range = [round(onset / dt)] * 2
    if "foot_stuck" in names:
        stuck = ev.get_term_cfg("foot_stuck").func
        stuck.stuck_cfg.p_stuck = 1.0 if scenario in ("stuck", "mixed") else 0.0
        stuck.onset_range = [round((args.mixed_stuck if mixed else args.onset) / dt)] * 2
        if args.busy:
            stuck.stuck_cfg.duration_s = (args.stuck_s, args.stuck_s)
    elif scenario == "stuck":
        raise ValueError("this task has no stuck foot (ANYmal D)")
    slip = ev.get_term_cfg("slip").params
    slip["p_slip"] = 1.0 if scenario in ("mixed", "slip") else 0.0
    onset, length = args.mixed_slip if mixed else (args.onset, args.slip_s)
    slip["onset_time_s"], slip["duration_s"] = (onset, onset), (length, length)
    # the same faulty legs for every policy (as eval_recovery.py)
    for name in ("motor_fault", "foot_stuck"):
        if name in names:
            ev.get_term_cfg(name).func.generator.manual_seed(base.cfg.seed or 0)


def _arm(base, kind: str, args) -> None:
    """Start one fault of ``kind`` on every robot at the next step, mid-episode (the injectors draw their fault at the
    reset, so the term is reset again with the onset set to now). The previous fault of that type must be over."""
    ev, dt = base.event_manager, base.step_dt
    now = int(base.episode_length_buf[0])
    if kind == "motor":
        term = ev.get_term_cfg("motor_fault").func
        term.fault_cfg.p_fault = 1.0
        term.fault_cfg.duration_s = (args.fault_s, args.fault_s)
        term.onset_range = [now + 1] * 2
    elif kind == "stuck":
        term = ev.get_term_cfg("foot_stuck").func
        term.stuck_cfg.p_stuck = 1.0
        term.onset_range = [now + 1] * 2
    else:
        cfg = ev.get_term_cfg("slip")
        cfg.params.update(p_slip=1.0, onset_time_s=((now + 1) * dt,) * 2, duration_s=(args.slip_s, args.slip_s))
        term = cfg.func
    term.reset(None)


def _overlay():
    """A function that writes lines of text on a frame, or None without Pillow."""
    try:
        from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415
    except ImportError:
        return None
    try:
        font = ImageFont.load_default(size=28)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()

    def draw(frame, lines):
        img = Image.fromarray(frame)
        d = ImageDraw.Draw(img)
        d.rectangle((12, 12, 900, 20 + 36 * len(lines)), fill=(0, 0, 0))
        for i, (text, color) in enumerate(lines):
            d.text((24, 18 + 36 * i), text, fill=color, font=font)
        return np.asarray(img)

    return draw


def _memory(robot) -> list:
    """Recurrent actuator states (SEA networks), synced with the twin as in state_est/collect.py."""
    names = ("sea_hidden_state_per_env", "sea_cell_state_per_env")
    return [getattr(a, n) for a in robot.actuators.values() for n in names if hasattr(a, n)]


def _save(robot, obs) -> dict:
    d = robot.data
    return {
        "pose": _t(d.root_link_pose_w).clone(),
        "vel": _t(d.root_com_vel_w).clone(),
        "q": _t(d.joint_pos).clone(),
        "qd": _t(d.joint_vel).clone(),
        "obs": {key: obs[key].clone() for key in obs.keys()},
        "mem": [x.clone() for x in _memory(robot)],
    }


def _restore(robot, obs, snap: dict) -> float:
    """Write the saved twin state into the simulation; returns the base drift before it [m] (robot 0)."""
    drift = float((_t(robot.data.root_link_pose_w)[0, :3] - snap["pose"][0, :3]).norm())
    ids = torch.arange(snap["pose"].shape[0], device=snap["pose"].device)
    robot.write_root_pose_to_sim_index(root_pose=snap["pose"].clone(), env_ids=ids)
    robot.write_root_velocity_to_sim_index(root_velocity=snap["vel"].clone(), env_ids=ids)
    robot.write_joint_position_to_sim_index(position=snap["q"].clone(), env_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=snap["qd"].clone(), env_ids=ids)
    for x, saved in zip(_memory(robot), snap["mem"]):
        x[:] = saved
    for key in obs.keys():
        obs[key][:] = snap["obs"][key]
    return drift


def _fallen(base, base_id) -> bool:
    """Robot 0: tilt above 45 deg with base contact."""
    d = base.scene["robot"].data
    tilt = float(torch.rad2deg(torch.acos((-_t(d.projected_gravity_b)[0, 2]).clamp(-1.0, 1.0))))
    sensor = base.scene.sensors["contact_forces"]
    return tilt > 45.0 and bool(_t(sensor.data.net_forces_w)[0, base_id].norm(dim=-1).amax() > 1.0)


def _search(args, env, base_policy, scenario: str, seed: int):
    """Walk the teacher unfilmed until it falls; returns (branch step, {step: state}) or None. The states are those at
    the clip start and at the branch (--lead s before the fall): both clips are synced to them, so they never jump."""
    base = env.unwrapped
    robot = base.scene["robot"]
    base_id = base.scene.sensors["contact_forces"].find_bodies("base.*")[0]
    lead, pre = round(args.lead / base.step_dt), round(args.pre / base.step_dt)
    ring = []
    with torch.inference_mode():
        _seed(base, seed)
        _configure(base, scenario, args)
        env.reset()
        obs = env.get_observations()
        for k in range(round(args.search_s / base.step_dt)):
            ring = [*ring[-(lead + pre) :], _save(robot, obs)]  # ring[0]: the state before step k - lead - pre
            obs, _, _, _ = env.step(base_policy(obs))
            if _fallen(base, base_id):
                if k < lead + pre:
                    return None  # too early for the clip
                return k - lead, {k - lead - pre: ring[0], k - lead: ring[pre]}
    return None


def record(
    args,
    env,
    policy,
    viz,
    scenario: str,
    name: str,
    label: str | None = None,
    base_policy=None,
    side: str | None = None,
    snap: dict | None = None,
    branch: int | None = None,
) -> None:
    import imageio_ffmpeg  # noqa: PLC0415

    base = env.unwrapped
    robot = base.scene["robot"]
    sensor = base.scene.sensors["contact_forces"]
    signals = base.event_manager.get_term_cfg("recovery_signals").func
    signal_params = base.event_manager.get_term_cfg("recovery_signals").params
    feet = base.reward_manager.get_term_cfg("stance").params["sensor_cfg"].body_ids
    legs = list(signal_params["feet"])
    dt, device = base.step_dt, base.device
    eye = torch.tensor(args.eye, device=device)
    draw = None if args.tracked else _overlay()
    track = None
    stage_steps = round(args.hold / dt)
    steps = {"risk": stage_steps * len(args.risks), "mixed": round(args.mixed_s / dt)}.get(
        scenario, round(args.seconds / dt)
    )

    def risk_at(k):
        """Fixed clean risk for step k; None (the task's own risk) in the mixed scenario and with --risk task."""
        if (scenario == "mixed" and not args.busy) or (scenario not in ("risk", "mixed") and args.risk == "task"):
            return None
        return [float(args.risks[min(k // stage_steps, len(args.risks) - 1)]) if scenario == "risk" else 0.0, 0.0, 0.0]

    with torch.inference_mode():
        _configure(base, scenario, args)
        signal_params["fixed_risk"] = risk_at(0)
        env.reset()
        obs = env.get_observations()
    writer, rows, texts = None, [], []
    # twin sync points: the clip start and the switch (0.1 s before the onset). Fault pairs: the default clip saves
    # the state there and the second clip restores it. Terrain pairs: both restore the states found by _search.
    switch = round(args.onset / dt) - 5
    start = 0
    if branch is not None:
        switch, start = branch, max(branch - round(args.pre / dt), 0)
        steps = start + round(args.seconds / dt)
    base_id = sensor.find_bodies("base.*")[0]
    fell, drift, first_fault = False, None, None
    terms = [x for v in base.event_manager.active_terms.values() for x in v]
    kinds = [x for x in FAULT_NAMES if x != "stuck" or "foot_stuck" in terms]  # ANYmal D: no stuck foot
    rng = np.random.default_rng(base.cfg.seed or 0)
    every = round(args.every / dt)
    with torch.inference_mode():
        for k in range(steps):
            signal_params["fixed_risk"] = risk_at(k)
            if scenario == "random" and k % every == round(args.onset / dt):
                _arm(base, str(rng.choice(kinds)), args)
            act = policy
            if side is not None:
                if side == "default" or k < switch:
                    act = base_policy
                if k in (start, switch):
                    if k in snap:
                        gap = _restore(robot, obs, snap[k])
                        drift = gap if drift is None else max(drift, gap)
                    else:
                        snap[k] = _save(robot, obs)
            obs, _, dones, _ = env.step(act(obs))
            d = robot.data
            danger = float(signals.danger()[0])
            vx = float(_t(d.root_lin_vel_b)[0, 0])
            tilt = float(torch.rad2deg(torch.acos((-_t(d.projected_gravity_b)[0, 2]).clamp(-1.0, 1.0))))
            stance = int((_t(sensor.data.net_forces_w)[0, feet].norm(dim=-1) > 1.0).sum())
            real = signals.real[0]
            faults = [f"{FAULT_NAMES[j]} {legs[i]}" for i, j in real.nonzero().tolist()]
            touch = bool(_t(sensor.data.net_forces_w)[0, base_id].norm(dim=-1).amax() > 1.0)
            fell = (fell and k > start) or (tilt > 45.0 and touch)  # from the clip start (synced) on
            if k < start:
                continue
            if side is not None and faults and first_fault is None:
                first_fault = sorted(faults)
                # the pair must share the fault type, or it is no twin (the feet on a world-fixed slip patch depend on
                # where each policy steps, so only the type is compared)
                kinds = sorted({x.split()[0] for x in faults})
                if side == "default":
                    snap["faults"] = kinds
                elif snap.get("faults") != kinds:
                    raise RuntimeError(f"{name}: fault {kinds} != {snap.get('faults')} of the default clip")
            rows.append((k * dt + dt, danger, vx, tilt, stance, int(len(faults) > 0), int(act is policy), int(fell)))
            texts.append(";".join(faults))
            if args.no_video:
                continue
            target = _t(d.root_pos_w)[0]
            if args.tracked:
                pos = target.cpu().numpy()
                if track is None:  # camera direction fixed per clip, in the heading at the start
                    yaw = float(_t(d.heading_w)[0])
                    fwd, left = np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])
                    view = -(args.view[0] * fwd + args.view[1] * left + np.array([0.0, 0.0, args.view[2]]))
                    view /= np.linalg.norm(view)  # camera -> robot
                    right = np.cross(view, [0.0, 0.0, 1.0])
                    right /= np.linalg.norm(right)
                    half_h = np.tan(np.radians(viz._viewer.camera.fov) / 2.0)  # fov is vertical
                    dist = args.fit * args.robot_h / (2.0 * half_h)
                    width, height = np.asarray(viz.render_rgb_array()).shape[1::-1]
                    shift = right * dist * half_h * (width / height) / 2.0  # a quarter of the frame width
                    track = pos
                track = track + (pos - track) * dt / 0.3  # 0.3 s low-pass, so the bouncing of the base stays visible
                look = track - shift
                base.sim.set_camera_view(tuple((look - dist * view).tolist()), tuple(look.tolist()))
            else:
                base.sim.set_camera_view(tuple((target + eye).tolist()), tuple(target.tolist()))
            base.sim.render()
            frame = np.ascontiguousarray(np.asarray(viz.render_rgb_array())[..., :3])
            if draw is not None:
                fault_text = "fault: " + (", ".join(faults) if faults else "none")
                frame = draw(
                    frame,
                    [
                        (
                            (f"{label}   " if label else "") + f"t {k * dt + dt:4.1f} s   cmd {args.vx:.1f} m/s   "
                            f"v {vx:+.2f} m/s",
                            (230, 230, 230),
                        ),
                        (
                            f"danger d = {danger:.2f}   risk " + " ".join(f"{p:.2f}" for p in signals.risk[0].tolist()),
                            (255, 140, 110) if danger > 0.05 else (120, 220, 190),
                        ),
                        (fault_text, (255, 200, 0) if faults else (160, 160, 160)),
                        (f"feet in contact {stance}" + ("   reset" if bool(dones[0]) else ""), (200, 200, 200)),
                    ],
                )
            if writer is None:
                writer = imageio_ffmpeg.write_frames(
                    os.path.join(args.out, f"{name}.mp4"), (frame.shape[1], frame.shape[0]), fps=round(1.0 / dt)
                )
                writer.send(None)
            writer.send(frame)
    if writer is not None:
        writer.close()
    with open(os.path.join(args.out, f"{name}.csv"), "w") as f:
        f.write("t,d,vx,tilt,stance,fault,ours,fell,faults\n")
        f.writelines(",".join(f"{x:.4f}" for x in r) + f",{s}\n" for r, s in zip(rows, texts))
    extra = ""
    if side is not None:
        extra = f", fell {int(fell)}, max tilt {max(r[3] for r in rows):.0f}, fault {first_fault}"
        if drift is not None:
            extra += f", twin drift before sync {drift * 100:.1f} cm"
    print(f"{name}: {len(rows)} frames, overlay {'on' if draw else 'off'}{extra}", flush=True)
    last = rows[-round(3.0 / dt) :]
    return fell, sum(r[2] for r in last) / len(last)  # fell, mean forward speed over the last 3 s


if __name__ == "__main__":
    main()
