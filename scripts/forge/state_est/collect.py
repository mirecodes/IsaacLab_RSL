# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Collect failure and fault sequences of a default locomotion policy (A2 or ANYmal D) for the state estimator.

Adapted from ``scripts/forge/anymal_d_robust/collect_failures.py`` (2026-12-01; that file is shared with other work and
left unchanged). Play mode, particle filter off, no terminations (robots keep going after a failure), command per robot
``v_x ~ U(--vx)``, ``omega_z ~ U(-wz, wz)``, ``v_y = 0``, held for the round. The random pushes are off (the twins
must stay identical; faults are the disturbance). A robot's failure is the first of

* ``fall``: tilt above ``--tilt_deg`` while the base touches the terrain (> 1 N);
* ``stall``: base speed along the command, averaged over ``--stall_window`` s, below ``--stall_speed``.

Cases:

* ``terrain``: the trained lattice map, nominal robot. Kept: first failures at least ``--pre`` + 1 s after the reset
  and ``--post`` s before the round ends, on a lattice tile; types spawned evenly, at most twice the even share of
  ``--target`` per type. The window is ``--pre`` s before to ``--post`` s after the failure. ``--keep_kind fall``
  (2026-12-05) keeps only falls (or only stalls) and lifts the per-type cap; pass a new ``--seed`` per run, since
  the default seed replays the spawns and commands of earlier runs.
* ``terrain_ok``: the same map; a random 30 s window of a robot that does not fail in it nor within 2 s after it
  (negatives for the fail-risk head on hard terrain).
* ``motor`` / ``slip`` / ``stuck``: the ``rough`` type only, lowest of 5 bands (gentle). Robots run in pairs: env
  ``e`` gets the fault, env ``e + n/2`` is its fault-free twin (same spawn, mass, CoM, inertia, foot friction,
  command; overwritten with ``e``'s state every step until the fault starts). Every lead whose fault started inside
  the window is kept, failure or not; the window is ``--pre`` s before to ``--post`` s after the fault's first step,
  and the twin's same steps are ``data_nominal``. Faults: ``motor`` one joint, health ``h ~ U(--health)`` (power
  loss), healthy again after ``--motor_s`` s; ``slip`` the first touchdown after the onset slips (friction
  U(0.05, 0.15) until lift-off, at most 1 s), later touchdowns with ``--slip_p`` (about one slip per 10 s);
  ``stuck`` one foot (3 modes) held until pulled along the leg (the recovery task's cone 20 deg, F U(50, 150) N).

* ``deploy`` (2026-12-07): the trained lattice map, no twins, every robot's whole round (``--pre`` 0, ``--post`` the
  round). Each robot draws each fault on its own: motor / slip / stuck with probabilities ``--deploy_p``, onsets
  ``U(--deploy_onset)`` (same fault models as the fault cases). Deployment-like test data for the estimators.
* ``mixed`` (``--video`` only): the gentle map with all three faults on every robot at ``--mixed_onsets`` (motor,
  first slip, stuck), no twins.

``--video``: renders robot 0 from a following camera (every 2nd step, 25 fps) for ``--rounds`` rounds instead of
collecting: ``<out>/round_<r>.mp4`` and ``<out>/round_<r>.npz`` (robot 0's whole round, ``data`` [L, D], frame ``i`` =
record step ``2 i``). No twins (robots spawn apart); ``--video_type`` names the tile type of robot 0, one per round.

Fault labels per foot (``fault_<foot>_{motor,slip,stuck}``): motor ``1 - h`` of that leg's weakest joint, slip and
stuck 0 / 1. Writes one HDF5 file per event type, ``<out>/<case>.h5`` (2026-12-04; earlier versions wrote one
``shard_<round>.npz`` per round), appended after every round:

* datasets ``data`` [N, L, D] float16 (the event at index ``pre_steps``), for fault cases ``data_nominal`` (the twins),
  and one row per sequence of metadata (``round``, ``env``, ``event_time``, ``fail_time``, ``fail_kind``, ...);
* attributes ``fields``, ``types``, ``feet``, ``joint_names``, ``default_joint_pos``, ``dt``, ``pre_steps``, ``robot``,
  ``case``, ``policy``, and ``complete`` (True once the target is reached or the time limit stops the run).

and ``<out>/<case>_summary.txt``::

    euler enqueue se_a2_terrain -- python scripts/forge/state_est/collect.py --robot a2 --case terrain \\
        --task IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Privileged \\
        --checkpoint logs/rsl_rl/a2_study_robust_stock/<run>/model_9999.pt --out logs/state_est/v3/a2
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

SETTLE_S = 1.0
"""[s] After the reset the robot drops and settles; a kept window starts after it."""
EASY_BANDS = 5
DIFFICULTY_KEYS = ("height", "amplitude")
FAIL_KINDS = ("none", "fall", "stall")
FAULTS = ("motor", "slip", "stuck")
ROBOTS = {
    "a2": dict(
        feet=["FL_foot", "FR_foot", "RL_foot", "RR_foot"],
        calves=["FL_calf", "FR_calf", "RL_calf", "RR_calf"],
        base="base_link",
        actuator="base_legs",
        terrains="isaaclab_tasks.forge.velocity.a2_velocity.mdp.lattice_terrains",
    ),
    "anymal_d": dict(
        feet=["LF_FOOT", "RF_FOOT", "LH_FOOT", "RH_FOOT"],
        calves=["LF_SHANK", "RF_SHANK", "LH_SHANK", "RH_SHANK"],
        base="base",
        actuator="legs",
        terrains="isaaclab_tasks.forge.velocity.anymal_d_robust.mdp.terrains",
    ),
}


def _t(x):
    return getattr(x, "torch", x)


def append_h5(h5, name: str, arr: np.ndarray) -> None:
    """Append ``arr`` along axis 0 to dataset ``name`` (created resizable on first use; sequences chunked one each)."""
    if name not in h5:
        chunks = (1,) + arr.shape[1:] if arr.ndim == 3 else None
        h5.create_dataset(
            name,
            data=arr,
            maxshape=(None,) + arr.shape[1:],
            chunks=chunks or True,
            compression="gzip" if arr.ndim == 3 else None,
            compression_opts=1 if arr.ndim == 3 else None,
            shuffle=arr.ndim == 3,
        )
        return
    ds = h5[name]
    ds.resize(ds.shape[0] + len(arr), axis=0)
    ds[-len(arr) :] = arr


def gentle_rough(sub_terrains, min_tiles: int = 196) -> None:
    """In place: only the ``rough`` type, its main parameter cut to the lowest of ``EASY_BANDS`` bands, and that value
    repeated until the map has ``min_tiles`` tiles (each a new random draw): a robot walks ~45 m in a round, which
    left the 15-tile map (32 m) of the smoke test and failed the fault-free twins at the edge."""
    for name in [k for k in sub_terrains if k != "rough"]:
        del sub_terrains[name]
    cfg = sub_terrains["rough"]
    key = next((k for k in DIFFICULTY_KEYS if k in cfg.lattice), next(iter(cfg.lattice)))
    values = cfg.lattice[key]
    keep = tuple(v for i, v in enumerate(values) if int(i / max(len(values) - 1, 1) * EASY_BANDS + 1e-9) == 0)
    others = math.prod(len(v) for k, v in cfg.lattice.items() if k != key)
    cfg.lattice = {**cfg.lattice, key: keep * math.ceil(min_tiles / (others * len(keep)))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", required=True, choices=tuple(ROBOTS))
    parser.add_argument("--case", required=True, choices=("terrain", "terrain_ok", "mixed", "deploy") + FAULTS)
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--target", type=int, default=1000, help="Sequences to collect.")
    parser.add_argument("--pre", type=float, default=15.0, help="Recorded time before the event [s].")
    parser.add_argument("--post", type=float, default=15.0, help="Recorded time after the event [s].")
    parser.add_argument("--seconds", type=float, default=None, help="Round length [s] (terrain 60, faults 35).")
    parser.add_argument("--vx", type=float, nargs=2, default=(1.0, 1.5), help="Forward command range [m/s].")
    parser.add_argument("--wz", type=float, default=0.2, help="Yaw-rate command range +- [rad/s].")
    parser.add_argument("--tilt_deg", type=float, default=45.0, help="Fall: tilt above this [deg] with base contact.")
    parser.add_argument("--stall_speed", type=float, default=0.1, help="Stall: mean speed along the command below.")
    parser.add_argument("--stall_window", type=float, default=2.0, help="Stall: averaging window [s].")
    parser.add_argument("--onset", type=float, nargs=2, default=(16.0, 18.0), help="Fault onset range [s].")
    parser.add_argument("--health", type=float, nargs=2, default=(0.0, 0.6), help="motor: health range.")
    parser.add_argument("--motor_s", type=float, default=4.0, help="motor: fault duration [s].")
    parser.add_argument("--slip_p", type=float, default=0.0125, help="slip: later slips per touchdown.")
    parser.add_argument(
        "--keep_kind",
        choices=("fall", "stall"),
        default=None,
        help="terrain: keep only failures of this kind, with no per-type cap (types still spawned evenly).",
    )
    parser.add_argument(
        "--deploy_p", type=float, nargs=3, default=(0.5, 0.5, 0.3), help="deploy: motor, slip, stuck probability."
    )
    parser.add_argument("--deploy_onset", type=float, nargs=2, default=(5.0, 50.0), help="deploy: onset range [s].")
    parser.add_argument("--max_minutes", type=float, default=170.0, help="Stop after this wall time [min].")
    parser.add_argument("--video", action="store_true", help="Render robot 0 instead of collecting.")
    parser.add_argument("--rounds", type=int, default=2, help="--video: rounds to render.")
    parser.add_argument("--grey", action="store_true", help="--video: grey ground (shows every robot: --num_envs 1).")
    parser.add_argument("--video_type", nargs="*", default=(), help="--video: tile type of robot 0 per round.")
    parser.add_argument("--eye", type=float, nargs=3, default=(-2.2, -2.8, 1.3), help="--video: camera offset [m].")
    parser.add_argument(
        "--mixed_onsets", type=float, nargs=3, default=(10.0, 25.0, 42.0), help="mixed: motor, slip, stuck onset [s]."
    )
    args, argv = parser.parse_known_args()
    if args.seconds is None:
        args.seconds = (
            60.0 if args.case.startswith("terrain") or args.case in ("mixed", "deploy") else args.onset[1] + args.post + 2.0
        )
    assert args.case != "mixed" or args.video, "mixed is a video case"
    if args.case == "deploy":
        args.pre, args.post = 0.0, args.seconds  # the whole round
    spec = ROBOTS[args.robot]

    import importlib

    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.app import launch_simulation
    from isaaclab.utils import to_dict

    from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
    from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args, _resolve_checkpoint
    from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from isaaclab_tasks.forge.fault_injector.foot_stuck import FootStuckInjectorCfg, add_foot_stuck
    from isaaclab_tasks.forge.fault_injector.injector import MotorFaultInjectorCfg, add_motor_faults
    from isaaclab_tasks.forge.fault_injector.slip import SlipInjectorCfg, add_slip
    from isaaclab_tasks.utils import resolve_task_config

    terrains = importlib.import_module(spec["terrains"])
    args_cli = _parse_args(argv)
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=True)
    generator = env_cfg.scene.terrain.terrain_generator
    if not args.case.startswith("terrain") and args.case != "deploy":
        gentle_rough(generator.sub_terrains)
    generator.num_rows, generator.num_cols = terrains.lattice_grid_shape(
        len(terrains.lattice_tiles(generator.sub_terrains))
    )
    tiles = terrains.lattice_tiles(generator.sub_terrains)
    lattices = {name: dict(cfg.lattice) for name, cfg in generator.sub_terrains.items()}
    types = list(lattices)
    if args_cli.num_envs is None:
        args_cli.num_envs = 16 if args.video else 2048
    onset = tuple(args.onset)
    mixed = args.case == "mixed"
    on = {k: (t, t) for k, t in zip(FAULTS, args.mixed_onsets)} if mixed else dict.fromkeys(FAULTS, onset)
    deploy = args.case == "deploy"
    p = dict(zip(FAULTS, args.deploy_p)) if deploy else dict.fromkeys(FAULTS, 1.0)
    if deploy:
        on = dict.fromkeys(FAULTS, tuple(args.deploy_onset))
    if args.case in ("motor", "mixed", "deploy"):
        add_motor_faults(
            env_cfg,
            MotorFaultInjectorCfg(
                p_fault=p["motor"],
                fault_types={"power_loss": 1.0},
                power_loss_health=tuple(args.health),
                onset_time_s=on["motor"],
                duration_s=(args.motor_s, args.motor_s),
            ),
            actuator=spec["actuator"],
        )
    if args.case in ("stuck", "mixed", "deploy"):
        add_foot_stuck(
            env_cfg,
            FootStuckInjectorCfg(
                p_stuck=p["stuck"],
                feet=spec["feet"],
                calves=spec["calves"],
                onset_time_s=on["stuck"],
                escape_cone_angle_deg=20.0,
                escape_force=(50.0, 150.0),
            ),
        )
    if args.case in ("slip", "mixed", "deploy"):
        add_slip(
            env_cfg,
            SlipInjectorCfg(
                feet=spec["feet"], onset_time_s=on["slip"], p_touchdown=args.slip_p, p_event=p["slip"]
            ),
        )
    if args.video:
        from isaaclab_rl.entrypoints.common import pre_launch_video_config

        args_cli.video = "viz"
        pre_launch_video_config(env_cfg, args_cli)

    with launch_simulation(env_cfg, args_cli):
        if args.video:
            env_cfg.video_recorders = []  # frames are captured in collect()
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        env_cfg.curriculum.terrain_particle_filter = None
        if hasattr(env_cfg.curriculum, "lin_vel_x"):
            env_cfg.curriculum.lin_vel_x = None
        if hasattr(env_cfg.commands.base_velocity, "max_lin_vel_x_easy"):
            from isaaclab.envs.mdp import UniformVelocityCommand

            env_cfg.commands.base_velocity.class_type = UniformVelocityCommand
        for name in ("terrain_traversability", "video_camera", "push_robot", "base_external_force_torque"):
            if hasattr(env_cfg.events, name):
                setattr(env_cfg.events, name, None)
        for name in ("base_contact", "physics_blowup", "time_out"):
            if hasattr(env_cfg.terminations, name):
                setattr(env_cfg.terminations, name, None)
        ranges = env_cfg.commands.base_velocity.ranges
        ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z = tuple(args.vx), (0.0, 0.0), (-args.wz, args.wz)
        env_cfg.commands.base_velocity.heading_command = False
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
        env_cfg.commands.base_velocity.resampling_time_range = (1.0e6, 1.0e6)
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
            if args.video:
                from isaaclab.envs.utils.video_recorder_cfg import CAPTURE_VISUALIZER_TYPES

                VIZ["viz"] = next(
                    v
                    for v in env.unwrapped.sim.visualizers
                    if v.cfg.backend.visualizer_type in CAPTURE_VISUALIZER_TYPES
                )
                VIZ["fps"] = round(0.5 / env.unwrapped.step_dt)
                if args.grey:  # grey ground, so the white robot stands out (as render_survey.py)
                    model = VIZ["viz"].backend.model
                    colors = model.shape_color.numpy()
                    colors[model.shape_body.numpy() < 0] = (0.3, 0.3, 0.3)
                    model.shape_color.assign(colors)
                    VIZ["viz"]._viewer.set_model(model)
            collect(args, spec, env, policy, tiles, lattices, types, resume_path)
        finally:
            close_env(env)


class _Writer:
    """An mp4 writer that also holds the capture visualizer."""

    def __init__(self, path, viz, fps):
        import imageio_ffmpeg  # noqa: PLC0415

        self.path, self.viz, self.fps, self.gen = path, viz, fps, None
        self._ffmpeg = imageio_ffmpeg

    def send(self, frame):
        if self.gen is None:
            self.gen = self._ffmpeg.write_frames(self.path, (frame.shape[1], frame.shape[0]), fps=self.fps)
            self.gen.send(None)
        self.gen.send(frame)

    def close(self):
        if self.gen is not None:
            self.gen.close()


VIZ = {}


def video_writer(args, round_id):
    return _Writer(os.path.join(args.out, f"round_{round_id:03d}.mp4"), VIZ["viz"], VIZ["fps"])


def video_events(inj) -> dict:
    """Robot 0's fault steps (record index of the first faulty state, -1: none)."""
    out = {}
    if "motor" in inj:
        out["motor"] = inj["motor"].onset_step[0] - 1
    if "slip" in inj:
        out["slip"] = inj["slip"].slip_step[0] - 1
    if "stuck" in inj:
        out["stuck"] = inj["stuck"].stuck_step[0] - 1
    return out


def collect(args, spec, env, policy, tiles, lattices, types, resume_path) -> None:  # noqa: C901
    base = env.unwrapped
    robot, terrain = base.scene["robot"], base.scene.terrain
    sensor = base.scene.sensors["contact_forces"]
    device, n, dt = base.device, base.num_envs, base.step_dt
    os.makedirs(args.out, exist_ok=True)
    feet = spec["feet"]
    base_id = sensor.find_bodies(spec["base"])[0]
    foot_ids = sensor.find_bodies(feet, preserve_order=True)[0]
    deploy = args.case == "deploy"
    fault = not args.case.startswith("terrain") and not deploy
    # fault-free twins (env e + n/2) in the collection; a video has none, its robots spawn apart
    twins = fault and not args.video
    events = sum(base.event_manager.active_terms.values(), [])
    inj = {
        k: base.event_manager.get_term_cfg(name).func
        for k, name in (("motor", "motor_fault"), ("slip", "slip"), ("stuck", "foot_stuck"))
        if name in events
    }
    injector = inj.get(args.case)
    friction = base.event_manager.get_term_cfg("foot_friction").func if "foot_friction" in events else None
    # leg of every joint (by the foot's leg prefix, e.g. "FL" / "LF") for the per-foot motor label
    prefixes = [f.split("_")[0] for f in feet]
    joint_leg = torch.tensor(
        [next(i for i, p in enumerate(prefixes) if j.startswith(p)) for j in robot.joint_names], device=device
    )

    spawn = terrain.flat_patches["spawn"].flatten(0, 1)
    centers = terrain.terrain_origins.reshape(-1, 3)[:, :2]
    half = 0.5 * base.cfg.scene.terrain.terrain_generator.size[0]
    type_of_tile = torch.tensor([types.index(name) for name, _ in tiles], device=device)
    tiles_of_type = [torch.nonzero(type_of_tile == k).squeeze(1) for k in range(len(types))]
    if fault:
        # spawn only near the map center, so a round's walk (~45 m) stays on the gentle tiles
        lattice_centers = centers[: len(tiles)]
        mid = 0.5 * (lattice_centers.min(dim=0).values + lattice_centers.max(dim=0).values)
        near = (lattice_centers - mid).norm(dim=1) <= 1.6 * 2 * half
        tiles_of_type = [t[near[t]] for t in tiles_of_type]
    rows = torch.arange(n, device=device)
    m = n // 2 if twins else n
    if twins:
        assert n % 2 == 0, "fault cases need an even num_envs"
        d = robot.data
        robot.set_masses_index(masses=_t(d.body_mass)[:m].clone(), env_ids=rows[m:])
        robot.set_inertias_index(inertias=_t(d.body_inertia)[:m].clone(), env_ids=rows[m:])
        robot.set_coms_index(coms=_t(d.body_com_pose_b)[:m].clone(), env_ids=rows[m:])
        actuator = robot.actuators[spec["actuator"]]
        memory = [
            getattr(actuator, a) for a in ("sea_hidden_state_per_env", "sea_cell_state_per_env") if hasattr(actuator, a)
        ]

    pre, post = round(args.pre / dt), round(args.post / dt)
    num_steps = round(args.seconds / dt)
    first_ok = round((args.pre + SETTLE_S) / dt)
    window = round(args.stall_window / dt)
    stall_from = round(SETTLE_S / dt) + window
    cos_tilt = math.cos(math.radians(args.tilt_deg))
    # per type at most twice the even share: types that rarely fail (boxes, stairs) cannot hold the run up
    quota = args.target if args.keep_kind else math.ceil(2 * args.target / len(types))

    fields = (
        [f"pos_{a}" for a in "xyz"]
        + [f"quat_w_{a}" for a in "wxyz"]
        + [f"lin_vel_b_{a}" for a in "xyz"]
        + [f"ang_vel_b_{a}" for a in "xyz"]
        + [f"gravity_b_{a}" for a in "xyz"]
        + [f"joint_pos_{j}" for j in robot.joint_names]
        + [f"joint_vel_{j}" for j in robot.joint_names]
        + [f"torque_{j}" for j in robot.joint_names]
        + [f"action_{j}" for j in robot.joint_names]
        + [f"command_{a}" for a in ("vx", "vy", "wz")]
        + [f"foot_force_w_{f}_{a}" for f in feet for a in "xyz"]
        + [f"contact_{f}" for f in feet]
        + ["base_contact", "tilt_deg", "speed_along_cmd"]
        + [f"fault_{f}_{k}" for f in feet for k in FAULTS]
    )
    dim = len(fields)

    h5 = None
    if not args.video:
        import h5py  # noqa: PLC0415

        h5 = h5py.File(os.path.join(args.out, f"{args.case}.h5"), "w")
        h5.attrs.update(
            fields=list(fields),
            types=list(types),
            feet=list(feet),
            joint_names=list(robot.joint_names),
            default_joint_pos=_t(robot.data.default_joint_pos)[0].cpu().numpy(),
            dt=dt,
            pre_steps=pre,
            robot=args.robot,
            case=args.case,
            policy=str(resume_path),
            complete=False,
        )
    shards, stats = 0, {"rounds": 0, "robots": 0, "kept": 0, "failed": 0, "early": 0, "late": 0, "off_lattice": 0}
    per_type = [0] * len(types)
    kinds_total = np.zeros(3, dtype=np.int64)
    nominal_kinds = np.zeros(3, dtype=np.int64)
    start = time.time()
    rng = torch.Generator(device=device).manual_seed(int(base.cfg.seed or 0))
    while (stats["rounds"] < args.rounds) if args.video else (stats["kept"] < args.target):
        if (time.time() - start) / 60.0 > args.max_minutes:
            print("time limit reached", flush=True)
            break
        need = [k for k in range(len(types)) if per_type[k] < quota] if not (fault or deploy) else list(range(len(types)))
        pick = torch.tensor(need, device=device)[torch.randint(len(need), (n,), device=device, generator=rng)]
        env_tile = torch.empty(n, dtype=torch.long, device=device)
        for k in need:
            sel = (pick == k).nonzero().squeeze(1)
            choice = torch.randint(len(tiles_of_type[k]), (len(sel),), device=device, generator=rng)
            env_tile[sel] = tiles_of_type[k][choice]
        points = torch.randint(spawn.shape[1], (n,), device=device, generator=rng)
        if twins:
            env_tile[m:], points[m:] = env_tile[:m], points[:m]
        if args.video_type:
            k_type = types.index(args.video_type[stats["rounds"] % len(args.video_type)])
            env_tile[0] = tiles_of_type[k_type][
                torch.randint(len(tiles_of_type[k_type]), (1,), generator=rng, device=device)
            ]
        terrain.env_origins[:] = spawn[env_tile, points]
        origin = terrain.env_origins.clone()

        record = torch.empty(num_steps, n, dim, dtype=torch.float16, device=device)
        fail_step = torch.full((n,), -1, dtype=torch.long, device=device)
        fail_kind = torch.zeros(n, dtype=torch.long, device=device)
        v_hist = torch.zeros(window, n, device=device)
        env.reset()
        obs = env.get_observations()
        cmd_term = base.command_manager.get_term("base_velocity")
        if twins:
            d = robot.data
            cmd_term.vel_command_b[m:] = cmd_term.vel_command_b[:m]
            robot.write_root_pose_to_sim_index(root_pose=_t(d.root_link_pose_w)[:m].clone(), env_ids=rows[m:])
            robot.write_root_velocity_to_sim_index(root_velocity=_t(d.root_com_vel_w)[:m].clone(), env_ids=rows[m:])
            robot.write_joint_position_to_sim_index(position=_t(d.joint_pos)[:m].clone(), env_ids=rows[m:])
            robot.write_joint_velocity_to_sim_index(velocity=_t(d.joint_vel)[:m].clone(), env_ids=rows[m:])
            if friction is not None:
                from newton import ModelFlags

                friction.foot_friction[m:] = friction.foot_friction[:m].clone()
                view = wp.to_torch(friction._friction_binding)
                view[m:] = view[:m].clone()
                base.sim.backend_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
            if args.case == "motor":
                injector.fault_type[m:], injector.onset_step[m:] = 0, -1
            elif args.case == "stuck":
                injector.mode[m:], injector.onset_step[m:] = 0, -1
            else:
                injector.enabled[m:] = False
            obs = env.get_observations()
            for key in obs.keys():
                obs[key][m:] = obs[key][:m]
        writer = video_writer(args, stats["rounds"]) if args.video else None
        with torch.inference_mode():
            for k in range(num_steps):
                if twins:
                    if args.case == "motor":
                        # before the onset only: the joint is healthy again after the fault, but the pair has split
                        healthy = (injector.actuator.health[:m] == 1.0).all(dim=1)
                        healthy &= base.episode_length_buf[:m] < injector.onset_step[:m]
                    elif args.case == "stuck":
                        healthy = injector.stuck_step[:m] < 0
                    else:
                        healthy = injector.slip_step[:m] < 0
                    lead = healthy.nonzero().squeeze(1)
                    if len(lead):
                        twin = lead + m
                        d = robot.data
                        robot.write_root_pose_to_sim_index(root_pose=_t(d.root_link_pose_w)[lead].clone(), env_ids=twin)
                        robot.write_root_velocity_to_sim_index(
                            root_velocity=_t(d.root_com_vel_w)[lead].clone(), env_ids=twin
                        )
                        robot.write_joint_position_to_sim_index(position=_t(d.joint_pos)[lead].clone(), env_ids=twin)
                        robot.write_joint_velocity_to_sim_index(velocity=_t(d.joint_vel)[lead].clone(), env_ids=twin)
                        for x in memory:
                            x[:, twin] = x[:, lead]
                        for key in obs.keys():
                            obs[key][twin] = obs[key][lead]
                obs, _, dones, _ = env.step(policy(obs))
                policy.reset(dones)
                d = robot.data
                gravity = _t(d.projected_gravity_b)
                lin_vel = _t(d.root_lin_vel_b)
                normal = _t(sensor.data.net_normal_forces_w_history)[:, :, base_id].norm(dim=-1).amax(dim=1).amax(dim=1)
                contact = normal > 1.0
                forces = sensor.data.net_forces_w
                forces = _t(forces if forces is not None else sensor.data.net_normal_forces_w)[:, foot_ids]
                cmd = base.command_manager.get_command("base_velocity")
                along = (lin_vel[:, :2] * cmd[:, :2]).sum(dim=1) / cmd[:, :2].norm(dim=1).clamp(min=1e-6)
                v_hist[k % window] = along
                speed = v_hist.mean(dim=0)
                labels = torch.zeros(n, len(feet), len(FAULTS), device=device)
                if "motor" in inj:
                    weak = 1.0 - inj["motor"].actuator.health
                    labels[:, :, 0] = torch.zeros(n, len(feet), device=device).scatter_reduce(
                        1, joint_leg[inj["motor"].columns].expand(n, -1), weak, "amax"
                    )
                if "slip" in inj:
                    labels[:, :, 1] = inj["slip"].active.float()
                if "stuck" in inj:
                    stuck = (inj["stuck"].state == 1) & (inj["stuck"].mode > 0)
                    labels[rows, inj["stuck"].foot, 2] = stuck.float()
                cols = [
                    _t(d.root_pos_w) - origin,
                    _t(d.root_quat_w),
                    lin_vel,
                    _t(d.root_ang_vel_b),
                    gravity,
                    _t(d.joint_pos),
                    _t(d.joint_vel),
                    _t(d.applied_torque),
                    base.action_manager.action,
                    cmd,
                    forces.flatten(1),
                    (forces.norm(dim=-1) > 1.0).float(),
                    contact.float().unsqueeze(1),
                    torch.rad2deg(torch.acos((-gravity[:, 2]).clamp(-1.0, 1.0))).unsqueeze(1),
                    speed.unsqueeze(1),
                    labels.flatten(1),
                ]
                record[k] = torch.cat(cols, dim=1).to(torch.float16)
                fall = (-gravity[:, 2] < cos_tilt) & contact
                stall = (speed < args.stall_speed) & (k + 1 >= stall_from)
                new = (fail_step < 0) & (fall | stall)
                fail_step[new] = k
                fail_kind[new] = torch.where(fall[new], 1, 2)
                if writer is not None and k % 2 == 0:
                    target = _t(d.root_pos_w)[0]
                    base.sim.set_camera_view(
                        tuple((target + torch.tensor(args.eye, device=device)).tolist()), tuple(target.tolist())
                    )
                    base.sim.render()
                    frame = np.ascontiguousarray(np.asarray(writer.viz.render_rgb_array())[..., :3])
                    writer.send(frame)

        if writer is not None:
            writer.close()
            stats["rounds"] += 1
            meta = {f"{k}_step": int(v) for k, v in video_events(inj).items()}
            np.savez(
                os.path.join(args.out, f"round_{stats['rounds'] - 1:03d}.npz"),
                data=record[:, 0].cpu().numpy(),
                fields=np.array(fields),
                feet=np.array(feet),
                joint_names=np.array(robot.joint_names),
                default_joint_pos=_t(robot.data.default_joint_pos)[0].cpu().numpy(),
                dt=dt,
                frame_stride=2,
                fail_step=int(fail_step[0]),
                fail_kind=int(fail_kind[0]),
                tile_type=types[int(type_of_tile[env_tile[0]])] if int(env_tile[0]) < len(tiles) else "",
                **meta,
            )
            print(
                f"video round {stats['rounds']}: fail step {int(fail_step[0])} kind {int(fail_kind[0])}, {meta}",
                flush=True,
            )
            del record
            continue

        stats["rounds"] += 1
        stats["robots"] += m
        stats["failed"] += int((fail_step[:m] >= 0).sum())
        if fault:
            # record index k holds the state after episode step k + 1; the injectors' steps are the episode step of
            # the first observation that saw the fault
            if args.case == "motor":
                event = injector.onset_step.clone()
            elif args.case == "stuck":
                event = injector.stuck_step.clone()
            else:
                event = injector.slip_step.clone()
            event = event - 1
            ok = (event >= first_ok) & (event + post <= num_steps) & (rows < m)
            ok &= (fail_step < 0) | (fail_step >= event)
            stats["early"] += int(((rows < m) & (event >= 0) & (event < first_ok)).sum())
            stats["late"] += int(((rows < m) & (event + post > num_steps)).sum())
        elif deploy:
            event = torch.zeros(n, dtype=torch.long, device=device)
            ok = torch.ones(n, dtype=torch.bool, device=device)
        else:
            failed = fail_step >= 0
            if args.case == "terrain_ok":
                # a random window of a robot that does not fail in it nor within 2 s after it
                event = torch.randint(first_ok, num_steps - post + 1, (n,), device=device, generator=rng)
                idx = event
            else:
                event = fail_step
                idx = fail_step.clamp(min=0)
            pos = record[idx, rows, :2].float() + origin[:, :2]
            dist = (pos.unsqueeze(1) - centers.unsqueeze(0)).abs().amax(dim=2)
            nearest = dist.argmin(dim=1)
            on_lattice = (dist.min(dim=1).values < half) & (nearest < len(tiles))
            fail_tile = torch.where(on_lattice, nearest, -1)
            early = failed & (fail_step < first_ok)
            late = failed & (fail_step + post > num_steps)
            if args.case == "terrain_ok":
                ok = (~failed | (fail_step >= event + post + round(2.0 / dt))) & on_lattice
            else:
                ok = failed & ~early & ~late & on_lattice
                if args.keep_kind:
                    ok &= fail_kind == (1 if args.keep_kind == "fall" else 2)
                stats["early"] += int(early.sum())
                stats["late"] += int(late.sum())
                stats["off_lattice"] += int((failed & ~early & ~late & ~on_lattice).sum())

        keep = []
        for e in ok.nonzero().squeeze(1).tolist():
            if stats["kept"] + len(keep) >= args.target:
                break
            if not (fault or deploy):
                k_type = types.index(tiles[int(fail_tile[e])][0])
                if per_type[k_type] >= quota:
                    continue
                per_type[k_type] += 1
            keep.append(e)
        if keep:
            ids = torch.tensor(keep, device=device)
            ev = event[ids]
            steps = ev.unsqueeze(1) + torch.arange(-pre, post, device=device).unsqueeze(0)
            meta = {
                "env": ids.cpu().numpy(),
                "round": np.full(len(keep), stats["rounds"] - 1),
                "event_time": ((ev + 1) * dt).cpu().numpy(),
                "fail_time": torch.where(fail_step[ids] >= 0, (fail_step[ids] + 1) * dt, -1.0).cpu().numpy(),
                "fail_kind": fail_kind[ids].cpu().numpy(),
                "start_tile": env_tile[ids].cpu().numpy(),
                "command": base.command_manager.get_command("base_velocity")[ids].cpu().numpy(),
            }
            out = {"data": record[steps, ids.unsqueeze(1)].cpu().numpy()}
            if fault:
                twin = ids + m
                out["data_nominal"] = record[steps, twin.unsqueeze(1)].cpu().numpy()
                meta["nominal_fail_time"] = (
                    torch.where(fail_step[twin] >= 0, (fail_step[twin] + 1) * dt, -1.0).cpu().numpy()
                )
                meta["nominal_fail_kind"] = fail_kind[twin].cpu().numpy()
                last = (ev - 1).clamp(min=0)
                gap = (record[last, ids, :19].float() - record[last, twin, :19].float()).abs().amax(dim=1)
                meta["onset_gap"] = gap.cpu().numpy()
                if args.case == "motor":
                    meta["fault_joint"] = injector.columns[injector.fault_column[ids]].cpu().numpy()
                    meta["health"] = injector.severity[ids].cpu().numpy()
                elif args.case == "stuck":
                    meta["fault_foot"] = injector.foot[ids].cpu().numpy()
                    meta["stuck_mode"] = injector.mode[ids].cpu().numpy()
                    esc = injector.escape_step[ids]
                    meta["escape_time"] = torch.where(esc >= 0, esc * dt, -1.0).cpu().numpy()
                else:
                    meta["fault_foot"] = injector.first_foot[ids].cpu().numpy()
                    meta["slip_count"] = injector.count[ids].cpu().numpy()
            elif deploy:
                meta["start_type"] = type_of_tile[env_tile[ids]].cpu().numpy()
            else:
                meta["fail_tile"] = fail_tile[ids].cpu().numpy()
                meta["fail_type"] = type_of_tile[fail_tile[ids]].cpu().numpy()
            for key, arr in {**out, **meta}.items():
                append_h5(h5, key, np.asarray(arr))
            h5.flush()
            shards += 1
            stats["kept"] += len(keep)
            kinds_total += np.bincount(meta["fail_kind"], minlength=3)
            if fault:
                nominal_kinds += np.bincount(meta["nominal_fail_kind"], minlength=3)
        del record
        print(
            f"round {stats['rounds']}: kept {stats['kept']}"
            + (f" ({', '.join(f'{t} {c}' for t, c in zip(types, per_type))})" if not fault else "")
            + f"; {json.dumps(stats)}; {(time.time() - start) / 60.0:.1f} min",
            flush=True,
        )
        lines = [
            f"robot {args.robot}, case {args.case}, policy {resume_path}",
            f"{stats['kept']} sequences from {shards} rounds in {args.case}.h5, {args.pre:g} s before + "
            f"{args.post:g} s after the "
            f"{'fault' if fault else 'failure'}, dt {dt:g} s; cmd vx U{tuple(args.vx)}, wz +-{args.wz:g}",
            f"fall: tilt > {args.tilt_deg:g} deg with base contact; stall: speed along the command over "
            f"{args.stall_window:g} s < {args.stall_speed:g} m/s",
            f"failures of the kept: none {kinds_total[0]}, fall {kinds_total[1]}, stall {kinds_total[2]}",
        ]
        if fault:
            lines.append(f"their twins: none {nominal_kinds[0]}, fall {nominal_kinds[1]}, stall {nominal_kinds[2]}")
        else:
            lines.append("per type: " + ", ".join(f"{t} {c}" for t, c in zip(types, per_type)))
        lines.append("stats " + json.dumps(stats))
        with open(os.path.join(args.out, f"{args.case}_summary.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
    if h5 is not None:
        h5.attrs["complete"] = True
        h5.close()


if __name__ == "__main__":
    main()
