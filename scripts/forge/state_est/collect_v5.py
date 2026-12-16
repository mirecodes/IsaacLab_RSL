# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Data v5 (2026-12-07, results/reports/state_est/20261205_fail_risk_gp "Plan: data v5"): falls and matched
no-failure sequences of a default locomotion policy, even over terrain groups, with the difficulty raised in stages.

One run collects one fault row pair (``--fault none | motor | slip | stuck``): leads that **fall** and leads that do
**not fail**, per terrain group. Built on ``collect.py`` (same records, fields, fall test and twins; that file is
shared with other work and left unchanged). Differences:

* **Groups**: the lattice map's 9 types as 6 groups; the four stair kinds are one group ``stairs`` (the user, 12-07).
* **Levels**: per type the main parameter (rough amplitude, rough_discrete step, large_steps / boxes / grid_steps /
  stairs height) is moved to the first lattice axis; ``--extend`` values continue its last step above the trained
  range (levels >= the trained count are "extended"). The map is laid out by difficulty in rings (level / (trained
  levels - 1), all types interleaved; easiest at the centre), so a robot that walks off its tile stays near its
  difficulty.
* **Stages** (the user: start easy, raise like a curriculum, not the hardest tiles only): every group starts at level
  0. Leads spawn on the tiles of their group's current level. After each ``--stage_minutes`` of rounds, a group
  whose falls plus its current rate over the remaining time would miss ``--target`` moves one level up. Earlier data
  are kept.
* **Outcomes**: ``fall`` = the first failure is a fall (tilt above ``--tilt_deg`` with base contact), inside the
  window; ``none`` = no failure in the window nor 2 s after. Stalls are not kept (v4 ``stall.h5`` holds them).
  Level and group are those of the tile under the robot at the event (fall step, or window step for ``none``).
* **Matched negatives**: a ``none`` sequence is kept only while its (group, level) has fewer ``none`` than falls,
  so falls and non-failures of a group share one difficulty mix.
* **Command schedule**: piecewise constant, redrawn every ``U(--hold)`` s: 0 with ``--p_zero``, else
  ``v_x ~ U(--vx)``, ``omega_z ~ U(-wz, wz)``. A stall needs the command at >= 0.3 m/s through its window.
* **Faults** on the whole lattice map (v4: gentle rough only), leads + fault-free twins as ``collect.py``; the window
  is centred on the fault onset; for ``none`` it is centred on the fall or on a random step.

``--survey`` (2026-12-10, results/reports/state_est/20261210_terrain_failure_survey; fault ``none`` only): robots
spawn on every level of their group at once (no stages), stalls are kept as outcome 2 (up to ``--target`` per group),
and two datasets are added: ``root_pos_w`` (world position, float32; ``data`` holds it relative to a spawn point that
is not stored) and ``extra`` (attribute ``extra_fields``: per foot the position relative to the base, the velocity,
calf and thigh contact force, and the foot-ray heights = foot height above the ground under and around the foot).
``--group <name>`` builds a map of that terrain group only (see ``difficulty_layout``) and drops every window in which
the robot leaves the tiles (counted as ``off_lattice``), so a sequence never crosses into another terrain.

Fall collection (the ``--survey`` path) moved to ``scripts/forge/surveillance/collect_falls.py`` on 2026-12-16; this
file is kept unchanged otherwise.

Writes ``<out>/<fault>.h5`` (``data``, for faults ``data_nominal``; rows ``outcome``, ``group``, ``level``,
``extended``, ``spawn_group``, ``spawn_level``, ``tile``, ``round``, ``env``, ``event_time``, ``fail_time``,
``fail_kind``, fault details) and ``<out>/<fault>_summary.txt`` (falls and non-failures per group and level)::

    euler enqueue v5_a2_none -- python scripts/forge/state_est/collect_v5.py --robot a2 --fault none \\
        --task IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Fast-Blind-Hip --checkpoint <model.pt> \\
        --out logs/state_est/v5/a2
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collect import FAULTS, ROBOTS, SETTLE_S, _t, append_h5  # noqa: E402

STAIR_KINDS = ("stairs", "open_stairs", "ledged_stairs", "random_stairs")
GROUPS = ("rough", "rough_discrete", "large_steps", "boxes", "grid_steps", "stairs")
MAIN_KEY = {"rough": "amplitude", "rough_discrete": "step", "large_steps": "height", "boxes": "height"}
"""Main difficulty parameter per type (others: ``height``)."""
STALL_MIN_CMD = 0.3
"""[m/s] A stall counts only while the commanded speed stays at least this through the stall window."""


def group_of(name: str) -> str:
    return "stairs" if name in STAIR_KINDS else name


def level_lattices(sub_terrains, extend: int) -> dict[str, int]:
    """In place: each type's main parameter first (slowest axis), ``extend`` values added past its last with the same
    step. Returns the trained level count per type."""
    trained = {}
    for name, cfg in sub_terrains.items():
        key = MAIN_KEY.get(name, "height")
        values = tuple(cfg.lattice[key])
        step = values[-1] - values[-2]
        trained[name] = len(values)
        values += tuple(values[-1] + step * (i + 1) for i in range(extend))
        cfg.lattice = {key: values, **{k: v for k, v in cfg.lattice.items() if k != key}}
    return trained


def difficulty_layout(
    terrains, generator, extend: int, group: str | None = None, min_tiles: int = 196
) -> tuple[list, dict[str, int]]:
    """In place: the map laid out by difficulty. Returns its tiles ``(type, lattice index)`` and the trained level counts.

    Tiles are ranked by level / (trained levels - 1), types interleaved, and placed in rings from the centre
    (easiest) outwards, so a robot that walks off its tile lands on tiles of about its own difficulty (smoke 12-07:
    in type order every type's level 0 sat next to the previous type's extended levels; in rows the easiest band sat
    on the map edge). The generator calls the patched module function to place its tiles.

    ``group``: a map of that terrain group only (survey_v1: 63 % of the robots were on another group's tile at the
    event). A second lattice axis is repeated (each tile a new random draw) until the map has ``min_tiles`` tiles,
    as ``collect.gentle_rough`` does: one group alone has as few as 24 tiles (40 m), less than a robot walks in a round.
    """
    if group:
        for name in [k for k in generator.sub_terrains if group_of(k) != group]:
            del generator.sub_terrains[name]
    trained = level_lattices(generator.sub_terrains, extend)
    if group:
        count = sum(math.prod(len(v) for v in c.lattice.values()) for c in generator.sub_terrains.values())
        for cfg in generator.sub_terrains.values():
            key = list(cfg.lattice)[1]  # level_lattices put the level axis first
            cfg.lattice = {**cfg.lattice, key: tuple(cfg.lattice[key]) * math.ceil(min_tiles / count)}
    assert generator.class_type.__module__ == terrains.__name__, "the generator would not use the reordered tiles"
    order = {name: i for i, name in enumerate(generator.sub_terrains)}
    plain_tiles = terrains.lattice_tiles

    def by_difficulty(sub) -> list:
        ranked = sorted(plain_tiles(sub), key=lambda t: (t[1][0] / max(trained[t[0]] - 1, 1), order[t[0]], t[1]))
        rows, cols = terrains.lattice_grid_shape(len(ranked))
        ring = lambda i: math.hypot(i // cols - (rows - 1) / 2, i % cols - (cols - 1) / 2)  # noqa: E731
        placed = [None] * len(ranked)
        for tile, cell in zip(ranked, sorted(range(len(ranked)), key=ring)):
            placed[cell] = tile
        return placed

    terrains.lattice_tiles = by_difficulty
    tiles = terrains.lattice_tiles(generator.sub_terrains)
    generator.num_rows, generator.num_cols = terrains.lattice_grid_shape(len(tiles))
    return tiles, trained


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", required=True, choices=tuple(ROBOTS))
    parser.add_argument("--fault", required=True, choices=("none",) + FAULTS)
    parser.add_argument("--out", required=True)
    parser.add_argument("--target", type=int, default=None, help="Falls per group (none 1500, faults 750).")
    parser.add_argument("--extend", type=int, default=3, help="Levels added above the trained range per type.")
    parser.add_argument("--stage_minutes", type=float, default=20.0, help="Collection time per stage [min].")
    parser.add_argument("--pre", type=float, default=15.0)
    parser.add_argument("--post", type=float, default=15.0)
    parser.add_argument("--seconds", type=float, default=None, help="Round length [s] (none 60, faults 35).")
    parser.add_argument("--vx", type=float, nargs=2, default=(0.0, 1.5))
    parser.add_argument("--wz", type=float, default=0.2)
    parser.add_argument("--p_zero", type=float, default=0.25, help="Share of zero commands in the schedule.")
    parser.add_argument("--hold", type=float, nargs=2, default=(3.0, 6.0), help="Command hold time range [s].")
    parser.add_argument("--tilt_deg", type=float, default=45.0)
    parser.add_argument("--stall_speed", type=float, default=0.1)
    parser.add_argument("--stall_window", type=float, default=2.0)
    parser.add_argument("--onset", type=float, nargs=2, default=(16.0, 18.0))
    parser.add_argument("--health", type=float, nargs=2, default=(0.0, 0.6))
    parser.add_argument("--motor_s", type=float, default=4.0)
    parser.add_argument("--slip_p", type=float, default=0.0125)
    parser.add_argument("--slip_mu", type=float, nargs=2, default=(0.05, 0.15))
    parser.add_argument("--slip_max_s", type=float, default=1.0, help="Longest single slip [s].")
    parser.add_argument("--max_minutes", type=float, default=170.0)
    parser.add_argument(
        "--survey",
        action="store_true",
        help="Terrain failure survey (fault none only): spawn on every level, keep stalls (outcome 2), and write the"
        " world position (root_pos_w) and the per-foot extras (extra) that render_survey.py and the indicators need.",
    )
    parser.add_argument(
        "--group",
        choices=GROUPS,
        default=None,
        help="With --survey: a map of this terrain group only; windows that leave the map are dropped.",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="With --survey: keep the task's training pushes (base_external_force_torque) and record when one is on"
        " (extra field push_active), so that a fall after a push can be told from a terrain fall.",
    )
    args, argv = parser.parse_known_args()
    assert args.survey or not args.push, "--push needs --survey"
    assert not args.survey or args.fault == "none", "--survey is a fault-free collection"
    assert args.survey or not args.group, "--group needs --survey"
    fault = args.fault != "none"
    args.target = args.target or (750 if fault else 1500)
    args.seconds = args.seconds or (args.onset[1] + args.post + 2.0 if fault else 60.0)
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
    # play mode removed the push event: take it from the training configuration, built before the layout is patched
    push_event = type(env_cfg)().events.base_external_force_torque if args.push else None
    tiles, trained = difficulty_layout(terrains, generator, args.extend, args.group)
    if args_cli.num_envs is None:
        args_cli.num_envs = 2048  # the 11 GB 2080 Ti holders (a 512-robot smoke next to another run ran out)
    onset = tuple(args.onset)
    if args.fault == "motor":
        add_motor_faults(
            env_cfg,
            MotorFaultInjectorCfg(
                p_fault=1.0,
                fault_types={"power_loss": 1.0},
                power_loss_health=tuple(args.health),
                onset_time_s=onset,
                duration_s=(args.motor_s, args.motor_s),
            ),
            actuator=spec["actuator"],
        )
    elif args.fault == "stuck":
        add_foot_stuck(
            env_cfg,
            FootStuckInjectorCfg(
                p_stuck=1.0,
                feet=spec["feet"],
                calves=spec["calves"],
                onset_time_s=onset,
                escape_cone_angle_deg=20.0,
                escape_force=(50.0, 150.0),
            ),
        )
    elif args.fault == "slip":
        add_slip(
            env_cfg,
            SlipInjectorCfg(
                feet=spec["feet"],
                onset_time_s=onset,
                p_touchdown=args.slip_p,
                mu_range=tuple(args.slip_mu),
                max_duration_s=args.slip_max_s,
            ),
        )

    with launch_simulation(env_cfg, args_cli):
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
            if args.push and name == "base_external_force_torque":
                assert push_event is not None, "--push: the task has no push event"
                env_cfg.events.base_external_force_torque = push_event
            elif hasattr(env_cfg.events, name):
                setattr(env_cfg.events, name, None)
        for name in ("base_contact", "physics_blowup", "time_out"):
            if hasattr(env_cfg.terminations, name):
                setattr(env_cfg.terminations, name, None)
        ranges = env_cfg.commands.base_velocity.ranges
        ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z = tuple(args.vx), (0.0, 0.0), (-args.wz, args.wz)
        env_cfg.commands.base_velocity.heading_command = False
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
        env_cfg.commands.base_velocity.resampling_time_range = (1.0e6, 1.0e6)  # the schedule below sets it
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
            collect(args, spec, env, policy, tiles, trained, resume_path)
        finally:
            close_env(env)


def collect(args, spec, env, policy, tiles, trained, resume_path) -> None:  # noqa: C901
    base = env.unwrapped
    robot, terrain = base.scene["robot"], base.scene.terrain
    sensor = base.scene.sensors["contact_forces"]
    device, n, dt = base.device, base.num_envs, base.step_dt
    os.makedirs(args.out, exist_ok=True)
    feet = spec["feet"]
    base_id = sensor.find_bodies(spec["base"])[0]
    foot_ids = sensor.find_bodies(feet, preserve_order=True)[0]
    fault = args.fault != "none"
    events = sum(base.event_manager.active_terms.values(), [])
    inj = {
        k: base.event_manager.get_term_cfg(name).func
        for k, name in (("motor", "motor_fault"), ("slip", "slip"), ("stuck", "foot_stuck"))
        if name in events
    }
    injector = inj.get(args.fault)
    friction = base.event_manager.get_term_cfg("foot_friction").func if "foot_friction" in events else None
    prefixes = [f.split("_")[0] for f in feet]
    joint_leg = torch.tensor(
        [next(i for i, p in enumerate(prefixes) if j.startswith(p)) for j in robot.joint_names], device=device
    )

    # tiles: group, level (main parameter index, the first lattice axis), extended flag
    spawn = terrain.flat_patches["spawn"].flatten(0, 1)
    centers = terrain.terrain_origins.reshape(-1, 3)[:, :2]
    half = 0.5 * base.cfg.scene.terrain.terrain_generator.size[0]
    G = len(GROUPS)
    tile_group = torch.tensor([GROUPS.index(group_of(t)) for t, _ in tiles], device=device)
    tile_level = torch.tensor([idx[0] for _, idx in tiles], device=device)
    tile_ext = torch.tensor([idx[0] >= trained[t] for t, idx in tiles], device=device)
    n_levels = [int(tile_level[tile_group == g].max()) + 1 if (tile_group == g).any() else 0 for g in range(G)]
    L = max(n_levels)
    tiles_at = [[torch.nonzero((tile_group == g) & (tile_level == lv)).squeeze(1) for lv in range(L)] for g in range(G)]

    survey = args.survey
    if survey:
        # per foot: position relative to the base and velocity (world axes), calf and thigh contact force, and the
        # foot-ray heights (foot height above the ground under the foot and on the circle around it)
        foot_body = robot.find_bodies(feet, preserve_order=True)[0]
        thighs = [c.replace("calf", "thigh").replace("SHANK", "THIGH") for c in spec["calves"]]
        calf_ids = sensor.find_bodies(spec["calves"], preserve_order=True)[0]
        thigh_ids = sensor.find_bodies(thighs, preserve_order=True)[0]
        scanners = [base.scene.sensors[f"foot_scanner_{f.split('_')[0]}"] for f in feet]
        stalls = np.zeros((G, L), dtype=np.int64)
        # ponytail: reads the push term's private on/off flag; store force and torque too if the size matters
        push = base.event_manager.get_term_cfg("base_external_force_torque").func if args.push else None

    rows = torch.arange(n, device=device)
    m = n // 2 if fault else n
    if fault:
        assert n % 2 == 0, "fault runs need an even num_envs"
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
    after = round(2.0 / dt)
    cos_tilt = math.cos(math.radians(args.tilt_deg))
    hold_lo, hold_hi = (round(h / dt) for h in args.hold)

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

    import h5py  # noqa: PLC0415

    h5 = h5py.File(os.path.join(args.out, f"{args.fault}.h5"), "w")
    h5.attrs.update(
        fields=list(fields),
        groups=list(GROUPS),
        types=list(dict.fromkeys(t for t, _ in tiles)),
        trained_levels=json.dumps(trained),
        feet=list(feet),
        joint_names=list(robot.joint_names),
        default_joint_pos=_t(robot.data.default_joint_pos)[0].cpu().numpy(),
        dt=dt,
        pre_steps=pre,
        robot=args.robot,
        case=args.fault,
        policy=str(resume_path),
        args=json.dumps(vars(args)),
        complete=False,
    )
    if survey:
        # render_survey.py checks its regenerated map against these
        h5.create_dataset("terrain_origins", data=terrain.terrain_origins.reshape(-1, 3).cpu().numpy())
    level = [0] * G
    falls = np.zeros((G, L), dtype=np.int64)
    nones = np.zeros((G, L), dtype=np.int64)
    stage_falls, stage_rounds, round_minutes = np.zeros(G), 0, []
    history = []  # (round, group, level) when a group moved up
    stats = {"rounds": 0, "robots": 0, "fall": 0, "stall": 0, "kept_fall": 0, "kept_none": 0, "off_lattice": 0}
    start = time.time()
    rng = torch.Generator(device=device).manual_seed(int(base.cfg.seed or 0))

    def rand(*size):
        return torch.rand(*size, device=device, generator=rng)

    while True:
        active = [g for g in range(G) if n_levels[g] and falls[g].sum() < args.target]
        elapsed = (time.time() - start) / 60.0
        if not active or elapsed > args.max_minutes:
            print("done" if not active else "time limit reached", flush=True)
            break
        t0 = time.time()
        # spawn: leads evenly over the active groups, on their current level's tiles
        pick = torch.tensor(active, device=device)[torch.randint(len(active), (m,), device=device, generator=rng)]
        env_tile = torch.empty(n, dtype=torch.long, device=device)
        for g in active:
            sel = (pick == g).nonzero().squeeze(1)
            pool = torch.cat(tiles_at[g]) if survey else tiles_at[g][level[g]]
            env_tile[sel] = pool[torch.randint(len(pool), (len(sel),), device=device, generator=rng)]
        points = torch.randint(spawn.shape[1], (n,), device=device, generator=rng)
        if fault:
            env_tile[m:], points[m:] = env_tile[:m], points[:m]
        terrain.env_origins[:] = spawn[env_tile, points]
        origin = terrain.env_origins.clone()

        record = torch.empty(num_steps, n, dim, dtype=torch.float16, device=device)
        record_x, pos_w = None, torch.empty(num_steps if survey else 0, n, 3, device=device)
        fail_step = torch.full((n,), -1, dtype=torch.long, device=device)
        fail_kind = torch.zeros(n, dtype=torch.long, device=device)
        v_hist = torch.zeros(window, n, device=device)
        c_hist = torch.zeros(window, n, device=device)
        next_change = torch.zeros(n, dtype=torch.long, device=device)
        env.reset()
        obs = env.get_observations()
        cmd_term = base.command_manager.get_term("base_velocity")
        if fault:
            d = robot.data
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
            if args.fault == "motor":
                injector.fault_type[m:], injector.onset_step[m:] = 0, -1
            elif args.fault == "stuck":
                injector.mode[m:], injector.onset_step[m:] = 0, -1
            else:
                injector.enabled[m:] = False
            obs = env.get_observations()
            for key in obs.keys():
                obs[key][m:] = obs[key][:m]
        with torch.inference_mode():
            for k in range(num_steps):
                # command schedule (leads draw, twins copy)
                due = (next_change[:m] <= k).nonzero().squeeze(1)
                if len(due):
                    zero = rand(len(due)) < args.p_zero
                    vx = args.vx[0] + (args.vx[1] - args.vx[0]) * rand(len(due))
                    wz = args.wz * (2 * rand(len(due)) - 1)
                    new = torch.stack([vx, torch.zeros_like(vx), wz], dim=1) * (~zero).float().unsqueeze(1)
                    cmd_term.vel_command_b[due] = new
                    next_change[due] = k + torch.randint(
                        hold_lo, hold_hi + 1, (len(due),), device=device, generator=rng
                    )
                    if fault:
                        cmd_term.vel_command_b[due + m] = new
                        next_change[due + m] = next_change[due]
                if fault:
                    if args.fault == "motor":
                        healthy = (injector.actuator.health[:m] == 1.0).all(dim=1)
                        healthy &= base.episode_length_buf[:m] < injector.onset_step[:m]
                    elif args.fault == "stuck":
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
                all_forces = _t(forces if forces is not None else sensor.data.net_normal_forces_w)
                forces = all_forces[:, foot_ids]
                if survey:
                    foot_pos = _t(d.body_pos_w)[:, foot_body]
                    hits = torch.stack([_t(s.data.ray_hits_w)[..., 2] for s in scanners], dim=1)  # [n, feet, rays]
                    ray = (foot_pos[:, :, 2:3] - hits).nan_to_num(nan=2.0, posinf=2.0, neginf=-2.0).clamp(-2.0, 2.0)
                    x = torch.cat(
                        [
                            (foot_pos - _t(d.root_pos_w).unsqueeze(1)).flatten(1),
                            _t(d.body_lin_vel_w)[:, foot_body].flatten(1),
                            all_forces[:, calf_ids].norm(dim=-1),
                            all_forces[:, thigh_ids].norm(dim=-1),
                            ray.flatten(1),
                        ]
                        + ([push._active.float().unsqueeze(1)] if push is not None else []),
                        dim=1,
                    )
                    if record_x is None:
                        record_x = torch.empty(num_steps, n, x.shape[1], dtype=torch.float16, device=device)
                        h5.attrs["extra_fields"] = (
                            [f"foot_pos_rel_{f}_{a}" for f in feet for a in "xyz"]
                            + [f"foot_vel_w_{f}_{a}" for f in feet for a in "xyz"]
                            + [f"calf_force_{f}" for f in feet]
                            + [f"thigh_force_{f}" for f in feet]
                            + [f"foot_ray_{f}_{i}" for f in feet for i in range(ray.shape[2])]
                            + (["push_active"] if push is not None else [])
                        )
                    record_x[k], pos_w[k] = x.to(torch.float16), _t(d.root_pos_w)
                cmd = base.command_manager.get_command("base_velocity")
                cmd_speed = cmd[:, :2].norm(dim=1)
                along = (lin_vel[:, :2] * cmd[:, :2]).sum(dim=1) / cmd_speed.clamp(min=1e-6)
                v_hist[k % window], c_hist[k % window] = along, cmd_speed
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
                record[k] = torch.cat(
                    [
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
                    ],
                    dim=1,
                ).to(torch.float16)
                fall = (-gravity[:, 2] < cos_tilt) & contact
                stall = (speed < args.stall_speed) & (k + 1 >= stall_from) & (c_hist.amin(dim=0) >= STALL_MIN_CMD)
                new = (fail_step < 0) & (fall | stall)
                fail_step[new] = k
                fail_kind[new] = torch.where(fall[new], 1, 2)

        stats["rounds"] += 1
        stats["robots"] += m
        lead_rows = rows < m
        stats["fall"] += int(((fail_kind == 1) & lead_rows).sum())
        stats["stall"] += int(((fail_kind == 2) & lead_rows).sum())
        failed = fail_step >= 0
        is_stall = torch.zeros_like(failed)  # kept only by --survey
        if fault:
            if args.fault == "motor":
                onset_step = injector.onset_step.clone()
            elif args.fault == "stuck":
                onset_step = injector.stuck_step.clone()
            else:
                onset_step = injector.slip_step.clone()
            event = onset_step - 1
            valid = (event >= first_ok) & (event + post <= num_steps) & lead_rows & (~failed | (fail_step >= event))
            is_fall = valid & (fail_kind == 1) & (fail_step < event + post)
            is_none = valid & (~failed | (fail_step >= event + post + after))
            at = torch.where(is_fall, fail_step, event).clamp(min=0)
        else:
            rand_event = torch.randint(first_ok, num_steps - post + 1, (n,), device=device, generator=rng)
            in_window = (fail_step >= first_ok) & (fail_step + post <= num_steps)
            is_fall = (fail_kind == 1) & in_window
            is_stall = (fail_kind == 2) & in_window if survey else is_stall
            is_none = ~is_fall & ~is_stall & (~failed | (fail_step >= rand_event + post + after))
            event = torch.where(is_fall | is_stall, fail_step, rand_event)
            at = event
        # group and level of the tile under the robot at the event
        pos = record[at, rows, :2].float() + origin[:, :2]
        dist = (pos.unsqueeze(1) - centers.unsqueeze(0)).abs().amax(dim=2)
        nearest = dist.argmin(dim=1)
        on_lattice = (dist.min(dim=1).values < half) & (nearest < len(tiles))
        if args.group:  # the window must stay on the terrain: on a tile at every second of it, not on the flat border
            win = (event + torch.arange(-pre, post, round(1.0 / dt), device=device).unsqueeze(1)).clamp(0, num_steps - 1)
            path = (record[win, rows, :2].float() + origin[:, :2]).cpu()  # [seconds, robots, 2]
            gap = (path.unsqueeze(2) - centers[: len(tiles)].cpu()).abs().amax(dim=3).amin(dim=2)
            on_lattice &= (gap < half).all(dim=0).to(device)
        stats["off_lattice"] += int(((is_fall | is_stall | is_none) & ~on_lattice).sum())
        ev_tile = torch.where(on_lattice, nearest, 0)
        ev_group, ev_level = tile_group[ev_tile].cpu().numpy(), tile_level[ev_tile].cpu().numpy()
        # where the lead stalls happen (group of the tile at the stall)
        st = ((fail_kind == 2) & lead_rows).nonzero().squeeze(1)
        st_pos = record[fail_step[st], st, :2].float() + origin[st, :2]
        st_tile = (st_pos.unsqueeze(1) - centers.unsqueeze(0)).abs().amax(dim=2).argmin(dim=1).clamp(max=len(tiles) - 1)
        stats["stall_by_group"] = (
            np.array(stats.get("stall_by_group", [0] * G)) + np.bincount(tile_group[st_tile].cpu().numpy(), minlength=G)
        ).tolist()
        st_cmd = record[fail_step[st], st, fields.index("command_vx")].float().abs().cpu().numpy()
        stats["stall_by_cmd"] = (  # commanded v_x at the stall: [0.3, 0.5), [0.5, 0.8), [0.8, 1.1), [1.1, 1.5]
            np.array(stats.get("stall_by_cmd", [0] * 4)) + np.histogram(st_cmd, bins=(0.0, 0.5, 0.8, 1.1, 9.0))[0]
        ).tolist()

        keep, outcome = [], []
        fall_ids = (is_fall & on_lattice).nonzero().squeeze(1).tolist()
        for e in fall_ids:
            g, lv = ev_group[e], ev_level[e]
            if falls[g].sum() < args.target:
                falls[g, lv] += 1
                stage_falls[g] += 1
                keep.append(e)
                outcome.append(1)
        for e in (is_stall & on_lattice).nonzero().squeeze(1).tolist():
            g, lv = ev_group[e], ev_level[e]
            if stalls[g].sum() < args.target:
                stalls[g, lv] += 1
                keep.append(e)
                outcome.append(2)
        none_ids = (is_none & on_lattice).nonzero().squeeze(1)
        none_ids = none_ids[torch.randperm(len(none_ids), device=device, generator=rng)].tolist()
        for e in none_ids:
            g, lv = ev_group[e], ev_level[e]
            if nones[g, lv] < falls[g, lv] + (stalls[g, lv] if survey else 0):
                nones[g, lv] += 1
                keep.append(e)
                outcome.append(0)
        if keep:
            ids = torch.tensor(keep, device=device)
            ev = event[ids]
            steps = ev.unsqueeze(1) + torch.arange(-pre, post, device=device).unsqueeze(0)
            meta = {
                "outcome": np.array(outcome, dtype=np.int8),
                "group": ev_group[keep],
                "level": ev_level[keep],
                "extended": tile_ext[ev_tile[ids]].cpu().numpy(),
                "tile": ev_tile[ids].cpu().numpy(),
                "spawn_group": tile_group[env_tile[ids]].cpu().numpy(),
                "spawn_level": tile_level[env_tile[ids]].cpu().numpy(),
                "env": ids.cpu().numpy(),
                "round": np.full(len(keep), stats["rounds"] - 1),
                "event_time": ((ev + 1) * dt).cpu().numpy(),
                "fail_time": torch.where(fail_step[ids] >= 0, (fail_step[ids] + 1) * dt, -1.0).cpu().numpy(),
                "fail_kind": fail_kind[ids].cpu().numpy(),
            }
            out = {"data": record[steps, ids.unsqueeze(1)].cpu().numpy()}
            if survey:
                out["extra"] = record_x[steps, ids.unsqueeze(1)].cpu().numpy()
                out["root_pos_w"] = pos_w[steps, ids.unsqueeze(1)].cpu().numpy()
            if fault:
                twin = ids + m
                out["data_nominal"] = record[steps, twin.unsqueeze(1)].cpu().numpy()
                meta["nominal_fail_time"] = (
                    torch.where(fail_step[twin] >= 0, (fail_step[twin] + 1) * dt, -1.0).cpu().numpy()
                )
                meta["nominal_fail_kind"] = fail_kind[twin].cpu().numpy()
                if args.fault == "motor":
                    meta["fault_joint"] = injector.columns[injector.fault_column[ids]].cpu().numpy()
                    meta["health"] = injector.severity[ids].cpu().numpy()
                elif args.fault == "stuck":
                    meta["fault_foot"] = injector.foot[ids].cpu().numpy()
                    meta["stuck_mode"] = injector.mode[ids].cpu().numpy()
                else:
                    meta["fault_foot"] = injector.first_foot[ids].cpu().numpy()
                    meta["slip_count"] = injector.count[ids].cpu().numpy()
            for key, arr in {**out, **meta}.items():
                append_h5(h5, key, np.asarray(arr))
            h5.flush()
            stats["kept_fall"] += outcome.count(1)
            stats["kept_none"] += outcome.count(0)
            if survey:
                stats["kept_stall"] = stats.get("kept_stall", 0) + outcome.count(2)
        del record, record_x, pos_w

        # stages: move a group up one level if it would miss its target at the current rate
        round_minutes.append((time.time() - t0) / 60.0)
        stage_rounds += 1
        if sum(round_minutes[-stage_rounds:]) >= args.stage_minutes and not survey:
            left = (args.max_minutes - (time.time() - start) / 60.0) / max(np.mean(round_minutes), 1e-3)
            for g in range(G):
                rate = stage_falls[g] / stage_rounds
                if falls[g].sum() + rate * left < args.target and level[g] < n_levels[g] - 1:
                    level[g] += 1
                    history.append((stats["rounds"], GROUPS[g], level[g]))
            stage_falls[:], stage_rounds = 0, 0
        print(
            f"round {stats['rounds']}: levels {dict(zip(GROUPS, level))}, falls {dict(zip(GROUPS, falls.sum(1)))}, "
            f"{json.dumps(stats)}, {(time.time() - start) / 60.0:.1f} min",
            flush=True,
        )
        lines = [
            f"robot {args.robot}, fault {args.fault}, policy {resume_path}",
            f"{stats['kept_fall']} falls + {stats['kept_none']} non-failures in {args.fault}.h5 "
            f"({args.pre:g} s + {args.post:g} s windows), target {args.target} falls per group",
            f"trained levels {json.dumps(trained)}, extend {args.extend}; current levels {dict(zip(GROUPS, level))}",
            "level moves (round, group, new level): " + json.dumps(history),
            "falls / non-failures per group and level:",
        ]
        for g in range(G):
            cells = ", ".join(
                f"L{lv} {falls[g, lv]}/{nones[g, lv]}" for lv in range(n_levels[g]) if falls[g, lv] or nones[g, lv]
            )
            kept_stalls = f", {stalls[g].sum()} stalls" if survey else ""
            lines.append(f"  {GROUPS[g]}: {falls[g].sum()} / {nones[g].sum()}{kept_stalls}  ({cells})")
        lines.append("stats " + json.dumps(stats))
        with open(os.path.join(args.out, f"{args.fault}_summary.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
    h5.attrs["complete"] = True
    h5.close()


if __name__ == "__main__":
    main()
