# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Collect failure sequences of an ``anymal_d_robust`` policy: ``--pre`` s before each failure to ``--post`` s after.

Play mode, particle filter off, no terminations (robots keep going after a failure), fixed forward command ``--vx``.
Every round resets all ``num_envs`` robots onto random spawn points: a terrain type is drawn uniformly (among the
types still short of their quota in ``terrain``), then one of its tiles. A robot's failure is the first of:

* ``fall``: tilt (angle of the base z axis to the world z axis) above ``--tilt_deg`` while the base touches the
  terrain (net normal contact force on ``base`` above 1 N, as the stock ``base_contact`` termination);
* ``stall``: its forward base velocity, averaged over the last ``--stall_window`` s, below ``--stall_speed``.

A failure is kept if it happens at least ``--pre`` + ``SETTLE_S`` s after the reset and at least ``--post`` s before
the round ends; with a fault (``motor``, ``stuck``), only at or after the fault's first faulty step. Cases:

* ``terrain``: the trained lattice, nominal robot; failures on a lattice tile only, ``--target`` split evenly over
  the terrain types (by the tile under the robot at the failure).
* ``motor``: the easiest band (L1 of 5, as ``terrain_eval.py --levels 5``) of every type; one joint per robot loses
  power: torque and torque limit scaled by ``h ~ U(--health)``, from an onset ``~ U(--onset)`` s on.
* ``stuck``: the same easy terrain; one foot per robot stuck (``foot_stuck.py`` defaults: foot point, calf weld,
  calf slide) at its first contact after the onset.

``--twin`` (``motor``, ``stuck``): robots run in pairs, env ``e`` and ``e + num_envs / 2``, with the same spawn
point, base mass, inertia and CoM, reset pose and joint state; only ``e`` gets the fault. Two identical robots drift
apart on the GPU (about 0.3 m after 10 s, ``twin_div`` runs), so until ``e``'s fault starts (motor: the health of the
next step drops; stuck: the foot is anchored) the twin is overwritten every step with ``e``'s root and joint state,
actuator-net memory and observation. The partner's window of the same steps is stored as ``data_nominal``, with its
own first failure (``nominal_fail_*``, -1 / 0 if none) and the largest pre-fault difference of the pair
(``prefault_gap``: base pose and joint positions over the pre-fault steps; ``onset_gap``: everything up to the
joint velocities at the last synced step; joint velocities jump for single steps at foot impacts, then resync).
``--twin`` with ``terrain``: a twin world (``twin_world_class``). The map gets a second half in which every tile is
replaced by its easiest version (same other lattice values, the main parameter at its lowest) at the same grid
place; the twin starts at the same spawn point (same x, y) of its tile's easy copy (``twin_tile`` = tile index +
half the map) with the same mass, CoM, reset pose (shifted) and joint state, and when its partner walks into a
neighbouring tile it walks into that tile's easy copy. No syncing: the terrain differs from the start. (A first
version put the twin on the easy version of the spawn tile in the normal map; robots fail 20 s in, 96 % of them on
another tile, where the twin's neighbourhood was unrelated.)

Writes ``<out>/sequences.npz`` after every round (``data`` [N, L, D] float32, the failure at index
``pre_steps``; ``fields`` names the columns; per-sequence metadata) and ``<out>/summary.txt``::

    euler enqueue fail_terrain -- python scripts/forge/anymal_d_robust/collect_failures.py --case terrain \\
        --task IsaacContrib-Velocity-AnymalDRobust-StockSmooth \\
        --checkpoint logs/rsl_rl/anymal_d_robust_stock_smooth/<run dir>/model_<N>.pt --out logs/anymal_d_robust/<name>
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
"""``motor`` / ``stuck``: keep the lowest of this many bands of each type's main parameter (``terrain_eval.py``)."""
DIFFICULTY_KEYS = ("height", "amplitude")
FEET = ["LF_FOOT", "RF_FOOT", "LH_FOOT", "RH_FOOT"]
SHANKS = ["LF_SHANK", "RF_SHANK", "LH_SHANK", "RH_SHANK"]
FAIL_KINDS = ("none", "fall", "stall")


def _t(x):
    """Torch view of an asset data buffer (some expose ``.torch``)."""
    return getattr(x, "torch", x)


def easy_lattices(sub_terrains) -> None:
    """In place: cut each type's main parameter to the values of its lowest of ``EASY_BANDS`` bands."""
    for cfg in sub_terrains.values():
        key = next(k for k in DIFFICULTY_KEYS if k in cfg.lattice)
        values = cfg.lattice[key]
        keep = tuple(v for i, v in enumerate(values) if int(i / max(len(values) - 1, 1) * EASY_BANDS + 1e-9) == 0)
        cfg.lattice = {**cfg.lattice, key: keep}


def easy_index(tiles, lattices) -> list[int]:
    """For each lattice tile, the index of its easiest version: the main parameter at its lowest, the rest the same."""
    out = []
    for name, idx in tiles:
        lat = lattices[name]
        keys = list(lat)
        j = keys.index(next(k for k in DIFFICULTY_KEYS if k in lat))
        low = int(np.argmin(lat[keys[j]]))
        out.append(tiles.index((name, tuple(low if i == j else v for i, v in enumerate(idx)))))
    return out


def twin_world_class():
    """Generator class of the terrain twins' map: the lattice map in the first half of the rows, generated exactly as
    usual (same random draws), and below it a copy in which every tile is its easiest version, with spawn points at
    the same x, y as the original tile's (heights cast onto the easy mesh). Leftover cells stay flat in both halves."""
    from isaaclab_tasks.forge.velocity.anymal_d_robust.mdp.terrains import (
        LatticeSubTerrainCfg,
        LatticeTerrainGenerator,
        flat_terrain,
        lattice_tiles,
        spawn_points,
    )

    def surface(mesh, xy):
        starts = np.column_stack((xy, np.full(len(xy), 100.0)))
        hits, ray_ids, _ = mesh.ray.intersects_location(starts, np.tile([0.0, 0.0, -1.0], (len(xy), 1)))
        z = np.full(len(xy), -np.inf)
        np.maximum.at(z, ray_ids, hits[:, 2])
        return np.column_stack((xy, np.where(np.isfinite(z), z, 0.0)))

    class TwinWorldGenerator(LatticeTerrainGenerator):
        def _generate_curriculum_terrains(self):
            flat = LatticeSubTerrainCfg(function=flat_terrain, lattice={}, size=self.cfg.size)
            tiles = lattice_tiles(self.cfg.sub_terrains)
            easy = easy_index(tiles, {k: dict(c.lattice) for k, c in self.cfg.sub_terrains.items()})
            rows, cols, count = self.cfg.num_rows, self.cfg.num_cols, self.cfg.num_spawn_points
            half = rows // 2
            spawn = torch.zeros(rows, cols, count, 3, device=self.device)
            xy = {}
            for i in range(rows * cols):
                row, col = divmod(i, cols)
                j = i if row < half else i - half * cols
                if j < len(tiles):
                    name, idx = tiles[j if row < half else easy[j]]
                    sub_cfg = self.cfg.sub_terrains[name]
                    params = {k: v[q] for (k, v), q in zip(sub_cfg.lattice.items(), idx)}
                else:
                    sub_cfg, params = flat, {}
                mesh, origin = sub_cfg.function(params, sub_cfg, self.np_rng)
                if row < half:
                    points = spawn_points(mesh, sub_cfg.spawn_half_width, count, self.np_rng)
                    xy[j] = points[:, :2]
                else:
                    points = surface(mesh, xy[j])
                spawn[row, col] = torch.tensor(points - origin, dtype=torch.float, device=self.device)
                self._add_sub_terrain(mesh, origin, row, col, sub_cfg)
            self.flat_patches["spawn"] = spawn

    return TwinWorldGenerator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", required=True, choices=("terrain", "motor", "stuck"))
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--target", type=int, default=1000, help="Sequences to collect.")
    parser.add_argument("--pre", type=float, default=10.0, help="Recorded time before the failure [s].")
    parser.add_argument("--post", type=float, default=5.0, help="Recorded time after the failure [s].")
    parser.add_argument("--seconds", type=float, default=35.0, help="Length of one round [s].")
    parser.add_argument("--vx", type=float, default=0.6, help="Forward velocity command [m/s].")
    parser.add_argument("--tilt_deg", type=float, default=45.0, help="Fall: tilt above this [deg] with base contact.")
    parser.add_argument("--stall_speed", type=float, default=0.2, help="Stall: mean forward speed below [m/s].")
    parser.add_argument("--stall_window", type=float, default=2.0, help="Stall: averaging window [s].")
    parser.add_argument("--onset", type=float, nargs=2, default=(11.0, 16.0), help="Fault onset range [s].")
    parser.add_argument("--health", type=float, nargs=2, default=(0.2, 0.6), help="motor: health range.")
    parser.add_argument("--max_minutes", type=float, default=170.0, help="Stop after this wall time [min].")
    parser.add_argument(
        "--twin", action="store_true", help="Record a fault-free twin of each robot (terrain: on the easiest tile)."
    )
    parser.add_argument(
        "--twin_same",
        action="store_true",
        help="With --twin: the twin gets the same fault (and foot friction), so the pair differs only by"
        " --twin_noise and the simulator (lookahead divergence check, any case).",
    )
    parser.add_argument(
        "--twin_noise", type=float, default=0.0, help="With --twin: Gaussian noise std added to the twin's actions."
    )
    parser.add_argument(
        "--twin_floor",
        action="store_true",
        help="With --twin --twin_same (motor / stuck): also sync the twin until the fault, so the pair's gap after"
        " the fault is the simulator's own divergence (control for the fault-free twins).",
    )
    parser.add_argument(
        "--film",
        type=float,
        default=0.0,
        help="With --twin --twin_same: film the first --film_pairs pairs (lead and twin in one frame, their gap "
        "written on it) for this many seconds of the first round, then stop (<out>/twin_pair<i>.mp4).",
    )
    parser.add_argument("--film_pairs", type=int, default=4, help="Pairs to film with --film.")
    parser.add_argument("--replay", default=None, help="Film sequences of this sequences.npz instead (same --case).")
    parser.add_argument("--replay_ids", type=int, nargs="*", default=(), help="Sequence indices to film.")
    parser.add_argument("--eye", type=float, nargs=3, default=(-2.5, -2.5, 1.5), help="Replay camera offset [m].")
    parser.add_argument(
        "--replay_falls", action="store_true", help="Film every fall (fail_kind 1) of --replay (adds to --replay_ids)."
    )
    parser.add_argument(
        "--replay_window",
        type=float,
        nargs=2,
        default=None,
        metavar=("BEFORE", "AFTER"),
        help="Film only BEFORE s before to AFTER s after the failure (default: the whole window).",
    )
    parser.add_argument("--replay_stride", type=int, default=1, help="Film every N-th step (fps = 50 / N).")
    parser.add_argument("--replay_scale", type=int, default=1, help="Downsample the frames by this integer factor.")
    args, argv = parser.parse_known_args()

    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.app import launch_simulation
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

    from isaaclab_tasks.forge.fault_injector.foot_stuck import FootStuckInjectorCfg, add_foot_stuck
    from isaaclab_tasks.forge.fault_injector.injector import MotorFaultInjectorCfg, add_motor_faults
    from isaaclab_tasks.forge.velocity.anymal_d_robust.mdp.terrains import lattice_grid_shape, lattice_tiles
    from isaaclab_tasks.utils import resolve_task_config

    args_cli = _parse_args(argv)
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=True)
    generator = env_cfg.scene.terrain.terrain_generator
    if args.case != "terrain":
        easy_lattices(generator.sub_terrains)
        generator.num_rows, generator.num_cols = lattice_grid_shape(len(lattice_tiles(generator.sub_terrains)))
    if args.case == "terrain" and args.twin and not args.twin_same:
        generator.class_type = twin_world_class()
        generator.num_rows *= 2
    sub_terrains = generator.sub_terrains
    tiles = lattice_tiles(sub_terrains)
    lattices = {name: dict(cfg.lattice) for name, cfg in sub_terrains.items()}
    types = list(lattices)
    if args_cli.num_envs is None:
        args_cli.num_envs = 2048
    onset = tuple(args.onset)
    if args.replay:
        # kinematic replay on the same terrain (same seed and lattice); no injectors needed
        args_cli.num_envs = 1
        env_cfg.sim.visualizer_cfgs.visible_env_indices = None
        args_cli.video = "viz"
        pre_launch_video_config(env_cfg, args_cli)
    elif args.film:
        assert args.twin and args.twin_same, "--film needs --twin --twin_same"
        half_n = args_cli.num_envs // 2
        env_cfg.sim.visualizer_cfgs.visible_env_indices = [
            e for p in range(args.film_pairs) for e in (p, half_n + p)
        ]
        args_cli.video = "viz"
        pre_launch_video_config(env_cfg, args_cli)
    if args.case == "motor" and not args.replay:
        add_motor_faults(
            env_cfg,
            MotorFaultInjectorCfg(
                p_fault=1.0, fault_types={"power_loss": 1.0}, power_loss_health=tuple(args.health), onset_time_s=onset
            ),
            actuator="legs",
        )
    elif args.case == "stuck" and not args.replay:
        add_foot_stuck(env_cfg, FootStuckInjectorCfg(p_stuck=1.0, feet=FEET, calves=SHANKS, onset_time_s=onset))

    with launch_simulation(env_cfg, args_cli):
        if args.replay or args.film:
            env_cfg.video_recorders = []  # frames are captured here
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        env_cfg.curriculum.terrain_particle_filter = None
        if hasattr(env_cfg.curriculum, "lin_vel_x"):
            env_cfg.curriculum.lin_vel_x = None  # fast tasks: the command range stays at --vx
        if hasattr(env_cfg.commands.base_velocity, "max_lin_vel_x_easy"):
            # fast tasks: the terrain cap reads the particle filter, which is off here; the command is fixed anyway
            from isaaclab.envs.mdp import UniformVelocityCommand

            env_cfg.commands.base_velocity.class_type = UniformVelocityCommand
        env_cfg.events.terrain_traversability = None
        env_cfg.events.video_camera = None
        # failures are detected here; the robot keeps going after one
        env_cfg.terminations.base_contact = None
        ranges = env_cfg.commands.base_velocity.ranges
        ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z = (args.vx, args.vx), (0.0, 0.0), (0.0, 0.0)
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
            if args.replay:
                replay(args, env.unwrapped)
                return
            policy = runner.get_inference_policy(device=env.unwrapped.device)
            collect(args, env, policy, tiles, lattices, types, resume_path)
        finally:
            close_env(env)


def collect(args, env, policy, tiles, lattices, types, resume_path) -> None:  # noqa: C901
    base = env.unwrapped
    robot, terrain = base.scene["robot"], base.scene.terrain
    sensor = base.scene.sensors["contact_forces"]
    device, n, dt = base.device, base.num_envs, base.step_dt
    os.makedirs(args.out, exist_ok=True)
    base_id = sensor.find_bodies("base")[0]
    foot_ids = sensor.find_bodies(FEET, preserve_order=True)[0]
    injector = None
    if args.case == "motor":
        injector = base.event_manager.get_term_cfg("motor_fault").func
    elif args.case == "stuck":
        injector = base.event_manager.get_term_cfg("foot_stuck").func
    friction_term = None
    if args.twin_same and "foot_friction" in sum(base.event_manager.active_terms.values(), []):
        from newton import ModelFlags

        friction_term = base.event_manager.get_term_cfg("foot_friction").func
    gap_times = [t for t in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0) if t < args.seconds]
    gaps: list[list[float]] = [[] for _ in gap_times]
    """With --twin: per round, median base position gap of the pairs at ``gap_times`` after the reset [m]."""
    agree = {"both": 0, "lead_only": 0, "twin_only": 0, "lag_0.5": 0, "lag_1.0": 0, "lag_2.0": 0}
    """With --twin_same: failures of robot e (the lead) against its noisy twin, over all pairs."""

    spawn = terrain.flat_patches["spawn"].flatten(0, 1)
    centers = terrain.terrain_origins.reshape(-1, 3)[:, :2]
    half = 0.5 * base.cfg.scene.terrain.terrain_generator.size[0]
    type_of_tile = torch.tensor([types.index(name) for name, _ in tiles], device=device)
    rows = torch.arange(n, device=device)
    m = n // 2 if args.twin else n
    """Robots that may get a fault; with ``--twin`` robot ``e + m`` is the fault-free twin of ``e``."""
    if args.twin:
        assert n % 2 == 0, "--twin needs an even num_envs"
        d = robot.data
        robot.set_masses_index(masses=_t(d.body_mass)[:m].clone(), env_ids=rows[m:])
        robot.set_inertias_index(inertias=_t(d.body_inertia)[:m].clone(), env_ids=rows[m:])
        robot.set_coms_index(coms=_t(d.body_com_pose_b)[:m].clone(), env_ids=rows[m:])
    tiles_of_type = [torch.nonzero(type_of_tile == k).squeeze(1) for k in range(len(types))]
    easy_twin = args.twin and args.case == "terrain" and not args.twin_same
    sync = args.twin and args.case != "terrain" and (not args.twin_same or args.twin_floor)
    """Overwrite each twin with its partner's state every step until the partner's fault starts."""
    copy_offset = len(centers) // 2
    """Terrain twins: tile i of the lattice map has its easy copy at tile index i + copy_offset (twin_world_class)."""
    if sync:
        actuator = robot.actuators["legs"]
        # LSTM actuator-net memory, [layers, envs, joints, hidden] views (none for a DC motor)
        memory = [
            getattr(actuator, a) for a in ("sea_hidden_state_per_env", "sea_cell_state_per_env") if hasattr(actuator, a)
        ]

    pre, post = round(args.pre / dt), round(args.post / dt)
    num_steps = round(args.seconds / dt)
    first_ok = round((args.pre + SETTLE_S) / dt)
    window = round(args.stall_window / dt)
    # the stall window starts after the settle, so standing up at the reset is not a stall
    stall_from = round(SETTLE_S / dt) + window
    cos_tilt = math.cos(math.radians(args.tilt_deg))
    quota = math.ceil(args.target / len(types)) if args.case == "terrain" else args.target

    fields = (
        [f"pos_w_{a}" for a in "xyz"]
        + [f"quat_w_{a}" for a in "xyzw"]
        + [f"lin_vel_b_{a}" for a in "xyz"]
        + [f"ang_vel_b_{a}" for a in "xyz"]
        + [f"gravity_b_{a}" for a in "xyz"]
        + [f"joint_pos_{j}" for j in robot.joint_names]
        + [f"joint_vel_{j}" for j in robot.joint_names]
        + [f"torque_{j}" for j in robot.joint_names]
        + [f"action_{j}" for j in robot.joint_names]
        + [f"command_{a}" for a in ("vx", "vy", "wz")]
        + [f"foot_force_w_{f}_{a}" for f in FEET for a in "xyz"]
        + ["base_contact", "tilt_deg", "stall_speed"]
    )
    if args.case == "motor":
        fields += [f"health_{j}" for j in robot.joint_names]
    elif args.case == "stuck":
        fields += [f"stuck_{f}" for f in FEET] + ["stuck_mode", "anchor_force_x", "anchor_force_y", "anchor_force_z"]
    dim = len(fields)

    kept: list[dict] = []
    per_type = [0] * len(types)
    stats = {"rounds": 0, "robots": 0, "failed": 0, "early": 0, "late": 0, "before_fault": 0, "off_lattice": 0}
    start = time.time()
    rng = torch.Generator(device=device).manual_seed(int(base.cfg.seed or 0))
    while True:
        if args.case == "terrain":
            need = [k for k in range(len(types)) if per_type[k] < quota]
        else:
            need = list(range(len(types))) if len(kept) < args.target else []
        if not need:
            break
        if (time.time() - start) / 60.0 > args.max_minutes:
            print("time limit reached", flush=True)
            break
        # type uniform among the needed ones, then a tile of it, then a spawn point
        pick = torch.tensor(need, device=device)[torch.randint(len(need), (n,), device=device, generator=rng)]
        env_tile = torch.empty(n, dtype=torch.long, device=device)
        for k in need:
            sel = (pick == k).nonzero().squeeze(1)
            choice = torch.randint(len(tiles_of_type[k]), (len(sel),), device=device, generator=rng)
            env_tile[sel] = tiles_of_type[k][choice]
        points = torch.randint(spawn.shape[1], (n,), device=device, generator=rng)
        if easy_twin:
            # the same spawn point (same x, y on the tile) on the tile's easy copy
            env_tile[m:], points[m:] = env_tile[:m] + copy_offset, points[:m]
        elif args.twin:
            env_tile[m:], points[m:] = env_tile[:m], points[:m]
        terrain.env_origins[:] = spawn[env_tile, points]

        record = torch.empty(num_steps, n, dim, device=device)
        fail_step = torch.full((n,), -1, dtype=torch.long, device=device)
        fail_kind = torch.zeros(n, dtype=torch.long, device=device)
        vx_hist = torch.zeros(window, n, device=device)
        env.reset()
        obs = env.get_observations()
        if args.twin:
            d = robot.data
            pose = _t(d.root_link_pose_w)[:m].clone()
            pose[:, :3] += terrain.env_origins[m:] - terrain.env_origins[:m]
            robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=rows[m:])
            robot.write_root_velocity_to_sim_index(root_velocity=_t(d.root_com_vel_w)[:m].clone(), env_ids=rows[m:])
            robot.write_joint_position_to_sim_index(position=_t(d.joint_pos)[:m].clone(), env_ids=rows[m:])
            robot.write_joint_velocity_to_sim_index(velocity=_t(d.joint_vel)[:m].clone(), env_ids=rows[m:])
            if args.twin_same:
                # same fault: every per-robot buffer of the injector, and the same foot friction
                for term in [injector, friction_term]:
                    for value in vars(term).values() if term is not None else ():
                        if torch.is_tensor(value) and value.dim() > 0 and value.shape[0] == n:
                            value[m:] = value[:m].clone()
                if friction_term is not None:
                    view = wp.to_torch(friction_term._friction_binding)
                    view[m:] = view[:m].clone()
                    base.sim.backend_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
            elif args.case == "motor":
                injector.fault_type[m:], injector.onset_step[m:] = 0, -1
            elif args.case == "stuck":
                injector.mode[m:], injector.onset_step[m:] = 0, -1
            # terrain twin: its first height scan is its partner's (one step, while both drop at the reset)
            for key in obs.keys():
                obs[key][m:] = obs[key][:m]
        film = _Film(args, base, m) if args.film else None
        with torch.inference_mode():
            for k in range(num_steps):
                if sync:
                    if args.case == "motor":
                        healthy = (injector.actuator.health[:m] == 1.0).all(dim=1)
                    else:
                        healthy = injector.stuck_step[:m] < 0
                    lead = healthy.nonzero().squeeze(1)
                    if len(lead):
                        twin = lead + m
                        d = robot.data
                        pose = _t(d.root_link_pose_w)[lead].clone()
                        robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=twin)
                        vel = _t(d.root_com_vel_w)[lead].clone()
                        robot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=twin)
                        robot.write_joint_position_to_sim_index(position=_t(d.joint_pos)[lead].clone(), env_ids=twin)
                        robot.write_joint_velocity_to_sim_index(velocity=_t(d.joint_vel)[lead].clone(), env_ids=twin)
                        for x in memory:
                            x[:, twin] = x[:, lead]
                        for key in obs.keys():
                            obs[key][twin] = obs[key][lead]
                act = policy(obs)
                if args.twin and args.twin_noise > 0.0:
                    noise = torch.randn(act[m:].shape, device=device, generator=rng)
                    act[m:] += args.twin_noise * noise
                obs, _, dones, _ = env.step(act)
                policy.reset(dones)
                d = robot.data
                gravity = _t(d.projected_gravity_b)
                lin_vel = _t(d.root_lin_vel_b)
                normal = _t(sensor.data.net_normal_forces_w_history)[:, :, base_id].norm(dim=-1).amax(dim=1).amax(dim=1)
                contact = normal > 1.0
                forces = sensor.data.net_forces_w
                forces = _t(forces if forces is not None else sensor.data.net_normal_forces_w)[:, foot_ids]
                vx_hist[k % window] = lin_vel[:, 0]
                speed = vx_hist.mean(dim=0)
                cols = [
                    _t(d.root_pos_w),
                    _t(d.root_quat_w),
                    lin_vel,
                    _t(d.root_ang_vel_b),
                    gravity,
                    _t(d.joint_pos),
                    _t(d.joint_vel),
                    _t(d.applied_torque),
                    base.action_manager.action,
                    base.command_manager.get_command("base_velocity"),
                    forces.flatten(1),
                    contact.float().unsqueeze(1),
                    torch.rad2deg(torch.acos((-gravity[:, 2]).clamp(-1.0, 1.0))).unsqueeze(1),
                    speed.unsqueeze(1),
                ]
                if args.case == "motor":
                    cols.append(injector.observed_health)
                elif args.case == "stuck":
                    lab = injector.labels()
                    cols += [lab[:, :5], lab[:, -3:]]
                record[k] = torch.cat(cols, dim=1)
                fall = (-gravity[:, 2] < cos_tilt) & contact
                stall = (speed < args.stall_speed) & (k + 1 >= stall_from)
                new = (fail_step < 0) & (fall | stall)
                fail_step[new] = k
                fail_kind[new] = torch.where(fall[new], 1, 2)
                if film is not None and k < round(args.film / dt):
                    film.frame(k, _t(d.root_pos_w), fail_step, fail_kind)

        if film is not None:
            film.close()
            print(f"filmed {args.film_pairs} pairs, {args.film:g} s", flush=True)
            break

        if args.twin:
            for i, t in enumerate(gap_times):
                k = round(t / dt) - 1
                gaps[i].append(float((record[k, :m, :2] - record[k, m:, :2]).norm(dim=1).median()))
        if args.twin_same:
            lead, twin = fail_step[:m] >= 0, fail_step[m:] >= 0
            agree["both"] += int((lead & twin).sum())
            agree["lead_only"] += int((lead & ~twin).sum())
            agree["twin_only"] += int((~lead & twin).sum())
            lag = (fail_step[:m] - fail_step[m:]).abs() * dt
            for h in (0.5, 1.0, 2.0):
                agree[f"lag_{h}"] += int((lead & twin & (lag <= h)).sum())
            stats["gap_median"] = {f"{t:g}s": round(sum(g) / len(g), 4) for t, g in zip(gap_times, gaps)}
            stats["agree"] = agree
        # validity of each robot's first failure
        failed = fail_step >= 0
        idx = fail_step.clamp(min=0)
        pos = record[idx, torch.arange(n, device=device), :2]
        dist = (pos.unsqueeze(1) - centers.unsqueeze(0)).abs().amax(dim=2)
        nearest = dist.argmin(dim=1)
        on_lattice = (dist.min(dim=1).values < half) & (nearest < len(tiles))
        fail_tile = torch.where(on_lattice, nearest, -1)
        early = failed & (fail_step < first_ok)
        late = failed & (fail_step + post > num_steps)
        ok = failed & ~early & ~late
        # record index k holds the state after episode step k + 1; the injectors' steps are episode steps of the
        # first observation that saw the fault
        fault_step = torch.full((n,), -1, dtype=torch.long, device=device)
        if args.case == "motor":
            fault_step = injector.onset_step.clone()
        elif args.case == "stuck":
            fault_step = injector.stuck_step.clone()
        if injector is not None:
            before = ok & ((fault_step < 0) | (fail_step + 1 < fault_step))
        else:
            before = torch.zeros_like(ok)
        ok &= ~before
        off = ok & ~on_lattice if args.case == "terrain" else torch.zeros_like(ok)
        ok &= ~off
        ok &= rows < m
        for key, mask in (
            ("failed", failed),
            ("early", early),
            ("late", late),
            ("before_fault", before),
            ("off_lattice", off),
        ):
            stats[key] += int(mask.sum())
        stats["rounds"] += 1
        stats["robots"] += n

        for e in ok.nonzero().squeeze(1).tolist():
            t = int(fail_tile[e])
            k_type = types.index(tiles[t][0]) if t >= 0 else -1
            if args.case == "terrain" and per_type[k_type] >= quota:
                continue
            if args.case != "terrain" and len(kept) >= args.target:
                break
            fs = int(fail_step[e])
            item = {
                "data": record[fs - pre : fs + post, e].cpu().numpy(),
                "fail_kind": int(fail_kind[e]),
                "fail_time": (fs + 1) * dt,
                "fail_tile": t,
                "fail_type": k_type,
                "start_tile": int(env_tile[e]),
                "round": stats["rounds"] - 1,
                "env": e,
                "fault_time": float(fault_step[e]) * dt if fault_step[e] >= 0 else -1.0,
            }
            if args.case == "motor":
                item["fault_joint"] = int(injector.columns[injector.fault_column[e]])
                item["health"] = float(injector.severity[e])
            elif args.case == "stuck":
                item["stuck_foot"] = int(injector.foot[e])
                item["stuck_mode"] = int(injector.mode[e])
                esc = int(injector.escape_step[e])
                item["escape_time"] = esc * dt if esc >= 0 else -1.0
            if args.twin:
                t, f0 = e + m, int(fault_step[e])
                item["data_nominal"] = record[fs - pre : fs + post, t].cpu().numpy()
                item["nominal_fail_time"] = (int(fail_step[t]) + 1) * dt if fail_step[t] >= 0 else -1.0
                item["nominal_fail_kind"] = int(fail_kind[t])
                item["twin_tile"] = int(env_tile[t])
                # record index f0 - 1 is the first faulty observation
                if args.case != "terrain":
                    # pose and joint positions (velocities jump for one step at foot impacts, then resync)
                    cols = list(range(7)) + list(range(16, 28))
                    gap = record[: max(f0 - 1, 0), e][:, cols] - record[: max(f0 - 1, 0), t][:, cols]
                    item["prefault_gap"] = float(gap.abs().max()) if f0 > 1 else float("nan")
                    # whole state up to the joint velocities at the last synced step, the start of the divergence
                    last = max(f0 - 2, 0)
                    item["onset_gap"] = float((record[last, e, :40] - record[last, t, :40]).abs().max())
            kept.append(item)
            if args.case == "terrain":
                per_type[k_type] += 1
        del record
        print(
            f"round {stats['rounds']}: kept {len(kept)}"
            + (f" ({', '.join(f'{t} {c}' for t, c in zip(types, per_type))})" if args.case == "terrain" else "")
            + f"; {json.dumps(stats)}; {(time.time() - start) / 60.0:.1f} min",
            flush=True,
        )
        save(args, kept, fields, tiles, lattices, types, stats, resume_path, dt, pre, robot.joint_names)


class _Film:
    """Live frames of the first pairs: camera on the pair's midpoint, gap and failures written on the frame."""

    def __init__(self, args, base, m: int):
        import imageio_ffmpeg  # noqa: PLC0415
        from PIL import ImageFont  # noqa: PLC0415

        from isaaclab.envs.utils.video_recorder_cfg import CAPTURE_VISUALIZER_TYPES  # noqa: PLC0415

        self.args, self.base, self.m = args, base, m
        self.viz = next(
            v for v in base.sim.visualizers if v.cfg.backend.visualizer_type in CAPTURE_VISUALIZER_TYPES
        )
        self.font = ImageFont.load_default(size=28)
        self.eye = torch.tensor(args.eye, device=base.device)
        self.fps = round(1.0 / base.step_dt)
        self.new_writer = lambda path, size: imageio_ffmpeg.write_frames(path, size, fps=self.fps)
        self.writers: list = [None] * args.film_pairs

    def frame(self, k, pos, fail_step, fail_kind) -> None:
        from PIL import Image, ImageDraw  # noqa: PLC0415

        dt = self.base.step_dt
        kinds = {1: "fell", 2: "stalled"}
        for p in range(self.args.film_pairs):
            lead, twin = p, p + self.m
            mid = 0.5 * (pos[lead] + pos[twin])
            self.base.sim.set_camera_view(tuple((mid + self.eye).tolist()), tuple(mid.tolist()))
            self.base.sim.render()
            img = Image.fromarray(np.ascontiguousarray(np.asarray(self.viz.render_rgb_array())[..., :3]))
            gap = float((pos[lead, :2] - pos[twin, :2]).norm()) * 100.0

            def state(e):
                f = int(fail_step[e])
                return f"{kinds[int(fail_kind[e])]} at {(f + 1) * dt:.1f} s" if f >= 0 else "walking"

            lines = [
                f"pair {p}   noise {self.args.twin_noise:g}   t {(k + 1) * dt:4.1f} s",
                f"gap between the twins {gap:6.1f} cm",
                f"lead: {state(lead)}   twin: {state(twin)}",
            ]
            draw = ImageDraw.Draw(img)
            draw.rectangle((12, 12, 900, 20 + 36 * len(lines)), fill=(0, 0, 0))
            for i, text in enumerate(lines):
                draw.text((24, 18 + 36 * i), text, fill=(230, 230, 230), font=self.font)
            frame = np.asarray(img)
            if self.writers[p] is None:
                path = os.path.join(self.args.out, f"twin_pair{p}.mp4")
                self.writers[p] = self.new_writer(path, (frame.shape[1], frame.shape[0]))
                self.writers[p].send(None)
            self.writers[p].send(np.ascontiguousarray(frame))

    def close(self) -> None:
        for w in self.writers:
            if w is not None:
                w.close()


def replay(args, base) -> None:
    """Film the sequences ``--replay_ids`` of ``--replay`` kinematically (pose and joints written, no physics).

    Frame border: none while nominal, orange from the fault's first step (``motor`` / ``stuck``), red from the
    failure on. Writes ``<out>/<case>_<id>.mp4``. Batch options: ``--replay_falls`` (every fall; existing clips are
    skipped, so a stopped batch resumes), ``--replay_window`` (s before / after the failure), ``--replay_stride``
    (every N-th step), ``--replay_scale`` (integer downsampling of the frames).
    """
    import imageio_ffmpeg

    from isaaclab.envs.utils.video_recorder_cfg import CAPTURE_VISUALIZER_TYPES

    z = np.load(args.replay)
    fields = list(z["fields"])
    data = torch.tensor(z["data"], device=base.device)
    dt, pre = float(z["dt"]), int(z["pre_steps"])
    pos, quat = fields.index("pos_w_x"), fields.index("quat_w_x")
    jp = [fields.index(f"joint_pos_{j}") for j in base.scene["robot"].joint_names]
    robot = base.scene["robot"]
    viz = next(v for v in base.sim.visualizers if v.cfg.backend.visualizer_type in CAPTURE_VISUALIZER_TYPES)
    eye = torch.tensor(args.eye, device=base.device)
    os.makedirs(args.out, exist_ok=True)
    ids = list(args.replay_ids)
    if args.replay_falls:
        ids += [int(i) for i in np.nonzero(z["fail_kind"] == 1)[0] if int(i) not in ids]
    steps = range(data.shape[1])
    if args.replay_window is not None:
        before, after = args.replay_window
        steps = range(max(pre - round(before / dt), 0), min(pre + round(after / dt) + 1, data.shape[1]))
    for i in ids:
        seq = data[i]
        fault = -1
        if float(z["fault_time"][i]) >= 0:
            fault = max(pre - round((float(z["fail_time"][i]) - float(z["fault_time"][i])) / dt), 0)
        path = os.path.join(args.out, f"{args.case}_{i}.mp4")
        if args.replay_falls and os.path.exists(path):  # resume a batch
            continue
        writer = None
        with torch.inference_mode():
            robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=base.device))
            robot.write_joint_velocity_to_sim_index(velocity=torch.zeros(1, robot.num_joints, device=base.device))
            for k in steps[:: args.replay_stride]:
                robot.write_root_pose_to_sim_index(root_pose=seq[k : k + 1, pos : quat + 4])
                robot.write_joint_position_to_sim_index(position=seq[k : k + 1, jp])
                base.sim.forward()
                target = seq[k, pos : pos + 3]
                base.sim.set_camera_view(tuple((target + eye).tolist()), tuple(target.tolist()))
                base.sim.render()
                frame = np.asarray(viz.render_rgb_array())[..., :3]
                frame = np.ascontiguousarray(frame[:: args.replay_scale, :: args.replay_scale])
                color = (220, 30, 30) if k >= pre else (255, 150, 0) if 0 <= fault <= k else None
                if color is not None:
                    w = max(frame.shape[0] // 60, 4)
                    frame[:w], frame[-w:], frame[:, :w], frame[:, -w:] = color, color, color, color
                if writer is None:
                    fps = round(1.0 / (dt * args.replay_stride))
                    writer = imageio_ffmpeg.write_frames(path, (frame.shape[1], frame.shape[0]), fps=fps)
                    writer.send(None)
                writer.send(frame)
        writer.close()
        print(f"wrote {path}", flush=True)


def save(args, kept, fields, tiles, lattices, types, stats, resume_path, dt, pre, joint_names) -> None:
    if not kept:
        return
    meta = {k: np.array([x[k] for x in kept]) for k in kept[0] if not k.startswith("data")}
    if "data_nominal" in kept[0]:
        meta["data_nominal"] = np.stack([x["data_nominal"] for x in kept]).astype(np.float32)
    np.savez(
        os.path.join(args.out, "sequences.npz"),
        data=np.stack([x["data"] for x in kept]).astype(np.float32),
        fields=np.array(fields),
        types=np.array(types),
        fail_kinds=np.array(FAIL_KINDS),
        joint_names=np.array(joint_names),
        feet=np.array(FEET),
        tiles=np.array(
            [
                f"{name} " + ", ".join(f"{k} {v[i]:g}" for (k, v), i in zip(lattices[name].items(), idx))
                for name, idx in tiles
            ]
        ),
        dt=dt,
        pre_steps=pre,
        **meta,
    )
    kinds = meta["fail_kind"]
    lines = [
        f"case {args.case}, policy {resume_path}",
        f"{len(kept)} sequences, {args.pre:g} s before + {args.post:g} s after the failure, dt {dt:g} s; "
        f"fall: tilt > {args.tilt_deg:g} deg with base contact; stall: forward speed over {args.stall_window:g} s "
        f"< {args.stall_speed:g} m/s; cmd vx {args.vx:g} m/s",
        f"fall {int((kinds == 1).sum())}, stall {int((kinds == 2).sum())}",
        "stats " + json.dumps(stats),
        "",
        f"{'type':16s} {'kept':>5s} {'fall':>5s} {'stall':>5s}",
    ]
    for k, name in enumerate(types):
        m = meta["fail_type"] == k
        lines.append(
            f"{name:16s} {int(m.sum()):5d} {int((m & (kinds == 1)).sum()):5d} {int((m & (kinds == 2)).sum()):5d}"
        )
    m = meta["fail_type"] < 0
    lines.append(
        f"{'off lattice':16s} {int(m.sum()):5d} {int((m & (kinds == 1)).sum()):5d} {int((m & (kinds == 2)).sum()):5d}"
    )
    if "fault_time" in meta and (meta["fault_time"] >= 0).any():
        lag = meta["fail_time"] - meta["fault_time"]
        lines.append(
            f"fault to failure: median {np.median(lag):.2f} s, "
            f"p10 {np.percentile(lag, 10):.2f}, p90 {np.percentile(lag, 90):.2f}"
        )
    if "prefault_gap" in meta:
        gap, nk = meta["prefault_gap"], meta["nominal_fail_kind"]
        lines.append(
            f"twins: pre-fault gap max {np.nanmax(gap):.2e}, median {np.nanmedian(gap):.2e}; "
            "nominal twin failed (any time) "
            f"fall {int((nk == 1).sum())}, stall {int((nk == 2).sum())}"
        )
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
