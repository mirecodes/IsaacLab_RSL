# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play a trained RSL-RL velocity policy and drive it live from the keyboard.

Spawns one robot (``--num_envs`` overrides), follows it with the viewport camera and replaces the
``base_velocity`` command with the keyboard state every step:

    W / S   forward / backward  (v_x = +/- max of the task's lin_vel_x range)
    A / D   turn left / right   (w_z = +/- max of the task's ang_vel_z range)
    L       zero the command
    R       reset the robot (a new start on the terrain)

    LEFT / RIGHT   orbit the camera around the robot (15 deg per press)
    UP / DOWN      zoom the camera in / out

Command keys add while held and subtract on release. On a ``Recovery`` task the task's random faults are off and
faults come from the keyboard only, on every robot from the next step (the clock of robot 0):

    1       motor fault, ``--fault_s`` s
    2       stuck foot (A2 only), released after ``--fault_s`` s if not pulled free
    3       slip, ``--fault_s`` s (``-Blind-Retreat``: a world-fixed slippery patch ahead of the foot)

Meant for ``-Blind-Hidden`` / ``-Blind-Retreat``, whose risk follows the faults; older variants still fire random
risk events that slow the robot without a fault. Pushes are off (play mode).

No automatic reset but the time-out (1 h): the task's other terminations (falls, body contacts) never fire, so the
robot keeps going after a stumble and a fallen robot stays down until ``R``.

Terrain: ``--terrain type`` or ``type:level`` (``level`` 0 easiest, 1 hardest). On lattice terrain (the Recovery tasks)
every reset goes to one tile, lattice point ``level`` of every parameter of that type (``render_recovery.py
--segments``); without it, the easiest tile of a random type. Any other task (e.g. the Unitree-recipe students) plays
on our terrain maps instead of its own terrain (``forge/terrain``, ``IsaacContrib-Terrain-*``): one type of
``forge.terrain.TERRAINS`` (default ``rough_field``). With ``level`` the map is one continuous tile of 72 m
(``TERRAIN_SINGLE``) at that difficulty, the spawn platform at its center and no tile seams; without it, 3 x 3 tiles of
24 m (``TERRAIN_GRID``) in rows of rising difficulty (0, 0.5, 1 for most types). The look of each type by
difficulty is in ``forge/terrain/REPORT.md`` (3.5). Every run draws a new terrain seed, so a new layout (printed
at start); ``--seed N`` repeats one. ``sand_dunes`` is drawn sand colored: its shape is gentle hills, the sand is the
feet's 3D-RFT soil contact.

Needs a Kit window (the keyboard is read through carb). Usually started through ``play_keyboard.sh`` (picks the
policy and its version, see ``scripts/forge/README.md``). Base walking policy and fault-safe policy (ours; "recovery"
in the task names, not a fall-recovery policy) on the same task
(``--widen`` zero-pads the walking policy's missing fault-vector inputs, as the fine-tune does)::

    python scripts/forge/play_keyboard.py --task IsaacContrib-Velocity-Recovery-A2-Blind-Retreat \\
        --checkpoint logs/rsl_rl/a2_blind/<run>_a2_blind_hip01_long/model_<N>.pt --widen --terrain stairs:0.3 --viz kit

Any other velocity task with a ``base_velocity`` command works too, e.g. the Unitree-recipe students (commands only,
no fault keys).
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import logging  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
import runpy  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab.utils import to_dict  # noqa: E402

from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args  # noqa: E402
from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args, _resolve_checkpoint  # noqa: E402
from isaaclab_rl.entrypoints.common import (  # noqa: E402
    apply_env_overrides,
    close_env,
    create_isaaclab_env,
    run_playback,
)
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

logger = logging.getLogger(__name__)

COMMAND_NAME = "base_velocity"
RUNNERS = {"OnPolicyRunner": OnPolicyRunner, "DistillationRunner": DistillationRunner}
FAULT_KEYS = {"KEY_1": "motor", "KEY_2": "stuck", "KEY_3": "slip"}
"""carb key name -> fault kind of ``recovery/render_recovery.py``'s ``_arm``."""
TERRAIN_DEFAULT = "rough_field"
"""Our terrain map when ``--terrain`` names none (tasks off lattice terrain)."""
TERRAIN_GRID = (3, 3)
"""Difficulty rows x tiles per row of our terrain map without a level: the full 5 x 5 (32 M faces) does not fit a 12 GB
GPU."""
TERRAIN_SINGLE = 72.0
"""Side [m] of the one tile of our terrain map with a level (the area of the 3 x 3 grid, so the same GPU memory)."""
RESET_KEY = "R"
"""carb key name of the manual reset."""
CAMERA_EYE = (-2.5, -2.5, 1.5)
"""Initial camera position relative to robot 0's root, in the world frame (m)."""
CAMERA_KEYS = {
    "LEFT": (np.deg2rad(15.0), 1.0),
    "RIGHT": (-np.deg2rad(15.0), 1.0),
    "UP": (0.0, 0.8),
    "DOWN": (0.0, 1.25),
}
"""carb key name -> (yaw step around the robot in rad, distance factor) per press."""
CAMERA_SCALE = (0.2, 5.0)
"""Range of the camera distance as a multiple of the initial one."""


def _never(env) -> torch.Tensor:
    """Termination that never fires, in place of a task's own."""
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--widen", action="store_true", help="Walking policy on a Recovery task: zero-pad its inputs.")
    parser.add_argument("--fault_s", type=float, default=4.0, help="Motor fault and slip length, longest stuck hold.")
    parser.add_argument(
        "--terrain",
        default=None,
        help="type or type:level, e.g. stairs:0.3 (0 easiest, 1 hardest; with a level our maps are one tile).",
    )
    args, argv = parser.parse_known_args()
    args_cli = _parse_args(argv)
    # the keyboard is read through carb, and playback only makes sense at wall-clock speed
    args_cli.require_kit = True
    args_cli.real_time = True
    if args_cli.num_envs is None:
        args_cli.num_envs = 1

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=not args_cli.train_env_cfg)
    with launch_simulation(env_cfg, args_cli):
        # carb / omni exist only once Kit is running
        import isaaclab.sim as sim_utils
        from isaaclab.devices import Se2Keyboard, Se2KeyboardCfg

        # our terrain maps load USD (pxr) themselves: imported only once Kit has loaded its own
        from isaaclab_tasks.forge.terrain import LEGACY_TERRAINS, TERRAINS
        from isaaclab_tasks.forge.terrain.env_cfg import apply_terrain
        from isaaclab_tasks.forge.terrain.mdp.generator import SAND_COLOR
        from isaaclab_tasks.forge.terrain.world_cfg import TerrainWorldCfg

        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed

        # terrain: what --terrain means depends on the task's terrain (see the module docstring)
        terrain_curriculum = getattr(env_cfg.curriculum, "terrain_particle_filter", None)
        type_name, level = (args.terrain.split(":") + [None])[:2] if args.terrain else (None, None)
        if terrain_curriculum is None:
            # our terrain map in place of the task's own (Unitree's for the students); the task's commands are kept
            # a new layout every run; --seed repeats one (it also seeds the env)
            seed = args_cli.seed if args_cli.seed is not None else random.SystemRandom().randrange(2**31)
            world = TerrainWorldCfg(terrain=type_name or TERRAIN_DEFAULT, seed=seed)
            if world.terrain not in (*TERRAINS, *LEGACY_TERRAINS):
                raise ValueError(f"terrain type '{world.terrain}' is not one of {TERRAINS + LEGACY_TERRAINS}")
            if level is None:
                world.num_levels, world.tiles_per_level = TERRAIN_GRID
            else:
                if not 0.0 <= float(level) <= 1.0:
                    raise ValueError(f"terrain level {level} is outside [0, 1] (0 easiest, 1 hardest)")
                # one continuous tile; the template's own difficulty_range (the catalog types have one) wins over
                # the world's, so both are set
                world.num_levels, world.tiles_per_level, world.tile_size = 1, 1, TERRAIN_SINGLE
                world.difficulty_range = (float(level), float(level))
                if world.terrains[world.terrain].difficulty_range is not None:
                    world.terrains[world.terrain].difficulty_range = world.difficulty_range
            apply_terrain(env_cfg, world, robust_commands=False)
            env_cfg.scene.num_envs = args_cli.num_envs  # apply_terrain sets the map's own robot count
            if world.is_soil:
                # granular soil (3D-RFT) has the shape of gentle hills: sand colored, so it reads as sand
                env_cfg.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=SAND_COLOR)
            difficulty = world.template.difficulty_range or world.difficulty_range
            print(
                f"[INFO]: Terrain map: {world.terrain}, {world.num_levels} x {world.tiles_per_level} tiles of "
                f"{world.tile_size:g} m, difficulty {difficulty}, seed {world.seed} (same map again: --seed "
                f"{world.seed})",
                flush=True,
            )
        else:
            # lattice terrain (particle-filter curriculum): every reset on the easiest tile of a random type (as
            # render_recovery.py), or on the --terrain tile, pinned once the env exists
            terrain_curriculum.params["warmup_iterations"] = 10**9
            if type_name is not None:
                generator = env_cfg.scene.terrain.terrain_generator
                if type_name not in generator.sub_terrains:
                    raise ValueError(f"terrain type '{type_name}' not in this task's {list(generator.sub_terrains)}")
                if level is None:
                    raise ValueError("lattice terrain needs type:level, e.g. stairs:0.3")

        # the keyboard owns the command: zero ranges so a reset resample stays still, no heading or standing envs
        cmd_cfg = getattr(env_cfg.commands, COMMAND_NAME)
        v_x, w_z = cmd_cfg.ranges.lin_vel_x[1], cmd_cfg.ranges.ang_vel_z[1]
        cmd_cfg.ranges.lin_vel_x = cmd_cfg.ranges.lin_vel_y = cmd_cfg.ranges.ang_vel_z = (0.0, 0.0)
        cmd_cfg.ranges.heading = None
        cmd_cfg.heading_command = False
        cmd_cfg.rel_standing_envs = 0.0
        cmd_cfg.resampling_time_range = (1e6, 1e6)
        # no time-out resets while driving (1 h)
        env_cfg.episode_length_s = 3600.0
        # no other automatic reset: every termination but the time-out never fires; the terms are kept, not removed,
        # since rewards may read them (the Recovery tasks' fall). R resets by hand
        for term in vars(env_cfg.terminations).values():
            if term is not None and not getattr(term, "time_out", True):
                term.func, term.params = _never, {}
        # camera follows robot 0
        env_cfg.viewer.origin_type = "asset_root"
        env_cfg.viewer.asset_name = "robot"
        env_cfg.viewer.eye = CAMERA_EYE
        env_cfg.viewer.lookat = (0.0, 0.0, 0.0)
        if args.widen:
            # the fine-tune's widening load (zero weights on the inputs the walking policy never had)
            OnPolicyRunner.load = runpy.run_path("scripts/forge/train_widen.py")["_load"]

        log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        resume_path = _resolve_checkpoint(args_cli, agent_cfg, env_cfg, log_root_path)
        if resume_path is None:
            return
        env_cfg.log_dir = os.path.dirname(resume_path)

        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        try:
            env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            runner = RUNNERS[agent_cfg.class_name](env, to_dict(agent_cfg), log_dir=None, device=agent_cfg.device)
            logger.info(f"Loading model checkpoint from: {resume_path}")
            runner.load(resume_path)
            policy = runner.get_inference_policy(device=env.unwrapped.device)

            keyboard = Se2Keyboard(Se2KeyboardCfg(sim_device=env.unwrapped.device))
            # replace the stock arrow/numpad bindings; "L" (zero command) is kept by Se2Keyboard
            keyboard._INPUT_KEY_MAPPING = {
                "W": np.array([v_x, 0.0, 0.0]),
                "S": np.array([-v_x, 0.0, 0.0]),
                "A": np.array([0.0, 0.0, w_z]),
                "D": np.array([0.0, 0.0, -w_z]),
            }
            command = env.unwrapped.command_manager.get_term(COMMAND_NAME).vel_command_b
            logger.info(f"Keyboard play: W/S v_x = +/-{v_x} m/s, A/D w_z = +/-{w_z} rad/s, L = stop")

            # terrain pin and fault keys: the helpers of the recovery videos
            recovery = runpy.run_path("scripts/forge/recovery/render_recovery.py")
            base = env.unwrapped
            if type_name is not None and terrain_curriculum is not None:
                logger.info(f"Terrain: {recovery['_pin'](base, type_name, float(level))}")
            # fault keys, on a Recovery task only (its three injectors; ANYmal D has no stuck foot)
            events = base.event_manager
            terms = [x for v in events.active_terms.values() for x in v]
            pending = []  # faults pressed since the last step: armed in step(), never inside the carb callback
            if "recovery_signals" in terms:
                timing = SimpleNamespace(
                    onset=0.0, fault_s=args.fault_s, slip_s=args.fault_s, busy=True, stuck_s=args.fault_s
                )
                recovery["_configure"](base, "walk", timing)  # random faults off, stuck hold capped at --fault_s
                for key, kind in FAULT_KEYS.items():
                    if kind != "stuck" or "foot_stuck" in terms:
                        keyboard.add_callback(key, lambda kind=kind: pending.append(kind))
                logger.info(f"Fault keys: 1 motor, 2 stuck foot (A2), 3 slip, {args.fault_s} s each")
            # camera keys: orbit and zoom around robot 0; the Kit visualizer adds its eye offset to the robot's
            # position every frame, so the new offset is written to its cfg in step()
            kit_views = [v for v in base.sim.visualizers if v.cfg.backend.visualizer_type == "kit"]
            camera = {"yaw": float(np.arctan2(CAMERA_EYE[1], CAMERA_EYE[0])), "scale": 1.0, "moved": False}

            def move_camera(d_yaw: float, zoom: float) -> None:
                camera["yaw"] += d_yaw
                camera["scale"] = float(np.clip(camera["scale"] * zoom, *CAMERA_SCALE))
                camera["moved"] = True

            for key, (d_yaw, zoom) in CAMERA_KEYS.items():
                keyboard.add_callback(key, lambda d_yaw=d_yaw, zoom=zoom: move_camera(d_yaw, zoom))
            logger.info("Camera keys: LEFT/RIGHT orbit, UP/DOWN zoom in/out")
            # manual reset, done in step() like the faults
            reset_pressed = []
            keyboard.add_callback(RESET_KEY, lambda: reset_pressed.append(True))
            logger.info(f"Reset key: {RESET_KEY}")
            env.reset()  # the first reset drew the task's random faults and tile

            obs = env.get_observations()

            def step() -> None:
                nonlocal obs
                if reset_pressed:
                    reset_pressed.clear()
                    env.reset()
                    obs = env.get_observations()
                    policy.reset(torch.ones(base.num_envs, dtype=torch.long, device=base.device))  # as the dones
                    logger.info("Reset")
                if pending:
                    for kind in pending:
                        recovery["_arm"](base, kind, timing)
                        logger.info(f"Fault: {kind}")
                    pending.clear()
                    # _arm leaves the share at 1: back to 0, so the reset after a fall brings no fault
                    events.get_term_cfg("motor_fault").func.fault_cfg.p_fault = 0.0
                    events.get_term_cfg("slip").params["p_slip"] = 0.0
                    if "foot_stuck" in terms:
                        events.get_term_cfg("foot_stuck").func.stuck_cfg.p_stuck = 0.0
                if camera["moved"]:
                    radius = float(np.hypot(CAMERA_EYE[0], CAMERA_EYE[1])) * camera["scale"]
                    eye = (
                        radius * np.cos(camera["yaw"]),
                        radius * np.sin(camera["yaw"]),
                        CAMERA_EYE[2] * camera["scale"],
                    )
                    for view in kit_views:
                        view.cfg.eye = tuple(float(x) for x in eye)
                    camera["moved"] = False
                # (v_x, v_y, w_z) for every env; seen by the policy from the next observation on
                command[:] = keyboard.advance()
                obs, _, dones, _ = env.step(policy(obs))
                policy.reset(dones)

            run_playback(step, dt=base.step_dt, args_cli=args_cli, env_cfg=env_cfg)
        finally:
            close_env(env)


if __name__ == "__main__":
    main()
