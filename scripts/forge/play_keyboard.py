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

Keys add while held and subtract on release. On a ``Recovery`` task the task's random faults are off and faults come
from the keyboard only, on every robot from the next step (the clock of robot 0):

    1       motor fault, ``--fault_s`` s
    2       stuck foot (A2 only), released after ``--fault_s`` s if not pulled free
    3       slip, ``--fault_s`` s (``-Blind-Retreat``: a world-fixed slippery patch ahead of the foot)

Meant for ``-Blind-Hidden`` / ``-Blind-Retreat``, whose risk follows the faults; older variants still fire random
risk events that slow the robot without a fault. Pushes are off (play mode).

Terrain: ``--terrain type:level`` (``level`` 0 easiest, 1 hardest). On lattice terrain every reset goes to one tile,
lattice point ``level`` of every parameter of that type (``render_recovery.py --segments``); without it, the easiest
tile of a random type. On other generators (Unitree's) the map holds only that type, every tile at that difficulty;
without it, the play-mode map (5 x 5 tiles of every type and difficulty).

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
import runpy  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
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


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--widen", action="store_true", help="Walking policy on a Recovery task: zero-pad its inputs.")
    parser.add_argument("--fault_s", type=float, default=4.0, help="Motor fault and slip length, longest stuck hold.")
    parser.add_argument("--terrain", default=None, help="type:level, e.g. stairs:0.3 (0 easiest, 1 hardest).")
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
        from isaaclab.devices import Se2Keyboard, Se2KeyboardCfg

        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed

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
        # lattice terrain (particle-filter curriculum): every reset on the easiest tile of a random type (as
        # render_recovery.py), or on the --terrain tile, pinned once the env exists
        terrain_curriculum = getattr(env_cfg.curriculum, "terrain_particle_filter", None)
        if terrain_curriculum is not None:
            terrain_curriculum.params["warmup_iterations"] = 10**9
        if args.terrain:
            type_name, level = args.terrain.split(":")
            generator = env_cfg.scene.terrain.terrain_generator
            if type_name not in generator.sub_terrains:
                raise ValueError(f"terrain type '{type_name}' not in this task's {list(generator.sub_terrains)}")
            if terrain_curriculum is None:
                # any other generator (e.g. Unitree's): only that type, every tile at that difficulty
                generator.sub_terrains = {type_name: generator.sub_terrains[type_name].replace(proportion=1.0)}
                generator.difficulty_range = (float(level), float(level))
                generator.curriculum = False
        # camera follows robot 0
        env_cfg.viewer.origin_type = "asset_root"
        env_cfg.viewer.asset_name = "robot"
        env_cfg.viewer.eye = (-2.5, -2.5, 1.5)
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
            if args.terrain and terrain_curriculum is not None:
                logger.info(f"Terrain: {recovery['_pin'](base, type_name, float(level))}")
            # fault keys, on a Recovery task only (its three injectors; ANYmal D has no stuck foot)
            events = base.event_manager
            terms = [x for v in events.active_terms.values() for x in v]
            pending = []  # faults pressed since the last step: armed in step(), never inside the carb callback
            if "recovery_signals" in terms:
                timing = SimpleNamespace(onset=0.0, fault_s=args.fault_s, slip_s=args.fault_s, busy=True,
                                         stuck_s=args.fault_s)
                recovery["_configure"](base, "walk", timing)  # random faults off, stuck hold capped at --fault_s
                for key, kind in FAULT_KEYS.items():
                    if kind != "stuck" or "foot_stuck" in terms:
                        keyboard.add_callback(key, lambda kind=kind: pending.append(kind))
                logger.info(f"Fault keys: 1 motor, 2 stuck foot (A2), 3 slip, {args.fault_s} s each")
            env.reset()  # the first reset drew the task's random faults and tile

            obs = env.get_observations()

            def step() -> None:
                nonlocal obs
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
                # (v_x, v_y, w_z) for every env; seen by the policy from the next observation on
                command[:] = keyboard.advance()
                obs, _, dones, _ = env.step(policy(obs))
                policy.reset(dones)

            run_playback(step, dt=base.step_dt, args_cli=args_cli, env_cfg=env_cfg)
        finally:
            close_env(env)


if __name__ == "__main__":
    main()
