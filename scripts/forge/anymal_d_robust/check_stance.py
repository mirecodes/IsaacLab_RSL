# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check the ANYmal D teacher's CPG before training: leg lengths from the USD and a zero-action rollout.

Prints the sagittal HFE->KFE and KFE->foot lengths (to compare with the action cfg's ``thigh_length`` and
``calf_length``), then runs the policy-free CPG (zero actions, zero command, no disturbances) on the easiest
terrain and prints the lowest base height, the largest actuator torque and the terminations per term::

    python scripts/forge/anymal_d_robust/check_stance.py --task IsaacContrib-Velocity-AnymalDRobust-Teacher \
        --num_envs 64
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402

import torch  # noqa: E402

from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab.utils import math as math_utils  # noqa: E402
from isaaclab.utils import replace  # noqa: E402

from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args  # noqa: E402
from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env  # noqa: E402

from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

from isaaclab_assets.robots.anymal import ANYDRIVE_3_SIMPLE_ACTUATOR_CFG, ANYMAL_C_CFG  # noqa: E402

LEGS = ("LF", "RF", "LH", "RH")
STEPS = 250
"""Rollout length: 5 s at 50 Hz."""


def _sagittal_length(robot, parent: str, child: str) -> torch.Tensor:
    """Distance [m] from ``parent``'s origin to ``child``'s origin in ``parent``'s x-z plane (joint axis = local y)."""
    ids = robot.find_bodies([parent, child], preserve_order=True)[0]
    pos = robot.data.body_pos_w.torch[0, ids]
    quat = robot.data.body_quat_w.torch[0, ids[0]]
    rel = math_utils.quat_apply_inverse(quat[None], (pos[1] - pos[0])[None])[0]
    # x and z show an angle offset of the link at zero joint angle (the IK assumes the link points straight down)
    return torch.stack((rel[[0, 2]].norm(), rel.norm(), rel[0], rel[2]))


def _joint_state(robot) -> dict:
    """Mean over envs, per leg pair and joint: target - q [rad], computed and applied torque [N*m]; foot offsets [m].

    Foot offsets are in the base frame: x forward of the base, |y| sideways, z below.
    """
    out = {}
    error = robot.data.joint_pos_target.torch - robot.data.joint_pos.torch
    computed, applied = robot.data.computed_torque.torch, robot.data.applied_torque.torch
    for pair in ("F", "H"):
        for joint in ("HAA", "HFE", "KFE"):
            ids = robot.find_joints(f"[LR]{pair}_{joint}")[0]
            out[f"{pair}_{joint}"] = [
                round(error[:, ids].mean().item(), 4),
                round(computed[:, ids].mean().item(), 2),
                round(applied[:, ids].mean().item(), 2),
            ]
        feet = robot.find_bodies(f"[LR]{pair}_FOOT")[0]
        rel = robot.data.body_pos_w.torch[:, feet] - robot.data.root_pos_w.torch[:, None]
        quat = robot.data.root_quat_w.torch[:, None].expand(-1, len(feet), -1)
        rel_b = math_utils.quat_apply_inverse(quat.reshape(-1, 4), rel.reshape(-1, 3)).view(-1, len(feet), 3)
        out[f"{pair}_foot_x_absy_z"] = [
            round(v, 3)
            for v in (rel_b[..., 0].mean().item(), rel_b[..., 1].abs().mean().item(), rel_b[..., 2].mean().item())
        ]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stand", action="store_true", help="No swing: hold the nominal stance (CPG lift 0).")
    parser.add_argument("--no_reset_noise", action="store_true", help="Spawn upright at the default joint state.")
    parser.add_argument("--play_mode", action="store_true", help="Build the env with the play-mode overrides.")
    parser.add_argument(
        "--action_noise", type=float, default=0.0, help="Std of Gaussian actions, like the policy's exploration."
    )
    parser.add_argument(
        "--dc_motor", action="store_true", help="Replace the actuator net by the ANYdrive DC-motor PD model."
    )
    parser.add_argument("--anymal_c", action="store_true", help="Replace ANYmal D by ANYmal C (the paper's robot).")
    parser.add_argument(
        "--pd", type=float, nargs=2, default=None, help="Simulator PD (implicit) with these Kp, Kd instead of the net."
    )
    parser.add_argument(
        "--leg_lengths", type=float, nargs=2, default=None, help="CPG IK thigh and calf lengths [m] to use."
    )
    ga, argv = parser.parse_known_args(sys.argv[1:])
    args_cli = _parse_args(argv)
    env_cfg, _ = resolve_task_config(args_cli.task, args_cli.agent, play_mode=ga.play_mode)
    with launch_simulation(env_cfg, args_cli):
        apply_env_overrides(args_cli, env_cfg)
        if ga.stand:
            env_cfg.actions.joint_pos.swing_height = 0.0
        if ga.anymal_c:
            env_cfg.scene.robot = replace(
                ANYMAL_C_CFG,
                prim_path="{ENV_REGEX_NS}/Robot",
                init_state=replace(ANYMAL_C_CFG.init_state, pos=(0.0, 0.0, 0.6)),
            )
        if ga.leg_lengths is not None:
            env_cfg.actions.joint_pos.thigh_length, env_cfg.actions.joint_pos.calf_length = ga.leg_lengths
        if ga.dc_motor:
            env_cfg.scene.robot.actuators = {"legs": ANYDRIVE_3_SIMPLE_ACTUATOR_CFG}
        if ga.pd is not None:
            env_cfg.scene.robot.actuators = {
                "legs": ImplicitActuatorCfg(
                    joint_names_expr=[".*HAA", ".*HFE", ".*KFE"],
                    stiffness=ga.pd[0],
                    damping=ga.pd[1],
                    joint_effort_limit=80.0,
                    joint_velocity_limit=7.5,
                )
            }
        if ga.no_reset_noise:
            env_cfg.events.reset_robot_joints.params.update(
                {"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)}
            )
            env_cfg.events.reset_base.params["pose_range"].update({"roll": (0.0, 0.0), "pitch": (0.0, 0.0)})
            env_cfg.events.reset_base.params["velocity_range"] = {"x": (0.0, 0.0)}
        env_cfg.scene.terrain.max_init_terrain_level = 0
        env_cfg.events.push_robot = None
        if env_cfg.events.base_external_force_torque is not None:
            env_cfg.events.base_external_force_torque.params["force_range"] = (0.0, 0.0)
            env_cfg.events.base_external_force_torque.params["torque_range"] = (0.0, 0.0)
        ranges = env_cfg.commands.base_velocity.ranges
        ranges.lin_vel_x = ranges.lin_vel_y = ranges.ang_vel_z = (0.0, 0.0)
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        try:
            base = env.unwrapped
            robot = base.scene["robot"]
            base.reset()
            result = {"body_names": list(robot.body_names), "lengths": {}}
            result["mass"] = robot.data.body_mass.torch[0].sum().item()
            result["default_joint_pos"] = robot.data.default_joint_pos.torch[0].tolist()
            for leg in LEGS:
                thigh = _sagittal_length(robot, f"{leg}_THIGH", f"{leg}_SHANK")
                shank = _sagittal_length(robot, f"{leg}_SHANK", f"{leg}_FOOT")
                result["lengths"][leg] = {"thigh_xz_3d_x_z": thigh.tolist(), "shank_xz_3d_x_z": shank.tolist()}
            # collision shapes per foot that the friction randomization writes to (0 = it does nothing)
            if "foot_friction" in base.event_manager.active_terms.get("reset", []):
                friction = base.event_manager.get_term_cfg("foot_friction").func
                result["foot_shapes"] = [len(shapes) for shapes in friction._foot_shapes]

            term = base.action_manager.get_term("joint_pos")
            actions = torch.zeros(base.num_envs, term.action_dim, device=base.device)
            origin_z = base.scene.env_origins[:, 2]
            min_height = torch.full((base.num_envs,), 1e9, device=base.device)
            max_torque = 0.0
            dones = {name: 0 for name in base.termination_manager.active_terms}
            # per-step weighted reward of each term, as the paper writes it (Isaac Lab weight x step dt)
            reward_sum = torch.zeros(len(base.reward_manager.active_terms), device=base.device)
            # every 25 steps: mean base height, max torque and terminations per term in that window
            trace = []
            window = {"height": 0.0, "torque": 0.0, "dones": dict.fromkeys(dones, 0)}
            with torch.inference_mode():
                for step in range(1, STEPS + 1):
                    if ga.action_noise > 0.0:
                        actions = ga.action_noise * torch.randn_like(actions)
                    base.step(actions)
                    reward_sum += base.reward_manager._step_reward.mean(dim=0) * base.step_dt / STEPS
                    height = robot.data.root_pos_w.torch[:, 2] - origin_z
                    torque = robot.data.computed_torque.torch.abs().max().item()
                    min_height = torch.minimum(min_height, height)
                    max_torque = max(max_torque, torque)
                    window["height"] += height.mean().item() / 25
                    window["torque"] = max(window["torque"], torque)
                    for name in dones:
                        count = int(base.termination_manager.get_term(name).sum().item())
                        dones[name] += count
                        window["dones"][name] += count
                    if step % 25 == 0:
                        trace.append({"step": step, **window, **_joint_state(robot)})
                        window = {"height": 0.0, "torque": 0.0, "dones": dict.fromkeys(dones, 0)}
            result["min_base_height"] = {"min": min_height.min().item(), "mean": min_height.mean().item()}
            result["max_computed_torque"] = max_torque
            result["terminations"] = dones
            result["step_reward"] = dict(zip(base.reward_manager.active_terms, reward_sum.tolist()))
            result["trace"] = trace
            print("CHECK_STANCE " + json.dumps(result))
        finally:
            close_env(env)


if __name__ == "__main__":
    main()
