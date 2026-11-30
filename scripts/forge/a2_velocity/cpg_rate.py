# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Measure the CPG leg frequency a trained A2 CPG policy uses, per forward command.

Runs the training env (its own terrain and curriculum) with the command held at each ``--vx`` for ``--seconds``
and prints, per command: the base frequency f_0, the mean leg frequency f_0 + dphi / (2 pi dt), its share of steps
at the upper / lower limit of the phase action, the lift-off rate per leg from the foot contacts, and the forward
velocity::

    euler enqueue cpg_rate -- python scripts/forge/a2_velocity/cpg_rate.py \\
        --task IsaacContrib-Velocity-A2Study-RobustTeacherLattice \\
        --checkpoint logs/rsl_rl/<experiment>/<run dir>/model_<N>.pt --out logs/cpg_rate/<name>
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402

import torch  # noqa: E402

FEET = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]


def _t(x):
    """Torch view of a sensor or asset data buffer (some expose ``.torch``)."""
    return getattr(x, "torch", x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument(
        "--feet",
        nargs=4,
        default=FEET,
        help="Foot bodies in the order FL FR RL RR (ANYmal D: LF_FOOT RF_FOOT LH_FOOT RH_FOOT).",
    )
    parser.add_argument("--vx", type=float, nargs="+", default=(0.0, 0.5, 1.0), help="Forward commands [m/s].")
    parser.add_argument("--seconds", type=float, default=10.0, help="Rollout per command [s].")
    parser.add_argument("--contact_force", type=float, default=5.0, help="Foot contact threshold [N].")
    parser.add_argument("--zero_actions", action="store_true", help="Run the bare CPG (all actions 0), no policy.")
    parser.add_argument("--easiest", action="store_true", help="Keep every robot on the easiest terrain.")
    parser.add_argument("--scalar_std", action="store_true", help="Load a checkpoint with a scalar (not log) std.")
    parser.add_argument("--fall_depth", type=float, default=6.0, help="Base beyond +-this z [m] counts as a blow-up.")
    parser.add_argument(
        "--train_commands", action="store_true", help="Keep the training commands (resampled) instead of --vx."
    )
    args, argv = parser.parse_known_args()

    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.app import launch_simulation
    from isaaclab.utils import math as math_utils
    from isaaclab.utils import to_dict

    from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
    from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args, _resolve_checkpoint
    from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from isaaclab_tasks.forge.velocity.a2_velocity.mdp.lattice_terrains import lattice_tiles
    from isaaclab_tasks.utils import resolve_task_config

    args_cli = _parse_args(argv)
    if args_cli.num_envs is None:
        args_cli.num_envs = 256
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)
    with launch_simulation(env_cfg, args_cli):
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        if args.scalar_std:
            # checkpoints trained before the runner switched to log-std
            agent_cfg.actor.distribution_cfg.std_type = "scalar"
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        env_cfg.commands.base_velocity.heading_command = False
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
        if args.easiest:
            # lattice task: the warm start for the whole rollout; terrain-level tasks: the first row only
            if getattr(env_cfg.curriculum, "terrain_particle_filter", None) is not None:
                env_cfg.curriculum.terrain_particle_filter.params["warmup_iterations"] = 10**9
            else:
                env_cfg.scene.terrain.max_init_terrain_level = 0
                env_cfg.curriculum.terrain_levels = None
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
            if args.zero_actions:
                zeros = torch.zeros(env.num_envs, env.unwrapped.action_manager.total_action_dim, device=env.device)

                def policy(obs):  # noqa: F811
                    return zeros

                policy.reset = lambda dones: None
            base = env.unwrapped
            robot = base.scene["robot"]
            sensor = base.scene["contact_forces"]
            feet = sensor.find_bodies(args.feet, preserve_order=True)[0]
            clock = base.action_manager.get_term("joint_pos")
            command = base.command_manager.get_term("base_velocity").vel_command_b
            dt = base.step_dt
            # tasks without a CPG (plain joint-position actions): the CPG columns read 0
            has_cpg = hasattr(clock, "delta_phase")
            f0 = clock.base_frequency if has_cpg else 0.0
            limit = clock.cfg.phase_offset_scale if has_cpg else 1.0

            lines = [f"policy {resume_path}", f"{base.num_envs} envs, {args.seconds} s per command, dt {dt} s"]
            span = limit / (2 * math.pi * dt)
            if has_cpg:
                lines.append(
                    f"f_0 {f0:.3f} Hz (period {1 / f0:.3f} s);"
                    f" leg frequency range [{f0 - span:.3f}, {f0 + span:.3f}] Hz"
                )
            else:
                lines.append("no CPG in this task: the leg freq / at max / at min columns are 0")
            lines.append("cmd vx | leg freq [Hz] (FL FR RL RR)     | at max | at min | lift-offs/s (FL FR RL RR) | vx")
            # foot motion (per leg FL FR RL RR): dominant frequency of the foot height in the base frame (peak of
            # the env-averaged spectrum), mean peak-to-peak foot height, share of steps in contact
            motion = ["cmd vx | foot-height peak [Hz]   | foot-height p2p [m]     | contact share"]
            body_feet = robot.find_bodies(args.feet, preserve_order=True)[0]
            # lattice task: share of steps each robot spends on the tile its episode was assigned to
            manager = base.curriculum_manager
            pf = None
            if "terrain_particle_filter" in manager.active_terms:
                pf = manager._term_cfgs[manager.active_terms.index("terrain_particle_filter")].func
                # mean normalized lattice index of every tile (0 easiest, 1 hardest; filler tiles 0)
                sub_terrains = base.scene.terrain.cfg.terrain_generator.sub_terrains
                levels = []
                for name, idx in lattice_tiles(sub_terrains):
                    sizes = [len(v) for v in sub_terrains[name].lattice.values()]
                    levels.append(sum(i / max(s - 1, 1) for i, s in zip(idx, sizes)) / len(sizes))
                tile_level = torch.zeros(len(pf.centers), device=base.device)
                tile_level[: len(levels)] = torch.tensor(levels, device=base.device)
                tile_name = [name for name, _ in lattice_tiles(sub_terrains)]
                tile_name += ["filler"] * (len(pf.centers) - len(tile_name))
                # robots whose base is more than --fall_depth from z = 0 (beyond every tile surface): fell through,
                # or off the terrain; counted once per episode by the tile they were over when it was first seen
                falls: dict[str, int] = {}
                fallen = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)
            # joint limits: hard (simulator) and soft (rewards) [rad], and per command the min / max angle reached,
            # the share of steps within 0.02 rad of a hard limit and the largest overshoot past one
            hard = _t(robot.data.joint_pos_limits)[0]
            soft = _t(robot.data.soft_joint_pos_limits)[0]
            joints = ["joint | hard limits [rad] | soft limits [rad]"]
            for j, name in enumerate(robot.joint_names):
                joints.append(f"{name} | {hard[j, 0]:.3f} {hard[j, 1]:.3f} | {soft[j, 0]:.3f} {soft[j, 1]:.3f}")
            spacing = ["cmd vx | width front hind [m] | length left right [m] | mean foot (x, y) FL FR RL RR [m]"]
            obs = env.get_observations()
            for vx in args.vx:
                q_min = torch.full((len(robot.joint_names),), math.inf, device=base.device)
                q_max = -q_min
                near_hard = torch.zeros(len(robot.joint_names), device=base.device)
                past_soft = torch.zeros(len(robot.joint_names), device=base.device)
                overshoot = torch.zeros(len(robot.joint_names), device=base.device)
                n = round(args.seconds / dt)
                freq = torch.zeros(4, device=base.device)
                at_max = at_min = 0.0
                liftoffs = torch.zeros(4, device=base.device)
                in_contact = torch.zeros(4, device=base.device)
                foot_z = []
                # foot spectrum: skip the first second (command switch, spawn settle) and use only robots without a
                # reset in the window; a reset jumps the foot height and swamps the spectrum and the peak-to-peak
                warm = min(round(1.0 / dt), n // 2)
                no_reset = torch.ones(base.num_envs, dtype=torch.bool, device=base.device)
                vel = on_tile = under_sum = under_hard = 0.0
                prev = torch.ones(base.num_envs, 4, dtype=torch.bool, device=base.device)
                with torch.inference_mode():
                    for step in range(n):
                        if not args.train_commands:
                            command[:] = torch.tensor((vx, 0.0, 0.0), device=base.device)
                        obs, _, dones, _ = env.step(policy(obs))
                        if pf is not None:
                            offset = _t(robot.data.root_pos_w)[:, :2] - pf.tile_center[:, :2]
                            on_tile += float((offset.abs().amax(dim=1) < pf.tile_half_size).float().mean())
                            nearest = torch.cdist(_t(robot.data.root_pos_w)[:, :2], pf.centers[:, :2]).argmin(dim=1)
                            under = tile_level[nearest]
                            under_sum += float(under.mean())
                            under_hard += float((under > 0.5).float().mean())
                            low = _t(robot.data.root_pos_w)[:, 2].abs() > args.fall_depth
                            for i in torch.nonzero(low & ~fallen).flatten().tolist():
                                key = f"{tile_name[nearest[i]]}@{float(tile_level[nearest[i]]):.2f}"
                                falls[key] = falls.get(key, 0) + 1
                            fallen = (fallen | low) & ~dones.bool()
                        policy.reset(dones)
                        if has_cpg:
                            dphi = clock.delta_phase
                            freq += (f0 + dphi / (2 * math.pi * dt)).mean(0)
                            at_max += float((dphi >= 0.999 * limit).float().mean())
                            at_min += float((dphi <= -0.999 * limit).float().mean())
                        contact = _t(sensor.data.net_forces_w)[:, feet, 2] > args.contact_force
                        liftoffs += (prev & ~contact & ~dones.bool().unsqueeze(1)).float().sum(0)
                        in_contact += contact.float().mean(0)
                        prev = contact
                        vel += float(_t(robot.data.root_lin_vel_b)[:, 0].mean())
                        q = _t(robot.data.joint_pos)
                        q_min = torch.minimum(q_min, q.amin(0))
                        q_max = torch.maximum(q_max, q.amax(0))
                        near_hard += ((q < hard[:, 0] + 0.02) | (q > hard[:, 1] - 0.02)).float().mean(0)
                        past_soft += ((q < soft[:, 0]) | (q > soft[:, 1])).float().mean(0)
                        over = torch.maximum(hard[:, 0] - q, q - hard[:, 1]).clamp(min=0).amax(0)
                        overshoot = torch.maximum(overshoot, over)
                        if step < warm:
                            continue
                        no_reset &= ~dones.bool()
                        rel = _t(robot.data.body_pos_w)[:, body_feet] - _t(robot.data.root_pos_w)[:, None]
                        quat = _t(robot.data.root_quat_w)[:, None].expand(-1, 4, -1).reshape(-1, 4)
                        foot_z.append(math_utils.quat_apply_inverse(quat, rel.reshape(-1, 3)).view(-1, 4, 3))
                f = " ".join(f"{v:.2f}" for v in (freq / n).tolist())
                lo = " ".join(f"{v:.2f}" for v in (liftoffs / (base.num_envs * n * dt)).tolist())
                lines.append(f"{vx:6.2f} | {f:31s} | {at_max / n:6.2f} | {at_min / n:6.2f} | {lo:25s} | {vel / n:.2f}")
                joints.append(f"cmd vx {vx:.2f}: joint | min max [rad] | near hard | past soft | overshoot [rad]")
                for j, name in enumerate(robot.joint_names):
                    joints.append(
                        f"  {name} | {q_min[j]:.3f} {q_max[j]:.3f} | {near_hard[j] / n:.3f} | {past_soft[j] / n:.3f}"
                        f" | {overshoot[j]:.3f}"
                    )
                if pf is not None:
                    lines.append(
                        f"       on own tile {on_tile / n:.2f}; lattice level of the tile underfoot: mean"
                        f" {under_sum / n:.2f}, share of steps on tiles with level > 0.5: {under_hard / n:.2f}"
                    )
                    lines.append(f"       base beyond z = +-{args.fall_depth} m (tile type@level: robots): {falls}")
                xyz = torch.stack(foot_z)[:, no_reset]  # (steps, robots without a reset, legs, xyz) in the base frame
                if xyz.shape[1] == 0:
                    motion.append(f"{vx:6.2f} | every robot reset in the window; no foot spectrum")
                    continue
                z = xyz[..., 2]
                # foot spacing in the base frame, mean over steps and robots [m]: width front (FL-FR) and hind
                # (RL-RR), length left (FL-RL) and right (FR-RR)
                mean = xyz.mean((0, 1))
                spacing.append(
                    f"{vx:6.2f} | {mean[0, 1] - mean[1, 1]:.3f} {mean[2, 1] - mean[3, 1]:.3f}"
                    f" | {mean[0, 0] - mean[2, 0]:.3f} {mean[1, 0] - mean[3, 0]:.3f}"
                    f" | " + " ".join(f"({v[0]:+.3f}, {v[1]:+.3f})" for v in mean[:, :2].tolist())
                )
                power = torch.fft.rfft(z - z.mean(0), dim=0).abs().pow(2).mean(1)  # (freqs, legs)
                hz = torch.fft.rfftfreq(z.shape[0], dt).to(base.device)
                peak = hz[1:][power[1:].argmax(0)]
                # slow posture changes on hilly tiles can dominate; the stepping peak above 0.5 Hz and its share of
                # the power above 0.5 Hz (1 = one sharp line, small = no common period)
                fast = hz > 0.5
                step_peak = hz[fast][power[fast].argmax(0)]
                step_share = power[fast].amax(0) / power[fast].sum(0).clamp(min=1e-12)
                p2p = (z.amax(0) - z.amin(0)).mean(0)
                motion.append(
                    f"{vx:6.2f} | "
                    + " ".join(f"{v:.2f}" for v in peak.tolist()).ljust(23)
                    + " | "
                    + " ".join(f"{v:.3f}" for v in p2p.tolist()).ljust(23)
                    + " | "
                    + " ".join(f"{v:.2f}" for v in (in_contact / n).tolist())
                    + " | peak > 0.5 Hz: "
                    + " ".join(f"{v:.2f}" for v in step_peak.tolist())
                    + " (share "
                    + " ".join(f"{v:.2f}" for v in step_share.tolist())
                    + f") | {z.shape[1]} robots without a reset; base above foot [m] "
                    + " ".join(f"{v:.3f}" for v in (-z.mean((0, 1))).tolist())
                )
            lines += motion + spacing + joints
            text = "\n".join(lines)
            print(text, flush=True)
            os.makedirs(args.out, exist_ok=True)
            with open(os.path.join(args.out, "cpg_rate.txt"), "w") as f:
                f.write(text + "\n")
        finally:
            close_env(env)


if __name__ == "__main__":
    main()
