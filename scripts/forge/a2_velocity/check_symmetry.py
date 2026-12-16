# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Does the left-right mirror of ``mdp/symmetry.py`` match what the simulator produces from a mirrored state?

Builds the task on flat ground with every randomization that breaks mirror equivalence off (observation noise, mass,
COM, pushes, friction, command resampling; resets are deterministic). Envs ``i`` (A) and ``i + N/2`` (B) are put in
mirrored states (root pose and velocity, joint positions and velocities, command, a constant base wrench, the sampled
foot friction) and stepped with random smooth actions for A and the mirrored actions for B. At every step the mirror of
A's observations is compared with B's, per group and per term. A wrong sign or swap shows as an O(1) error in exactly
that term::

    euler enqueue sym_check -- python scripts/forge/a2_velocity/check_symmetry.py \\
        --task IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Fast-Blind-Hip-Stand-Exp-Mix --num_envs 64

The robot's state is mirrored here with its own small name rules (not the module's tables), so the test is not circular.
The mirror plane is the world x-z plane through each tile origin: A starts at a random yaw ``psi`` and B at ``-psi``,
so the y-flip of the world-frame contact forces and normals is tested at every yaw.
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import re  # noqa: E402

import torch  # noqa: E402

LEG_SWAP = {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"}


def mirror(name: str) -> str:
    return re.sub(r"(FL|FR|RL|RR)", lambda m: LEG_SWAP[m.group(1)], name, count=1)


def _t(x):
    """Torch view of a sensor or asset data buffer (some expose ``.torch``)."""
    return getattr(x, "torch", x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=100, help="Steps after the mirrored start.")
    parser.add_argument("--early", type=int, default=6, help="Steps counted as 'early' (free fall, before touch-down).")
    parser.add_argument("--height", type=float, default=0.6, help="Start height of the base [m]; feet start in the air.")
    parser.add_argument("--rel_tol", type=float, default=1e-3, help="Tolerance as a share of the term's largest value.")
    args, argv = parser.parse_known_args()

    from isaaclab.app import launch_simulation
    from isaaclab.utils import math as math_utils

    from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args
    from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env

    from isaaclab_tasks.forge.velocity.a2_velocity.mdp import flat_terrain, symmetry
    from isaaclab_tasks.utils import resolve_task_config

    args_cli = _parse_args(argv)
    if args_cli.num_envs is None:
        args_cli.num_envs = 64
    assert args_cli.num_envs % 2 == 0, "needs an even number of envs"
    env_cfg, _ = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)
    with launch_simulation(env_cfg, args_cli):
        apply_env_overrides(args_cli, env_cfg)
        torch.manual_seed(0)
        # -- everything that breaks mirror equivalence off
        for group in vars(env_cfg.observations).values():
            if hasattr(group, "enable_corruption"):
                group.enable_corruption = False
        events = env_cfg.events
        for name in ("physics_material", "add_base_mass", "base_com", "base_external_force_torque", "push_robot"):
            if hasattr(events, name):
                setattr(events, name, None)
        friction = events.foot_friction.params
        friction.update(friction_range=(0.8, 0.8), friction_std=None, low_friction_prob=0.0)
        events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
        events.reset_base.params["velocity_range"] = {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
        events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        command = env_cfg.commands.base_velocity
        command.resampling_time_range = (1e6, 1e6)
        command.heading_command = False
        command.rel_standing_envs = 0.0
        command.rel_slow_envs = 0.0
        env_cfg.episode_length_s = 3600.0
        # -- flat ground: every lattice tile flat, the warm start (easiest tile) for the whole check
        for sub_cfg in env_cfg.scene.terrain.terrain_generator.sub_terrains.values():
            sub_cfg.function = flat_terrain
        env_cfg.curriculum.terrain_particle_filter.params["warmup_iterations"] = 10**9
        scanners = list(env_cfg.observations.terrain.foot_heights.params["sensor_names"])

        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        try:
            with torch.no_grad():
                run(env.unwrapped, args, scanners, symmetry, math_utils)
        finally:
            close_env(env)


def run(base, args, scanners, symmetry, math_utils) -> None:
    device = base.device
    n = base.num_envs
    half = n // 2
    a_ids = torch.arange(half, device=device)
    b_ids = a_ids + half
    robot = base.scene["robot"]
    manager = base.observation_manager

    # -- name-derived layout, printed for the audit
    joints = list(robot.joint_names)
    jperm = torch.tensor([joints.index(mirror(j)) for j in joints], device=device)
    jsign = torch.tensor([-1.0 if "_hip_" in j else 1.0 for j in joints], device=device)
    print("\njoints (observation / action order), mirror source index and sign:")
    for i, name in enumerate(joints):
        print(f"  {i:2d} {name:14s} <- {jperm[i].item():2d} {joints[jperm[i]]:14s} sign {jsign[i]:+.0f}")
    default = _t(robot.data.default_joint_pos)[0]
    print("default joint pos:", {j: round(float(q), 3) for j, q in zip(joints, default)})

    base.reset()
    # -- mirrored start: A random, B its mirror image
    q_a = default + 0.15 * (2 * torch.rand(half, 12, device=device) - 1)
    dq_a = 0.3 * torch.randn(half, 12, device=device)
    roll, pitch = 0.1 * (2 * torch.rand(2, half, device=device) - 1)
    yaw = torch.pi * (2 * torch.rand(half, device=device) - 1)
    quat_a = math_utils.quat_from_euler_xyz(roll, pitch, yaw)
    quat_b = math_utils.quat_from_euler_xyz(-roll, pitch, -yaw)
    # isaaclab.utils.math.quat_from_euler_xyz returns (x, y, z, w) in this version (see its docstring)
    lin = 0.3 * torch.randn(half, 3, device=device)
    ang = 0.3 * torch.randn(half, 3, device=device)
    # start in the air: until touch-down the two halves must agree to rounding, after it contacts make them drift
    height = torch.tensor([0.0, 0.0, args.height], device=device)
    origins = base.scene.env_origins
    flip_vec = torch.tensor([1.0, -1.0, 1.0], device=device)
    flip_axial = torch.tensor([-1.0, 1.0, -1.0], device=device)
    for ids, q, dq, quat, lv, av in (
        (a_ids, q_a, dq_a, quat_a, lin, ang),
        (b_ids, q_a[:, jperm] * jsign, dq_a[:, jperm] * jsign, quat_b, lin * flip_vec, ang * flip_axial),
    ):
        robot.write_root_pose_to_sim_index(root_pose=torch.cat([origins[ids] + height, quat], dim=-1), env_ids=ids)
        robot.write_root_velocity_to_sim_index(root_velocity=torch.cat([lv, av], dim=-1), env_ids=ids)
        robot.write_joint_position_to_sim_index(position=q, joint_ids=slice(None), env_ids=ids)
        robot.write_joint_velocity_to_sim_index(velocity=dq, joint_ids=slice(None), env_ids=ids)
    # command (v_x, v_y, w_z) -> (v_x, -v_y, -w_z)
    cmd = base.command_manager.get_term("base_velocity").vel_command_b
    c_a = torch.stack([0.8 * torch.rand(half, device=device), 0.3 * torch.randn(half, device=device), 0.3 * torch.randn(half, device=device)], 1)
    cmd[a_ids] = c_a
    cmd[b_ids] = c_a * torch.tensor([1.0, -1.0, -1.0], device=device)
    # constant base wrench: force a vector, torque a pseudo-vector (applied in the base frame)
    base_id = robot.find_bodies("base_link")[0]
    f_a, t_a = 3.0 * torch.randn(half, 3, device=device), 0.5 * torch.randn(half, 3, device=device)
    for ids, f, t in ((a_ids, f_a, t_a), (b_ids, f_a * flip_vec, t_a * flip_axial)):
        robot.permanent_wrench_composer.set_forces_and_torques_index(
            forces=f[:, None], torques=t[:, None], body_ids=base_id, env_ids=ids
        )
    # sampled foot friction (observation only; the simulator keeps 0.8 for all feet): B has the feet swapped
    friction_term = base.event_manager.get_term_cfg("foot_friction")
    foot_cfg = friction_term.params["asset_cfg"]
    foot_names = [robot.body_names[i] for i in foot_cfg.body_ids]
    fperm = torch.tensor([foot_names.index(mirror(f)) for f in foot_names], device=device)
    mu = 0.6 + 0.4 * torch.rand(half, len(foot_names), device=device)
    friction_term.func.foot_friction[a_ids] = mu
    friction_term.func.foot_friction[b_ids] = mu[:, fperm]

    # -- layout printout
    sensor = base.scene.sensors["contact_forces"]
    print("\nfoot order of the per-foot terms:", foot_names)
    for group in manager.active_terms:
        for term, cfg in zip(manager.active_terms[group], manager._group_obs_term_cfgs[group]):
            sensor_cfg = cfg.params.get("sensor_cfg")
            if sensor_cfg is not None:
                print(f"  {group}/{term}: bodies {symmetry._body_names(base, sensor_cfg)}")
    for name in scanners:
        offsets = symmetry._ray_offsets(base.scene.sensors[name])
        print(f"ray offsets (x, y) of {name}: {[tuple(round(v, 4) for v in o) for o in offsets.tolist()]}")
    ray_perm = symmetry._ray_maps(base, scanners)[0]
    print("ray permutation (output index <- input index, 9 rays per scanner in order", scanners, "):")
    print(" ", ray_perm)

    # -- stepping: smooth random actions for A, mirrored for B
    freq = 0.5 + 1.5 * torch.rand(half, 12, device=device)
    phase = 2 * torch.pi * torch.rand(half, 12, device=device)
    alive = torch.ones(half, dtype=torch.bool, device=device)
    names, dims = [], []
    for group in manager.active_terms:
        for term, dim in zip(manager.active_terms[group], manager.group_obs_term_dim[group]):
            names.append((group, term))
            dims.append(dim[0])
    stats = {k: {"early": 0.0, "late": 0.0, "scale": 0.0, "bad": 0, "n": 0} for k in names}
    # mean |error| of three candidates against B: the mirror, the mirror with signs ignored, A without any mirror
    means = {k: {"early": torch.zeros(3), "late": torch.zeros(3), "n_early": 0, "n_late": 0} for k in names}
    geometry = {"early": 0.0, "late": 0.0}
    for step in range(args.steps):
        a_act = 0.4 * torch.sin(2 * torch.pi * freq * step * base.step_dt + phase)
        actions = torch.cat([a_act, a_act[:, jperm] * jsign], dim=0)
        obs, _, terminated, truncated, _ = base.step(actions)
        done = (terminated | truncated)
        alive &= ~(done[a_ids] | done[b_ids])
        if not alive.any():
            print("all pairs ended")
            break
        mirrored, _ = symmetry.compute_symmetric_states(base, {g: v[a_ids] for g, v in obs.items()}, None)
        phase_key = "early" if step < args.early else "late"
        offset = {g: 0 for g in obs}
        for (group, term), dim in zip(names, dims):
            lo = offset[group]
            offset[group] += dim
            want = mirrored[group][half:, lo : lo + dim][alive]
            got = obs[group][b_ids][:, lo : lo + dim][alive]
            err = (want - got).abs()
            s = stats[(group, term)]
            s[phase_key] = max(s[phase_key], err.max().item())
            s["scale"] = max(s["scale"], got.abs().max().item())
            s["bad"] += int((err > args.rel_tol * max(1.0, s["scale"])).sum())
            s["n"] += err.numel()
            source = obs[group][a_ids][:, lo : lo + dim][alive]
            m = means[(group, term)]
            m[phase_key] += torch.stack(
                [err.mean(), (want.abs() - got.abs()).abs().mean(), (source - got).abs().mean()]
            ).cpu()
            m["n_" + phase_key] += 1
        # geometry of the foot rays: hit positions of B's rays are the y-flipped hits of A's partner rays
        hits = torch.cat([_t(base.scene.sensors[s].data.ray_hits_w)[..., :] for s in scanners], dim=1)
        rel = hits - origins[:, None]
        want_xy = rel[a_ids][:, ray_perm, :2] * torch.tensor([1.0, -1.0], device=device)
        gerr = (want_xy - rel[b_ids][..., :2]).abs()[alive].max().item()
        geometry[phase_key] = max(geometry[phase_key], gerr)

    print(f"\npairs still alive at the end: {int(alive.sum())} / {half}; steps {step + 1}")
    print(f"tolerance: {args.rel_tol} x max(1, term's largest value); early = first {args.early} steps")
    print(f"{'group/term':32s} {'dim':>4s} {'max|obs|':>10s} {'err early':>10s} {'err late':>10s} {'bad/n':>14s}  result")
    fails = 0
    for (group, term), dim in zip(names, dims):
        s = stats[(group, term)]
        tol = args.rel_tol * max(1.0, s["scale"])
        # judged before touch-down only; after it the pair drifts apart even with a correct mirror (next table)
        ok = s["early"] <= tol
        fails += not ok
        print(
            f"{group + '/' + term:32s} {dim:4d} {s['scale']:10.4f} {s['early']:10.2e} {s['late']:10.2e}"
            f" {s['bad']:6d}/{s['n']:<7d}  {'ok' if ok else 'FAIL'}"
        )
    print(f"foot-ray hit xy geometry (m): early {geometry['early']:.2e} late {geometry['late']:.2e}")
    print(f"RESULT: {fails} of {len(names)} terms FAIL (before touch-down)")
    # a correct mirror: 'mirror' ~ 'no sign' (signs right) and both well below 'no mirror' (swap right)
    print("\nmean |error| against B: mirror / mirror with signs ignored / A without mirror")
    print(f"{'group/term':32s} {'early':>32s} {'late':>32s}")
    for key in names:
        m = means[key]
        early, late = m["early"] / max(m["n_early"], 1), m["late"] / max(m["n_late"], 1)
        row = " ".join(f"{v:10.2e}" for v in early.tolist()) + "  " + " ".join(f"{v:10.2e}" for v in late.tolist())
        print(f"{key[0] + '/' + key[1]:32s} {row}")


if __name__ == "__main__":
    main()
