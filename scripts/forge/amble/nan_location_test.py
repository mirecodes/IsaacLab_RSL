# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Does the non-finite simulation state depend on where the robot is? Count events per spawn location.

In the four-times-wrench runs 59 of 60 events happened at the level-0 end of the 'boxes' columns, 58 of them just
outside the terrain grid. This separates "that place" from "robots go there more often": the envs are split into
groups, each spawned (at every reset) around a fixed point, with the training task's disturbances and random
commands and a trained policy with its action noise. When an env's state becomes non-finite it is counted for its
group and reset. Prints events per million env-steps for each group::

    euler enqueue nan_location -- python scripts/forge/amble/nan_location_test.py \\
        --task IsaacContrib-Velocity-A2Amble-Wrench4 --checkpoint <model.pt> --steps 20000
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

GROUPS = {
    # name: (x, y) spawn point [m]; the teacher terrain grid spans x in [-40, 40] (levels), y in [-80, 80] (types)
    "boxes, border (x -41.5)": (-41.5, 68.0),
    "hills, border (x -41.5)": (-41.5, -68.0),
    "grid_steps, border (x -41.5)": (-41.5, -4.0),
    "boxes, level-0 tile (x -36)": (-36.0, 68.0),
}
SPREAD = 2.0
"""Spawn points are uniform within +-SPREAD [m] of the group's point in x and y (y spans most of the type's columns
for the border groups)."""


def _t(x):
    return getattr(x, "torch", x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=20000, help="Policy steps.")
    parser.add_argument("--out", default="logs/amble/nan_location", help="Output directory.")
    parser.add_argument(
        "--groups",
        nargs="+",
        default=None,
        help="Spawn groups as name:x:y (default: the four groups of GROUPS).",
    )
    parser.add_argument("--spread", type=float, default=SPREAD, help="Spawn half-width [m] around each point.")
    parser.add_argument(
        "--tessellate_border",
        type=float,
        default=None,
        help="Split the terrain border's triangles to edges of at most this length [m] (its top faces are otherwise a "
        "few triangles over 100 m long).",
    )
    parser.add_argument(
        "--substep_probe",
        action="store_true",
        help="Check the state at every collision pass (one per substep; needs use_cuda_graph=False) and print the "
        "contacts and body state of the substep before the first non-finite state.",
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

    if args.tessellate_border:
        import isaaclab.terrains.terrain_generator as terrain_generator

        make_border = terrain_generator.make_border

        def tessellated_border(*a, **k):
            return [m.subdivide_to_size(max_edge=args.tessellate_border) for m in make_border(*a, **k)]

        terrain_generator.make_border = tessellated_border

    args_cli = _parse_args(argv)
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)
    with launch_simulation(env_cfg, args_cli):
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        # the spawn points are set below; the distance-based terrain levels would move them
        env_cfg.curriculum.terrain_levels = None
        log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        resume_path = _resolve_checkpoint(args_cli, agent_cfg, env_cfg, log_root_path)
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        try:
            env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            runner = OnPolicyRunner(env, to_dict(agent_cfg), log_dir=None, device=agent_cfg.device)
            runner.load(resume_path)
            policy = runner.get_inference_policy(device=env.unwrapped.device)
            ckpt = torch.load(resume_path, map_location=env.unwrapped.device, weights_only=False)
            std = ckpt["actor_state_dict"]["distribution.std_param"].abs()
            base = env.unwrapped
            robot = base.scene["robot"]
            n, device = base.num_envs, base.device
            groups = GROUPS
            if args.groups:
                groups = {g.split(":")[0]: tuple(float(v) for v in g.split(":")[1:3]) for g in args.groups}
            names = list(groups)
            group = torch.arange(n, device=device) % len(names)
            points = torch.tensor([groups[k] for k in names], device=device)

            def place(ids: torch.Tensor) -> None:
                """New spawn origins for ids (uniform around their group's point), then reset them."""
                xy = points[group[ids]] + (torch.rand(len(ids), 2, device=device) * 2.0 - 1.0) * args.spread
                origins = base.scene.terrain.env_origins
                origins[ids, :2] = xy
                origins[ids, 2] = 0.0
                base._reset_idx(ids)

            place(torch.arange(n, device=device))
            base.obs_buf = base.observation_manager.compute(update_history=False)
            obs = env.get_observations()
            events = torch.zeros(len(names), device=device)
            env_steps = torch.zeros(len(names), device=device)
            # MuJoCo-Warp solver data: per-world constraint count and overflow bitmask (OverflowType)
            mjw = base.sim.physics_manager._solver.mjw_data
            overflow_steps = torch.zeros(len(names), device=device)
            nefc_max = torch.zeros(len(names), device=device)
            overflow_bits = torch.zeros(len(names), 16, device=device)
            prev_ovf = torch.zeros(n, dtype=torch.long, device=device)
            pm = base.sim.physics_manager
            model = pm.backend.model
            shape_world = model.shape_world.numpy()
            shape_label = list(model.shape_label)
            dumped = [0]

            body_world = model.body_world.numpy()
            probe = {"prev": None, "fired": 0}

            def snapshot_substep(state, contacts) -> dict:
                count = int(contacts.rigid_contact_count.numpy()[0])
                return {
                    "body_q": state.body_q.numpy().copy(),
                    "body_qd": state.body_qd.numpy().copy(),
                    "count": count,
                    "s0": contacts.rigid_contact_shape0.numpy()[:count].copy(),
                    "s1": contacts.rigid_contact_shape1.numpy()[:count].copy(),
                    "p0": contacts.rigid_contact_point0.numpy()[:count].copy(),
                    "p1": contacts.rigid_contact_point1.numpy()[:count].copy(),
                    "n": contacts.rigid_contact_normal.numpy()[:count].copy(),
                    "m0": contacts.rigid_contact_margin0.numpy()[:count].copy(),
                    "m1": contacts.rigid_contact_margin1.numpy()[:count].copy(),
                    "o0": contacts.rigid_contact_offset0.numpy()[:count].copy(),
                    "o1": contacts.rigid_contact_offset1.numpy()[:count].copy(),
                }

            def report_substep(prev: dict, world: int) -> None:
                bodies = np.nonzero(body_world == world)[0]
                print(
                    f"[substep] world {world}: state and contacts one substep before the non-finite state", flush=True
                )
                for b in bodies:
                    print(
                        f"   body {b}: q {prev['body_q'][b].round(4).tolist()}"
                        f"  qd {prev['body_qd'][b].round(3).tolist()}"
                    )
                mine = [
                    k for k in range(prev["count"]) if world in (shape_world[prev["s0"][k]], shape_world[prev["s1"][k]])
                ]
                print(f"   {len(mine)} contacts", flush=True)
                for k in mine:
                    print(
                        f"   {shape_label[prev['s0'][k]].split('/')[-1]}"
                        f" <-> {shape_label[prev['s1'][k]].split('/')[-1]}"
                        f"  p0 {prev['p0'][k].round(4).tolist()}  p1 {prev['p1'][k].round(4).tolist()}"
                        f"  n {prev['n'][k].round(4).tolist()}  margins {prev['m0'][k]:.4f} {prev['m1'][k]:.4f}"
                        f"  o0 {prev['o0'][k].round(4).tolist()}  o1 {prev['o1'][k].round(4).tolist()}",
                        flush=True,
                    )

            if args.substep_probe:
                collide = pm._collision_pipeline.collide

                def probed_collide(state, contacts, *a, **k):
                    out = collide(state, contacts, *a, **k)
                    q = state.body_q.numpy()
                    bad_bodies = ~np.isfinite(q).all(axis=1)
                    if bad_bodies.any() and probe["prev"] is not None and probe["fired"] < 10:
                        for w in sorted(set(body_world[bad_bodies].tolist()))[:2]:
                            report_substep(probe["prev"], int(w))
                        probe["fired"] += 1
                    probe["prev"] = snapshot_substep(state, contacts)
                    return out

                pm._collision_pipeline.collide = probed_collide

            def dump_contacts(e: int) -> None:
                """Print env e's contacts from the last collision pass (its last substep's input state)."""
                c = pm._contacts
                count = int(c.rigid_contact_count.numpy()[0])
                s0 = c.rigid_contact_shape0.numpy()[:count]
                s1 = c.rigid_contact_shape1.numpy()[:count]
                mine = [k for k in range(count) if e in (shape_world[s0[k]], shape_world[s1[k]])]
                p0, p1 = c.rigid_contact_point0.numpy(), c.rigid_contact_point1.numpy()
                nrm, tids = c.rigid_contact_normal.numpy(), c.rigid_contact_tids.numpy()
                m0, m1 = c.rigid_contact_margin0.numpy(), c.rigid_contact_margin1.numpy()
                print(f"[contacts] env {e}: {len(mine)} contacts (total {count})", flush=True)
                for k in mine[:24]:
                    print(
                        f"   {shape_label[s0[k]].split('/')[-1]} <-> {shape_label[s1[k]].split('/')[-1]}"
                        f"  p0 {p0[k].round(4).tolist()}  p1 {p1[k].round(4).tolist()}  n {nrm[k].round(4).tolist()}"
                        f"  margins {m0[k]:.4f} {m1[k]:.4f}  tid {tids[k]}",
                        flush=True,
                    )

            prev_nefc = torch.zeros(n, dtype=torch.long, device=device)
            with torch.inference_mode():
                for step in range(args.steps):
                    actions = policy(obs)
                    obs, _, dones, _ = env.step(actions + torch.randn_like(actions) * std)
                    state = torch.cat(
                        [
                            _t(robot.data.root_pos_w).reshape(n, -1),
                            _t(robot.data.root_lin_vel_w).reshape(n, -1),
                            _t(robot.data.joint_vel).reshape(n, -1),
                        ],
                        dim=1,
                    )
                    bad = ~torch.isfinite(state).all(dim=1)
                    ovf = wp.to_torch(mjw.overflow).long()
                    nefc = wp.to_torch(mjw.nefc).long()
                    bits = ((ovf.unsqueeze(1) >> torch.arange(16, device=device)) & 1).float()
                    for g in range(len(names)):
                        in_g = group == g
                        env_steps[g] += float(in_g.sum())
                        overflow_steps[g] += float((ovf[in_g] != 0).sum())
                        nefc_max[g] = torch.maximum(nefc_max[g], nefc[in_g].max().float())
                        overflow_bits[g] += bits[in_g].sum(0)
                    if bad.any():
                        ids = torch.nonzero(bad).flatten()
                        for i in ids.tolist():
                            events[group[i]] += 1
                        print(
                            f"[nan_location] step {step}: envs {ids.tolist()[:8]} in "
                            f"{[names[int(group[i])] for i in ids.tolist()[:8]]}; overflow t-1 / t0 "
                            f"{[(int(prev_ovf[i]), int(ovf[i])) for i in ids.tolist()[:8]]}; nefc t-1 / t0 "
                            f"{[(int(prev_nefc[i]), int(nefc[i])) for i in ids.tolist()[:8]]}",
                            flush=True,
                        )
                        if dumped[0] < 12:
                            for i in ids.tolist()[:2]:
                                dump_contacts(int(i))
                            dumped[0] += 1
                        place(ids)
                        fresh = base.observation_manager.compute(update_history=False)
                        for key, value in base.obs_buf.items():
                            value[ids] = fresh[key][ids]
                        obs = env.get_observations()
                    prev_ovf, prev_nefc = ovf.clone(), nefc.clone()
                    # natural resets went to the event manager's default origins: keep them on their group's point
                    done_ids = torch.nonzero(dones.bool() & ~bad).flatten()
                    if len(done_ids):
                        origins = base.scene.terrain.env_origins
                        xy = (
                            points[group[done_ids]]
                            + (torch.rand(len(done_ids), 2, device=device) * 2 - 1) * args.spread
                        )
                        origins[done_ids, :2] = xy
                        origins[done_ids, 2] = 0.0
                    if step % 2000 == 0:
                        print(f"[nan_location] step {step}, events so far {events.tolist()}", flush=True)
            lines = [
                f"policy {resume_path}",
                f"task {args_cli.task}, {n} envs, {args.steps} steps, spread {args.spread} m",
            ]
            for g, name in enumerate(names):
                rate = 1e6 * events[g] / env_steps[g]
                lines.append(
                    f"{name:32s} events {int(events[g]):4d}  env-steps {env_steps[g]:.3g}  per 1e6 env-steps {rate:.2f}"
                    f"  overflow steps {int(overflow_steps[g])}  max nefc {int(nefc_max[g])}"
                    f"  overflow bits {[(b, int(c)) for b, c in enumerate(overflow_bits[g].tolist()) if c]}"
                )
            text = "\n".join(lines)
            print(text, flush=True)
            os.makedirs(args.out, exist_ok=True)
            with open(os.path.join(args.out, "nan_location.txt"), "w") as f:
                f.write(text + "\n")
        finally:
            close_env(env)


if __name__ == "__main__":
    main()
