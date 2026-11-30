# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Render the ``anymal_d_robust`` lattice terrains to PNGs: per terrain type, its easy, middle and hard tile.

The easy / middle / hard tile takes every lattice parameter at the start, middle and end of its value list (values
are ordered easy to hard); stairs climb up from the platform on the easy and middle tiles and go down on the hard one.
One robot stands at the spawn of each rendered tile for scale (no policy, zero actions for ``--seconds``)::

    euler enqueue terrain_view -- python scripts/forge/anymal_d_robust/terrain_view.py \\
        --task IsaacContrib-Velocity-AnymalDRobust-Stock --out logs/anymal_d_robust/terrain_view

Writes ``<out>/<type>_<easy|middle|hard>.png``.
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import os  # noqa: E402

import torch  # noqa: E402

LEVELS = (("easy", 0.0, 0), ("middle", 0.5, 0), ("hard", 1.0, 1))
"""(name, position in each parameter's value list, stairs direction)."""


def pick(lattice: dict[str, tuple], frac: float, direction: int) -> tuple[int, ...]:
    """Lattice index with every parameter at ``frac`` of its value list (``direction`` for stairs)."""
    return tuple(
        direction if key == "direction" else round(frac * (len(values) - 1)) for key, values in lattice.items()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--seconds", type=float, default=1.0, help="Settling time before the shots [s].")
    parser.add_argument("--eye", type=float, nargs=3, default=(-6.5, -6.5, 5.0), help="Camera offset from the tile [m].")
    args, argv = parser.parse_known_args()

    from PIL import Image

    from isaaclab.app import launch_simulation
    from isaaclab.envs.utils.video_recorder_cfg import CAPTURE_VISUALIZER_TYPES

    from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args
    from isaaclab_rl.entrypoints.common import apply_env_overrides, create_isaaclab_env, pre_launch_video_config

    from isaaclab_tasks.forge.velocity.anymal_d_robust.mdp.terrains import lattice_tiles
    from isaaclab_tasks.utils import resolve_task_config

    args_cli = _parse_args(argv)
    env_cfg, _ = resolve_task_config(args_cli.task, args_cli.agent, play_mode=True)
    sub_terrains = env_cfg.scene.terrain.terrain_generator.sub_terrains
    tiles = lattice_tiles(sub_terrains)
    shots = [
        (f"{name}_{level}", tiles.index((name, pick(dict(cfg.lattice), frac, direction))))
        for name, cfg in sub_terrains.items()
        for level, frac, direction in LEVELS
    ]
    args_cli.num_envs = len(shots)
    # every env is drawn (the task draws env 0 only, for its training videos)
    env_cfg.sim.visualizer_cfgs.visible_env_indices = None
    args_cli.video = "viz"
    pre_launch_video_config(env_cfg, args_cli)
    with launch_simulation(env_cfg, args_cli):
        env_cfg.video_recorders = []
        apply_env_overrides(args_cli, env_cfg)
        # tiles are fixed here, not picked by the particle filter
        env_cfg.curriculum.terrain_particle_filter = None
        env_cfg.events.terrain_traversability = None
        env_cfg.events.video_camera = None
        for command in vars(env_cfg.commands).values():
            if hasattr(command, "debug_vis"):
                command.debug_vis = False
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False).unwrapped
        terrain = env.scene.terrain
        index = torch.tensor([i for _, i in shots], device=env.device)
        terrain.env_origins[:] = terrain.terrain_origins.reshape(-1, 3)[index]
        env.reset()
        actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        with torch.inference_mode():
            for _ in range(round(args.seconds / env.step_dt)):
                env.step(actions)
        viz = next(v for v in env.sim.visualizers if v.cfg.backend.visualizer_type in CAPTURE_VISUALIZER_TYPES)
        os.makedirs(args.out, exist_ok=True)
        eye = torch.tensor(args.eye, device=env.device)
        for e, (name, _) in enumerate(shots):
            target = terrain.env_origins[e]
            env.sim.set_camera_view(tuple((target + eye).tolist()), tuple(target.tolist()))
            for _ in range(2):  # the first frame after a camera jump can be stale
                env.sim.render()
            Image.fromarray(viz.render_rgb_array()).save(os.path.join(args.out, f"{name}.png"))
            print(f"[view] {name}.png", flush=True)
        env.close()


if __name__ == "__main__":
    main()
