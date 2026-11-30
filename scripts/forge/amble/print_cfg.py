# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Print config values after Hydra overrides, through the same argument path as the play scripts (no simulation)::

    python scripts/forge/amble/print_cfg.py --task <task> --keys scene.terrain.terrain_generator.sub_terrains.boxes \\
        env.scene.terrain.terrain_generator.sub_terrains.boxes.obstacle_height_mode=fixed
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keys", nargs="+", required=True, help="Dotted paths into the env cfg to print.")
    args, argv = parser.parse_known_args()

    from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args

    from isaaclab_tasks.utils import resolve_task_config

    args_cli = _parse_args(argv)
    env_cfg, _ = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)
    for key in args.keys:
        value = env_cfg
        for part in key.split("."):
            value = value[part] if isinstance(value, dict) else getattr(value, part)
        print(f"[print_cfg] {key} = {value}", flush=True)


if __name__ == "__main__":
    main()
