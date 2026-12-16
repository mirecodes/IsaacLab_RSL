# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Recovery policy for A2 and ANYmal D (see ``REPORT.md``)."""

import gymnasium as gym

from . import agents

# 2026-11-30: temporary faults, risk and leg signals, danger-dependent rewards, mid-walk start states;
# -Crouch: a lowered base instead of the default pose; -Blind (2026-12-04): from the blind defaults, tracking x 0.25,
# fall -50
for robot in ("A2", "AnymalD"):
    variants = {"": "", "Crouch": "-Crouch", "Blind": "-Blind", "BlindClean": "-Blind-Clean", "BlindGP": "-Blind-GP"}
    variants["BlindGPEvents"] = "-Blind-GPEvents"  # 2026-12-07: GP risk and random risk events
    variants["BlindHidden"] = "-Blind-Hidden"  # 2026-12-10: risk in the rewards and the critic only, not the actor
    variants["BlindRetreat"] = "-Blind-Retreat"  # 2026-12-10: -Blind-Hidden with a world-fixed slip patch and retreat
    # 2026-12-16: -Blind-Retreat with an action anchor to the base walker and fault-free rehearsal robots
    variants["BlindRetreatAnchor"] = "-Blind-Retreat-Anchor"
    # 2026-12-16: -Blind-Retreat-Anchor with the anchor reward replaced by kickstarting + replay losses (AnchoredPPO)
    variants["BlindRetreatKickstart"] = "-Blind-Retreat-Kickstart"
    for variant, suffix in variants.items():
        gym.register(
            id=f"IsaacContrib-Velocity-Recovery-{robot}{suffix}",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}.env_cfg:{robot}Recovery{variant}EnvCfg",
                "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{robot}Recovery{variant}PPORunnerCfg",
            },
        )
