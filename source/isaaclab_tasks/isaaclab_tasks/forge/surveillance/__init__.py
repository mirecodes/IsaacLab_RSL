# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Deployment play tasks ``IsaacContrib-Surveillance-<Type>-{Robust,Energy}`` on the terrain maps: the 11 types of
``forge/terrain``, its 4 legacy types, and :data:`EXTRA_TERRAINS`, 32 tasks, their ``...-Hard`` variants (the maps' hardest rows,
stronger terrain events), ``...-Faults`` / ``...-FaultsMild`` variants of both (motor faults and stuck feet
injected; mild power losses only), and robust-only ``...-Hard-Stress<N>`` test tiers (``env_cfg.STRESS``).

``IsaacContrib-Surveillance-<Type>-Unitree`` (one per terrain type, 18): the Unitree A2 blind student on the full map
(all difficulty rows), for ``scripts/forge/surveillance/collect_falls.py``.

Play-only: the runner configs are the trained tasks' own, so their checkpoints load unchanged. See ``REPORT.md``.
"""

import itertools

import gymnasium as gym

from isaaclab_tasks.forge.terrain import AGENTS, LEGACY_TERRAINS, RUNNERS, TERRAINS

EXTRA_TERRAINS = ("mixed_field",)
"""Terrain types this task adds to ``forge/terrain``'s catalog (``env_cfg.extra_templates``), listed here so that
registration imports nothing."""
STRESS_TIERS = {
    "pit_field": 3,
    "stub_field": 6,
    "sand_field": 9,
    "crust_collapse": 6,
    "gravel_field": 6,
}
"""Test tiers per terrain type (``env_cfg.STRESS``, listed here so that registration imports nothing)."""


def task_id(terrain: str, policy: str, hard: bool = False, faults: str = "", stress: int = 0) -> str:
    """``rough_field``, ``Robust`` -> ``IsaacContrib-Surveillance-RoughField-Robust`` (``hard``: ``...-Hard``,
    ``faults`` ``"Faults"`` / ``"FaultsMild"``: ``...-Faults`` / ``...-FaultsMild``, after ``-Hard``; ``stress``:
    ``...-Stress<N>``, last)."""
    name = f"IsaacContrib-Surveillance-{terrain.title().replace('_', '')}-{policy}"
    return name + ("-Hard" if hard else "") + (f"-{faults}" if faults else "") + (f"-Stress{stress}" if stress else "")


def _env_cfg_entry_point(terrain: str, policy: str, hard: bool, faults: str, stress: int = 0):
    def make():
        from .env_cfg import make_env_cfg

        return make_env_cfg(terrain, policy, hard, faults, stress)

    return make


for _terrain in (*TERRAINS, *LEGACY_TERRAINS, *EXTRA_TERRAINS):
    for _policy, _hard, _faults in itertools.product(("Robust", "Energy"), (False, True), ("", "Faults", "FaultsMild")):
        gym.register(
            id=task_id(_terrain, _policy, _hard, _faults),
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": _env_cfg_entry_point(_terrain, _policy, _hard, _faults),
                "rsl_rl_cfg_entry_point": f"{AGENTS}:{RUNNERS['A2' + _policy]}",
            },
        )

UNITREE_AGENT = "isaaclab_tasks.forge.velocity.a2_unitree.agents.rsl_rl_distillation_cfg:A2UnitreeDistillationRunnerCfg"
"""Runner cfg of the Unitree A2 blind student, the checkpoints ``scripts/forge/surveillance/collect_falls.py`` loads."""

# 2026-12-16: ``...-Unitree``: Unitree's blind A2 student on the full terrain map (all 5 difficulty rows)
for _terrain in (*TERRAINS, *LEGACY_TERRAINS, *EXTRA_TERRAINS):
    gym.register(
        id=task_id(_terrain, "Unitree"),
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": _env_cfg_entry_point(_terrain, "Unitree", False, ""),
            "rsl_rl_cfg_entry_point": UNITREE_AGENT,
        },
    )

for _terrain, _tiers in STRESS_TIERS.items():
    for _stress in range(1, _tiers + 1):
        gym.register(
            id=task_id(_terrain, "Robust", True, "", _stress),
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": _env_cfg_entry_point(_terrain, "Robust", True, "", _stress),
                "rsl_rl_cfg_entry_point": f"{AGENTS}:{RUNNERS['A2Robust']}",
            },
        )
