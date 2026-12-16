# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Quota rule of ``collect_falls.py`` (standard library only, so it can be tested without torch or the simulator).

One terrain map has ``L`` difficulty levels (cells), easiest first. Every cell starts with the quota ``target / L``.
A cell that would miss its quota at its measured fall rate hands the missing part to the next harder level, so a level
that never falls does not block the run and the harder levels fill the gap.
"""


MIN_TRACK_EXPOSURE_S = 600.0
"""[robot-s] A level's tracking ratio counts only after this much walking exposure."""


def track_ratios(cmd_sum: list[float], act_sum: list[float]) -> list[float | None]:
    """Per level: sum of the speed along the command / sum of the commanded forward speed, over the steps with a
    commanded forward speed above 0.1 m/s (``None`` without such steps)."""
    return [a / c if c > 0.0 else None for c, a in zip(cmd_sum, act_sum)]


def blocked_levels(
    track: list[float | None], exposure_s: list[float], min_track: float, min_exposure_s: float = MIN_TRACK_EXPOSURE_S
) -> list[bool]:
    """Levels where the policy does not walk: tracking ratio below ``min_track`` after ``min_exposure_s`` of exposure."""
    return [t is not None and t < min_track and e >= min_exposure_s for t, e in zip(track, exposure_s)]


def level_quotas(
    target: float,
    falls: list[float],
    exposure_s: list[float],
    share: list[float],
    remaining_robot_s: float,
    blocked: list[bool] | None = None,
) -> list[float]:
    """Quota per level after the hand-over, from the base quota ``target / L`` (recomputed from it every time).

    ``falls``: kept falls per level; ``exposure_s``: robot-seconds spent per level so far; ``share``: share of the
    remaining robot-seconds each level will get (sums to 1); ``remaining_robot_s``: robot-seconds left in the run.
    Going from the easiest level up, a level owes its base quota plus what the level below handed over; it expects
    ``falls + rate x share x remaining_robot_s`` falls (``rate`` = kept falls per robot-second so far). If that is
    below what it owes, its quota drops to the expected number and the shortfall moves up one level. The hardest level
    keeps its shortfall (nobody to hand it to). A level without exposure yet is assumed to meet its quota.

    A ``blocked`` level (:func:`blocked_levels`) takes no handed-over quota (what arrives passes on to the next harder
    level) and hands none on: its quota is the base quota capped at its falls, and the rest is a shortfall (see
    :func:`shortfall`).
    """
    levels = len(falls)
    quotas, carry = [], 0.0
    for lv in range(levels):
        if blocked and blocked[lv]:
            quotas.append(min(target / levels, falls[lv]))
            continue
        owed = target / levels + carry
        if exposure_s[lv] <= 0.0:
            expected = owed
        else:
            expected = falls[lv] + falls[lv] / exposure_s[lv] * share[lv] * remaining_robot_s
        if expected >= owed or lv == levels - 1:
            quotas.append(owed)
            carry = 0.0
        else:
            quotas.append(max(expected, falls[lv]))
            carry = owed - quotas[-1]
    return quotas


def shortfall(target: float, quotas: list[float]) -> float:
    """Falls of ``target`` that no level is asked for (the quota of blocked levels that nobody can take over)."""
    return target - sum(quotas)


def spawn_shares(quotas: list[float], falls: list[float], min_share: float = 0.0) -> list[float]:
    """Spawn share per level, in proportion to the quota still missing (``max(quota - falls, 0)``), plus a floor of
    ``min_share`` in total spread evenly, so that a level with no quota left keeps being measured. All quotas met:
    even."""
    levels = len(quotas)
    missing = [max(q - f, 0.0) for q, f in zip(quotas, falls)]
    total = sum(missing)
    if total <= 0.0:
        return [1.0 / levels] * levels
    return [(1.0 - min_share) * m / total + min_share / levels for m in missing]


def done(quotas: list[float], falls: list[float]) -> bool:
    """Every level has its quota."""
    return all(f >= q - 1e-9 for q, f in zip(quotas, falls))
