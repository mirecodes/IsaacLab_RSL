# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check of the quota rule of ``collect_falls.py`` (``python test_collect_falls.py`` or pytest)."""

from falls_quota import blocked_levels, done, level_quotas, shortfall, spawn_shares, track_ratios


def test_no_handover_when_every_level_delivers():
    # 4 levels, quota 10 each; every level falls at 0.1 per robot-s and gets 100 more robot-s
    q = level_quotas(40, [5, 5, 5, 5], [50] * 4, [0.25] * 4, 400)
    assert q == [10.0] * 4


def test_missing_quota_moves_to_the_next_harder_level():
    # level 0 never falls (owes 10, expects 0); level 1 then owes 20 and expects 8; level 2 owes 22 and expects 12;
    # level 3 owes 20 and expects 20
    q = level_quotas(40, [0, 4, 6, 10], [100] * 4, [0.25] * 4, 400)
    assert q == [0.0, 8.0, 12.0, 20.0] and sum(q) == 40
    assert not done(q, [0, 4, 6, 10]) and done(q, [0, 8, 12, 20])


def test_spawn_shares_follow_the_missing_quota():
    s = spawn_shares([0.0, 8.0, 12.0, 20.0], [0, 4, 6, 10], min_share=0.0)
    assert abs(sum(s) - 1.0) < 1e-12 and s[0] == 0.0 and abs(s[1] - 0.2) < 1e-12 and abs(s[3] - 0.5) < 1e-12
    s = spawn_shares([0.0, 8.0, 12.0, 20.0], [0, 4, 6, 10], min_share=0.2)
    assert abs(sum(s) - 1.0) < 1e-12 and abs(s[0] - 0.05) < 1e-12
    assert spawn_shares([5, 5], [5, 5]) == [0.5, 0.5]


def test_track_ratio_and_blocked_levels():
    t = track_ratios([10.0, 0.0, 20.0], [9.0, 0.0, 2.0])
    assert t == [0.9, None, 0.1]
    # level 2 is below min_track but has too little exposure yet; level 1 has no commanded steps
    assert blocked_levels(t, [1000.0, 1000.0, 100.0], 0.5) == [False, False, False]
    assert blocked_levels(t, [1000.0, 1000.0, 1000.0], 0.5) == [False, False, True]


def test_blocked_level_takes_no_handover_and_hands_none_on():
    falls = [0, 4, 6, 10]
    free = level_quotas(40, falls, [100] * 4, [0.25] * 4, 400)
    assert free == [0.0, 8.0, 12.0, 20.0]
    # level 2 does not walk: its base quota 10 is capped at its 6 falls, the 12 handed over by level 1 skips it
    q = level_quotas(40, falls, [100] * 4, [0.25] * 4, 400, [False, False, True, False])
    assert q == [0.0, 8.0, 6.0, 22.0] and shortfall(40, q) == 4.0
    # a blocked hardest level: what reaches it is lost, and it is reported
    q = level_quotas(40, falls, [100] * 4, [0.25] * 4, 400, [False, False, False, True])
    assert q == [0.0, 8.0, 12.0, 10.0] and shortfall(40, q) == 10.0
    # no blocked levels given: unchanged
    assert level_quotas(40, falls, [100] * 4, [0.25] * 4, 400, [False] * 4) == free
    # spawn: the blocked level keeps only the min_share floor, the others share the rest by the quota missing
    s = spawn_shares([0.0, 8.0, 6.0, 22.0], falls, min_share=0.2)
    assert abs(s[2] - 0.05) < 1e-12 and abs(sum(s) - 1.0) < 1e-12 and s[3] > s[1]


def test_unicycle_crosses_the_centre_and_stays_in_the_inset_square():
    try:
        import torch
    except ImportError:  # no torch here: skipped, not run
        print("skipped: torch is not installed")
        return
    import math

    import falls_waypoints as wp

    tile, centre_half, radius = 24.0, 0.2 * 24.0, 0.3
    half = wp.inset_half(tile)  # 12 - 3.6 = 8.4
    gen = torch.Generator().manual_seed(0)
    n, dt = 200, 0.02
    pos = (torch.rand(n, 2, generator=gen) * 2 - 1) * half
    heading = (torch.rand(n, generator=gen) * 2 - 1) * math.pi
    state = wp.init_state(pos, centre_half, gen)
    v = torch.ones(n)
    legs, crossed, closest = 0, 0, torch.full((n,), 1e9)
    worst = 0.0
    for _ in range(9000):  # 180 s
        stage = state["stage"]
        # rim points are pulled in by the waypoint radius: the U-turn after a rim point swings out by about that much
        state = wp.step_waypoints(state, pos, radius, centre_half, half - radius, gen=gen)
        vx, wz = wp.command(pos, heading, state["wp"], v, 1.5, 1.0)
        pos = pos + vx.unsqueeze(1) * torch.stack([heading.cos(), heading.sin()], 1) * dt
        heading = heading + wz * dt
        worst = max(worst, float(pos.abs().amax()))
        closest = torch.minimum(closest, pos.abs().amax(dim=1))
        # a leg (rim -> via -> rim) ends when the robot reaches a rim point (stage 1 -> 0): did it pass the centre?
        ended = (stage == 1) & (state["stage"] == 0)
        legs += int(ended.sum())
        crossed += int((ended & (closest <= centre_half + radius)).sum())
        closest = torch.where(ended, torch.full_like(closest, 1e9), closest)
    assert worst <= half + 0.5, worst
    assert legs >= 200 and crossed >= legs, (legs, crossed)


if __name__ == "__main__":
    test_no_handover_when_every_level_delivers()
    test_missing_quota_moves_to_the_next_harder_level()
    test_spawn_shares_follow_the_missing_quota()
    test_track_ratio_and_blocked_levels()
    test_blocked_level_takes_no_handover_and_hands_none_on()
    test_unicycle_crosses_the_centre_and_stays_in_the_inset_square()
    print("ok")
