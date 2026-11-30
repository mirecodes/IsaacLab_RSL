# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Static stability margin of every regular quadruped crawl sequence for A2's foot layout (pure Python, no sim).

Each leg is in stance for a share ``beta`` of the cycle; lift-offs are spaced a quarter cycle apart in the given
order. In stance a foot moves backward in the body frame from ``+L/2`` to ``-L/2`` around its hip (body moving
forward at constant speed). The margin at an instant is the signed distance from the center of mass (body origin) to
the nearest edge of the support polygon (negative: outside). The script prints the minimum over the cycle per
sequence and per stroke length; the best sequence maximizes it (McGhee & Frank 1968's criterion)::

    python scripts/forge/amble/crawl_margin.py
"""

import itertools
import math

HIPS = {"FL": (0.259, 0.203), "FR": (0.259, -0.203), "RL": (-0.259, 0.203), "RR": (-0.259, -0.203)}
"""Nominal foot positions [m]: hip-joint x and hip + thigh-joint y of the A2 URDF (feet below the thigh joints)."""


def hull(points):
    """Convex hull, counter-clockwise (monotone chain)."""
    pts = sorted(set(points))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def margin(polygon):
    """Signed distance [m] from the origin to the nearest edge of a counter-clockwise polygon (< 0: outside)."""
    if len(polygon) < 3:
        return -math.inf
    best = math.inf
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        # left of each counter-clockwise edge is inside
        d = (x2 - x1) * (0 - y1) - (y2 - y1) * (0 - x1)
        best = min(best, d / math.hypot(x2 - x1, y2 - y1))
    return best


def min_margin(order, beta=0.75, stroke=0.2, samples=400):
    """Minimum margin [m] over one cycle for lift-off order ``order`` (lift-offs at 0, 1/4, 2/4, 3/4)."""
    liftoff = {leg: k / 4 for k, leg in enumerate(order)}
    worst = math.inf
    for i in range(samples):
        t = (i + 0.5) / samples  # avoid the exact hand-over instants
        feet = []
        for leg, (hx, hy) in HIPS.items():
            since_touchdown = (t - liftoff[leg] - (1 - beta)) % 1.0  # swing lasts 1 - beta after lift-off
            if since_touchdown < beta:
                feet.append((hx + stroke * (0.5 - since_touchdown / beta), hy))
        worst = min(worst, margin(hull(feet)))
    return worst


if __name__ == "__main__":
    # sanity checks: four feet at the hips give the half-width; two diagonal feet give zero
    assert abs(margin(hull(list(HIPS.values()))) - 0.203) < 1e-9
    assert margin(hull([HIPS["FL"], HIPS["RR"]])) == -math.inf
    orders = [("RL",) + p for p in itertools.permutations(("FL", "FR", "RR"))]
    strokes = (0.1, 0.2, 0.3)
    print("beta 0.75; min static margin [m] over a cycle (body center), per stance stroke L")
    print(f"{'lift-off order':26s}" + "".join(f"L={s:.1f}   " for s in strokes))
    for order in orders:
        print(f"{' -> '.join(order):26s}" + "".join(f"{min_margin(order, stroke=s):+.3f}   " for s in strokes))
