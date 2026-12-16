# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Threshold sweep of the estimator's fault head: recall, precision and false alarms per minute.

Loads the held-out part of every set exactly as ``train_estimator.py`` does (same split, same subsampling seed) and
the trained ``model.pt``, then for each threshold ``th`` on the per-foot fault probability:

* **recall** per fault type: share of fault events in which the faulty foot's probability exceeds ``th`` while its
  fault is on; with the median delay from the onset;
* **precision** per fault type, per foot-step: alarms on the faulty foot while its fault is on / all foot alarms, over
  the lead sequences of that type (before and after the onset);
* **false alarms per minute** on fault-free time, per group (fault-free twins, ``terrain_ok``, ``terrain`` before the
  failure, fault leads before the onset): a false alarm starts where a foot's probability rises above ``th`` while
  that foot has no fault; also the share of fault-free sequences with at least one.
* **per leg** (``LEG_THRESHOLDS``): recall and delay per faulty leg, the leg that alarms first after the onset (a
  confusion count, last column = no alarm), precision per alarming leg, false alarms per minute per leg and group.

Steps are counted from 1 s after the window start (the GRU's warm-up) and before a failure, as in the evaluation.
Writes ``<model_dir>/sweep.json`` and ``sweep.txt``::

    euler enqueue se_sweep_a2 -- python scripts/forge/state_est/sweep_fault.py --robot a2 \\
        --data logs/state_est/v2 --model_dir logs/state_est/v2/estimator_ok_a2 --with_ok
"""

import argparse
import glob
import json
import os

import numpy as np
import torch
from train_estimator import SETS, Estimator, load, risk_targets

THRESHOLDS = [round(t, 2) for t in np.arange(0.05, 1.0, 0.05)]
LEG_THRESHOLDS = (0.5, 0.7, 0.9)
"""Thresholds of the per-leg breakdown (``legs`` in sweep.json)."""


def rising(alarm: torch.Tensor) -> torch.Tensor:
    """Starts of alarm runs along time (dim 1), shape as ``alarm``."""
    prev = torch.zeros_like(alarm)
    prev[:, 1:] = alarm[:, :-1]
    return alarm & ~prev


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--limit", type=int, default=4000, help="As in training (sets the held-out subsample).")
    parser.add_argument("--test_frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--with_ok", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # same loading order as train_estimator.main, so the rng draws (held-out subsample) match
    parts, dt, n_feet = {}, None, None
    for s in SETS:
        if s == "terrain_ok" and not args.with_ok:
            continue
        for nominal in (False, True) if not s.startswith("terrain") else (False,):
            res = load(os.path.join(args.data, f"{args.robot}_{s}"), nominal, args.limit, rng, args.test_frac)
            if res is not None:
                parts[f"{s}_twin" if nominal else s], dt, n_feet = res
    ckpt = torch.load(os.path.join(args.model_dir, "model.pt"), map_location=device)
    first = next(iter(parts.values()))["test"][0]
    model = Estimator(first.shape[-1], n_feet).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    per_min = 60.0 / dt
    groups = {"twins": [], "terrain_ok": [], "terrain": [], "pre_onset": []}
    faults = {}
    for name, part in parts.items():
        x, y, k = part["test"]
        probs = []
        with torch.no_grad():
            for i in range(0, len(x), 64):
                probs.append(torch.sigmoid(model(torch.tensor(x[i : i + 64], device=device).float())[2]))
        prob = torch.cat(probs)  # [N, T, F]
        g = torch.tensor(y[..., 3 + 2 * n_feet : 3 + 3 * n_feet], device=device).float() > 0
        kt = torch.tensor(k, device=device)
        _, mask = risk_targets(kt, x.shape[1], torch.zeros_like(kt), dt)
        mask[:, :50] = False
        t = torch.arange(x.shape[1], device=device).unsqueeze(0)
        has_fault = g.any(-1).any(-1)
        onset = g.any(-1).float().argmax(1)
        free = mask.clone()  # fault-free steps of this set
        if has_fault.any():
            free &= ~has_fault.unsqueeze(1) | (t < onset.unsqueeze(1))
        group = "twins" if name.endswith("_twin") else name if name in ("terrain_ok", "terrain") else "pre_onset"
        groups[group].append((prob, free, g))
        if has_fault.any() and not name.endswith("_twin"):
            faults[name] = (prob[has_fault], g[has_fault], mask[has_fault], onset[has_fault])

    out = {"robot": args.robot, "model": args.model_dir, "dt": dt, "thresholds": THRESHOLDS, "fault": {}, "false": {}}
    for name, (prob, g, mask, onset) in faults.items():
        rows = []
        leg = g.any(1).float().argmax(-1)
        p_leg = prob[torch.arange(len(prob), device=prob.device), :, leg]
        g_leg = g[torch.arange(len(g), device=g.device), :, leg]
        for th in THRESHOLDS:
            hit = (p_leg > th) & g_leg & mask
            detected = hit.any(1)
            delay = (hit.float().argmax(1) - onset).float() * dt
            alarms = (prob > th) & mask.unsqueeze(-1)
            tp = (alarms & g).sum()
            rows.append(
                {
                    "th": th,
                    "recall": float(detected.float().mean()),
                    "delay_median_s": float(delay[detected].median()) if detected.any() else None,
                    "precision": float(tp / alarms.sum().clamp(min=1)),
                    "alarm_steps": int(alarms.sum()),
                }
            )
        out["fault"][name] = rows
    for group, items in groups.items():
        if not items:
            continue
        rows = []
        minutes = sum(float(free.sum()) for _, free, _ in items) / per_min
        n_seq = sum(int(free.any(1).sum()) for _, free, _ in items)
        for th in THRESHOLDS:
            starts, seqs = 0, 0
            for prob, free, g in items:
                false = (prob > th) & ~g & free.unsqueeze(-1)
                starts += int(rising(false).sum())
                seqs += int(false.any(-1).any(-1)[free.any(1)].sum())
            rows.append({"th": th, "per_min": starts / max(minutes, 1e-9), "seq_share": seqs / max(n_seq, 1)})
        out["false"][group] = {"minutes": minutes, "sequences": n_seq, "rows": rows}

    # per leg, at a few thresholds: recall / delay per faulty leg, which leg alarms first (confusion), precision per
    # alarming leg, false alarms per minute per leg
    shard = sorted(glob.glob(os.path.join(args.data, f"{args.robot}_motor", "shard_*.npz")))[0]
    feet = [str(f) for f in np.load(shard)["feet"]]
    legs = {"feet": feet, "fault": {}, "false": {}}
    for name, (prob, g, mask, onset) in faults.items():
        n = len(prob)
        ar = torch.arange(n, device=prob.device)
        leg = g.any(1).float().argmax(-1)
        t = torch.arange(prob.shape[1], device=prob.device).unsqueeze(0)
        legs["fault"][name] = {}
        for th in LEG_THRESHOLDS:
            hit = (prob[ar, :, leg] > th) & g[ar, :, leg] & mask
            detected = hit.any(1)
            delay = (hit.float().argmax(1) - onset).float() * dt
            alarm = (prob > th) & mask.unsqueeze(-1)
            after = alarm & (t >= onset.unsqueeze(1)).unsqueeze(-1)
            any_after = after.any(-1)
            first = any_after.float().argmax(1)
            which = (prob[ar, first] * after[ar, first]).argmax(-1)
            which = torch.where(any_after.any(1), which, n_feet)  # n_feet = no alarm
            per_leg = []
            for j in range(n_feet):
                sel = leg == j
                d = delay[sel & detected]
                per_leg.append(
                    {
                        "events": int(sel.sum()),
                        "recall": float(detected[sel].float().mean()) if sel.any() else None,
                        "delay_median_s": float(d.median()) if len(d) else None,
                        "first_alarm": [int(((which == k) & sel).sum()) for k in range(n_feet + 1)],
                        "precision": float((alarm[..., j] & g[..., j]).sum() / alarm[..., j].sum().clamp(min=1)),
                        "alarm_steps": int(alarm[..., j].sum()),
                    }
                )
            legs["fault"][name][str(th)] = per_leg
    for group, items in groups.items():
        if not items:
            continue
        minutes = sum(float(free.sum()) for _, free, _ in items) / per_min
        legs["false"][group] = {}
        for th in LEG_THRESHOLDS:
            starts = torch.zeros(n_feet)
            for prob, free, g in items:
                false = (prob > th) & ~g & free.unsqueeze(-1)
                starts += rising(false).sum((0, 1)).float().cpu()
            legs["false"][group][str(th)] = (starts / max(minutes, 1e-9)).tolist()
    out["legs"] = legs

    lines = [f"{args.robot}  {args.model_dir}"]
    for th_show in (0.3, 0.5, 0.7, 0.9):
        i = THRESHOLDS.index(th_show)
        lines.append(f"th {th_show}:")
        for name, rows in out["fault"].items():
            r = rows[i]
            lines.append(
                f"  {name:7s} recall {r['recall']:.3f}  delay {r['delay_median_s']}  precision {r['precision']:.3f}"
            )
        for group, d in out["false"].items():
            r = d["rows"][i]
            lines.append(
                f"  false {group:10s} {r['per_min']:.3f} /min  seq {r['seq_share']:.3f}  ({d['minutes']:.0f} min)"
            )
    with open(os.path.join(args.model_dir, "sweep.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(args.model_dir, "sweep.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
