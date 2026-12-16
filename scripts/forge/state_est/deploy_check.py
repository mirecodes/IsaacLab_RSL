# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Two checks of the proprio estimator on the deploy rounds (2026-12-07, report 20261207_proprio_estimator).

1. Onset alignment: training crops put every fault onset 5 s after a zero hidden state; deploy onsets come 5-50 s
   into a 60 s rollout. For each motor / stuck event of a walking robot (onset >= 5 s, onset + 10 s inside the
   round), detection with the whole rollout vs with the estimator restarted on the crop [onset - 5 s, onset + 10 s].
   Same rule as ``fault_events``: the foot probability of the faulty foot > 0.5 while the fault is on.
2. Rounds the input check drops: which inputs are bad and when, relative to the robot's fall / stall.

    python scripts/forge/state_est/deploy_check.py logs/state_est/v4/anymal_d --size h128_l1
"""

import argparse
import json
import os

import h5py
import numpy as np
import torch

from proprio_estimator import ACTION_CLIP, FAULTS, Estimator, columns


def inputs(block, cols):
    """Estimator inputs as in ``prepare`` without dropping: x [B, T, 45], bad [B, T] (non-finite or > 1e3)."""
    inp, _, _, _, _, default, _ = cols
    x = block[:, :, inp].astype(np.float32)
    n_j = len(default)
    x[:, :, 6 : 6 + n_j] -= default
    act = slice(6 + 2 * n_j, 6 + 3 * n_j)
    x[:, :, act] = np.clip(np.nan_to_num(x[:, :, act], nan=0.0), -ACTION_CLIP, ACTION_CLIP)
    bad = ~(np.isfinite(x) & (np.abs(x) < 1.0e3)).all(2)
    return x, bad


@torch.no_grad()
def foot_prob(model, x, device, batch):
    out = []
    for s in range(0, len(x), batch):
        *_, ft, _ = model(torch.from_numpy(x[s : s + batch]).to(device).float())
        out.append(torch.sigmoid(ft).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dir")
    parser.add_argument("--size", default="h128_l1")
    parser.add_argument("--sub", default="proprio", help="Model folder under <dir> (proprio_long: --crop long).")
    parser.add_argument("--deploy", default=None, help="deploy.h5 (default <dir>/deploy/deploy.h5).")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(os.path.join(args.dir, args.sub, args.size, "model.pt"), map_location=device)
    path = args.deploy or os.path.join(args.dir, "deploy", "deploy.h5")
    with h5py.File(path, "r") as f:
        cols = columns(f)
        fields = [s.decode() if isinstance(s, bytes) else str(s) for s in f.attrs["fields"]]
        dt = float(f.attrs["dt"])
        n_feet = len(cols[6])
        model = Estimator(len(cols[0]), n_feet, ckpt["hidden"], ckpt["layers"]).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        pre, post = round(5.0 / dt), round(10.0 / dt)
        rows = {"full": [], "crop": [], "type": [], "onset_s": []}
        drop = {"rounds": 0, "columns": {}, "first_bad_minus_end_s": []}
        n = len(f["round"])
        for s0 in range(0, n, 64):
            block = f["data"][s0 : min(s0 + 64, n)]
            x, bad = inputs(block, cols)
            t = x.shape[1]
            tilt, contact, speed = (block[:, :, cols[k]].astype(np.float32) for k in (2, 3, 4))
            fall = (tilt > 45.0) & (contact > 0.5)
            slow = (speed < 0.1) & (np.linalg.norm(x[..., -3:-1], axis=-1) >= 0.3)  # standing on command: no stall
            slow[:, : round(3.0 / dt)] = False
            end = np.minimum(np.where(fall.any(1), fall.argmax(1), t), np.where(slow.any(1), slow.argmax(1), t))
            # check 2: dropped rounds
            for i in np.flatnonzero(bad.any(1)):
                drop["rounds"] += 1
                k = int(bad[i].argmax())
                drop["first_bad_minus_end_s"].append((k - int(end[i])) * dt)
                raw = block[i, k, cols[0]].astype(np.float32)
                for c in np.flatnonzero(~np.isfinite(raw) | (np.abs(raw) > 1e3)):
                    name = fields[cols[0][c]]
                    drop["columns"][name] = drop["columns"].get(name, 0) + 1
            ok = ~bad.any(1)
            if not ok.any():
                continue
            x, block, end = x[ok], block[ok], end[ok]
            lab = block[:, :, cols[1]].astype(np.float32).reshape(len(x), t, n_feet, len(FAULTS)) > 0.05
            batch = max(1, int(2.5e7 / (t * ckpt["hidden"] * ckpt["layers"])))
            p_full = foot_prob(model, x, device, batch)
            # check 1: events of motor / stuck with onset while walking and the crop inside the round
            crops, meta = [], []
            for k, name in ((0, "motor"), (2, "stuck")):
                on = lab[..., k] & ~np.pad(lab[..., k], ((0, 0), (1, 0), (0, 0)))[:, :-1]
                for i, s, ft in zip(*np.nonzero(on)):
                    if s < pre or s + post > t or s >= end[i]:
                        continue
                    run = lab[i, s:, ft, k]
                    r_end = s + (int(np.argmin(run)) if not run.all() else len(run))
                    crops.append(x[i, s - pre : s + post])
                    meta.append((i, s, ft, r_end, name))
            if not crops:
                continue
            p_crop = foot_prob(model, np.stack(crops), device, max(1, int(2.5e7 / (pre + post) / ckpt["hidden"])))
            for j, (i, s, ft, r_end, name) in enumerate(meta):
                rows["full"].append(bool((p_full[i, s:r_end, ft] > 0.5).any()))
                stop = min(r_end - s, post)  # the crop holds 10 s after the onset
                rows["crop"].append(bool((p_crop[j, pre : pre + stop, ft] > 0.5).any()))
                rows["type"].append(name)
                rows["onset_s"].append(s * dt)
    out = {"size": args.size, "events": {}, "dropped": {}}
    typ, onset = np.array(rows["type"]), np.array(rows["onset_s"])
    full, crop = np.array(rows["full"]), np.array(rows["crop"])
    for name in ("motor", "stuck"):
        m = typ == name
        out["events"][name] = {"n": int(m.sum()), "detected_full_rollout": float(full[m].mean()),
                               "detected_restarted_crop": float(crop[m].mean())}
        for lo, hi in ((5, 15), (15, 30), (30, 50)):
            mm = m & (onset >= lo) & (onset < hi)
            if mm.any():
                out["events"][name][f"onset_{lo}_{hi}s"] = {
                    "n": int(mm.sum()), "full": float(full[mm].mean()), "crop": float(crop[mm].mean())}
    d = np.array(drop["first_bad_minus_end_s"])
    out["dropped"] = {
        "rounds": drop["rounds"],
        "columns": dict(sorted(drop["columns"].items(), key=lambda kv: -kv[1])[:12]),
        "first_bad_after_fall_or_stall": float((d >= 0).mean()) if len(d) else float("nan"),
        "first_bad_minus_end_s_percentiles_0_10_50_90_100": np.percentile(d, [0, 10, 50, 90, 100]).tolist()
        if len(d) else [],
    }
    text = json.dumps(out, indent=1)
    print(text)
    with open(os.path.join(args.dir, args.sub, args.size, "deploy_check.json"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
