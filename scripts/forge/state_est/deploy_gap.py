# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Why the proprio estimator finds ~99 % of motor / stuck faults on the held-out fault sets but ~75 % in the deploy
rounds (2026-12-07, report 20261207_proprio_estimator). One row per fault event of a walking robot, from the
held-out rounds (``round % 7 == 0``) of ``motor.h5`` / ``stuck.h5`` (whole 30 s sequences, onset at 15 s) and from
``deploy/deploy.h5`` (onset >= 5 s, 10 s left), each run from a zero hidden state at the sequence start:

detected (foot probability of the faulty foot > 0.5 while the fault is on), type, severity (motor: 1 - health),
other faults on any foot from 5 s before to 2 s after the onset, base shake before the onset (std of the base
angular velocity norm over 2 s: a terrain proxy, deploy rounds store no tile per step), speed along the command at
the onset, fall or stall within 3 s of the onset, deploy start tile type.

    python scripts/forge/state_est/deploy_gap.py logs/state_est/v4/a2 --sub proprio_long
Writes ``<dir>/<sub>/h128_l1/deploy_gap.npz`` (one array per column) and prints a summary.
"""

import argparse
import os

import h5py
import numpy as np
import torch

from deploy_check import foot_prob, inputs
from proprio_estimator import FAULTS, Estimator, columns


def events(model, device, f, rows, cols, dt, hidden, src):
    """Rows of all motor / stuck events in the sequences ``rows`` of ``f["data"]``."""
    n_feet = len(cols[6])
    out = []
    for s0 in range(0, len(rows), 64):
        idx = rows[s0 : s0 + 64]
        block = f["data"][idx]
        x, bad = inputs(block, cols)
        ok = ~bad.any(1)
        x, block, idx = x[ok], block[ok], idx[ok]
        if not len(x):
            continue
        t = x.shape[1]
        tilt, contact, speed = (block[:, :, cols[k]].astype(np.float32) for k in (2, 3, 4))
        fall = (tilt > 45.0) & (contact > 0.5)
        slow = (speed < 0.1) & (np.linalg.norm(x[..., -3:-1], axis=-1) >= 0.3)  # standing on command is no stall
        slow[:, : round(3.0 / dt)] = False
        end = np.minimum(np.where(fall.any(1), fall.argmax(1), t), np.where(slow.any(1), slow.argmax(1), t))
        raw = block[:, :, cols[1]].astype(np.float32).reshape(len(x), t, n_feet, len(FAULTS))
        lab = raw > 0.05
        shake = np.linalg.norm(block[:, :, cols[0][:3]].astype(np.float32), axis=2)
        p = foot_prob(model, x, device, max(1, int(2.5e7 / (t * hidden))))
        start_type = f["start_type"][idx] if "start_type" in f else np.full(len(idx), -1)
        for k, name in ((0, "motor"), (2, "stuck")):
            on = lab[..., k] & ~np.pad(lab[..., k], ((0, 0), (1, 0), (0, 0)))[:, :-1]
            for i, s, ft in zip(*np.nonzero(on)):
                if s < round(5.0 / dt) or s + round(10.0 / dt) > t or s >= end[i]:
                    continue
                run = lab[i, s:, ft, k]
                r_end = s + (int(np.argmin(run)) if not run.all() else len(run))
                other = lab[i, max(0, s - round(5.0 / dt)) : s + round(2.0 / dt)].copy()
                other[:, ft, k] = False
                out.append(
                    {
                        "src": src,
                        "type": name,
                        "detected": bool((p[i, s:r_end, ft] > 0.5).any()),
                        "severity": float(raw[i, s, ft, k]),
                        "concurrent": bool(other.any()),
                        "shake": float(shake[i, s - round(2.0 / dt) : s].std()),
                        "speed": float(speed[i, s]),
                        "fail_3s": bool(end[i] - s < round(3.0 / dt)),
                        "start_type": int(start_type[i]),
                        "onset_s": s * dt,
                    }
                )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dir")
    parser.add_argument("--sub", default="proprio_long")
    parser.add_argument("--size", default="h128_l1")
    parser.add_argument("--deploy", default=None, help="deploy.h5 (default <dir>/deploy/deploy.h5).")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(os.path.join(args.dir, args.sub, args.size, "model.pt"), map_location=device)
    rows = []
    deploy = args.deploy or os.path.join(args.dir, "deploy", "deploy.h5")
    for name, src in (("motor", "test"), ("stuck", "test"), ("deploy", "deploy")):
        with h5py.File(deploy if src == "deploy" else os.path.join(args.dir, f"{name}.h5"), "r") as f:
            cols = columns(f)
            dt = float(f.attrs["dt"])
            model = Estimator(len(cols[0]), len(cols[6]), ckpt["hidden"], ckpt["layers"]).to(device)
            model.load_state_dict(ckpt["model"])
            model.eval()
            sel = np.arange(len(f["round"]))
            if src == "test":
                sel = sel[f["round"][:] % 7 == 0]
            rows += events(model, device, f, sel, cols, dt, ckpt["hidden"], src)
            if src == "deploy":
                types = [s.decode() if isinstance(s, bytes) else str(s) for s in f.attrs.get("types", [])]
    data = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    np.savez(os.path.join(args.dir, args.sub, args.size, "deploy_gap.npz"), types=np.array(types), **data)

    def line(label, m):
        d = data["detected"][m]
        return f"  {label:34s} n {m.sum():5d} detected {d.mean() if len(d) else float('nan'):.3f}"

    for typ in ("motor", "stuck"):
        for src in ("test", "deploy"):
            m = (data["type"] == typ) & (data["src"] == src)
            print(f"== {typ} {src}")
            print(line("all", m))
            print(f"  shake median {np.median(data['shake'][m]):.3f}, speed median {np.median(data['speed'][m]):.2f}, "
                  f"concurrent {data['concurrent'][m].mean():.2f}, fail within 3 s {data['fail_3s'][m].mean():.2f}")
            for key in ("concurrent", "fail_3s"):
                for v in (False, True):
                    print(line(f"{key}={v}", m & (data[key] == v)))
            edges = np.percentile(data["shake"][(data["type"] == typ) & (data["src"] == "test")], [50, 90])
            for lo, hi, lab in ((0, edges[0], "shake < test median"), (edges[0], edges[1], "shake test p50-p90"),
                                (edges[1], np.inf, "shake > test p90")):
                print(line(lab, m & (data["shake"] >= lo) & (data["shake"] < hi)))
            if typ == "motor":
                for lo, hi in ((0.4, 0.6), (0.6, 0.8), (0.8, 1.01)):
                    print(line(f"1-health {lo}-{hi}", m & (data["severity"] >= lo) & (data["severity"] < hi)))
            if src == "deploy":
                for k, name in enumerate(types):
                    print(line(f"start {name}, onset < 15 s", m & (data["start_type"] == k) & (data["onset_s"] < 15)))


if __name__ == "__main__":
    main()
