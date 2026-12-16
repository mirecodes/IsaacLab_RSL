# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Small summaries of the ``collect.py`` sets (run next to the data on Euler; the shards are tens of GB).

Per ``<data>/<robot>_<case>``: counts, failure kinds, failures per terrain type, mean curves aligned at the event
(speed along the command, tilt, base height change, feet in contact; leads and twins), and how often the lead and the
twin fail within the window. Writes ``<out>/<robot>_<case>.json`` and ``.npz``::

    python scripts/forge/state_est/summarize.py --data logs/state_est/v2 --out logs/state_est/v2/summary
"""

import argparse
import glob
import json
import os

import numpy as np

COLS = ("speed_along_cmd", "tilt_deg", "pos_z", "lin_vel_b_x")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for folder in sorted(glob.glob(os.path.join(args.data, "*_*"))):
        files = sorted(glob.glob(os.path.join(folder, "shard_*.npz")))
        name = os.path.basename(folder)
        if not files or name in ("summary", "smoke") or name.startswith("estimator"):
            continue
        sums, sq, cnt = {}, {}, 0
        meta: dict[str, list] = {}
        lead_window, twin_window = [], []
        for f in files:
            z = np.load(f)
            fields = list(z["fields"])
            dt, pre = float(z["dt"]), int(z["pre_steps"])
            feet_cols = [i for i, x in enumerate(fields) if x.startswith("contact_")]
            for key in z.files:
                if key in ("data", "data_nominal") or z[key].ndim == 0 or key in ("fields", "types", "feet"):
                    continue
                if key in ("joint_names", "default_joint_pos"):
                    continue
                meta.setdefault(key, []).append(z[key])
            for part in ("data", "data_nominal"):
                if part not in z.files:
                    continue
                d = z[part]
                for c in COLS:
                    x = d[:, :, fields.index(c)].astype(np.float64)
                    if c == "pos_z":
                        x = x - x[:, pre - 50 : pre].mean(axis=1, keepdims=True)
                    sums[(part, c)] = sums.get((part, c), 0.0) + x.sum(0)
                    sq[(part, c)] = sq.get((part, c), 0.0) + (x**2).sum(0)
                k = d[:, :, feet_cols].astype(np.float64).sum(-1).sum(0)
                sums[(part, "feet_in_contact")] = sums.get((part, "feet_in_contact"), 0.0) + k
            cnt += len(z["env"])
            if "nominal_fail_time" in z.files:
                end = z["event_time"] + (z["data"].shape[1] - pre) * dt
                lead_window.append((z["fail_time"] >= 0) & (z["fail_time"] <= end))
                twin_window.append((z["nominal_fail_time"] >= 0) & (z["nominal_fail_time"] <= end))
        meta = {k: np.concatenate(v) for k, v in meta.items()}
        res = {"n": cnt, "shards": len(files), "dt": dt, "pre_steps": pre}
        kinds = meta["fail_kind"]
        res["fail_kinds"] = {k: int((kinds == i).sum()) for i, k in enumerate(("none", "fall", "stall"))}
        if "fail_type" in meta:
            types = list(np.load(files[0])["types"])
            res["per_type"] = {
                t: {
                    "fall": int(((meta["fail_type"] == i) & (kinds == 1)).sum()),
                    "stall": int(((meta["fail_type"] == i) & (kinds == 2)).sum()),
                }
                for i, t in enumerate(types)
            }
            res["fail_time_median_s"] = float(np.median(meta["fail_time"]))
        if lead_window:
            lw, tw = np.concatenate(lead_window), np.concatenate(twin_window)
            res["fail_in_window"] = {
                "lead": float(lw.mean()),
                "twin": float(tw.mean()),
                "lead_only": float((lw & ~tw).mean()),
            }
            res["twin_fail_kinds"] = {
                k: int((meta["nominal_fail_kind"] == i).sum()) for i, k in enumerate(("none", "fall", "stall"))
            }
            res["onset_gap_p99"] = float(np.percentile(meta["onset_gap"], 99))
            for key in ("health", "slip_count", "escape_time", "stuck_mode", "fault_foot"):
                if key in meta:
                    v = meta[key].astype(np.float64)
                    res[f"{key}_mean"] = float(v.mean())
                    if key == "escape_time":
                        res["escaped_share"] = float((v >= 0).mean())
        curves = {}
        for (part, c), s in sums.items():
            curves[f"{part}_{c}"] = (s / cnt).astype(np.float32)
            if (part, c) in sq:
                curves[f"{part}_{c}_std"] = np.sqrt(np.maximum(sq[(part, c)] / cnt - (s / cnt) ** 2, 0)).astype(
                    np.float32
                )
        np.savez(os.path.join(args.out, f"{name}.npz"), **curves, **{f"meta_{k}": v for k, v in meta.items()})
        with open(os.path.join(args.out, f"{name}.json"), "w") as fh:
            json.dump(res, fh, indent=1)
        print(name, json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
