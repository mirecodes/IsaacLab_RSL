# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Draw state snapshots and fail-within-0.5/1/2 s labels from the v4 sets of one robot (2026-12-05).

Sets: ``fall``, ``stall``, ``terrain_ok`` and the fault sets ``motor``, ``slip``, ``stuck`` (leads and their twins in
``data_nominal``). Per sequence ``--near`` snapshots in the 3 s before its failure (if it fails) and ``--uniform``
snapshots anywhere valid: before the failure, and at least 2 s before the window end so that every horizon is
inside the round. Fault sequences start 2 s before the fault onset.

Features (55, one step): base linear and angular velocity, projected gravity (base frame), joint positions minus the
default, joint velocities, joint torques, command (v_x, omega_z), foot contact force magnitude, foot contact flags.
Left out: position, quaternion (gravity holds the tilt), tilt, base contact and the 2 s speed (they define the
failure), the fault labels, the actions.

Label ``y[:, k]`` = the sequence's failure (fall or stall) comes within ``HORIZONS[k]`` s after the snapshot.
Test split: rounds with ``round % 7 == 0`` (the v4 sets share one seed, so a round holds the same spawns and commands
in every set; leads and twins stay together). Writes ``<out>`` (npz)::

    python scripts/forge/state_est/snapshots.py logs/state_est/v4/a2 logs/state_est/v4/a2/snapshots.npz
"""

import argparse
import os

import h5py
import numpy as np

HORIZONS = (0.5, 1.0, 2.0)
SETS = ("fall", "stall", "terrain_ok", "motor", "slip", "stuck")


def feature_index(f: h5py.File) -> tuple:
    """Return the field names, plain columns, force columns [feet, 3], contact columns, joint count, feature names."""
    fields = [s.decode() if isinstance(s, bytes) else str(s) for s in f.attrs["fields"]]
    col = {name: i for i, name in enumerate(fields)}
    pick = lambda prefix: [i for i, name in enumerate(fields) if name.startswith(prefix)]  # noqa: E731
    plain = pick("lin_vel_b_") + pick("ang_vel_b_") + pick("gravity_b_")
    joint = pick("joint_pos_")
    rest = pick("joint_vel_") + pick("torque_") + [col["command_vx"], col["command_wz"]]
    force = np.array(pick("foot_force_w_")).reshape(-1, 3)
    contact = pick("contact_")
    names = (
        [fields[i] for i in plain + joint + rest]
        + [f"force_norm_{fields[r[0]][len('foot_force_w_'):-2]}" for r in force]
        + [fields[i] for i in contact]
    )
    return fields, np.array(plain + joint + rest), force, contact, len(joint), names


def features(rows: np.ndarray, cols: np.ndarray, force: np.ndarray, contact: list, n_joint: int, default) -> np.ndarray:
    """rows [B, D] float16 -> [B, 55] float32."""
    r = rows.astype(np.float32)
    x = r[:, cols].copy()
    x[:, 9 : 9 + n_joint] -= default  # joint positions follow the 9 base values
    return np.concatenate([x, np.linalg.norm(r[:, force], axis=2), r[:, contact]], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dir")
    parser.add_argument("out")
    parser.add_argument("--near", type=int, default=3)
    parser.add_argument("--uniform", type=int, default=3)
    parser.add_argument("--max_seq", type=int, default=None, help="Sequences per set (smoke tests).")
    parser.add_argument(
        "--sets",
        nargs="+",
        default=list(SETS),
        help="Set names in <dir> (a relative path works, e.g. v5: none motor slip stuck ../../v4/a2/stall).",
    )
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    keys = ("x", "y", "set", "twin", "seq", "round", "kind", "tte", "test", "group", "level", "outcome")
    cols = {k: [] for k in keys}
    names = None
    for set_id, name in enumerate(args.sets):
        path = os.path.join(args.dir, f"{name}.h5")
        with h5py.File(path, "r") as f:
            if names is None:
                fields, sel, force, contact, n_joint, names = feature_index(f)
                default = np.asarray(f.attrs["default_joint_pos"], np.float32).reshape(-1)[:n_joint]
            dt, pre = float(f.attrs["dt"]), int(f.attrs["pre_steps"])
            n, length, _ = f["data"].shape
            n = min(n, args.max_seq or n)
            fault = "data_nominal" in f
            event_time = f["event_time"][:n]
            rounds = f["round"][:n] + 1000 * (f["source"][:n] if "source" in f else 0)
            # v5 tags (terrain group, difficulty level, 1 = fall / 0 = no failure); -1 in older sets
            tag = {k: f[k][:n] if k in f else np.full(n, -1) for k in ("group", "level", "outcome")}
            arrays = [("data", f["fail_time"][:n], f["fail_kind"][:n], 0)]
            if fault:
                arrays.append(("data_nominal", f["nominal_fail_time"][:n], f["nominal_fail_kind"][:n], 1))
            for key, fail_time, kind, twin in arrays:
                for s in range(0, n, 256):
                    block = f[key][s : min(s + 256, n)]
                    for j in range(len(block)):
                        q = s + j
                        fail = (
                            pre + int(round((fail_time[q] - event_time[q]) / dt)) if fail_time[q] >= 0 else 10**9
                        )
                        lo = pre - round(2.0 / dt) if fault else 0
                        hi = min(fail, length - round(max(HORIZONS) / dt))
                        if hi <= lo:
                            continue
                        idx = list(rng.integers(lo, hi, args.uniform))
                        if fail < length:
                            idx += list(rng.integers(max(lo, fail - round(3.0 / dt)), hi, args.near))
                        idx = np.array(idx)
                        tte = (fail - idx) * dt if fail < length else np.full(len(idx), np.inf)
                        cols["x"].append(features(block[j, idx], sel, force, contact, n_joint, default))
                        cols["y"].append(np.stack([tte <= h for h in HORIZONS], axis=1))
                        cols["tte"].append(tte)
                        for k, v in (("set", set_id), ("twin", twin), ("seq", q), ("round", rounds[q]),
                                     ("kind", kind[q] if fail < length else 0), ("test", rounds[q] % 7 == 0),
                                     ("group", tag["group"][q]), ("level", tag["level"][q]),
                                     ("outcome", tag["outcome"][q])):
                            cols[k].append(np.full(len(idx), v))
                print(f"{name} {key}: {n} sequences, {sum(len(t) for t in cols['tte'])} snapshots so far", flush=True)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out["x"] = out["x"].astype(np.float32)
    sets = np.array([os.path.basename(s) for s in args.sets])
    np.savez_compressed(args.out, **out, names=np.array(names), sets=sets, horizons=np.array(HORIZONS))
    y = out["y"]
    print(f"wrote {args.out}: {len(y)} snapshots, {len(names)} features, positive rate {y.mean(0).round(3)}, "
          f"test {out['test'].mean():.2f}")
    # snapshots and 2 s positive rate per set x twin x group x outcome (v5 cells)
    cell = np.stack([out["set"], out["twin"], out["group"], out["outcome"]], axis=1)
    for c in np.unique(cell, axis=0):
        sel = (cell == c).all(axis=1)
        print(f"  {sets[c[0]]} twin {c[1]} group {c[2]} outcome {c[3]}: {sel.sum()} snapshots, "
              f"positive@2s {y[sel, -1].mean():.3f}")


if __name__ == "__main__":
    main()
