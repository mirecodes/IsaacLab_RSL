# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Split the v4 terrain failures into a fall and a stall dataset (2026-12-05).

``<dir>/fall.h5``: every fall of ``<dir>/terrain.h5`` plus those of the falls-only runs ``<dir>/fall_s*/terrain.h5``
(``collect.py --keep_kind fall --seed <s>``), up to ``--target``. ``<dir>/stall.h5``: ``--target`` stalls drawn at
random from ``<dir>/terrain.h5``. Same layout as ``collect.py``'s files, plus a row dataset ``source`` (0 = the v4
terrain run, else the seed of the falls-only run)::

    python scripts/forge/state_est/build_fall_stall.py logs/state_est/v4/a2
"""

import argparse
import glob
import os

import h5py
import numpy as np


def write(path: str, case: str, parts: list[tuple[h5py.File, np.ndarray, int]]) -> None:
    """Write the rows ``idx`` of each ``(file, idx, source)`` part into a new file at ``path``."""
    first = parts[0][0]
    keys = [k for k in first if k != "data"]
    n = sum(len(idx) for _, idx, _ in parts)
    _, length, dim = first["data"].shape
    with h5py.File(path + ".tmp", "w") as out:
        out.create_dataset(
            "data", (n, length, dim), np.float16, chunks=(1, length, dim), compression="gzip", compression_opts=1,
            shuffle=True,
        )
        for k in keys:
            out.create_dataset(k, (n, *first[k].shape[1:]), first[k].dtype)
        out.create_dataset("source", (n,), np.int64)
        row = 0
        for f, idx, source in parts:
            for s in range(0, len(idx), 256):
                rows = idx[s : s + 256]
                out["data"][row : row + len(rows)] = f["data"][rows]
                for k in keys:
                    out[k][row : row + len(rows)] = f[k][rows]
                out["source"][row : row + len(rows)] = source
                row += len(rows)
            print(f"{case}: {row}/{n} rows", flush=True)
        for k, v in first.attrs.items():
            out.attrs[k] = v
        out.attrs["case"] = case
        out.attrs["complete"] = True
    os.replace(path + ".tmp", path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dir", help="logs/state_est/v4/<robot>")
    parser.add_argument("--target", type=int, default=10000)
    args = parser.parse_args()

    terrain = h5py.File(os.path.join(args.dir, "terrain.h5"), "r")
    kind = terrain["fail_kind"][:]
    falls = [(terrain, np.flatnonzero(kind == 1), 0)]
    for path in sorted(glob.glob(os.path.join(args.dir, "fall_s*", "terrain.h5"))):
        f = h5py.File(path, "r")
        assert (f["fail_kind"][:] == 1).all(), path
        falls.append((f, np.arange(len(f["fail_kind"])), int(path.split("fall_s")[1].split("/")[0])))
    left, parts = args.target, []
    for f, idx, source in falls:
        parts.append((f, idx[:left], source))
        left -= len(parts[-1][1])
    print(f"falls: {[(s, len(i)) for _, i, s in parts]}, short by {max(left, 0)}", flush=True)
    write(os.path.join(args.dir, "fall.h5"), "fall", [p for p in parts if len(p[1])])

    stalls = np.flatnonzero(kind == 2)
    pick = np.sort(np.random.default_rng(0).choice(stalls, min(args.target, len(stalls)), replace=False))
    write(os.path.join(args.dir, "stall.h5"), "stall", [(terrain, pick, 0)])


if __name__ == "__main__":
    main()
