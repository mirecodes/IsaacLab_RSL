#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Fail-risk GP (2026-12-05, results/reports/state_est/20261205_fail_risk_gp): once the robot's falls-only runs are
# done, build fall.h5 / stall.h5, draw the snapshots and train the GP. Run from /workspace/isaaclab:
#
#   euler enqueue se4gp_a2 -- bash scripts/forge/state_est/fail_risk_gp.sh a2 101 102
set -uo pipefail
export HDF5_USE_FILE_LOCKING=FALSE # read-only access; /cluster/work locks can stay held after the writer exits

robot=$1
shift
dir=logs/state_est/v4/$robot
for seed in "$@"; do # the holder ends a job that prints nothing for 30 min: print every minute
    until [ -f "$dir/fall_s$seed/terrain_summary.txt" ]; do
        echo "waiting for $dir/fall_s$seed"
        sleep 60
    done
done
python scripts/forge/state_est/build_fall_stall.py "$dir" || exit 1
python scripts/forge/state_est/snapshots.py "$dir" "$dir/snapshots.npz" || exit 1
python scripts/forge/state_est/gp.py "$dir/snapshots.npz" "$dir/gp"
