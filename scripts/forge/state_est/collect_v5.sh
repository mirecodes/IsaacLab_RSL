#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# State-estimator data v5 (2026-12-07, results/reports/state_est/20261207_data_v5): collect_v5.py for one robot and
# the given fault rows, with the blind default policy the v4 data came from (last checkpoint). Run from
# /workspace/isaaclab:
#
#   euler enqueue v5_a2 -- bash scripts/forge/state_est/collect_v5.sh a2 logs/state_est/v5/a2 none motor slip stuck
# Extra collect_v5.py arguments go after "--": ... collect_v5.sh a2 <out> none -- --num_envs 256 --target 10
set -uo pipefail
export HDF5_USE_FILE_LOCKING=FALSE

robot=$1 # a2 | anymal_d
out=$2
shift 2
faults=()
while [ $# -gt 0 ] && [ "$1" != -- ]; do
    faults+=("$1")
    shift
done
[ "${1:-}" = -- ] && shift
if [ "$robot" = a2 ]; then
    task=IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Fast-Blind-Hip
    run=$(ls -d logs/rsl_rl/a2_blind/*_a2_blind_hip01_long | tail -1)
else
    task=IsaacContrib-Velocity-AnymalDRobust-StockFootRay-Fast-Blind-Pose
    run=$(ls -d logs/rsl_rl/anymal_d_blind/*_anymal_d_blind_pose_long | tail -1)
fi
ckpt=$(ls "$run"/model_*.pt | sort -V | tail -1) # A2 model_29998, ANYmal D model_23700
echo "policy $ckpt"
mkdir -p "$out"
for fault in "${faults[@]}"; do
    python scripts/forge/state_est/collect_v5.py --robot "$robot" --fault "$fault" --task "$task" \
        --checkpoint "$PWD/$ckpt" --out "$out" "$@" || echo "FAILED $fault"
    cat "$out/${fault}_summary.txt"
done
