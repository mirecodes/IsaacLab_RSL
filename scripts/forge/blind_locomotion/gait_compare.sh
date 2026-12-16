#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Gait check of the blind baseline against one reward candidate (results/reports/blind_locomotion).
#
# Runs scripts/forge/a2_velocity/cpg_rate.py (forward commands 0-2.5 m/s, 256 robots, 10 s each) on:
#   1. the candidate's newest checkpoint (iteration N; the run is cut when its holder ends),
#   2. the baseline at the same iteration N,
#   3. the baseline's newest checkpoint.
# Writes logs/cpg_rate/blind_<robot>_{cand,base}_<N> and blind_<robot>_base_<M>. Run from /workspace/isaaclab:
#
#   euler enqueue gait_blind_a2 -- bash scripts/forge/blind_locomotion/gait_compare.sh a2 hip
#   euler enqueue gait_blind_anymal_d -- bash scripts/forge/blind_locomotion/gait_compare.sh anymal_d pose
set -euo pipefail

robot=$1 # a2 | anymal_d
cand=$2  # candidate suffix: hip | pose

if [ "$robot" = a2 ]; then
    base_task=IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Fast-Blind
    cand_task=IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Fast-Blind-Hip
    feet=()
else
    base_task=IsaacContrib-Velocity-AnymalDRobust-StockFootRay-Fast-Blind
    cand_task=IsaacContrib-Velocity-AnymalDRobust-StockFootRay-Fast-Blind-Pose
    feet=(--feet LF_FOOT RF_FOOT LH_FOOT RH_FOOT)
fi

logs=logs/rsl_rl/${robot}_blind
newest() { ls "$1"/model_*.pt | sed 's/.*model_//;s/[.]pt$//' | sort -n | tail -1; }
base_dir=$(ls -d "$logs"/*_"${robot}"_blind_s1 | tail -1)
cand_dir=$(ls -d "$logs"/*_"${robot}"_blind_"${cand}"_s0 | tail -1)
n=$(newest "$cand_dir")
m=$(newest "$base_dir")
echo "candidate $cand_dir model_$n; baseline $base_dir model_$n and model_$m"

check() { # task checkpoint name
    python scripts/forge/a2_velocity/cpg_rate.py --task "$1" --checkpoint "$2" --out "logs/cpg_rate/$3" \
        --vx 0 0.5 1 1.5 2 2.5 "${feet[@]}"
}
check "$cand_task" "$cand_dir/model_$n.pt" "blind_${robot}_${cand}_$n"
check "$base_task" "$base_dir/model_$n.pt" "blind_${robot}_base_$n"
[ "$m" != "$n" ] && check "$base_task" "$base_dir/model_$m.pt" "blind_${robot}_base_$m"
