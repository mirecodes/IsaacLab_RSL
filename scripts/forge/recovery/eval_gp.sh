#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# GP-risk recovery policy vs the blind default, on the -Blind-GP task with danger bins (eval_recovery.py), tiles of every difficulty (--terrain uniform)
# (results/reports/recovery/20261207_clean_gp_recovery). Run from /workspace/isaaclab:
#
#   euler enqueue egp_a2 -- bash scripts/forge/recovery/eval_gp.sh a2 <run name, e.g. direct_a2_gp>
set -uo pipefail
export HDF5_USE_FILE_LOCKING=FALSE

robot=$1
rn=$2
if [ "$robot" = a2 ]; then
    name=A2
    run=$(ls -d logs/rsl_rl/a2_blind/*_a2_blind_hip01_long | tail -1)
else
    name=AnymalD
    run=$(ls -d logs/rsl_rl/anymal_d_blind/*_anymal_d_blind_pose_long | tail -1)
fi
teacher=$PWD/$(ls "$run"/model_*.pt | sort -V | tail -1)
policy=$PWD/$(ls -t logs/rsl_rl/recovery_${robot}_blind_gp/*_"$rn"/model_*.pt | head -1)
task=IsaacContrib-Velocity-Recovery-$name-Blind-GP
common=(--task "$task" --num_envs 512 --terrain uniform)
echo "policy $policy, default $teacher"
python scripts/forge/recovery/eval_recovery.py "${common[@]}" --checkpoint "$policy" --out "logs/recovery/egp_$rn" \
    --scenarios nominal motor stuck slip risk_0 risk_0.25 risk_0.5 risk_0.75 risk_1 || echo "FAILED policy"
python scripts/forge/recovery/eval_recovery.py "${common[@]}" --widen --checkpoint "$teacher" \
    --out "logs/recovery/egp_${robot}_default" --scenarios nominal motor stuck slip || echo "FAILED default"
