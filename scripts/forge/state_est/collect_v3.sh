#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# State-estimator data v3 (2026-12-04): the v2 sets (results/reports/state_est/20261201_estimator_v2), recollected
# with the blind default policies after their long training (results/reports/blind_locomotion/20261203_long_training),
# one HDF5 file per event type: logs/state_est/v3/<robot>/{terrain,terrain_ok,motor,slip,stuck}.h5.
#
# First checks the policy itself (fixed-level terrain evaluation and gait check of model_29999, for the long-training
# report), then collects the five sets one after another. Run from /workspace/isaaclab:
#
#   euler enqueue se3_anymal_d -- bash scripts/forge/state_est/collect_v3.sh anymal_d
#   euler enqueue se3_a2 -- bash scripts/forge/state_est/collect_v3.sh a2
set -uo pipefail

robot=$1 # a2 | anymal_d
it=${2:-29999}
if [ "$robot" = a2 ]; then
    task=IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Fast-Blind-Hip
    run=$(ls -d logs/rsl_rl/a2_blind/*_a2_blind_hip01_long | tail -1)
    feet=()
else
    task=IsaacContrib-Velocity-AnymalDRobust-StockFootRay-Fast-Blind-Pose
    run=$(ls -d logs/rsl_rl/anymal_d_blind/*_anymal_d_blind_pose_long | tail -1)
    feet=(--feet LF_FOOT RF_FOOT LH_FOOT RH_FOOT)
fi
ckpt=$run/model_$it.pt
# a holder may take this job before the training writes the checkpoint: wait up to 2 h, printing every minute (the
# holder ends a job that prints nothing for 30 min)
for _ in $(seq 120); do
    [ -f "$ckpt" ] && break
    echo "waiting for $ckpt"
    sleep 60
done
[ -f "$ckpt" ] || { echo "missing $ckpt"; exit 1; }
sleep 30 # let the training finish writing it
echo "policy $ckpt"

python scripts/forge/blind_locomotion/eval_level.py --task "$task" --checkpoint "$ckpt" \
    --out "logs/eval_level/${robot}_long_$it" || echo "FAILED eval_level"
python scripts/forge/a2_velocity/cpg_rate.py --task "$task" --checkpoint "$ckpt" \
    --out "logs/cpg_rate/blind_${robot}_long_$it" --vx 0 0.5 1 1.5 2 2.5 "${feet[@]}" || echo "FAILED cpg_rate"

out=logs/state_est/v3/$robot
collect() { # case target max_minutes
    python scripts/forge/state_est/collect.py --robot "$robot" --case "$1" --task "$task" --checkpoint "$ckpt" \
        --out "$out" --num_envs 2048 --target "$2" --max_minutes "$3" || echo "FAILED $1"
}
collect terrain 10000 200
collect motor 5000 150
collect slip 5000 150
collect stuck 5000 150
collect terrain_ok 5000 60
ls -la "$out"
