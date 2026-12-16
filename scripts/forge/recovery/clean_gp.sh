#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Clean then GP-risk recovery (2026-12-07, results/reports/recovery/20261207_clean_gp_recovery):
#   1. -Blind-Clean from the blind default (last checkpoint): no signal noise, leg signals = smoothed ground truth, random
#      risk events; full map, particle filter as in the default training;
#   2. -Blind-GP from the clean run's last model: risk = fall-only GP of the live state, its std as an extra input.
# Each stage is evaluated with eval_recovery.py. Run from /workspace/isaaclab:
#
#   euler enqueue cg_a2 -- bash scripts/forge/recovery/clean_gp.sh a2 [iterations] [num_envs] [tag] [direct|clean] [GP|GPEvents]
# "direct" skips the Clean stage (GP from the blind default); "clean" runs only the Clean stage. GPEvents trains the GP
# stage with the random risk events on top (-Blind-GPEvents); every stage is evaluated without the events.
set -uo pipefail
export HDF5_USE_FILE_LOCKING=FALSE

robot=$1 # a2 | anymal_d
it=${2:-3000}
envs=${3:-4096}
tag=${4:-long}
if [ "$robot" = a2 ]; then
    name=A2
    run=$(ls -d logs/rsl_rl/a2_blind/*_a2_blind_hip01_long | tail -1)
else
    name=AnymalD
    run=$(ls -d logs/rsl_rl/anymal_d_blind/*_anymal_d_blind_pose_long | tail -1)
fi
# the last checkpoint: A2 model_29998, ANYmal D model_23700 (the policies the GP data came from)
teacher=$PWD/$(ls "$run"/model_*.pt | sort -V | tail -1)
echo "teacher $teacher"
gp=logs/state_est/v4/$robot/gp_fall/model.pt
until [ -f "$gp" ]; do # the holder ends a job that prints nothing for 30 min
    echo "waiting for $gp"
    sleep 60
done

stage() { # variant (Clean | GP), checkpoint, eval scenarios...
    local variant=$1 ckpt=$2
    shift 2
    local task=IsaacContrib-Velocity-Recovery-$name-Blind-$variant
    local exp=recovery_${robot}_blind_${variant,,}
    local rn=${tag}_${robot}_${variant,,}
    python scripts/forge/train_widen.py --rl_library rsl_rl --logger wandb --task "$task" --checkpoint "$ckpt" \
        --no-resume_optimizer_state --num_envs "$envs" --max_iterations "$it" --run_name "$rn" || return 1
    last=$(ls -t logs/rsl_rl/$exp/*_"$rn"/model_*.pt | head -1)
    echo "last $last"
    python scripts/forge/recovery/eval_recovery.py --task "${task%Events}" --num_envs 512 --terrain uniform \
        --scenarios "$@" --checkpoint "$PWD/$last" --out "logs/recovery/eval_$rn" || echo "FAILED eval_$rn"
}

if [ "${5:-}" = direct ]; then # GP straight from the blind default, no Clean stage (the user, 12-07)
    last=${teacher#"$PWD"/} # relative, as the Clean stage leaves it
else
    stage Clean "$teacher" risk_0 risk_0.25 risk_0.5 risk_0.75 risk_1 motor stuck slip || { echo "FAILED clean"; exit 1; }
    [ "${5:-}" = clean ] && exit 0 # Clean stage only
fi
stage "${6:-GP}" "$PWD/$last" nominal motor stuck slip risk_0 risk_0.25 risk_0.5 risk_0.75 risk_1 ||
    { echo "FAILED gp"; exit 1; }
# baseline: the default policy in the same GP scenarios (--widen: zero weights on the signal inputs, never reacts)
python scripts/forge/recovery/eval_recovery.py --task "IsaacContrib-Velocity-Recovery-$name-Blind-GP" --num_envs 256 \
    --terrain uniform --widen --scenarios nominal motor stuck slip --checkpoint "$teacher" \
    --out "logs/recovery/eval_${tag}_${robot}_default" || echo "FAILED eval default"
