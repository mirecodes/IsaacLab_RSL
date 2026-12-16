#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Blind recovery, first round (2026-12-04, results/reports/recovery/20261204_blind_recovery): from the blind default
# (model_29999 of the long run), record the start-state bank, then two quick fine-tunes (1024 robots, 600 iterations,
# easy tiles, as quick_*_v15f50) with the tracking weights x 0.25 (task default) and x 0.5, each evaluated with
# eval_recovery.py. Run from /workspace/isaaclab:
#
#   euler enqueue rb_anymal_d -- bash scripts/forge/recovery/blind_round.sh anymal_d [it] [tracking scales...]
set -uo pipefail

robot=$1 # a2 | anymal_d
it=${2:-29999}
if [ "$robot" = a2 ]; then
    base_task=IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Fast-Blind-Hip
    task=IsaacContrib-Velocity-Recovery-A2-Blind
    run=$(ls -d logs/rsl_rl/a2_blind/*_a2_blind_hip01_long | tail -1)
    exp=recovery_a2_blind
else
    base_task=IsaacContrib-Velocity-AnymalDRobust-StockFootRay-Fast-Blind-Pose
    task=IsaacContrib-Velocity-Recovery-AnymalD-Blind
    run=$(ls -d logs/rsl_rl/anymal_d_blind/*_anymal_d_blind_pose_long | tail -1)
    exp=recovery_anymal_d_blind
fi
ckpt=$PWD/$run/model_$it.pt
[ -f "$ckpt" ] || { echo "missing $ckpt"; exit 1; }
echo "teacher $ckpt"

bank=logs/recovery/start_states/${robot}_blind.pt
[ -f "$bank" ] || python scripts/forge/recovery/record_states.py --task "$base_task" --checkpoint "$ckpt" --out "$bank" \
    || echo "FAILED bank"

quick() { # name, extra Hydra overrides...
    local name=$1
    shift
    python scripts/forge/train_widen.py --rl_library rsl_rl --logger wandb --task "$task" --checkpoint "$ckpt" \
        --no-resume_optimizer_state --num_envs 1024 --max_iterations 600 --run_name "$name" \
        env.curriculum.terrain_particle_filter.params.warmup_iterations=100000 \
        env.curriculum.signal_noise.params.ramp_steps=9600 "$@" || { echo "FAILED $name"; return; }
    python scripts/forge/recovery/eval_recovery.py --task "$task" --num_envs 256 \
        --scenarios risk_0 risk_0.25 risk_0.5 risk_0.75 risk_1 motor stuck slip \
        --checkpoint "$(ls -t logs/rsl_rl/$exp/*_"$name"/model_*.pt | head -1)" --out "logs/recovery/eval_$name" \
        || echo "FAILED eval_$name"
}
shift $(($# < 2 ? $# : 2))
for s in ${@:-0.25 0.5}; do # tracking scales (lin weight = s, yaw = s / 2); 0.25 -> t025, 1 -> t1
    quick "quick_${robot}_blind_t${s//./}" env.rewards.track_lin_vel_xy_exp.weight="$s" \
        env.rewards.track_ang_vel_z_exp.weight="$(awk "BEGIN{print $s / 2}")"
done
