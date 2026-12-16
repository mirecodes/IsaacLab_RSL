#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Four policies in the same scenes (results/reports/discussion/20261207_weekly10_deck): the blind default
# locomotion, last week's recovery (v11, perceptive, risk held at 0), the random-risk recovery (12-05) and the
# GP-risk recovery (12-07), the last two with the live GP risk. Same seed, tiles and fault timing; one clip per
# segment in logs/recovery/w10_render_<robot>_<policy>/. Then the v11 fall rates on tiles of every difficulty
# (the other three exist: eval_gate_<robot>_{default,gp}, eval_rand_<robot>_ongp). Run from /workspace/isaaclab:
#
#   euler enqueue w10_a2 -- bash scripts/forge/recovery/compare_four.sh a2
set -uo pipefail
export HDF5_USE_FILE_LOCKING=FALSE

robot=$1
newest() { ls "$1"/model_*.pt | sort -V | tail -1; }
if [ "$robot" = a2 ]; then
    name=A2
    teacher=$(newest "$(ls -d logs/rsl_rl/a2_blind/*_a2_blind_hip01_long | tail -1)")
    rand=$(newest "$(ls -d logs/rsl_rl/recovery_a2_blind/*_long_a2_blind_t075_e001 | tail -1)")
    segments=(rough:0.5:walk stairs:0.4:walk boxes:0.5:motor rough:0.5:stuck grid_steps:0.4:slip)
else
    name=AnymalD
    teacher=$(newest "$(ls -d logs/rsl_rl/anymal_d_blind/*_anymal_d_blind_pose_long | tail -1)")
    rand=$(newest "$(ls -d logs/rsl_rl/recovery_anymal_d_blind/*_long_anymal_d_blind_t1 | tail -1)")
    segments=(rough:0.5:walk stairs:0.4:walk boxes:0.5:motor rough:0.6:motor grid_steps:0.4:slip)
fi
v11=$(newest "$(ls -d logs/rsl_rl/recovery_${robot}/*_long_${robot}_v11 | tail -1)")
gp=$(newest "$(ls -d logs/rsl_rl/recovery_${robot}_blind_gp/*_gate_${robot}_gp | tail -1)")
blind=IsaacContrib-Velocity-Recovery-$name-Blind-GP
echo "default $teacher"
echo "v11 $v11"
echo "random $rand"
echo "gp $gp"

render=(--num_envs 16 --seed 7 --seconds 12 --onset 4 --fault_s 4 --slip_s 6 --vx 1.0 --segments "${segments[@]}")
out=logs/recovery/w10_render_$robot
python scripts/forge/recovery/render_recovery.py --task "$blind" --checkpoint "$PWD/$teacher" --widen --risk task \
    "${render[@]}" --out "${out}_default" || echo "FAILED default"
python scripts/forge/recovery/render_recovery.py --task "IsaacContrib-Velocity-Recovery-$name" \
    --checkpoint "$PWD/$v11" --risk zero "${render[@]}" --out "${out}_v11" || echo "FAILED v11"
python scripts/forge/recovery/render_recovery.py --task "$blind" --checkpoint "$PWD/$rand" --widen --risk task \
    "${render[@]}" --out "${out}_random" || echo "FAILED random"
python scripts/forge/recovery/render_recovery.py --task "$blind" --checkpoint "$PWD/$gp" --risk task \
    "${render[@]}" --out "${out}_gp" || echo "FAILED gp"

python scripts/forge/recovery/eval_recovery.py --task "IsaacContrib-Velocity-Recovery-$name" --num_envs 512 \
    --terrain uniform --checkpoint "$PWD/$v11" --out "logs/recovery/w10_eval_${robot}_v11" \
    --scenarios risk_0 motor stuck slip || echo "FAILED v11 eval"
