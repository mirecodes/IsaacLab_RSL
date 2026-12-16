#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Hazard-reward recovery, quick rounds (2026-12-10, results/reports/recovery/20261210_hazard_rewards): -Blind-Hidden
# from the blind default's last checkpoint (easy tiles, as the quick_* runs), then eval_recovery.py on no fault and the
# three faults. Run from /workspace/isaaclab:
#
#   euler enqueue hz_a2_r1 -- bash scripts/forge/recovery/hazard_round.sh a2 r1 [iterations] [num_envs] [Hydra overrides...]
#   euler enqueue hz_a2_default -- bash scripts/forge/recovery/hazard_round.sh a2 default   (the never-react baseline)
set -uo pipefail
export HDF5_USE_FILE_LOCKING=FALSE

robot=$1 # a2 | anymal_d
tag=$2
it=${3:-2000}
envs=${4:-1024}
shift $(($# < 4 ? $# : 4))
if [ "$robot" = a2 ]; then
    name=A2
    run=$(ls -d logs/rsl_rl/a2_blind/*_a2_blind_hip01_long | tail -1)
else
    name=AnymalD
    run=$(ls -d logs/rsl_rl/anymal_d_blind/*_anymal_d_blind_pose_long | tail -1)
fi
variant=${VARIANT:-Hidden} # Hidden | Retreat (world-fixed slip patch + retreat reward); set with `env VARIANT=...`
task=IsaacContrib-Velocity-Recovery-$name-Blind-$variant
teacher=$PWD/$(ls "$run"/model_*.pt | sort -V | tail -1)
echo "teacher $teacher"
scenarios="risk_0 motor stuck slip"

if [ "$tag" = default ]; then # the blind default in the same scenarios (--widen: zero weights on the signal inputs)
    python scripts/forge/recovery/eval_recovery.py --task "$task" --num_envs 512 --widen --scenarios $scenarios \
        --checkpoint "$teacher" --out "logs/recovery/eval_hz_${robot}_default_${variant,,}"
    exit
fi

rn=hz_${robot}_${tag}
python scripts/forge/train_widen.py --rl_library rsl_rl --logger wandb --task "$task" --checkpoint "$teacher" \
    --no-resume_optimizer_state --num_envs "$envs" --max_iterations "$it" --run_name "$rn" \
    env.curriculum.terrain_particle_filter.params.warmup_iterations=100000 "$@" || { echo "FAILED $rn"; exit 1; }
last=$(ls -t logs/rsl_rl/recovery_${robot}_blind_${variant,,}/*_"$rn"/model_*.pt | head -1)
echo "last $last"
python scripts/forge/recovery/eval_recovery.py --task "$task" --num_envs 512 --scenarios $scenarios \
    --checkpoint "$PWD/$last" --out "logs/recovery/eval_$rn" || echo "FAILED eval_$rn"
