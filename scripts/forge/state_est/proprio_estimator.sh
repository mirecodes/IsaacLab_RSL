#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Proprioceptive estimator (2026-12-07, results/reports/state_est/20261207_proprio_estimator): collect the deploy
# rounds (default policy, random faults on the lattice map), then train the GRU size ablation on the v4 sets and
# evaluate it on the held-out rounds and the deploy rounds. Run from /workspace/isaaclab:
#
#   euler enqueue pe_a2 -- bash scripts/forge/state_est/proprio_estimator.sh a2
#   euler exec --job <holder> -- bash scripts/forge/state_est/proprio_estimator.sh a2 smoke
set -uo pipefail
export HDF5_USE_FILE_LOCKING=FALSE # /cluster/work locks can stay held after the writer exits
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# a rerun resumes: sizes with a model.pt are loaded, not retrained; every size is evaluated again

robot=$1
mode=${2:-full}
dir=logs/state_est/v4/$robot
case $robot in
a2)
    task=IsaacContrib-Velocity-A2Study-RobustStock-FootRay-Fast-Blind-Hip
    ckpt=logs/rsl_rl/a2_blind/2026-12-03_14-04-55_a2_blind_hip01_long/model_29998.pt
    ;;
anymal_d)
    task=IsaacContrib-Velocity-AnymalDRobust-StockFootRay-Fast-Blind-Pose
    ckpt=logs/rsl_rl/anymal_d_blind/2026-12-03_14-05-04_anymal_d_blind_pose_long/model_23700.pt
    ;;
*)
    echo "unknown robot $robot"
    exit 1
    ;;
esac

if [ "$mode" = smoke ]; then
    python scripts/forge/state_est/collect.py --robot "$robot" --case deploy --task "$task" --checkpoint "$ckpt" \
        --out "$dir/deploy_smoke" --num_envs 64 --target 64 --seconds 20 --deploy_onset 3 15 || exit 1
    python scripts/forge/state_est/proprio_estimator.py "$dir" "$dir/proprio_smoke" --sizes 32x1 --iters 200 \
        --max_seq 60 --cap 40 --test_cap 20 --deploy "$dir/deploy_smoke/deploy.h5"
    exit $?
fi

if [ "$mode" = long ]; then # README issue 7: faults start 0-15 s after a zero hidden state, windows up to 20 s
    python scripts/forge/state_est/proprio_estimator.py "$dir" "$dir/proprio_long" --sizes 128x1 --crop long \
        --chunk 400,1000 --deploy "$dir/deploy/deploy.h5" || exit 1
    python scripts/forge/state_est/deploy_check.py "$dir" --sub proprio_long --size h128_l1
    exit $?
fi

if [ "$mode" = v5 ]; then # same model as long, trained on the v5 sets (faults and falls on every terrain group)
    v5=logs/state_est/v5/$robot
    from=""
    [ "$robot" = anymal_d ] && from="--from_v4 slip" # v5 ANYmal D slip stopped after 17 rounds (Warp CUDA assert)
    python scripts/forge/state_est/proprio_estimator.py "$v5" "$v5/proprio_long" --sizes 128x1 --crop long \
        --chunk 400,1000 --v4 "$dir" $from --deploy "$dir/deploy/deploy.h5" || exit 1
    python scripts/forge/state_est/deploy_check.py "$v5" --sub proprio_long --deploy "$dir/deploy/deploy.h5"
    python scripts/forge/state_est/deploy_gap.py "$v5" --sub proprio_long --deploy "$dir/deploy/deploy.h5"
    exit $?
fi

sizes=32x1,64x1,128x1,256x1,64x2,128x2,256x2,512x2
if [ "$mode" = eval ]; then # re-evaluate the saved models (same data subsets: same seed)
    python scripts/forge/state_est/proprio_estimator.py "$dir" "$dir/proprio" --sizes $sizes --eval_only \
        --deploy "$dir/deploy/deploy.h5"
    exit $?
fi

if [ ! -f "$dir/deploy/deploy_summary.txt" ]; then
    python scripts/forge/state_est/collect.py --robot "$robot" --case deploy --task "$task" --checkpoint "$ckpt" \
        --out "$dir/deploy" --num_envs 1024 --target 2048 --max_minutes 120 || exit 1
fi
python scripts/forge/state_est/proprio_estimator.py "$dir" "$dir/proprio" \
    --sizes $sizes --deploy "$dir/deploy/deploy.h5"
