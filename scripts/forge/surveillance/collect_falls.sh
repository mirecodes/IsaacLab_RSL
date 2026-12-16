#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Falls of the newest Unitree A2 blind student on terrain maps, one collect_falls.py run per terrain type. Run from
# /workspace/isaaclab:
#
#   euler enqueue falls_unitree -- bash scripts/forge/surveillance/collect_falls.sh logs/falls/unitree sand_field slip_field boxes
# Extra collect_falls.py arguments go after "--": ... collect_falls.sh <out_root> boxes -- --num_envs 256 --target 12
#
# The student run is the newest directory logs/rsl_rl/$STUDENT_EXPERIMENT/ (default a2_unitree_student) whose name
# matches the glob $STUDENT_RUN (default *), and its last model_*.pt. Output: <out_root>/<terrain type>/{none.h5,
# falls_summary.json, none_summary.txt}.
set -uo pipefail
export HDF5_USE_FILE_LOCKING=FALSE

out_root=$1
shift
types=()
while [ $# -gt 0 ] && [ "$1" != -- ]; do
    types+=("$1")
    shift
done
[ "${1:-}" = -- ] && shift

experiment=${STUDENT_EXPERIMENT:-a2_unitree_student}
run=$(ls -dt logs/rsl_rl/"$experiment"/${STUDENT_RUN:-*}/ 2>/dev/null | head -1)
run=${run%/}
[ -n "$run" ] || { echo "no run under logs/rsl_rl/$experiment matching '${STUDENT_RUN:-*}'" >&2; exit 1; }
ckpt=$(ls "$run"/model_*.pt | sort -V | tail -1)
echo "student $ckpt"

camel() { # rough_field -> RoughField
    local s="" part
    IFS=_ read -ra parts <<<"$1"
    for part in "${parts[@]}"; do s+="${part^}"; done
    echo "$s"
}

for terrain in "${types[@]}"; do
    out="$out_root/$terrain"
    mkdir -p "$out"
    python scripts/forge/surveillance/collect_falls.py --task "IsaacContrib-Surveillance-$(camel "$terrain")-Unitree" \
        --checkpoint "$PWD/$ckpt" --out "$out" "$@" || echo "FAILED $terrain"
    cat "$out/none_summary.txt"
done
