#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Drive an A2 policy live from the keyboard (play_keyboard.py) on an A2 fault-safe task, in a Kit window.
# Usage (from the repository root, see scripts/forge/README.md):
#
#   bash scripts/forge/play_keyboard.sh list
#   bash scripts/forge/play_keyboard.sh <policy> [type:level|random] [extra play_keyboard.py args]
#
#   base[:<version>]         base walking policy, run *_a2_blind_<version> (default hip01_long), fault-vector
#                            inputs zero-padded (--widen)
#   fault-safe[:<version>]   fault-safe policy, run *_hz_a2_<version> (default c1), on the task it was trained on
#   path/to/model_<N>.pt     any checkpoint (add --task, and --widen for a walking policy)
#
# A version picks the newest run of that name with a checkpoint, and its last model. Checkpoints are read from
# $LOGS (default logs/rsl_rl).
set -euo pipefail

usage="usage: play_keyboard.sh list | <base[:version]|fault-safe[:version]|model.pt> [type:level|random] [args...]"
policy=${1:?$usage}
terrain=${2:-random}
shift $(($# < 2 ? $# : 2))
logs=${LOGS:-logs/rsl_rl}
# fault-safe runs per task: one experiment folder per task variant
base_runs="$logs/a2_blind/*_a2_blind_"
safe_runs="$logs/recovery_a2_blind_*/*_hz_a2_"

# last model of the newest run matching a glob that has one (run folders start with their date)
model_of() {
    local run
    for run in $(ls -d $1 2>/dev/null | sort -r); do
        ls "$run"/model_*.pt 2>/dev/null | sort -V | tail -1 | grep . && return
    done
    echo "no checkpoint matches $1 (see: bash scripts/forge/play_keyboard.sh list)" >&2
    return 1
}

if [ "$policy" = list ]; then
    # versions with a checkpoint
    ls $base_runs*/model_*.pt 2>/dev/null | sed "s|/model_.*||; s|.*_a2_blind_|base:|" | sort -u || true
    ls $safe_runs*/model_*.pt 2>/dev/null | sed "s|/model_.*||; s|.*_hz_a2_|fault-safe:|" | sort -u || true
    exit
fi

version=${policy#*:}
[ "$version" != "$policy" ] || version=
args=()
case ${policy%%:*} in
    base) checkpoint=$(model_of "$base_runs${version:-hip01_long}"); args+=(--widen) ;;
    fault-safe) checkpoint=$(model_of "$safe_runs${version:-c1}") ;;
    *) checkpoint=$policy ;;
esac
# the task a fault-safe run was trained on; the base walking policy runs on the newest one (-Blind-Retreat)
case $checkpoint in
    *recovery_a2_blind_hidden/*) task=IsaacContrib-Velocity-Recovery-A2-Blind-Hidden ;;
    *) task=IsaacContrib-Velocity-Recovery-A2-Blind-Retreat ;;
esac
[ "$terrain" = random ] || args+=(--terrain "$terrain")
echo "policy $checkpoint"
echo "task $task, terrain $terrain"

${PYTHON:-python} scripts/forge/play_keyboard.py --task "$task" --checkpoint "$(realpath "$checkpoint")" --viz kit \
    ${args[@]+"${args[@]}"} "$@"
