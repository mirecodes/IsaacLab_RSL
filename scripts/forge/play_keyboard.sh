#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Drive an A2 policy live from the keyboard (play_keyboard.py) on the task it belongs to, in a Kit window.
# Usage (from the repository root, see scripts/forge/README.md):
#
#   bash scripts/forge/play_keyboard.sh list
#   bash scripts/forge/play_keyboard.sh <policy> [type[:level]|random] [extra play_keyboard.py args]
#
#   base[:<version>]         base walking policy, run *_a2_blind_<version> (default hip01_long), on the fault-safe
#                            task with its fault-vector inputs zero-padded (--widen)
#   fault-safe[:<version>]   fault-safe policy, run *_hz_a2_<version> (default c1), on the task it was trained on
#   student[:<version>]      blind student of Unitree's A2 recipe, run *_a2u_student_<version> (default s0), on its
#                            own task (no fault keys) with our terrain map (forge/terrain) in place of Unitree's
#   path/to/model_<N>.pt     any checkpoint (add --task, and --widen for a walking policy)
#
# A version picks the newest run of that name with a checkpoint, and its last model. Checkpoints are read from
# $LOGS, default the `euler fetch` copy ../../results/fetch/isaaclab3/rsl_rl (the workspace's results/fetch).
set -euo pipefail

usage="usage: play_keyboard.sh list | <base|fault-safe|student[:version] | model.pt> [type[:level]|random] [args...]"
policy=${1:?$usage}
terrain=${2:-random}
shift $(($# < 2 ? $# : 2))
logs=${LOGS:-../../results/fetch/isaaclab3/rsl_rl}
# inside the isaac-lab-base container (docker/docker-compose.codes.yaml) the fetch copy is mounted under /workspace
[ -n "${LOGS:-}" ] || [ -d "$logs" ] || logs=/workspace/results/fetch/isaaclab3/rsl_rl
# Isaac Sim's own interpreter when `python` alone cannot import it (the isaac-lab-base container)
python_cmd=${PYTHON:-python}
if [ -z "${PYTHON:-}" ] && command -v isaaclab >/dev/null && ! python -c "import isaacsim" 2>/dev/null; then
    python_cmd="isaaclab -p"
fi
# one experiment folder per task variant
base_runs="$logs/a2_blind/*_a2_blind_"
safe_runs="$logs/recovery_a2_blind_*/*_hz_a2_"
student_runs="$logs/a2_unitree_student*/*_a2u_student_"

# last model of the newest run matching a glob that has one (run folders start with their date)
model_of() {
    local run
    for run in $(ls -d $1 2>/dev/null | sort -r); do
        ls "$run"/model_*.pt 2>/dev/null | sort -V | tail -1 | grep . && return
    done
    echo "no checkpoint matches $1 (see: bash scripts/forge/play_keyboard.sh list; LOGS=<dir> to read elsewhere)" >&2
    return 1
}

if [ "$policy" = list ]; then
    echo "checkpoints in $logs:"
    # versions with a checkpoint
    ls $base_runs*/model_*.pt 2>/dev/null | sed "s|/model_.*||; s|.*_a2_blind_|base:|" | sort -u || true
    ls $safe_runs*/model_*.pt 2>/dev/null | sed "s|/model_.*||; s|.*_hz_a2_|fault-safe:|" | sort -u || true
    ls $student_runs*/model_*.pt 2>/dev/null | sed "s|/model_.*||; s|.*_a2u_student_|student:|" | sort -u || true
    exit
fi

version=${policy#*:}
[ "$version" != "$policy" ] || version=
args=()
case ${policy%%:*} in
    base) checkpoint=$(model_of "$base_runs${version:-hip01_long}"); args+=(--widen) ;;
    fault-safe) checkpoint=$(model_of "$safe_runs${version:-c1}") ;;
    student) checkpoint=$(model_of "$student_runs${version:-s0}") ;;
    *) checkpoint=$policy ;;
esac
# the task a run was trained on, from its experiment folder; the base walking policy runs on -Blind-Retreat
case $checkpoint in
    *a2_unitree_student_lee/*) task=IsaacContrib-Velocity-A2Unitree-Rough-Student-Lee ;;
    *a2_unitree_student_fromlatent/*) task=IsaacContrib-Velocity-A2Unitree-Rough-Student-FromLatent ;;
    *a2_unitree_student/*) task=IsaacContrib-Velocity-A2Unitree-Rough-Student ;;
    *recovery_a2_blind_hidden/*) task=IsaacContrib-Velocity-Recovery-A2-Blind-Hidden ;;
    *) task=IsaacContrib-Velocity-Recovery-A2-Blind-Retreat ;;
esac
[ "$terrain" = random ] || args+=(--terrain "$terrain")
echo "policy $checkpoint"
echo "task $task, terrain $terrain"

$python_cmd scripts/forge/play_keyboard.py --task "$task" --checkpoint "$(realpath "$checkpoint")" --viz kit \
    ${args[@]+"${args[@]}"} "$@"
