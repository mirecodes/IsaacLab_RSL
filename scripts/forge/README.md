# Forge scripts

## Keyboard play

Drive an A2 walking policy live from the keyboard and watch it in the simulator: `play_keyboard.sh` picks the policy,
its version and the terrain, `play_keyboard.py` does the work. One robot, real-time, camera following the robot, on
the A2 fault-safe task (`IsaacContrib-Velocity-Recovery-A2-Blind-*`).

Two kinds of policy:

- **base**: the blind base walking policy, no fault input.
- **fault-safe**: our policy, which gets the 12-value per-leg fault vector and reacts to motor faults, stuck feet and
  slips. "Recovery" in task and folder names means this policy, not a policy that gets up after a fall.

Needs a Kit window and a GPU (a Linux machine with a display, not Euler or the Mac). Run from the repository root,
with the checkpoints under `logs/rsl_rl/` (fetch them from Euler first; `LOGS=<dir>` reads them from elsewhere):

```bash
bash scripts/forge/play_keyboard.sh <policy> [terrain] [extra play_keyboard.py args]
```

| Argument | Values |
| --- | --- |
| `policy` | `base` or `base:<version>`: run `a2_blind/*_a2_blind_<version>`, default `hip01_long`; its missing fault-vector inputs are zero-padded (`--widen`) |
| | `fault-safe` or `fault-safe:<version>`: run `recovery_a2_blind_*/*_hz_a2_<version>`, default `c1`; played on the task it was trained on |
| | a path to a `model_*.pt` (add `--task <task>`, and `--widen` for a walking policy) |
| | `list`: print the versions found under `logs/rsl_rl/` |
| `terrain` | `random` (default): easiest tile of a random terrain type at every reset |
| | `type:level`: every reset on one tile, `level` from 0 (easiest) to 1 (hardest) on every parameter of the type |
| extra | e.g. `--fault_s 6` (fault length), `--seed 3` |

A version takes the newest run of that name that has a checkpoint, and its last `model_*.pt`; the script prints the
checkpoint and the task it uses.

Versions on Euler (2026-12-15):

| Policy | Version | Task | Note |
| --- | --- | --- | --- |
| base | `hip01_long` (default) | `-Blind-Retreat` | the blind base walker of the paired evaluation |
| base | `hip01_s0`, `hip_s0`, `hip_s1`, `s0`, `s1` | `-Blind-Retreat` | earlier blind walkers (`blind-locomotion` tuning) |
| fault-safe | `c1` (default) | `-Blind-Retreat` | newest, paired evaluation 2026-12-11 |
| fault-safe | `b1` | `-Blind-Retreat` | midterm slide 10 |
| fault-safe | `p2`, `p3` | `-Blind-Retreat` | slip-patch rounds of 2026-12-10 |
| fault-safe | `r1`, `r2a` | `-Blind-Hidden` | first hidden-risk rounds (slippery foot, no patch); `r1` stands still |

Older recovery runs (`recovery_a2/*`, `recovery_a2_blind/*`, `-Blind-Clean`, `-Blind-GP`) take the risk as a policy
input, which the current design excludes; they are not offered. ANYmal D has no fault-safe policy of the current design.

Terrain types: `rough`, `rough_discrete`, `large_steps`, `boxes`, `grid_steps`, `stairs`, `open_stairs`,
`ledged_stairs`, `random_stairs`. Examples:

```bash
bash scripts/forge/play_keyboard.sh list
bash scripts/forge/play_keyboard.sh base
bash scripts/forge/play_keyboard.sh base:hip01_s0 stairs:0.3
bash scripts/forge/play_keyboard.sh fault-safe:b1 rough:0.5 --fault_s 6
```

Keys (in the Kit window):

| Key | Action |
| --- | --- |
| `W` / `S` | forward / backward (task's largest forward command) |
| `A` / `D` | turn left / right (task's largest turn rate) |
| `L` | stop (zero command) |
| `1` | motor fault on a random joint, `--fault_s` s (default 4) |
| `2` | stuck foot, released after `--fault_s` s if not pulled free |
| `3` | slip, `--fault_s` s: a slippery patch ahead of a foot (`-Blind-Retreat`) or a slippery foot (`-Blind-Hidden`) |

The task's own random faults are off: faults come only from the keys, starting at the next step. A fall resets the
robot to a walking start state on the chosen terrain. Ctrl+C in the terminal ends the run.
