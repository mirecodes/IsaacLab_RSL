# Forge scripts

## Keyboard play

Drive an A2 walking policy live from the keyboard and watch it in the simulator: `play_keyboard.sh` picks the policy,
its version and the terrain, `play_keyboard.py` does the work. One robot, real-time, camera following the robot, on
the task the policy belongs to.

Three kinds of policy:

- **base**: the blind base walking policy (`a2_blind`), no fault input; played on the A2 fault-safe task
  (`IsaacContrib-Velocity-Recovery-A2-Blind-Retreat`) so that the fault keys work on it too.
- **fault-safe**: our policy, which gets the 12-value per-leg fault vector and reacts to motor faults, stuck feet and
  slips. "Recovery" in task and folder names means this policy, not a policy that gets up after a fall.
- **student**: the blind student distilled from Unitree's A2 recipe (`IsaacContrib-Velocity-A2Unitree-Rough-Student*`),
  the candidate to replace the base walking policy; played on its own task, commands only (no fault keys).

Needs a Kit window and a GPU (a Linux machine with a display, not Euler or the Mac). Run from the repository root
(`codes/IsaacLab-3` on Linux, `codes/IsaacSim-3` on the Mac). Checkpoints are read from the `euler fetch` copy,
`../../results/fetch/isaaclab3/rsl_rl/`; fetch them first, or point `LOGS=<dir>` at another `rsl_rl` folder:

```bash
euler fetch rsl_rl/a2_unitree_student
```
```bash
bash scripts/forge/play_keyboard.sh <policy> [terrain] [extra play_keyboard.py args]
```

| Argument | Values |
| --- | --- |
| `policy` | `base` or `base:<version>`: run `a2_blind/*_a2_blind_<version>`, default `hip01_long`; its missing fault-vector inputs are zero-padded (`--widen`) |
| | `fault-safe` or `fault-safe:<version>`: run `recovery_a2_blind_*/*_hz_a2_<version>`, default `c1` |
| | `student` or `student:<version>`: run `a2_unitree_student*/*_a2u_student_<version>`, default `s0` |
| | a path to a `model_*.pt` (add `--task <task>`, and `--widen` for a walking policy on the fault-safe task) |
| | `list`: print the versions that have a checkpoint |
| `terrain` | `random` (default): fault-safe task, easiest tile of a random type at every reset; student task, the play map (5 x 5 tiles of every type and difficulty) |
| | `type:level`, `level` from 0 (easiest) to 1 (hardest): fault-safe task, every reset on one tile of that type; student task, a map of that type only, every tile at that difficulty |
| extra | e.g. `--fault_s 6` (fault length), `--seed 3` |

A version takes the newest run of that name that has a checkpoint, and its last `model_*.pt`, and plays it on the task
it was trained on (read from its experiment folder). The script prints the checkpoint and the task.

Versions on Euler (2026-12-16):

| Policy | Version | Task | Note |
| --- | --- | --- | --- |
| base | `hip01_long` (default) | `-Blind-Retreat` | the blind base walker of the paired evaluation |
| base | `hip01_s0`, `hip_s0`, `hip_s1`, `s0`, `s1` | `-Blind-Retreat` | earlier blind walkers (`blind-locomotion` tuning) |
| fault-safe | `c1` (default) | `-Blind-Retreat` | newest, paired evaluation 2026-12-11 |
| fault-safe | `b1` | `-Blind-Retreat` | midterm slide 10 |
| fault-safe | `p2`, `p3` | `-Blind-Retreat` | slip-patch rounds of 2026-12-10 |
| fault-safe | `r1`, `r2a` | `-Blind-Hidden` | first hidden-risk rounds (slippery foot, no patch); `r1` stands still |
| student | `s0` (default) | `A2Unitree-Rough-Student` | MLP student on a proprioception history |
| student | `lee_s0` | `A2Unitree-Rough-Student-Lee` | GRU student matching the teacher's latent and action (Lee 2020) |

Older recovery runs (`recovery_a2/*`, `recovery_a2_blind/*`, `-Blind-Clean`, `-Blind-GP`) take the risk as a policy
input, which the current design excludes; they are not offered. ANYmal D has no fault-safe policy of the current design.

Terrain types, fault-safe task (lattice): `rough`, `rough_discrete`, `large_steps`, `boxes`, `grid_steps`, `stairs`,
`open_stairs`, `ledged_stairs`, `random_stairs`. Student task (Unitree's): `flat`, `pyramid_stairs`,
`pyramid_stairs_inv`, `hf_pyramid_slope`, `hf_pyramid_slope_inv`, `random_rough`, `wave_terrain`. Examples:

```bash
bash scripts/forge/play_keyboard.sh list
bash scripts/forge/play_keyboard.sh base
bash scripts/forge/play_keyboard.sh base:hip01_s0 stairs:0.3
bash scripts/forge/play_keyboard.sh fault-safe:b1 rough:0.5 --fault_s 6
bash scripts/forge/play_keyboard.sh student pyramid_stairs:0.5
bash scripts/forge/play_keyboard.sh student:lee_s0
```

Keys (in the Kit window):

| Key | Action |
| --- | --- |
| `W` / `S` | forward / backward (task's largest forward command: student task 2.0 m/s) |
| `A` / `D` | turn left / right (task's largest turn rate) |
| `L` | stop (zero command) |
| `1` | motor fault on a random joint, `--fault_s` s (default 4); fault-safe task only |
| `2` | stuck foot, released after `--fault_s` s if not pulled free; fault-safe task only |
| `3` | slip, `--fault_s` s: a slippery patch ahead of a foot (`-Blind-Retreat`) or a slippery foot (`-Blind-Hidden`); fault-safe task only |

On the fault-safe task the task's own random faults are off: faults come only from the keys, starting at the next
step. A fall resets the robot on the chosen terrain. Ctrl+C in the terminal ends the run.
