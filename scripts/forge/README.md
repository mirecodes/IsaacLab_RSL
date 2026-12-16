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
| `terrain` | `random` (default): fault-safe task, easiest tile of a random type at every reset; student task, our `rough_field` map, rows of rising difficulty |
| | `type:level`, `level` from 0 (easiest) to 1 (hardest): fault-safe task, every reset on one tile of that type; student task, our map of that type as one continuous 72 m tile at that difficulty |
| | `type` alone (student task): our map of that type, rows of rising difficulty |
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
`open_stairs`, `ledged_stairs`, `random_stairs`.

Student task: not Unitree's training terrain but our terrain maps, the ones of the `IsaacContrib-Terrain-*` tasks
(`source/isaaclab_tasks/isaaclab_tasks/forge/terrain`, its `REPORT.md` describes every type), with their terrain
physics (slip, ice, sand drag, crust collapse): `rough_field`, `boxes`, `grid_steps`, `rough_discrete`, `large_steps`,
`stairs`, `random_stairs`, `rough_slope`, `ice_field`, `slip_field`, `slip_slope`, `sand_field`, `crust_collapse`,
`sand_dunes` (legacy: `pit_field`, `stub_field`, `rough_stairs`, `gravel_field`). With a level (`stairs:0.5`) the map is one
continuous tile of 72 m (`TERRAIN_SINGLE` in `play_keyboard.py`) at that difficulty: no tile seams, the robot starts
on the flat 3 m platform at its center. The pit types grow with the tile (`stairs` and `rough_slope` climb away from
the platform up to the edge: at `d` = 1 about 21 m and 23 m deep, at 0.5 about 4.5 m and 10 m). Without a level the
map is 3 x 3 tiles of 24 m (`TERRAIN_GRID`) in rows of rising difficulty (0, 0.5, 1 for most types; 0.4, 0.7, 1 for
`sand_field`, `crust_collapse`, `slip_slope`), the robot on the platform of a tile. Either covers 72 x 72 m; the
tasks' 5 x 5 map (32 M faces) does not fit the workstation's 12 GB GPU. Levels outside 0 to 1 are refused. What each
type looks like at d = 0, 0.25, 0.5, 0.75, 1 (renders and values): `forge/terrain/REPORT.md` §3.5. Every run draws
a new terrain seed, so a new layout; the start prints it (`Terrain map: ... seed N`), and `--seed N` builds that map
again. `sand_dunes` is drawn sand colored: its shape is gentle hills, the sand is in the feet's soil contact (they
sink). Examples:

```bash
bash scripts/forge/play_keyboard.sh list
bash scripts/forge/play_keyboard.sh base
bash scripts/forge/play_keyboard.sh base:hip01_s0 stairs:0.3
bash scripts/forge/play_keyboard.sh fault-safe:b1 rough:0.5 --fault_s 6
bash scripts/forge/play_keyboard.sh student stairs:0.5
bash scripts/forge/play_keyboard.sh student rough_field:1
bash scripts/forge/play_keyboard.sh student rough_field:0.5 --seed 1498705843
bash scripts/forge/play_keyboard.sh student sand_field
bash scripts/forge/play_keyboard.sh student:lee_s0
```

Keys (in the Kit window):

| Key | Action |
| --- | --- |
| `W` / `S` | forward / backward (task's largest forward command: student task 2.0 m/s) |
| `A` / `D` | turn left / right (task's largest turn rate) |
| `L` | stop (zero command) |
| `R` | reset the robot: a new start on the terrain |
| `←` / `→` | orbit the camera around the robot, 15° per press |
| `↑` / `↓` | zoom the camera in / out (0.2x to 5x the start distance) |
| `1` | motor fault on a random joint, `--fault_s` s (default 4); fault-safe task only |
| `2` | stuck foot, released after `--fault_s` s if not pulled free; fault-safe task only |
| `3` | slip, `--fault_s` s: a slippery patch ahead of a foot (`-Blind-Retreat`) or a slippery foot (`-Blind-Hidden`); fault-safe task only |

On the fault-safe task the task's own random faults are off: faults come only from the keys, starting at the next
step. Ctrl+C in the terminal ends the run.

No automatic reset but the time-out (1 h): the task's other terminations (falls, body contacts such as the student
task's 10 N limit on the base, hips, thighs and calves) never fire, so the robot keeps going after a stumble, and a
fallen robot stays down until `R`.

### On the Linux workstation (Docker)

The workstation has no Isaac Lab install of its own; the script runs in the Kit image `isaac-lab-base` (Isaac Sim
6.2, about 34 GB, kept under the rootless Docker root `/scratch/$USER/docker_root`). The overlay
`docker/docker-compose.codes.yaml` mounts `~/hyeslee/results` at `/workspace/results`, where `play_keyboard.sh` finds
the fetched checkpoints; inside the container it also launches Python through `isaaclab -p`, since plain `python`
there cannot import Isaac Sim.

```bash
cd ~/hyeslee/codes/IsaacLab-3
python3 docker/container.py build base                                      # once, or after a Dockerfile change
python3 docker/container.py start base --files docker-compose.codes.yaml   # if `docker ps` does not list isaac-lab-base
python3 docker/container.py enter base                                      # shell in /workspace/isaaclab
bash scripts/forge/play_keyboard.sh student rough_field:0.5                 # inside the container
```

`source/`, `scripts/` and `apps/` are bind-mounted, so code changes on the host apply without a rebuild. Stop the
container with `python3 docker/container.py stop base`.

What to expect:

- **Startup takes about 1-2 minutes**, and the Kit window shows "not responding" while the scene and the policy load.
  Choose *Wait*, not *Force quit*; force quitting kills the run (`Killed` in the terminal). The run is ready when the
  terminal prints `Policy playback is running`.
- Click once into the viewport so that it gets the keys.
- End the run with Ctrl+C in the terminal, not by closing the window.
