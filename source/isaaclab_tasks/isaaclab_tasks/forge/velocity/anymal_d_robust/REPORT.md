# ANYmal D robust teacher (Miki et al. 2022)

**Gym IDs:** `IsaacContrib-Velocity-AnymalDRobust-Teacher`; `IsaacContrib-Velocity-AnymalDRobust-Stock`,
`IsaacContrib-Velocity-AnymalDRobust-StockCpg` (section 6)
**Base:** `isaaclab_tasks.core.velocity.config.anymal_d.rough_env_cfg:AnymalDRoughEnvCfg` ·
**Copied from:** `forge/velocity/go2_velocity` (mdp terms, robust teacher cfg), `contrib/keyboard/agents/models.py`
(encoder model pattern) · **Sources:** Miki et al., "Learning robust perceptive locomotion for quadrupedal robots in
the wild", Science Robotics 2022 (arXiv 2201.08117v1, Sec. 4 and S3–S7); Lee et al., "Learning quadrupedal
locomotion over challenging terrain", Science Robotics 2020 (arXiv 2010.11251; terrain generators, particle filter);
RSLGym (github.com/leggedrobotics/rslgym; PPO defaults)

## 1. Summary

The teacher stage of Miki et al. 2022 on ANYmal D, at the paper's own scale: the paper trained ANYmal C, which
shares ANYmal D's size and ANYdrive actuators, so no length or torque scaling is applied (unlike the Go2 and A2
ports). The teacher sees proprioception, noiseless foot-centered height samples and privileged state, acts through a
CPG with residual joint targets, and uses the paper's network, PPO hyperparameters (Table S1) and per-step reward
coefficients (S7). The student stage (belief encoder, noisy heights) is not part of this task.

## 2. Architecture

```mermaid
flowchart LR
    cmd["Command v_des (3)"] --> pro
    sim[(Newton sim, 200 Hz)] --> pro["Proprioception (133)"]
    sim --> scan["Foot height scanners 4 x 52"] --> ge["g_e per foot: 52-80-60-24 (shared)"]
    sim --> priv["Privileged state (50)"] --> gp["g_p: 50-64-32-24"]
    pf["Particle filter (every 10 iterations)"] -->|tile per reset| sim
    sim -->|traversability per step| pf
    pro --> main["Main MLP 256-160-128"]
    ge -->|96| main
    gp -->|24| main
    main --> a["a = (dphi 4, dq 12)"]
    a --> cpg["CPG + IK + residual"] --> net["Simulator PD, Kp 400, Kd 8, 80 N·m"] --> sim
```

| Module | Rate [Hz] | Input → output | Notes |
|---|---|---|---|
| Policy | 50 | $o_t$ (391) $\to a_t$ (16) | sim $\Delta t$ 0.005 s, decimation 4 (paper: 50 Hz) |
| CPG + IK | 50 | $\phi_l, a_t \to q^\ast$ | $f_0$ = 1.25 Hz, swing height 0.2 m |
| Actuator | 200 (in the solver) | $\tau = \mathrm{clip}(400 (q^\ast - q) - 8 \dot q, \pm 80)$ | implicit PD (`ImplicitActuatorCfg`), speed limit 7.5 rad/s |
| Foot scanners | 50 | terrain → 4 x 52 heights | 5 circles, radii 0.08–0.48 m, {6, 8, 10, 12, 16} points |
| Terrain particle filter | per reset; update every 10 iterations | traversability labels → particles → tile of each reset env | 9 terrain types x 10 particles over 448 lattice tiles |

**Networks.**

| Network | Input (dim) | Layers | Output (dim) | Trained by |
|---|---|---|---|---|
| $g_e$ (height encoder) | heights of one foot (52, normalized) | MLP [80, 60], LeakyReLU, shared by the 4 feet | 24 per foot (96) | PPO |
| $g_p$ (privileged encoder) | `privileged` (50, normalized) | MLP [64, 32], LeakyReLU | 24 | PPO |
| Actor main | `proprio` (133, normalized) + 96 + 24 | MLP [256, 160, 128], LeakyReLU | $\mu$ (16), learned $\log\sigma$ | PPO |
| Critic | `proprio` + `height` + `privileged` (391, normalized) | MLP [256, 160, 128], LeakyReLU | $V$ (1) | PPO |

## 3. Method

Weights in Isaac Lab are multiplied by the step $\Delta t$ = 0.02 s. To reproduce the paper's per-step reward,
each weight is $w_i = c_i / \Delta t = 50\,c_i$, where $c_i$ is the S7 coefficient.

### 3.1 Observations (Table S3)

| Group | Term | Definition | Dim |
|---|---|---|---|
| `proprio` | command | $(v_x, v_y, \omega_z)^{des}$ | 3 |
| | orientation | projected gravity | 3 |
| | base velocity | $v_b, \omega_b$ | 6 |
| | joint position | $q - q_0$ | 12 |
| | joint position error history | $q^\ast - q$, 3 steps | 36 |
| | joint velocity history | $\dot q$, current + 2 steps | 36 |
| | joint target history | $q^\ast - q_0$, 2 steps | 24 |
| | CPG phase | $\Delta\phi_l, \cos\phi_l, \sin\phi_l$, $f_0$ | 13 |
| `height` | foot height samples | $z_{terrain} - z_{foot}$ per ray (negative: terrain below the foot), clipped to [-1, 1] | 208 |
| `privileged` | contact states, forces (x0.01), normals | feet | 4 + 12 + 12 |
| | foot friction | per foot | 4 |
| | thigh and shank contact | | 8 |
| | external wrench in base frame | force x0.05, torque x0.05 | 6 |
| | foot air time | | 4 |

The teacher has no observation noise.

### 3.2 Actions (S5)

$q^\ast = \mathrm{IK}\big(p(\phi_l)\big) + 0.25\,a_{\Delta q}$, with $\phi_l \leftarrow \phi_l + 2\pi f_0 \Delta t + 0.079\,a_{\Delta\phi,l}$
(unbounded; the 0.25 rad and 0.079 rad scales per unit action are not stated in the paper).
$p(\phi)$ lifts the foot by 0.2 m with cubic Hermite splines over $\phi \in [0, \pi]$ and holds the nominal stance
position over $(\pi, 2\pi)$. Initial phases trot: (LF, RF, LH, RH) = $(0, \pi, \pi, 0)$.

The sagittal IK carries a per-leg knee sign: ANYmal's front knees bend backward ($q_{KFE} < 0$) and its hind knees
forward ($q_{KFE} > 0$). Thigh (HFE→KFE) 0.337 m and shank (KFE→foot) 0.393 m are the sagittal lengths measured
from the ANYmal D USD with `scripts/forge/anymal_d_robust/check_stance.py`.

With zero actions the CPG's in-place trot holds the base at 0.54 m (nominal 0.55 m) with knee lag below 0.09 rad
on the simulator PD; with the ANYmal C actuator net it sank to 0.34 m (see Deviations).

### 3.3 Rewards (S7)

$r_t = 0.75(r_{lv} + r_{av} + r_{lvo}) + r_b + 0.003 r_{fc} + 0.1 c_k r_{co} + 0.001 c_k r_j + 0.08 r_{jc} + 0.003 c_k r_s
+ 10^{-6} c_k r_\tau + 0.003 c_k r_{slip}$

| Term | $r_i$ | $w_i$ (= 50 $c_i$) |
|---|---|---|
| `track_lin_vel` | 1 if $v_{des}\!\cdot\!v > \lvert v_{des}\rvert$, else $\exp(-(v_{des}\!\cdot\!v - \lvert v_{des}\rvert)^2)$; $\exp(-\lvert v\rvert^2)$ for zero command | 37.5 |
| `track_ang_vel` | same for $\omega_z$ | 37.5 |
| `lin_vel_orthogonal` | $\exp(-3\lvert v_o\rvert^2)$ | 37.5 |
| `body_motion` | $1.25 v_z^2 + 0.4\lvert\omega_x\rvert + 0.4\lvert\omega_y\rvert$ | -50 |
| `foot_clearance` | number of swing feet ($\phi_l \in [0, \pi)$) whose max height sample is below -0.2 m | -0.15 |
| `leg_collision` [$c_k$] | 1 if any thigh or shank is in contact | -5 |
| `joint_vel_l2` [$c_k$] | $\sum 0.01\dot q^2$ | -0.05 x 0.01 |
| `joint_acc_l2` [$c_k$] | $\sum \ddot q^2$, $\ddot q = (\dot q_t - \dot q_{t-1}) / 0.02$ s | -9.4e-6 (see Deviations) |
| `knee_front`, `knee_hind` | $\sum (q - q_{th})^2$ past $q_{th}$: front KFE $> -0.2$, hind KFE $< 0.2$ rad | -4 |
| `target_smoothness` [$c_k$] | first + second differences of $q^\ast$ | -0.15 |
| `dof_torques_l2` [$c_k$] | $\sum \tau^2$ | -5e-5 |
| `foot_slip` [$c_k$] | $\sum_{contact} \lvert v_{foot}\rvert^2$ | -0.15 |
| `cpg_phase_advance` (A2 lattice task, not in the paper) | $\mathrm{mean}_l \max(0, a_{\Delta\phi,l})$ | -2.5 (A2's -0.1 relative to its tracking weight) |
| `joint_pos_limits` (A2 lattice task, not in the paper) | $\sum_i$ distance past the soft joint limits (0.95 of the URDF range) | -250 (A2's -10 relative to its tracking weight) |

All stock ANYmal velocity rewards are removed.

### 3.4 Events and randomization

| Term | Mode | Distribution / trigger |
|---|---|---|
| `foot_friction` | reset | per foot $\mu \sim \mathcal N(0.7, 0.2)$ clipped at 0.1 (Lee et al. 2020); with probability 0.1 $\mu \sim U(0.05, 0.2)$ |
| `add_base_mass` | startup | stock: x log-uniform [1/1.25, 1.25] |
| `add_leg_mass` | startup | x U(0.8, 1.2) on hips, thighs and shanks |
| `reset_base` | reset | stock pose and velocity, plus roll and pitch U(-0.3, 0.3) rad |
| `reset_robot_joints` | reset | $q_0$ + U(-0.25, 0.25) rad, $\dot q$ ~ U(-1, 1) rad/s |
| `base_external_force_torque` | interval 2–6 s | force U(-100, 100) N, torque U(-15, 15) N·m per axis, x $c_k$ |
| `terrain_traversability` | every step | traversability label for the particle filter (3.5) |

The stock `base_com`, `push_robot` and `physics_material` events are removed (not in Sec. 4). Commands
$(v_x, v_y, \omega_z)$ are sampled directly in U(-1, 1) each (no heading controller), resampled every 10 s.

### 3.5 Terminations and curriculum

- Terminations (Sec. 4): base contact and tilt above 1.0 rad. The torque-limit termination is left out (see
  Deviations); the PD torque is clipped at 80 N·m.
- Reward and disturbance curriculum: $c_{k+1} = c_k^{0.98}$, $c_0$ = 0.3, applied to the [$c_k$] terms above and to
  the external wrench ranges.
- Terrain curriculum: particle filter of Lee et al. 2020. Per terrain type $T$, 10 particles $c^k_T$ hold indices
  into the type's parameter lattice. Each reset sends the robot to the tile of a random particle of a random type
  (types equally likely), at the tile center. Each step is labeled

  $\nu_t = \mathbb 1\big[v_b \cdot \hat v_{des} > 0.2\ \text{m/s}\big]$, counted only if $|v_{des}| \ge 0.3$ m/s and
  the base is on its tile; a termination adds a step with $\nu = 0$.

  An episode's traversability is $Tr = \bar\nu$ (measured when at least 50 steps count). Every 10 iterations, per
  type: measurement $P_k$ = share of particle $k$'s episodes with $Tr \in [0.5, 0.9]$; resample the particles with
  probability $\propto P_k$; append them to a replay memory; replace each with a replay sample with probability
  0.05; move each parameter to a neighboring lattice value with probability 0.8. Initial particles: the easiest
  lattice point, moved once. Warm start (from the A2 lattice task, not in the papers): for the first 400 iterations
  (A2's 1000 iterations in samples) every reset goes to the easiest tile of a random type and the filter neither
  measures nor moves.
- Terrain types (S4), one 8 m tile per lattice point (448 tiles; values listed easy to hard):

| Type | Generator | Lattice |
|---|---|---|
| `rough` | $h = A\,\mathrm{Perlin}(f) + U(-r, r)$ on a 0.2 m grid (Lee et al. 2020 "Hills") | $r$ {0, 0.025, 0.05} m, $f$ {0.2, …, 1.0} 1/m, $A$ {0.2, 0.5, 0.9, 1.4, 2.0, 3.0} m |
| `rough_discrete` | Perlin rounded to multiples of a step | $A$ {0.3, 0.6, 1.0} m, $f$ 0.5 1/m, step {0.02, …, 0.2} m |
| `large_steps` | Perlin > 0 raised by $h$ (two levels) | $f$ {0.2, 0.4} 1/m, $h$ {0, 0.05, …, 0.4} m |
| `boxes` | boxes, sides U(0.4, 1.5) m, height U(0.5, 1) $h$, random position and yaw | count {10, 20, 40}, $h$ {0.05, …, 0.25} m |
| `grid_steps` | square cells of side $d$, height U(0, $h$) | $d$ {0.7, …, 0.2} m, $h$ {0.05, …, 0.4} m |
| `stairs`, `open_stairs`, `ledged_stairs`, `random_stairs` | square pyramid of steps from boxes around a 2 m platform; open: 5 cm treads without risers; ledged: 4 cm nosing; random: height and depth x $\epsilon \sim \mathcal N(1, 0.2)$ per step | $h$ {0.01, 0.04, …, 0.22} m, $d$ {1.0, 0.75, 0.5, 0.25} m, platform at the bottom or the top |

Height-field types fall to z = 0 over 1.5 m at the tile edges. Each tile has 32 spawn points on its surface,
uniform within ±2.5 m of the center (stairs: ±0.6 m, on the platform); a reset picks one at random (Lee et al.
2020: the robot starts at a random position).

Videos (`--video`): the recorder's visualizer draws only env 0, and the `video_camera` event keeps the camera
2.5 m behind-right and 1.5 m above that robot.

### 3.6 Algorithm

PPO (rsl_rl), Table S1 values:

| Parameter | Value | Paper |
|---|---|---|
| envs x steps per iteration | 4096 x 61 = 249,856 | 1000 x 250 = 250,000 |
| minibatches | 30 (8,329 samples each) | batch size 8,300 |
| epochs | 2 | 2 |
| learning rate | 5e-4, x 0.9999 per iteration (`agents/ppo.py`) | same |
| $\gamma$, $\lambda$ | 0.996, 0.95 | same |
| clip, entropy | 0.2, 0.005 | same |
| observation normalization | running mean/std, every group | same |
| action noise | learned $\log\sigma$, $\sigma_0$ = 1 | not stated (RSLGym: learned $\log\sigma$) |
| max grad norm, value loss coef | 0.5, 0.5 | not stated (RSLGym defaults) |
| iterations | 4000 (about 1e9 samples) | not stated |

## 4. Deviations

- **Simulator:** Newton instead of RaiSim.
- **Actuator: simulator PD instead of the actuator net.** The paper uses an actuator net of ANYmal C's drives
  (its sim-to-real model). The only public one (ANYmal C's ANYdrive 3 LSTM net, also used by Isaac Lab's ANYmal D)
  behaves in Newton like a PD of Kp ~80: in the CPG's in-place trot with zero actions the knees lag up to 0.47 rad
  and the base sinks from 0.46 to 0.34 m, so most of the 0.2 m swing is lost; legged_gym's ANYmal PD (Kp 80, Kd 2)
  sinks the same way, and ANYmal C (same net) as well. Training videos of `anymal_d_teacher_s3` showed no
  visible gait. Steady state with zero actions, 256 robots, 5 s (`check_stance.py --pd`, 2026-11-22):

  | Kp / Kd | base height | max knee lag | mean knee torque |
  |---|---|---|---|
  | actuator net | 0.34 m | 0.47 rad | – |
  | 150 / 4 | 0.44 m | 0.27 rad | 36 N·m |
  | 250 / 6 | 0.51 m | 0.15 rad | 26 N·m |
  | 400 / 8 (used) | 0.54 m | 0.09 rad | 21 N·m |

  An iteration takes about 5.2 s at Kp 400 (2.8 s at 150).
- **No torque-limit termination:** with the PD, the demanded torque $400 (q^\ast - q) - 8\dot q$ passes 80 N·m at
  a 0.2 rad error (2085 terminations of 256 robots in 5 s with zero actions at Kp 150), while the applied torque is
  clipped at 80 N·m and never exceeds it. The clip enforces the limit; $r_\tau$ still penalizes torque. With the
  actuator net the termination was usable but strict (58 of 256 robots ended on it within 5 s with zero actions).
- **Terrain:** one tile per lattice point instead of a new terrain per episode (Lee et al. 2020); tiles are 8 m, so
  robots can walk onto a neighboring tile, where their steps no longer count for traversability. Ranges not stated
  in the papers: rough-discrete amplitude, frequency and step; large-step frequency; box sides, heights and count;
  open-stair tread thickness (5 cm: thin mesh slabs let feet push through in Newton); ledge nosing (4 cm); the
  clip of the random-stair factor ([0.4, 1.6]). Grid-step heights are U(0, $h$) as in Lee et al. 2020; reading
  $h$ as a mean would allow 0.8 m between neighbors. Stairs are square pyramids (every command direction meets
  steps); the paper's figures show straight flights. "Step stairs" (listed in S4, not described) are left out.
  Terrain types are sampled with equal probability (not stated).
- **Joint acceleration:** not the paper's 0.001 on $\ddot q^2$. With zero actions the CPG's own trot gives −80 per
  step at that weight ($c_k$ = 1) against +2 for tracking (`check_stance.py`, 2026-11-21), so the best policy would
  stop moving. The weight keeps Isaac Lab's stock ratio to the tracking reward: $-2.5\times10^{-7} \times 0.75$ per
  step. $\ddot q$ is the change of $\dot q$ over one 50 Hz policy step.
- **Critic and weight sharing:** the paper states neither the critic nor whether $g_e$ is shared across feet.
  The critic is a plain MLP of the main network's shape on all observations; $g_e$ is shared.
- **Values not stated in the paper:** action scales, initial $\sigma$, value-loss coefficient and gradient clipping
  (RSLGym defaults), friction (Lee et al. 2020's N(0.7, 0.2)) and its low range and probability, leg-mass range,
  external wrench (about 0.2 x ANYmal D's weight; lever 0.15 m), knee thresholds $q_{th}$, tilt limit, $c_0$,
  command ranges, episode length (20 s), iteration count.
- **IK geometry:** the IK assumes each link points straight down at zero joint angle. In the USD the thigh body's
  origin sees the shank origin at (x, z) = (-0.18, -0.285) m, so the body origins may not sit on the joint axes.
  The stance is exact either way (the IK inverts its own model); the nominal swing lift is approximate.
- **Privileged scales:** contact force x0.01 and wrench x0.05 are the Go2 study's; normalization rescales them.
- **Samples per iteration:** 4096 envs x 61 steps instead of 1000 x 250 (same 250k samples; 1000 envs would make
  each iteration about 4x slower on GPU).
- **Play mode:** the curriculum factor is removed in play mode, since play mode removes the wrench event it scales;
  the full lattice terrain is kept, since the particle filter needs every tile.

## 5. Paper audit (2026-11-21)

Line-by-line comparison of this task with Miki et al. 2022 (main text Sec. 4, supplementary S3–S7) and the two
sources it builds on: Lee et al. 2020 (arXiv 2010.11251; CPG, terrain generators and particle-filter curriculum,
cited as [4]) and RSLGym (github.com/leggedrobotics/rslgym, the PPO implementation cited in S3 as [70]). Written
after the second run (`anymal_d_teacher_s1`) diverged with Table S1 PPO values in place: since the stated values
already match, the cause must be among the rows below where the paper is silent or this task deviates.

Status: **match**; **fix** (this task deviated from a stated value and now follows the paper, implemented
2026-11-21); **choose** (not stated, value picked here with the reason); **keep** (deviation kept, with the reason).

### 5.1 Training algorithm

| Item | Paper / source | Current | Plan |
|---|---|---|---|
| Algorithm | PPO, RSLGym (S3) | rsl_rl 5.5.1 PPO | keep: same update rule (clipped surrogate, clipped value loss, Adam, advantages normalized over the batch, entropy summed over action dims) |
| Samples per iteration | 1000 envs x 250 steps (S3) | 4096 x 61 | keep: same 250k samples; 1000 envs would make each iteration about 4x slower on GPU. Rollout length 1.2 s instead of 5 s |
| Learning rate | 5e-4, exponential decay 0.9999 per iteration (Table S1; RSLGym `ExponentialLR`) | 5e-4 fixed | **fix**: exponential decay |
| Epochs, batch | 2, 8300 (Table S1) | 2, 30 minibatches of 8329 | match |
| γ, λ, clip, entropy | 0.996, 0.95, 0.2, 0.005 | same | match |
| Value loss coefficient | not stated; RSLGym default 0.5 | 1.0 | **choose** 0.5 (RSLGym default) |
| Max gradient norm | not stated; RSLGym default 0.5 | 1.0 | **choose** 0.5 (RSLGym default) |
| Action noise | $\mathcal N(\pi(o), \sigma I)$, learned σ (Sec. 4). RSLGym learns log σ; its ANYmal example starts at σ = 1 and floors σ at 0.2 after each update | learned σ, start 1.0, no bounds | **choose**: log-σ parameterization, start 1.0 (RSLGym). Initial value and bounds are not stated |
| Observation normalization | all observations, running mean and std (S3) | actor: proprioception only; height and privileged enter raw (privileged up to 5–10) | **fix**: normalize all groups |
| Critic | not stated | MLP 256-160-128 on all observations | keep |

### 5.2 Networks (S6)

| Item | Paper | Current | Plan |
|---|---|---|---|
| $g_e$ | per foot 52 → 80-60 → 24, "fed into the encoder separately for each foot" | same, weights shared by the 4 feet | match (sharing not stated) |
| $g_p$ | 50 → 64-32 → 24 | same | match |
| Main MLP | 256-160-128, LeakyReLU | same | match |

### 5.3 Action (S5)

| Item | Paper | Current | Plan |
|---|---|---|---|
| Action | $(\Delta\phi_l, \Delta q_i)$, $q^{target} = IK(p(\phi_l + \Delta\phi_l + \Delta\phi_0)) + \Delta q$ | same, phase integrated each step as in Lee 2020 | match |
| Bound on $\Delta\phi$ | none stated | clamped to [-1, 1], then x 0.079 rad | **fix**: no clamp. The clamp makes noise beyond ±1 invisible to the environment, so only the entropy bonus acts on it; the phase std grew fastest in `s1` (1.0 → 8.8) |
| Scale of $\Delta\phi$ | not stated | 0.079 rad per unit (leg frequency 0.5–1.5 $f_0$ at ±1) | choose: keep |
| Scale of $\Delta q$ | not stated (RSLGym ANYmal example: 0.4 rad per unit) | 0.25 rad per unit | choose: keep |
| Foot trajectory, $f_0$ | cubic Hermite swing up $[0, \pi/2]$, down $(\pi/2, \pi]$, 0.2 m; stance $(\pi, 2\pi]$; $f_0$ = 1.25 Hz (Lee) | same | match |
| Standing state machine | Lee 2020 stops the CPG after 0.5 s of zero command; Miki does not mention it | none | keep (not in Miki) |

### 5.4 Observations (Table S3)

| Item | Paper | Current | Plan |
|---|---|---|---|
| Proprioception (133) | command 3, orientation 3, body velocity 6, joint position 12, joint velocity 12, joint position history 3 steps 36, joint velocity history 2 steps 24, joint target history 24, CPG phase 13 | same sizes; the position history holds the joint position error $q^\ast - q$ (Lee 2020's input, which feeds the actuator model) | match in size; "joint position history" read as position error, as in Lee 2020 |
| Height samples (208) | 4 feet x {6, 8, 10, 12, 16} points at radii {0.08, …, 0.48} m, relative to the foot height | same, clipped to [-1, 1] | match |
| Privileged (50) | contact states, forces, normals, friction, thigh and shank contact, external wrench, air time | same, raw scales | match; normalized after the 5.1 fix |

### 5.5 Reward (S7)

| Term | Paper | Current | Plan |
|---|---|---|---|
| $r_{lv}, r_{av}, r_{lvo}, r_b, r_{jc}, r_s, r_\tau, r_{slip}$ | S7 definitions and coefficients | same | match |
| $r_{fc}$ foot clearance | only legs in swing, $\phi_l \in [0, \pi)$: −1 per swing foot whose highest sample is more than 0.2 m below it | all four feet | **fix**: swing legs only |
| $r_{co}$ collision | $-c_k$ if a shank or knee is in collision (one penalty) | number of thigh and shank bodies in contact | **fix**: one penalty if any |
| $r_j$ acceleration part | $0.001\,c_k \sum \ddot q^2$ | −9.4e-6 per step on Isaac Lab's solver acceleration (sim rate) | **fix**: $\ddot q$ by finite difference at the 50 Hz policy step. The paper coefficient was checked on the nominal trot first and failed the check (−80 per step against +2 for tracking), so the Isaac Lab ratio stays (see Deviations) |
| Curriculum on $r_b$ | main text lists "orientation" among the curriculum terms; S7 does not scale $r_b$ by $c_k$ | not scaled | keep (S7 is the detailed definition) |

### 5.6 Domain randomization, commands, terminations (Sec. 4)

| Item | Paper | Current | Plan |
|---|---|---|---|
| Body and leg mass | randomized, range not stated | base x [0.8, 1.25] log-uniform, legs x U(0.8, 1.2) | choose: keep |
| Base center-of-mass shift | not in the paper | stock Isaac Lab event on | **fix**: remove |
| Velocity push (`push_robot`) | not in the paper (disturbance is the external wrench) | stock event every 10–15 s | **fix**: remove |
| Material randomization on all bodies | not in the paper | stock startup event on | **fix**: remove (foot friction has its own event) |
| Foot friction | "occasionally set to a low value"; Lee 2020 samples terrain friction from N(0.7, 0.2), clipped at 0.1 | U(0.4, 1.0), with probability 0.1 U(0.05, 0.2) | choose: N(0.7, 0.2) clipped at 0.1 (Lee), with probability 0.1 U(0.05, 0.2) |
| External wrench | applied to the body, magnitude not stated, scaled by $c_k$ | ±100 N, ±15 N·m per axis, every 2–6 s, x $c_k$ | choose: keep |
| Initial state | joint position, velocity, body orientation, velocity randomized, ranges not stated | roll and pitch ±0.3, joints ±0.25 rad and ±1 rad/s, stock base velocity | choose: keep |
| Command | $v_{des} = (v_x, v_y, \omega)$ in the body frame, random | stock heading command: $\omega$ comes from a heading error controller | **fix**: sample $\omega$ directly (no heading control); ranges ±1 kept (not stated) |
| Terminations | body collision, large tilt, joint torque above the actuator limit | base contact, tilt > 1.0 rad | **fix**: restore the torque-limit termination. `s0` lost to it at the same time as its action std grew; with the fixes above, stop the run if it ends more than half of the episodes at iteration 300 |

### 5.7 Terrain (S4, Lee 2020 S5)

The paper's terrains come from continuous generators (Perlin noise and box primitives), not from square cells. Only
grid steps are square blocks in the paper.

| Terrain | Paper | Current | Plan |
|---|---|---|---|
| Rough | Perlin noise; Lee 2020: $hm = Perlin(f, A) + U(-r, r)$ on a 0.2 m grid, roughness $r$ ∈ [0, 0.05] m, frequency $f$ ∈ [0.2, 1.0], amplitude $A$ ∈ [0.2, 3.0] m | uniform noise ±0.03–0.225 m on 0.5 m cells, smoothed | **fix**: Lee's Perlin generator and ranges |
| Rough discrete | rough terrain quantized, any number of levels | independent random height per 0.1 m cell | **fix**: quantized Perlin; step height of the quantization in [0.02, 0.2] m (not stated) |
| Large steps | rough terrain quantized to two levels, $h$ ∈ [0, 0.4] m | square pit or square box around a platform | **fix**: Perlin thresholded into two levels $h$ apart |
| Boxes | boxes up to 0.25 m high at random positions and random yaw | axis-aligned boxes and holes, 0.045–0.25 m | **fix**: raised boxes with random yaw; height ∈ [0.05, 0.25] m, sides 0.4–1.5 m (not stated) |
| Grid steps | mean step height $h$ ∈ [0.05, 0.4] m, cell width $d$ ∈ [0.2, 0.7] m (Lee 2020: each cell height ~ U(0, h)) | one cell width 0.45 m, heights 0.05–0.4 m | **fix**: both parameters; cell heights ~ U(0, h) as in Lee 2020. Reading $h$ as a mean would give U(0, 2h), up to 0.8 m between neighboring cells, which ANYmal cannot climb |
| Stairs | four kinds built from boxes: standard, open (no risers), ledged (tread overhangs the riser), random (each step's height and depth x ε, ε ~ N(1, 0.2)); height $h$ ∈ [0.01, 0.22] m, depth $d$ ∈ [0.25, 1.0] m. Lee 2020: the robot starts on a flat segment in the middle | standard pyramid stairs only, depth fixed at 0.4 m | **fix**: all four kinds and both parameters, as pyramid stairs up and down around a middle platform. Open-stair treads at least 5 cm thick, since thin mesh slabs let feet push through in Newton |
| "Step stairs" | listed in S4, not described | – | leave out (no definition) |
| Curriculum | particle filter (Lee 2020): per terrain type 10 particles over a bounded, discretized parameter space; a particle's measurement is the share of its episodes whose traversability (share of steps with velocity along the command above 0.2 m/s, 0 after a termination) lies in [0.5, 0.9]; every 10 iterations: resample by that weight, replay memory (p = 0.05), random walk to an adjacent parameter value (p = 0.8). Start uniform or near flat | Isaac Lab terrain levels (10 difficulty rows, promote and demote by distance walked) | **fix**: particle filter. Pre-generated tiles, one per point of each type's parameter grid; an env reset sends the robot to the tile of a particle of its terrain type. Steps with a command speed below 0.3 m/s do not count towards traversability (the 0.2 m/s test needs a command above it) |
| Regeneration | Lee 2020 regenerates the terrain every episode with a new seed | tiles fixed at startup | keep: random start position and yaw on a fixed tile instead |

## 6. Stock variants

`stock_env_cfg.py`: Isaac Lab's stock `Isaac-Velocity-Rough-AnymalD` on this task's terrain and terrain curriculum.
Asked by the user on 2026-11-22, after the CPG teacher's actuator trials (net sag, then a simulator PD without a
speed limit that ended `anymal_d_teacher_s4` on NaN): use the framework's own actuator model and settings, and train
the way Isaac Lab's demos walk (gait from the rewards, Rudin et al. 2022), keeping the Miki-style CPG variant on file.

| Part | `...-Stock` (trained) | `...-StockCpg` (recorded, not trained) |
|---|---|---|
| Robot, actuator | stock `ANYMAL_D_CFG`: ANYdrive LSTM net clipped by the DC-motor torque–speed curve (120 N·m, 80 N·m, 7.5 rad/s) | same |
| Action | stock joint position offsets x 0.5 | the CPG of 3.2 (`cpg_action()`) |
| Observations, network | stock (`policy` group with a base-centered height scan; MLP 512-256-128, ELU, no normalization) | stock plus the CPG phase (13) |
| Events, commands, terminations | stock, plus the traversability labels and the video camera | same |
| PPO | stock (24 steps, 5 epochs, 4 minibatches, adaptive learning rate 1e-3, γ 0.99); 10000 iterations | same |
| Rewards | stock (tracking, `feet_air_time`, ...) | the S7 terms of 3.3, weight = coefficient / 0.75 (stock tracking 1.0 = the paper's 0.75); joint acceleration −2.5e-7 (stock); the A2 lattice task's `cpg_phase_advance` −0.1 / 1.5 and `joint_pos_limits` −10 / 1.5 |
| Terrain | the lattice tiles of 3.5 with spawn points | same, plus foot height scanners for the clearance reward |
| Curriculum | the particle filter of 3.5 (24 steps per iteration; warm start 1000 iterations as in the A2 lattice task) | same, plus $c_k$ on the [$c_k$] penalties (no wrench to scale) |

Smoke runs (20 iterations, 4096 envs, 2026-11-22): `...-Stock` 1.5 s/iteration, `...-StockCpg` 2.0 s/iteration.

`...-StockSmooth` (asked by the user on 2026-11-22: the trained stock policy's legs tremble): `...-Stock` plus the
second-order half of r_s, `action_second_difference_l2` $= \sum (a_t - 2a_{t-1} + a_{t-2})^2$ at weight −0.01, and no
terrain warm start. r_s weighs the first and second differences of the joint targets equally; the stock reward
already has the first one (`action_rate_l2`, −0.01 on actions, i.e. −0.04 on joint targets, ten times the paper's
−0.003 / 0.75), so the second one gets the same weight. Meant to be fine-tuned from a `...-Stock` checkpoint
(`--checkpoint`, 2000 more iterations); results in `results/reports/anymal_d_robust/20261122_smooth/`.

## 7. Changelog

- 2026-11-21: task created.
- 2026-11-21: torque-limit termination removed. It ended 83% of episodes by iteration 300 of the first run and
  collapsed the terrain curriculum.
- 2026-11-21: paper audit (section 5) applied. Particle-filter curriculum over lattice tiles of the S4 terrain
  types (Perlin rough, rough discrete, large steps, yawed boxes, grid steps, four kinds of stairs); unbounded phase
  offsets; every observation group normalized; learned log sigma; learning-rate decay 0.9999; RSLGym's value-loss
  and gradient-clip defaults; swing-only foot clearance; one collision penalty per step; joint acceleration at the
  policy rate; Lee et al. 2020 friction; base center-of-mass, push and material events removed; direct yaw-rate
  commands; torque-limit termination restored. Reason: the second run diverged with Table S1's values in place,
  so the task was brought in line with every statement of the paper and its sources.
- 2026-11-21: random spawn points per tile and training videos that follow env 0. Reason: about 45 robots share
  each particle's tile and all started within 1 m of its center; Lee et al. 2020 start the robot at a random
  position.
- 2026-11-22: simulator PD (Kp 400, Kd 8, 80 N·m) instead of the actuator net; torque-limit termination removed.
  Reason: the net lets the CPG trot sag to 0.34 m with up to 0.47 rad knee lag and the videos showed no gait; with
  the PD the demanded torque makes the termination fire constantly while the applied torque is clipped.
- 2026-11-22: the A2 lattice task's additions (`forge/velocity/a2_velocity/lattice_env_cfg.py`): `cpg_phase_advance`
  and `joint_pos_limits` penalties, weights scaled by the ratio of the tracking weights (37.5 / 1.5), and a warm
  start of the terrain curriculum (400 iterations, A2's sample count). Reason: asked by the user, to train ANYmal D
  with the A2 policy's changes.
- 2026-11-22: stock variants (section 6). `...-Stock`: stock task with this task's terrain and particle filter only;
  `...-StockCpg` (on file): plus the CPG, the S7 reward and $c_k$. The CPG action moved into `cpg_action()`. Reason:
  the user asked to keep the framework's actuator model and settings and to train the way Isaac Lab's demos walk
  (the S7 reward relies on the CPG for the gait, so without a CPG it lacks a stepping incentive).
- 2026-11-22: `...-StockSmooth` (section 6) with `action_second_difference_l2`; `terrain_eval.py` measures jitter.
  Reason: the user saw the trained stock policy's legs tremble and asked for a regularization from the paper.
- 2026-11-26: `...-StockFootScan` with `foot_disk_height_scan`. The policy's (and critic's) height scan is cut to the
  base-grid points within 0.15 m of each foot's nearest grid point: 3 × 3 per foot, 36 values instead of 187. No
  rays are cast at the feet. Reason: the user chose Lee et al. 2020 as the base for distillation into a blind
  student, with Lee's terrain input of points within a radius of each foot.
- 2026-12-01: `...-StockFootRay-Fast-Blind` (`AnymalDRobustStockFootRayFastBlindEnvCfg`, runner
  `AnymalDBlindPPORunnerCfg`, experiment `anymal_d_blind`). The actor sees `policy` without the 36 foot rays plus
  `privileged` (94 values); the critic also gets the rays as a noiseless `terrain` group (130 values). Log-std
  clamped to [0.05, 1.5]. Reason: Weekly #8, no perceptive teacher for a blind student; the user asked for a blind
  default locomotion policy first. Report: `results/reports/blind_locomotion/20261201_blind_baseline`.
- 2026-12-01: `...-StockFootRay-Fast-Blind-Pose` (`AnymalDRobustStockFootRayFastBlindPoseEnvCfg`): the blind task
  plus `joint_deviation_l1` on all 12 joints, weight −0.05. Reason: the perceptive fast run gathers its feet fore-aft,
  narrows the hind feet and folds the LF knee backwards; the stock rewards have no posture term. First result
  (iteration 3100): an even trot at 2.56 Hz on all feet, hind width held. Same report.
- 2026-12-02: `...-StockFootRay-Fast-Blind-Pose-Still` (`AnymalDRobustStockFootRayFastBlindPoseStillEnvCfg`): the pose
  task plus 5 % standing robots and `stand_still_joint_deviation_l1` (Isaac Lab core), weight −0.5. Reason: the
  final pose run (iteration 9999) is the most natural blind gait but steps up to 5 times/s at a zero command; the
  ANYmal D tasks never sampled a zero command. Same report.
