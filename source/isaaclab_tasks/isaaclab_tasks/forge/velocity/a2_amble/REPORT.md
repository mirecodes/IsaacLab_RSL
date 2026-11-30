# A2 amble

**Gym ID:** `IsaacContrib-Velocity-A2Amble`
**Base:** `velocity/a2_velocity` `A2RobustTeacherEnvCfg` (env), `A2RobustTeacherPPORunnerCfg` (runner) ·
**Copied from:** the CPG action of `velocity/a2_velocity/mdp/actions.py` · **Sources:** the user's request of
2026-11-22; Miki et al. 2022 for the base; Hildebrand 1965 and Humphreys & Zhou 2024 for the amble pattern.

## 1. Summary

The A2 robust teacher with its CPG (central pattern generator: one phase clock per leg that drives a nominal foot
trajectory) locked to a lateral-sequence amble. The feet lift one at a time in the order left hind, left fore, right
hind, right fore, a quarter cycle apart. The teacher lets the policy shift each leg's phase on its own, which lets the
gait drift (to a trot, for instance). Here the policy shifts all four phases by the same amount, so the legs keep the
amble's spacing for good. Everything else (terrain, observations, rewards, randomization, commands) is the teacher's,
so the result compares directly with the trot teacher.

## 2. Architecture

```mermaid
flowchart LR
    cmd[Velocity command] --> obs[Teacher observation 391]
    sim[(Newton, 200 Hz)] --> sens[Joint state, IMU, contacts, foot height scans] --> obs
    obs --> pi[Actor MLP]
    pi --> dphi[Shared phase offset 1]
    pi --> res[Residuals 12]
    dphi --> clock[Amble clock: 4 phases, fixed spacing]
    clock --> ik[Foot trajectory IK]
    ik --> sum((+))
    res --> sum --> dc[DC motor] --> sim
```

| Module | Rate [Hz] | Input → output | Notes |
|---|---|---|---|
| Policy | 50 | $o_t$ (391) $\to a_t$ (13) | teacher input; `cpg_phase` holds the shared offset 4 times |
| Amble clock + IK | 50 | $a_t[0]$ → phases (4) → nominal targets (12) | $q^{\ast} = \mathrm{IK}(p_l(\phi_l)) + 0.25\,a_{1:13}$ |
| Actuator | 200 | $q^{\ast}, q, \dot q \to \tau$ | teacher's DC motor |

**Networks.**

| Network | Input (dim) | Layers | Output (dim) | Trained by |
|---|---|---|---|---|
| Actor | `policy` (391) | MLP [512, 256, 128], ELU | $\mu, \sigma$ (13) | PPO, from scratch |
| Critic | `policy` (391) | MLP [512, 256, 128], ELU | $V$ (1) | PPO, from scratch |

## 3. Method

Only what differs from the robust teacher.

### 3.1 Amble pattern

Hildebrand (1965) describes a symmetric gait by its duty factor $\beta$ (the share of the cycle a foot is on the
ground) and its limb phase (the share of the cycle by which the fore foot follows the hind foot on the same side).
At limb phase 0.25 the four footfalls are evenly spaced. This is the singlefoot or amble, between the lateral-pair
pace (0) and the diagonal-pair walk/trot side (0.5). Elephants keep this lateral sequence and move toward 0.25 as they
speed up (Hutchinson et al. 2006). Humphreys & Zhou (2024) train an RL amble with offsets 0, 0.5, 0.25, 0.75.

The leg phases after reset, for (FL, FR, RL, RR), are

$$\phi^0 = \left(\tfrac{3\pi}{2},\ \tfrac{\pi}{2},\ 0,\ \pi\right).$$

Phase 0 is lift-off, so the feet lift at $t/T$ = 0 (RL), 0.25 (FL), 0.5 (RR), 0.75 (FR). The teacher's trot is
$(0, \pi, \pi, 0)$. A leg swings while $\phi \le \pi$, so $\beta$ = 0.5. Two feet carry the robot most of the time,
and the supporting pair alternates between a lateral pair and a diagonal pair.

### 3.2 Action (`mdp/amble.py`)

$a_t = [\delta, \Delta q] \in \mathbb{R}^{1+12}$, and

$$\phi_l \leftarrow \phi_l + 2\pi f_0 \Delta t + s\,\mathrm{clip}(\delta, -1, 1), \qquad
q^{\ast} = \mathrm{IK}(p_l(\phi_l)) + 0.25\,\Delta q,$$

with $f_0 = 1.25/\sqrt{s_{A2}}$ = 1.34 Hz and $s = \pi f_0 \Delta t$. The same $\delta$ moves all four legs, so
$\phi_l - \phi_m = \phi^0_l - \phi^0_m$ always holds, and the common frequency stays in $[0.5, 1.5]\,f_0$. The teacher
has a separate $\delta_l$ per leg (16 actions). The `cpg_phase` observation keeps its 13 values: $\delta$ appears 4
times, then $\cos\phi$, $\sin\phi$ and $f_0$.

### 3.3 Duty factor

A leg swings while $\phi < 2\pi(1-\beta)$; the Hermite lift spans that window. $\beta$ = 0.5 (default) reproduces the
teacher's profile.

### 3.4 Crawl (`-Crawl`)

`IsaacContrib-Velocity-A2Amble-Crawl` (`A2AmbleCrawlEnvCfg`) keeps the amble's lift-off order and spacing and sets
$\beta$ = 0.75: one leg in the air at a time, three feet always down.

**Footfall order.** `scripts/forge/amble/crawl_margin.py` computes the static stability margin $S$ (signed distance
from the center of mass to the nearest edge of the support polygon; McGhee & Frank 1968) over a cycle for all six
orders, with A2's feet at $(\pm 0.259, \pm 0.203)$ m, stance feet moving back by a stroke $L$ around their hips, and
lift-offs a quarter cycle apart:

| Lift-off order | $\min S$, $L$ = 0.1 | 0.2 | 0.3 m |
|---|---|---|---|
| **RL → FL → RR → FR** (lateral sequence) | **0.000** | **0.000** | **0.000** |
| RL → FL → FR → RR | −0.011 | −0.024 | −0.039 |
| RL → RR → FR → FL | −0.011 | −0.024 | −0.039 |
| RL → FR → RR → FL (diagonal sequence) | −0.020 | −0.038 | −0.055 |
| RL → FR → FL → RR | −0.021 | −0.044 | −0.069 |
| RL → RR → FL → FR | −0.021 | −0.044 | −0.069 |

Only the lateral sequence keeps the center of mass on or inside the support triangle. Scanning the lift-off delay
$\psi$ of the fore foot after the same-side hind foot gives the best $\psi = 1-\beta$: 0.25 at $\beta$ = 0.75
($\min S$ = 0) and 0.20 at $\beta$ = 0.8 ($\min S$ = +0.009 m at $L$ = 0.2 m). This is the regular crawl of McGhee &
Frank (1968), as secondary sources describe it. At $\beta$ = 0.75 the margin is zero at the hand-over instants, so the
policy has to shift the body with its residuals.

**Timing and command.** $f = 0.5 f_0$ = 0.67 Hz keeps the teacher's swing time ($(1-\beta)/f$ = 0.37 s); the phase
action still spans $[0.5, 1.5]\,f$. Commands: $v_x \in$ ±0.3, $v_y \in$ ±0.15 m/s, $\omega_z \in$ ±0.6 rad/s; at
0.3 m/s the stance stroke is $v\beta/f$ = 0.34 m. Tracking std: $\sqrt{s_{A2}}$ × 0.3 (linear) and × 0.6 (yaw).

### 3.5 Walk These Ways gait rewards (`-WTW`, `-CrawlWTW`, `mdp/gait_rewards.py`)

Measured stance half-widths of 0.03–0.17 m (nominal 0.203 m) in the amble, the crawl and the trot teacher led to
adding the gait rewards of Walk These Ways (Margolis & Agrawal 2022, `corl_rewards.py`, scales from
`scripts/train.py`), driven by this task's clock. The phase is warped as in their `_step_contact_targets`: stance onto
$p \in [0, 0.5)$, swing onto $[0.5, 1)$. The desired contact is
$d = \Phi(p)(1-\Phi(p-0.5)) + \Phi(p-1)(1-\Phi(p-1.5))$ with $\Phi$ the CDF of $\mathcal{N}(0, \kappa)$, $\kappa$ = 0.07.

| Term | Definition | Weight [1/s] |
|---|---|---|
| `gait_contact_force` | $-\frac14\sum_l (1-d_l)(1-e^{-\lVert F_l\rVert^2/100})$ | +4 |
| `gait_contact_vel` | $-\frac14\sum_l d_l(1-e^{-\lVert v_l\rVert^2/10})$ | +4 |
| `raibert_heuristic` | $\sum_l \lVert p_l^{xy} - p_l^{des}\rVert^2$, base yaw frame | −10 |

Raibert targets: $x^{des}_l = \pm L/2 + s_l v_x^{cmd} T_{st}$, $y^{des}_l = \pm W/2 \pm s_l (\omega^{cmd} L/2) T_{st}$
(minus for hind legs), $s_l = |1-2p_l| - 0.5$, $T_{st} = \beta/f$ the stance time at the clock's current frequency.
Walk These Ways writes $0.5/f$, the case $\beta$ = 0.5. $W$ = 0.406 m and $L$ = 0.519 m are A2's foot spacing under
the thigh joints (URDF), in place of Go1's 0.3 × 0.45 m.

Not taken over: their commanded gait (here fixed by the CPG), their swing-height term (the CPG's foot trajectory sets
the swing), and their reward combination $r_+ \exp(r_-/0.02)$ (here the plain sum of Isaac Lab).

### 3.6 Twice the external wrench (`-Wrench2`, `-CrawlWrench2`)

The teacher's `base_external_force_torque` (resampled every 2–6 s; force $U[-F, F]$ per axis with $F = 0.2\,m g$ =
79 N, torque $U[-0.1 s_{G} F, 0.1 s_{G} F]$) is doubled: $F$ = 157 N, about 0.4 × A2's weight. The exponential
curriculum reads the ranges once at construction, so it ramps the doubled ranges from 0.3 to 1. Velocity pushes
(±0.5 m/s every 10–15 s) are unchanged. The user proposed this as the alternative to §3.5: a wider stance should
emerge if it is needed to resist the wrench, instead of being prescribed.

### 3.7 Crouch (`-Crouch`)

`IsaacContrib-Velocity-A2Amble-Crouch` (`A2AmbleCrouchEnvCfg`): `-WTW` (§3.5) made low and slow, on the ANYmal D
task's terrain (asked by the user on 2026-11-23: slow but safe walking, with the ANYmal D task's terrain and rewards).

* Terrain and curriculum: the A2 lattice task's (`a2_velocity/lattice_env_cfg.py`): the Sec. S4 types of Miki et
  al. 2022 on parameter lattices with A2 heights, and the particle filter of Lee et al. 2020, warm start 1000
  iterations; with its `cpg_phase_advance` (−0.1) and `dof_pos_limits` (−10) penalties. Traversability counts a step
  when the speed along the command exceeds 0.1 m/s with a command of at least 0.15 m/s (half the A2 lattice task's
  0.2 and 0.3, with the halved command range).
* Pose: thigh 1.07 rad, calf −2.14 rad (A2 default 0.9, −1.8), so the CPG's nominal stance and the base-height target
  sit at $h_c = 0.385 - 0.55(\cos 0.9 - \cos 1.07)$ = 0.307 m, 0.8 × standing. Foot lift 0.12 m: from this pose the
  teacher's 0.173 m needs the calf at −2.81 rad, past its soft limit −2.66 rad; 0.12 m needs −2.61 rad.
* Commands $v_x, v_y, \omega_z \in$ ±0.5, ±0.25 m/s, ±0.5 rad/s; tracking std $\sqrt{s_{A2}}$ × 0.5.
* Runner: 10000 iterations, the A2 lattice task's budget.

## 4. Deviations

* $\beta$ = 0.5, from the teacher's swing profile. Humphreys & Zhou use 0.55, and fast elephant ambles reach about
  0.37. A variable stance window is left until the first run shows whether 0.5 walks.
* The teacher's base frequency (1.34 Hz, a 0.75 s cycle) is kept. Humphreys & Zhou use a 0.5 s period for a smaller
  robot.
* No gait reward: the clock fixes the pattern, and the teacher's rewards stay unchanged.
* Crawl: the McGhee & Frank (1968) optimum is taken from secondary sources and checked by `crawl_margin.py`, which
  ignores the center-of-mass offset (+7 mm forward on the base link) and leg masses. The terrain level curriculum is
  kept, although at ±0.3 m/s only robots with large commands can cross the 4 m needed for promotion.

## 5. References

* McGhee & Frank 1968, *Mathematical Biosciences* 3:331: static stability margin, the regular crawl as the optimally
  stable creeping gait (read through secondary sources).
* Hildebrand 1965, *Science* 150:701, doi:10.1126/science.150.3697.701: gait diagram, limb phase, singlefoot.
* Hutchinson et al. 2006, *J Exp Biol* 209:3812, doi:10.1242/jeb.02443: elephant amble, duty factor down to 0.37.
* Humphreys & Zhou 2024, arXiv:2412.09440: RL gait scheduler, amble at duty 0.55, offsets 0, 0.5, 0.25, 0.75.
* Margolis & Agrawal 2022, *Walk These Ways*, arXiv:2212.03238: gait commanded by phase offsets $\theta$ and foot
  clocks. The amble is $\theta = (0.5, 0, 0.25)$ in its convention; the paper does not train it.
* Bellegarda, Shafiee & Ijspeert 2024, *AllGaits*, arXiv:2411.04787: CPG-RL with 9 gaits, amble among them.
* Miki et al. 2022, *Science Robotics*, doi:10.1126/scirobotics.abk2822: the base teacher and its CPG.

## 6. Results

`results/reports/amble/`.

## 7. Changelog

2026-11-22: task created.

2026-11-22: `duty_factor` parameter (§3.3) and the `-Crawl` variant (§3.4). The user asked for three-foot support in
the most stable footfall order.

2026-11-22: `-WTW` and `-CrawlWTW` variants with Walk These Ways' gait rewards (§3.5). The crawl stood with its feet
3–6 cm from the centerline; the user asked for a fix or the standard training method.

2026-11-22: `-Wrench2` and `-CrawlWrench2` variants (§3.6), the user's proposal to double the external force.

2026-11-23: `-Crouch` variant (§3.7), the user's request for a slow, safe crouched walk on the ANYmal D terrain.
