# A2 Unitree (Unitree's own A2 rough-terrain velocity task and its blind student)

**Gym IDs:** `IsaacContrib-Velocity-A2Unitree-Rough` (teacher), `IsaacContrib-Velocity-A2Unitree-Rough-Student` (distillation)
**Base:** `LocomotionVelocityRoughEnvCfg` · **Copied from:** `a2_velocity` (`randomize_foot_friction`, ring ray pattern) · **Sources:** [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) commit 9a8e1313 (2026-12-10, Apache-2.0), task `Unitree-A2-Rough`; terrain from mjlab v1.6.0 `ROUGH_TERRAINS_CFG`

## 1. Summary

Unitree's published A2 walking recipe, ported unchanged into our simulator as the standard walking policy to compare
against (asked by the user on 2026-12-15): rewards, observations, actions, commands, randomization, terminations,
curricula, terrain and PPO settings are Unitree's. The teacher sees a height scan of the terrain; a blind student
(ours) is distilled from it on a short proprioception history.

## 2. Architecture

```mermaid
flowchart LR
    cmd[Velocity command + gait clock] --> obs[Observations 50 Hz]
    sim[(Newton simulation 200 Hz)] --> sens[Height scan, foot ring scans, contact sensor] --> obs
    obs --> pi[Teacher actor / blind student]
    pi --> act["q* = q0 + 0.25 a"]
    act --> ctl[DC-motor PD actuator 200 Hz]
    ctl --> sim
```

| Module | Rate [Hz] | Input → output | Notes |
|---|---|---|---|
| Policy | 50 | $o_t \to a_t$ | teacher: `policy`; student: `student` |
| Actuator | 200 | $q^{\ast}, q, \dot q \to \tau$ | $K_p$ 100 / 100 / 150, $K_d$ 4 / 4 / 6 (hip / thigh / calf); torque limits 120 / 120 / 180 N m; speed limits 22 / 22 / 14.67 rad/s |
| Base height scan | 50 | terrain → 17 x 11 heights | 1.6 x 1.0 m grid at 0.1 m, yaw-aligned |
| Foot height scan | 50 | terrain → 4 heights | 6 rays on a 0.03 m ring per foot, minimum clearance |
| Contact sensor | 200 | → net forces, air time | 4 physics steps of history |

| Network | Input (dim) | Layers | Output (dim) | Trained by |
|---|---|---|---|---|
| Teacher actor | `policy` (234) | MLP [512, 256, 128], ELU, input normalization | $\mu$ (12), scalar $\sigma$ (init 1.0) | PPO |
| Critic | `critic` (261) | MLP [512, 256, 128], ELU, input normalization | $V$ (1) | PPO |
| Student | `student` (470 = 10 x 47) | MLP [512, 256, 128], ELU, input normalization | $\mu$ (12), scalar $\sigma$ (init 0.1) | distillation |

Lee et al. 2020 variants (added 2026-12-16; separate tasks, the three above stay as they are; code in
`agents/networks.py`, cfgs in `agents/rsl_rl_latent_cfg.py`):

| Task | Network | Trained by |
|---|---|---|
| `...-Rough-Latent` (`a2_unitree_latent`, 5000 it.) | actor: `policy` normalized, scan (187) → MLP [128, 64] → latent $z$ (32); head MLP [512, 256, 128] on $[\text{proprio}_{47}, z]$ → 12; critic as above | PPO with left-right mirror data augmentation of every mini-batch (`mdp/symmetry.py`; gait clock $(\sin,\cos)\to(-\sin,-\cos)$ because the mirror swaps the trot pairs; no mirror loss) |
| `...-Rough-Student-Lee` (`a2_unitree_student_lee`, 3000 it.) | `student` (47, one step) → normalizer → GRU 256 → linear → $\hat z$ (32); head as the teacher's on $[\text{proprio}_{47}, \hat z]$, initialised from the teacher's head and proprioception statistics | distillation, $L = \mathrm{MSE}(a, a_T) + \mathrm{MSE}(\hat z, z_T)$, truncated BPTT over 48 steps |
| `...-Rough-Student-FromLatent` (`a2_unitree_student_fromlatent`) | the history MLP student above | distillation of the encoder teacher, action MSE only |

## 3. Method

$c = |v^{cmd}_{xy}| + |\omega^{cmd}_z|$ is the command size; the robot is to stand when $c \le 0.1$.

### 3.1 Observations

| Group | Term | Definition | Dim |
|---|---|---|---|
| `policy` | base_ang_vel | base angular velocity, base frame; noise ±0.2 | 3 |
| | projected_gravity | gravity direction in the base frame; noise ±0.05 | 3 |
| | velocity_commands | $(v_x, v_y, \omega_z)^{cmd}$ | 3 |
| | phase | $(\sin, \cos)(2\pi t / 0.6)$, $t$ since the episode start; zero when $c \le 0.1$ | 2 |
| | joint_pos | $q - q_0 + b$, $b$ the encoder bias; noise ±0.01 | 12 |
| | joint_vel | $\dot q$; noise ±1.5 | 12 |
| | actions | $a_{t-1}$ | 12 |
| | height_scan | base height above the terrain at the scan points, clip ±5 m, x 0.2; noise ±0.1 | 187 |
| `critic` (no noise) | base_lin_vel | base linear velocity, base frame | 3 |
| | the `policy` terms | joint_pos without bias | 231 |
| | foot_height | foot centre above the highest terrain point under its ring | 4 |
| | foot_air_time | time since lift-off | 4 |
| | foot_contact | net force > 1 N | 4 |
| | foot_contact_forces | $\mathrm{sign}(F)\log(1 + |F|)$, world frame | 12 |
| `student` | the `policy` terms without height_scan, last 10 steps, oldest first | | 470 |

### 3.2 Actions

$q^{\ast}_t = q_0 + 0.25\, a_t$ for the 12 joints; $q_0$: hip ∓0.1, thigh 0.9, calf −1.8 rad.

### 3.3 Rewards

$r_t = \Delta t \sum_i w_i\, r_i(s_t, a_t)$, $\Delta t = 0.02$ s. Terms marked † are zero when $c \le 0.1$.

| Term | $r_i$ | $w_i$ |
|---|---|---|
| track_linear_velocity | $\exp(-(|v^{cmd}_{xy} - v_{xy}|^2 + 2 v_z^2) / 0.25)$ | 1.0 |
| track_angular_velocity | $\exp(-((\omega^{cmd}_z - \omega_z)^2 + 0.05(\omega_x^2 + \omega_y^2)) / 0.5)$ | 1.0 |
| body_orientation_l2 | $g_x^2 + g_y^2$ | −1.0 |
| pose | $\exp(-\mathrm{mean}_j((q_j - q_{0,j})^2 / \sigma_j^2))$; $\sigma$ (hip / thigh / calf) 0.05 / 0.1 / 0.15 for $c < 0.1$, else 0.15 / 0.35 / 0.5 | 1.0 |
| body_ang_vel | $\omega_x^2 + \omega_y^2$, world frame | −0.05 |
| angular_momentum | $|L|^2$ of the whole robot about its centre of mass | −0.025 |
| is_terminated | 1 at a fall or a non-foot contact, not at a time-out | −200 |
| joint_acc_l2 | $\sum \ddot q^2$ | −2.5e-7 |
| joint_pos_limits | $\sum$ excess beyond 0.9 x the joint range | −10 |
| action_rate_l2 | $\sum (a_t - a_{t-1})^2$ | −0.05 |
| foot_gait † | share of feet whose contact matches the clock: stance while $(t / 0.6 + o) \bmod 1 < 0.56$, $o$ = 0 (FR, RL), 0.5 (FL, RR) | 0.5 |
| foot_clearance † | $\sum_{feet} |h - 0.10| \, |v_{xy}|$ | −1.0 |
| foot_slip † | $\sum |v_{xy}|^2$ over feet in contact | −0.25 |
| soft_landing † | $\sum |F|$ at touch-down | −1e-3 |
| stand_still | $\sum (q - q_0)^2$ when $c \le 0.1$, else 0 | −1.0 |

### 3.4 Events and randomization

| Term | Mode | Distribution / trigger |
|---|---|---|
| foot_friction | startup | one $\mu$ for all feet, $U(0.3, 1.6)$; ground at 0.05 |
| encoder_bias | startup | per joint $U(-0.015, 0.015)$ rad, actor observation only |
| base_com | startup | ±0.05 m on each axis |
| reset_base, reset_robot_joints | reset | x, y ±0.5 m, yaw ±3.14 rad, zero velocity, default joints |
| push_robot | interval 5–6 s | velocity kick: x, y ±0.5, z ±0.4 m/s; roll, pitch ±0.52, yaw ±0.78 rad/s |
| command | every 3–8 s | $v_x$ (−1, 2), $v_y$ (−1, 1), $\omega_z$ (−1, 1) from heading control (stiffness 0.5); 5 % standing; samples with $c \le 0.1$ set to zero |

### 3.5 Terminations and curriculum

- Terminations: 20 s time-out; base tilted more than 70°; more than 10 N on the base, a hip, a thigh or a calf in any
  of the last 4 physics steps.
- `terrain_levels`: one level up after walking more than 4 m, one down after less than half the commanded distance;
  frozen at the first reset. Start levels 0–5.
- `command_vel`: $v_x$ (−0.5, 1), $v_y$ (−0.5, 0.5) for the first 5000 iterations, the full ranges after.
- Terrain: 10 levels x 20 columns of 8 m tiles, 20 m border. Flat 0.2; stairs up 0.2 and down 0.2 (step 0.01–0.10 m,
  tread 0.3 m); slopes up 0.1 and down 0.1 (rise / run 0–1.0); random rough 0.1 (0.02–0.10 m); waves 0.1 (amplitude
  0–0.2 m, 4 waves).

### 3.6 Algorithm

- PPO (Unitree's values): 4096 environments x 24 steps, 10001 iterations, 5 epochs, 4 mini-batches, learning rate
  1e-3 adaptive (KL 0.01), $\gamma$ 0.99, $\lambda$ 0.95, clip 0.2, entropy 0.01, value loss 1.0 (clipped), gradient
  norm 1.0.
- Distillation (ours): the student acts, loss = mean squared error to the frozen teacher's action; 24 steps, 3000
  iterations, 2 epochs, learning rate 1e-3, gradient step every 4 policy steps. The teacher is the PPO checkpoint's
  actor (weights, input normalizer and std, loaded strictly); pass the checkpoint with `--checkpoint` and never
  `--no-resume_optimizer_state`.

## 4. Deviations

1. Actuator: our DC-motor model through Newton's native actuators (same gains and torque limits, plus the URDF speed
   limits), as in every A2 task here and under the fault injectors; Unitree uses an ideal PD with a torque clip.
2. Physics: the Newton / MuJoCo-Warp preset of Isaac Lab's velocity task instead of mjlab's MuJoCo settings.
3. Angular momentum: summed over the links (inertia taken in each link's centre-of-mass frame); MuJoCo's
   `subtreeangmom` sensor does not exist here.
4. Stairs start at a 0.01 m step instead of 0.0 m, to keep zero-height boxes out of the mesh.
5. Terrain columns: 20 columns split by proportion; mjlab uses one column per type and spawns by proportion. The
   share of robots per type is the same.
6. Foot friction: MuJoCo-Warp takes $\max(\mu_{foot}, \mu_{ground})$, so the ground is set to 0.05; Unitree uses
   contact priority.
7. Height scan: clip ±5 m stands in for the 5 m ray range (a missed ray gives −5 here, +5 in mjlab). Foot rays start
   0.5 m above the foot.
8. Contact: "in contact" = net force above 1 N; the non-foot termination uses the net force on the body, Unitree the
   geom contact with the terrain only.
9. Foot height and velocity are taken at the foot body, Unitree's at a foot site at the same place.
10. World-frame command environments of mjlab are not ported (unused by Unitree's config).
11. The student (10-step history, network size, distillation values) is ours; Unitree has none.

## 5. Changelog

- 2026-12-16: added the Lee et al. 2020 tasks `-Rough-Latent`, `-Rough-Student-Lee`, `-Rough-Student-FromLatent`.
  Reason: encoder teacher and GRU student with a latent loss; the existing tasks are unchanged.
- 2026-12-16: task created as the standard A2 walking policy to compare against. Teacher and student smoke runs
  (256 environments, 2 iterations) passed on Euler.
