# Recovery

**Gym IDs:** `IsaacContrib-Velocity-Recovery-A2`, `IsaacContrib-Velocity-Recovery-AnymalD`, `-Crouch` and `-Blind` of
each
**Base:** `A2RobustStockFootRayFastPrivilegedEnvCfg` (`a2_velocity`), `AnymalDRobustStockFootRayFastPrivilegedEnvCfg`;
`-Blind`: `A2RobustStockFootRayFastBlindHipEnvCfg` (hip pull −0.1), `AnymalDRobustStockFootRayFastBlindPoseEnvCfg`
(`anymal_d_robust`) · **Copied from:** `fault_signal/mdp/signal.py` (danger scaling, rate and still rewards, fall
termination), `a2_velocity/mdp/events.py` (per-foot friction write), `scripts/forge/state_est/gp.py` (GP inference,
`mdp/gp_risk.py`) · **Sources:** the user's design, 2026-11-30
(`results/reports/discussion/20261130_discussion_temporary_fault_recovery/`, chat answers of 2026-11-30)

## 1. Summary

One large recovery policy per robot, fine-tuned from the newest walking teachers (A2 `a2_footray_fast_s0`, ANYmal D
`anymal_d_footray_fast_s1`; `fast_s0` until it is done). It walks on the base task's terrain with temporary faults and
observes two independent signal families:

- **Risk** for 0.5, 1 and 2 s: random events, noisy, not tied to the real state. They set the danger $d$. As $d$
  grows, the policy tracks a scaled-down command with less weight, stops paying for flight phases, and is paid for
  standing still, a steady base, the default pose and four-foot stance.
- **Leg faults**, per leg and type (motor, stuck, slip): a detector-like view of the real faults, with plateaus and
  heavy noise; the rewards use the ground truth. Each type has its
  own reaction: a weak-motor or slipping foot is unloaded, a slipping foot stops sliding, a stuck foot is pulled out
  along the leg. Every fault that ends without a fall earns a bonus.

Episodes start mid-walk, from states recorded from the base policy.

## 2. Architecture

```mermaid
flowchart LR
    cmd[Command v_cmd] --> obs[policy + privileged + risk 3 + legs 12]
    risk[Risk events] --> obs
    inj[Faults: motor, stuck, slip] --> leg[Leg-fault signals] --> obs
    risk --> d[danger d, rewards and v_eff only]
    inj --> sim
    sim[(Simulation)] --> sens[Sensors, foot rays] --> obs
    obs --> pi[Actor MLP 512-256-128]
    pi --> act[Joint position action]
    act --> ctl[Actuator: A2 DC motor / ANYdrive LSTM, health h]
    ctl --> sim
```

| Module | Rate [Hz] | Input → output | Notes |
|---|---|---|---|
| Faults | 50 (stuck anchor 200) | → health $h$, anchor wrench, foot friction | shared `forge/fault_injector` + task slip event |
| Signals | 50 | random events, faults → $p_h$, $l_{i,k}$, $d$ | lag 0.2 s (risk), 0.1 s (legs) |
| Policy | 50 | $o_t \to a_t$ | base task's |
| Actuator | 200 | $q^{\ast}, q, \dot q \to \tau$ | Isaac Lab path (`use_newton_actuators = False`, the injectors need it) |

**Networks.** The base runners (`*RobustStockPrivilegedPPORunnerCfg`) with the input widened by 15:

| Network | Input (dim) | Layers | Output (dim) | Trained by |
|---|---|---|---|---|
| Actor | `policy`, `privileged`, `risk` (base + 15) | [512, 256, 128] | $\mu, \sigma$ (12) | PPO |
| Critic | `policy`, `privileged`, `risk` (base + 15) | [512, 256, 128] | $V$ (1) | PPO |

Warm start: `scripts/forge/train_widen.py` zero-pads the new inputs, so iteration 0 acts as the base policy.

## 3. Method

### 3.1 Risk and danger

Per horizon $h \in \{0.5, 1, 2\}$ s independently: while off, a risk event starts with rate 0.15 /s, lasts
U(0.5, 3) s with a level U(0.1, 1), then the target is 0. $p_h \leftarrow p_h + \frac{\Delta t}{0.2}(p_h^\ast - p_h)$.

Each $p_h$ is read as the probability of a fall within $h$; the constant hazard that gives it is
$\lambda_h = -\ln(1 - p_h)/h$. Blended and turned back into the probability of a fall within $T = 0.5$ s:

$$d = 1 - \exp\Big(-T \sum_h w_h \lambda_h\Big), \qquad w = (1, 0.8, 0.4)$$

For small $p$, $\lambda_h \approx p_h / h$, so the importance is $2 : 0.8 : 0.2$ = **10 : 4 : 1** (the user's
ratio). A lone $p_{0.5}$ gives $d = p_{0.5}$; several risks add like independent hazards. Examples: $p_1 = 0.9$
alone gives $d = 0.60$, $p_2 = 0.9$ alone $d = 0.21$.

### 3.2 Leg-fault signals

Ground truth $g_{i,k} \in \{0, 1\}$ for leg $i$ (foot order of the robot spec) and type $k \in$ (motor, stuck, slip):
leg $i$ has a weakened joint / a stuck foot / a slipping foot. The **rewards use $g$** (the faults are really
injected). The policy sees a detector-like level: it approaches $U(0.6, 1.0)$ (drawn per fault) while $g = 1$, else
0, and is raised to $U(0.3, 0.6)$ during a plateau (about one per 10 s per robot, a random leg and type, U(0.5, 2) s,
whatever the truth); lag 0.1 s. Leg signals do **not** enter $d$.

### 3.2b Observation noise

Observed $= \mathrm{reflect}(x + c\,(n_s + n_l + n_w))$: $n_s$ a fast Ornstein-Uhlenbeck process ($\tau$ = 0.05 s),
$n_l$ a slow one ($\tau$ = 1 s), $n_w$ white; `reflect` folds the value back into [0, 1]. Stds: risk 0.14 / 0.14 /
0.05 (total 0.2), legs 0.10 / 0.10 / 0.04 (total 0.15). Curriculum `signal_noise`: $c$ from 0.3 to 1.0 over 4800
policy steps. Measured 5–95 % bands (stand-alone check of the same process):

| Signal at | $c = 0.3$ | $c = 1$ |
|---|---|---|
| risk 0 | [0.00, 0.12] | [0.01, 0.40] |
| risk 1 | [0.88, 1.00] | [0.60, 0.99] |
| leg 0 | [0.00, 0.09] | [0.01, 0.29] |
| leg 0.8 | [0.73, 0.87] | [0.56, 0.98] |

Rewards and the command use the clean risk and the ground-truth faults.

### 3.2c Clean and GP-risk variants (`-Blind-Clean`, `-Blind-GP`)

**Clean**: $c = 0$ (no curriculum), no plateaus, the active level is 1, so the observed leg signal is the ground
truth $g$ through the 0.1 s lag. Risk events as in 3.1. Tracking weights of the chosen blind runs (A2 0.75 / 0.375,
entropy 0.001; ANYmal D 1.0 / 0.5).

**GP**: $p_h = \bar p_h(x_t)$, the probability mean of the fall-only snapshot GP
(`scripts/forge/state_est/gp.py --fall_only`, `logs/state_est/v4/<robot>/gp_fall/model.pt`) on the live state
$x_t$ (55 features: base velocities, gravity, joint positions minus default, joint velocities, torques, raw command
$v_x, \omega_z$, foot force magnitudes, contact flags), every policy step, no lag; 0 on the first two steps after a
reset. $d$, the command and the rewards follow from $p_h$ as in 3.1. The std $s_h(x_t)$ is an extra input after the
leg signals (3 values × 10 steps of history). Inference (`mdp/gp_risk.py`, copied from `gp.py`):
$\mu = c + k_{xz} L_z^{-T} m$, $\sigma^2 = k_{xx} - k_{xz} L_z^{-T}(I - S) L_z^{-1} k_{zx}$, then the mean and std of
$\mathrm{sigmoid}(f)$ by 20-point Gauss-Hermite. Falls only: with stalls as failures a standing robot read
$p = (0.43, 0.85, 0.97)$, so a stopped robot would keep its risk. Logged: `danger_share`, the share of robots with
$d > 0.5$.

**Trust gate** (the GP saw only the default walker under a 1–1.5 m/s command, so slowing on purpose reads as a
stall): with $r = v_{xy} \cdot c_{xy} / \max(|c_{xy}|, 0.1)^2$ the speed along the raw command as a share of it,
$p_h \leftarrow \bar p_h$ if $r > 0.6$ (`gp_trust_ratio`), else $\min(\bar p_h, p_h e^{-\Delta t / 1\,\mathrm{s}})$
(`gp_decay_s`).

**GP + events** (`-Blind-GPEvents`, `gp_events`): $p_h = \max(p_h^{\mathrm{GP}}, p_h^{\mathrm{ev}})$, the gated GP and
the random events of 3.1 (rate 0.075 /s per horizon, 1–4 s, level U(0.4, 1)), so high risk is common and lasts
while the robot stands. Evaluated on `-Blind-GP` (no events).

### 3.3 Command

`RiskScaledVelocityCommand`: sampled $v_{cmd}$ with $v_x \sim U(1, 1.5)$ m/s, $v_y = 0$,
$\omega_z \sim U(-0.2, 0.2)$ (the user, 2026-12-01: forward 1 m/s and above, weak turns only), resampled as in the base task. `get_command` returns $v_{eff} = (1 - d)\, v_{cmd}$ (tracking,
the `feet_air_time` gate, A2's joint-pose fade, the terrain particle filter); the policy observes $v_{cmd}$
(`raw_command`). The base tasks' speed curriculum is dropped.

### 3.4 Faults (all temporary)

| Fault | Share / rate | Onset | Ends | Robot |
|---|---|---|---|---|
| Motor power out ($h = 0$) or power loss ($h \sim U[0.1, 0.6]$), one joint | 40 % of episodes | U(1, 12) s | after U(4, 20) s | both |
| Stuck foot (foot point / calf weld / calf slide) | 30 % of episodes | U(1, 12) s | only when pulled out: force within 20° of the calf axis above $F_{esc} \sim U(50, 150)$ N for 0.2 s | A2 |
| Slip: $\mu \sim U(0.05, 0.15)$ on one foot | 40 % of episodes | U(1, 12) s | after U(4, 20) s | both |
| Terrain failures | the base task's lattice terrain | – | – | both |

### 3.5 Start states

`reset_from_state_bank`: with probability 0.9 a reset takes a random state from the bank recorded by
`scripts/forge/recovery/record_states.py` (base policy on its own task, every 0.5 s after 2 s, tilt < 30°, no base
contact): joint positions and velocities, roll and pitch, base velocities (rotated with a random yaw), base height
above the lowest foot + 0.05 m above the env origin. Without a bank file: stock resets.

### 3.6 Rewards

$r_t = \Delta t \sum_i w_i\, r_i$ (per-second weights). $f_i = \max_k g_{i,k}$ (ground truth). Scales are rough per-second values
for a robot that does what the term asks.

| Term | $r_i$ | $w_i$ (A2 / ANYmal D) | Scale [1/s] |
|---|---|---|---|
| `track_lin_vel_xy_exp` | $(1 - d) \exp(-\lVert v_{eff} - v\rVert^2/0.25)$ | 1.0 | 0 – 1.0 |
| `track_ang_vel_z_exp` | $(1 - d) \exp(-(\omega_{eff} - \omega_z)^2/0.25)$ | 0.5 | 0 – 0.5 |
| `feet_air_time` | base term $\times (1 - d)$ | 0.5 / 0.125 | ±0.1–0.3, 0 at $d = 1$ |
| `lin_vel_z_l2`, `ang_vel_xy_l2`, `action_rate_l2` | base penalty $\times (1 + 3d)$ | −2.0, −0.05, −0.015 / −0.01 | −0.01 – −0.08 each at $d = 0$, ×4 at $d = 1$ |
| `joint_deviation_l1` (A2) | base term $\times (1 - d)$ | −0.2 | 0 – −0.1 |
| `alive` | $1 + 3d$ | 0.5 | 0.5 – 2.0 |
| `fall` | $\mathbb 1[\text{fall}](1 + 3d)$ | −200 | −4 to −16 per fall |
| `still` | $d^4 \exp(-\lVert v_{xy}\rVert^2/0.25^2)$ | 1.5 | 0 – 1.5 |
| `balance_rate` | $d^2 \exp(-\lVert\omega_{xy}\rVert^2/0.5^2)$ | 1.0 | 0 – 1.0 |
| `nominal_pose` | $d^2 \exp(-\overline{(q - q_0)^2}_w / 0.3^2)$, $w_j = 1 - f_{leg(j)}$ | 0.3 | 0 – 0.3 |
| `stance` | $d^2 \sum_i (1 - f_i) c_i / \sum_i (1 - f_i)$ | 0.5 | 0 – 0.5 |
| `unload` | $\sum_i \max(g_{i,motor}, g_{i,slip}) \lVert F_i\rVert/(mg)$ | −8.0 | 0 – −4.0 |
| `slip_speed` | $\sum_i g_{i,slip} \lVert v_{i,xy}\rVert$ | −1.0 | 0 – −0.5 |
| `stuck_pull` (A2) | $g_{i,stuck} \min(f_a/F_{esc}, 1) \exp(-\theta^2/20°^2)$ | 2.0 | 0 – 2.0 |
| `recovered` | $\sum_{i,k} e_{i,k} b_k$, $b = (0, 5, 0)$ (motor, stuck, slip), only without a fall | 50 (= 1/Δt) | +5 per freed stuck foot |
| `crouch` (`-Crouch`, replaces `nominal_pose`) | $d^2 \exp(-((h - 0.85\bar h)/(0.1\bar h))^2)$ | 1.0 | 0 – 1.0 |

Unchanged base terms: joint torques, joint accelerations, action second difference, thigh contacts. No level-base
term: on a slope the base cannot be level.

**Reward balance** (per second, a 1 m/s command, yaw command 0, no leg fault, penalties left out). Standing gets
`still`, `balance_rate`, `nominal_pose` and `stance` at full value (1.5, 1.0, 0.3, 0.5); walking gets `still` at the
value of its speed and the other three at 0.6:

| $d$ | walk at $v_{cmd}$ | walk at $v_{eff}$ | stand still |
|---|---|---|---|
| 0 | **2.0** | 2.0 | 1.0 |
| 0.5 | 1.96 | **2.27** | 2.23 |
| 0.75 | 1.98 | 2.78 | **3.43** |
| 1 | 3.08 | (= stand) | **5.30** |

With `still` on $d^2$ instead of $d^4$, standing (2.51) beat walking at $v_{eff}$ at $d = 0.5$; with $d^4$ the robot
should slow down up to about $d = 0.6$ and stand above. The margin at $d = 0.5$ is small (0.04 per second); the first
runs show what the policy picks.

### 3.6b Rewards of `-Blind-Hidden` (ledger #3)

The reward list of the current variant, kept here. Two training-only signals: the danger $d$ (follows any injected
fault, up 0.3 s, down 1.0 s; critic only) and the ground-truth fault $g_{i,k}$ per leg $i$ and type $k$ (the actor
sees it). "Uses" says which of the two a term reads and why; a term reads $d$ only if the wanted behaviour changes
while a fault lasts, and $g$ only if it concerns the faulty leg itself.

| Term | $r_i$ | $w_i$ (A2) | Uses $d$ | Uses $g$ | Why |
|---|---|---|---|---|---|
| `track_lin_vel_xy_exp` | $\exp(-\lVert v_{eff} - v\rVert^2/0.25)$, $v_{eff} = (1 - d) v_{cmd}$ | 0.75 | yes | – | One term for walking and standing at a constant weight: the target speed falls to 0 with $d$ (w10 Q4–Q5), and standing in a fault pays no more than walking without one (the user) |
| `track_ang_vel_z_exp` | same with the yaw rate | 0.375 | yes | – | as above |
| `feet_air_time` | base term $\times (1 - d)$ | 0.5 | yes | – | No pay for stepping while the robot should stand |
| `joint_deviation_l1` | base term $\times (1 - d)$ | −0.2 | yes | – | Walking-pose pull only while walking; `nominal_pose` takes over |
| `still`, `nominal_pose`, `stance` | removed (were $d^4 \times$ standing 3.0, $d^2 \times$ default pose 0.3, $d^2 \times$ healthy feet down 0.5) | – | – | – | They paid only inside a hazard: standing with a stuck foot earned ~5.3/s against ~3.2/s for healthy walking, and `hz_a2_p3` freed 4 % of the stuck feet. The healthy legs are free to move (the user) |
| `escape` | $1 - \max_i g_{i,stuck}$ | 0.5 | – | yes | Every second in the trap costs 0.5: leave it fast |
| `foot_off` | $1 - \max_i \max(g_{i,motor}, g_{i,slip})\, c_i$ | 1.0 | – | yes | The weak or slipping foot stays off the ground |
| `stuck_pull` | $g_{i,stuck} \min(f_a/F_{esc}, 1) \exp(-\theta^2/45°^2)$ | 1.0 | – | yes | Shapes the pull that frees the foot; 1.0 so that pulling without freeing does not beat walking. Width 45° since `hz_a2_c1` (20° gave almost no gradient away from the leg axis, 0.022/s in `hz_a2_b1`); the injector's cone stays 20° |
| `recovered` | $+5\,e^{-t/3\,\mathrm s}$ per freed stuck foot ($t$ = time held), only without a fall | 50 (= 1/Δt) | – | yes | The escape itself; decays since `hz_a2_c1` so that a fast release pays more (the user) |
| `slip_speed` | $\sum_i g_{i,slip} c_i \lVert v_{i,xy}\rVert$ | −1.0 | – | yes | If the slipping foot is down, it must not slide |
| `fall` | $\mathbb 1[\text{fall}]$ | −50 | – | – | A fall is equally bad with or without a fault (the user) |
| `alive` | 1 | 0.5 | – | – | as above |
| `lin_vel_z_l2`, `ang_vel_xy_l2` | base penalty $\times 4$ | −2.0, −0.05 | – | – | Balance is wanted always, strongly (the user) |
| `action_rate_l2` | base penalty | −0.015 | – | – | Smooth actions are no safer in a fault; lifting a foot needs a fast action |
| torques, accelerations, action 2nd difference, thigh contacts, hip pull | base terms | base | – | – | Regularisation, unrelated to faults |

Changed against `-Blind-Clean` by this review: `fall`, `alive`, `lin_vel_z_l2`, `ang_vel_xy_l2` and `action_rate_l2`
lost their $(1 + 3d)$ factor; `balance_rate` ($d^2 \times$ no roll-pitch rate) removed, it duplicated the constant
`ang_vel_xy_l2`; `unload` replaced by `foot_off`. `escape` and `foot_off` are paid for hazard-free seconds rather than
charged for hazard seconds: the gradient is the same, but a charge per second would pay for falling early.
Weights after the quick rounds of 2026-12-10 (`results/reports/recovery/20261210_hazard_rewards`): the first set
(`fall` −100, `foot_off` 4.0, `escape` 2.0) made the policy stand still even without a fault.

**`-Blind-Retreat`** (the user, 2026-12-10; w10 Q4–Q5: step back to where the risk began) = `-Blind-Hidden` plus:

- the slip is a patch fixed in the world (`patch_radius` 1.5 m, placed ahead of the drawn foot at the onset so that
  0.1 m backwards leaves it and 3 m forwards crosses it; same duration and friction): every foot inside it slips, so $g_{i,slip}$ is "foot $i$ is in the patch" and the robot can leave it;
- since `hz_a2_c1` (the user, 2026-12-10): `retreat` is multiplied by the accumulated exposure $e \in [0, 1]$,
  $\dot e = n (1 - e) / 2\,\mathrm s$ with $n$ active (leg, fault) pairs, $\dot e = -e / 3\,\mathrm s$ without a fault
  (one slipping foot 0.63 after 2 s, four after 0.5 s); weight 1.25, so retreating (2.9/s on A2) stays below healthy
  walking (3.125/s) and above standing in the patch (2.125/s) once $e > 0.4$. $e$ goes to the critic, not the actor;
  the tracking target still uses the fast $d$;
- `retreat` $= \mathbb 1[\exists i: g_{i,slip}]\ \mathrm{clip}(v \cdot \hat u / 0.5, 0, 1)$, weight 2.0 until `hz_a2_b1` (uses $g$, not
  $d$): $\hat u$ points from the base to the safe point $p_s = p_{base}(t_0) - 1.0\,\hat v(t_0)$ [m], the place the
  robot came from, fixed in the world at the onset $t_0$. Not "walk backwards": the direction is wherever the robot
  was safe. Until `hz_a2_p3` the standing reward `still` (3.0 $d^4$) out-paid it; `still` is removed since `hz_a2_b1`.

Limit: the actor sees the patch only while a foot is in it (0.2 s history), so once out it cannot know the patch is
still there and may walk in again; waiting outside needs memory or the take-over rule (ledger #4).

Open points, to settle by the runs: `foot_off` on a motor fault (a leg with a dead joint may not be able to lift, and
unloading did not help before, leg_guard 20261107); the
slip stays on its foot for 4–20 s, so holding the foot up is its only way out.

### 3.7 Terminations

One failure: `fall` (fault_signal's, replaces `base_contact`), tilt above 45° while the base touches the terrain
(> 1 N). The user, 2026-12-01: the recovery policy fails only when it falls. A stall (not following the command) is a
failure of the default locomotion and labels its data (`scripts/forge/state_est/collect.py`); v12–v13 ended stalls
here too and lost the risk response (v14 removed it).

## 4. Deviations

Not given by the user, chosen here (reasons in `env_cfg.py`): risk event rate, length and level; horizon weights
beyond the 10 : 4 : 1 ratio; false leg alarms; $d^2$ on the balance terms; all reward weights; fault shares and
durations; the stuck cone widened from 5° to 15°; the command range 0–1.5 m/s without the speed curriculum (until v11); the
tilt-and-contact fall; A2's joint-pose pull × (1 − d); no stuck foot on ANYmal D (its anchor shook the joints in
`fault_signal`); slip as a friction drop, not the terrain world's slip patches.

Not yet in the task (user decisions still open in it): probing of a flagged leg, the separate takeover and hand-back,
the default policy trained from many start states.

## 5. Changelog

- 2026-12-10: `-Blind-Hidden` (the user; ledger #3, w10 Q3): on `-Blind-Clean`, the risk leaves the actor input.
  Actor: `policy`, `privileged`, `legs` (12 leg-fault signals × 10 steps = 120). Critic: `policy`, `privileged`,
  `terrain`, `legs`, `risk` (clean $p_h$, 3). The rewards and $v_{eff}$ still read $d$; the critic sees the risk
  because the actor's inputs do not determine it (asymmetric actor-critic). Warm start from the blind defaults only.
- 2026-12-10: `-Blind-Hidden`, hazard rewards (the user). Risk tied to the injected faults (`fault_risk`), no
  random events: with $o = \mathbb 1[\exists\, i,k:\ g_{i,k}]$, $p_{0.5} \leftarrow p_{0.5} + \frac{\Delta t}{\tau}
  (o - p_{0.5})$, $\tau = 0.3$ s while $o = 1$ and 1.0 s after; $p_1 = p_2 = 0$, so $d = p_{0.5}$. `fall` −100
  and `alive` 0.5 without the $(1 + 3d)$ factor; `lin_vel_z_l2`, `ang_vel_xy_l2` × 4 always (the user: strong, whatever
  the risk). New, per second: `escape` $= 1 - \max_i g_{i,stuck}$, weight 2.0 (A2); `foot_off` $= 1 - \max_i
  \max(g_{i,motor}, g_{i,slip})\, c_i$, weight 4.0, replacing `unload`. Paid for hazard-free seconds instead of
  penalising hazard seconds: same gradient, but a penalty stream would pay for falling early. The other $d$ terms
  (tracking $\times (1 - d)$, $v_{eff}$, `still`, `balance_rate`, `nominal_pose`, `stance`) are unchanged. Caveat: the
  slip stays on its foot for 4–20 s whatever the robot does, so it can only be avoided by keeping that foot up.

- 2026-12-04: `-Blind` (the user): the recovery task on the blind default policies (`a2_blind_hip01_long`,
  `anymal_d_blind_pose_long`; actor without foot rays, rays critic-only, `risk` appended last to both groups), banks
  from the blind teachers, tracking weights × 0.25 (the user: cut the speed reward a lot, so the risk response
  dominates) and fall −50 (v15f50: −200 made v14 stand at every risk). Results in
  `results/reports/recovery/20261204_blind_recovery/`.
- 2026-12-01: v12 (the user): command $v_x$ U(1, 1.5) m/s, $v_y$ 0, yaw ±0.2 rad/s (speed tracking matters little);
  `stall` failure (mean speed along $v_{eff}$ below 0.1 m/s for 2 s while $\overline{\lVert v_{eff}\rVert} \ge$ 0.2 m/s),
  penalised as a fall, its window restarted while a foot is stuck (freeing took 2.5–4 s); motor faults and slips last
  U(4, 20) s, a slip is one foot at low friction for that whole time (40 % of episodes); `slip_speed` only while the
  slipping foot touches the ground.
- 2026-11-30: task created (v1: one leg signal per leg, world-level base reward, tracking weights unchanged).
- 2026-11-30: v2 after the user's review: 12 leg-fault signals (leg × motor / stuck / slip) kept out of $d$; risk as
  independent random events per horizon, blended through hazards (10 : 4 : 1); tracking weighted by $(1 - d)$ and a
  `still` reward; level-base term removed (slopes); `nominal_pose` 1.0 → 0.3; per-type reactions (`unload` for
  motor and slip, `slip_speed`, `stuck_pull`) and a `recovered` bonus; the stuck foot is released only by pulling
  (no time limit), cone 15°.
- 2026-11-30: v3: large coloured observation noise folded into [0, 1]; leg signals shown as detector-like levels
  with plateaus (no false alarms); leg-fault rewards on the ground truth; `still` on $d^4$; start-state reset fixed
  for a slice of env ids.
- 2026-11-30: v5-v10 (results in `results/reports/recovery/20261130_first_runs/`): risk events 0.05 /s, levels
  U(0.4, 1), 1-4 s; particle filter without warm start; stuck cone 20°, $F_{esc}$ U(50, 150) N, `stuck_pull` 2.0; no
  slip bonus (farmed by stepping in place); `unload` −2 → −4 → −8 and no motor bonus (the user: only the freed stuck
  foot is paid).
- 2026-12-01: v11: the `risk` group carries the last 10 policy steps (0.2 s) of all 15 signals (150 inputs; the
  networks' input is base + 150, not base + 15); risk rate 0.075 /s; `still` 3.0. Without the history the MLP could not
  average the noise and walked at 0.2–0.45 of the command even at $d = 0$.
- 2026-11-30: v4: the noise has a fast (0.05 s) and a slow (1 s) part, scaled by the `signal_noise` curriculum
  (0.3 → 1.0).
- 2026-12-01: v12: command $v_x \sim U(1, 1.5)$ m/s, $v_y = 0$, $\omega_z \sim U(-0.2, 0.2)$; new `stall` termination
  (not even 0.1 m/s along the command for 2 s while $\lVert v_{eff}\rVert \ge 0.2$ m/s) penalised like a fall; `eval_recovery.py` reports `stall` apart from `fall`. The user
  set the two failure conditions: a large tilt with base contact, and not following the command.
- 2026-12-01: v13: no stall while a real fault is on; stall penalty −50 (`v13e`) or 0 (`v13n`). Still failed: a
  robot that stops for the risk at d = 0.75 (command 0.25–0.4 m/s) was ended as a stall.
- 2026-12-01: v14 (the user): the stall applies to the default locomotion only; here the only failure is the fall.
  The `stall` termination, its reward and `stall_tracking` are removed; `eval_recovery.py` reports `still` instead
  (share of robots that stood below 0.1 m/s along the command for 2 s, not a failure).
- 2026-12-07: `-Blind-Clean` (no signal noise, leg signals = smoothed ground truth) and `-Blind-GP` (risk = fall-only
  snapshot GP of the live state, std as input; `mdp/gp_risk.py`), `danger_share` logger. Reason: Weekly #9, tune with
  ground-truth signals before noise, and train on risk that matches the state (results/reports/recovery/20261207_clean_gp_recovery).
- 2026-12-07: GP trust gate (`gp_trust_ratio`, `gp_decay_s`). Reason: the ungated GP latched ANYmal D into standing
  everywhere within ~200 iterations.
- 2026-12-07: `-Blind-GPEvents` (`gp_events`). Reason: with the gated GP alone high risk is rare and short, and the
  policy never learned to stop on it (the user chose random events on top).
