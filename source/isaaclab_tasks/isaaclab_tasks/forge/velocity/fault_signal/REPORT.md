# Fault signal

**Gym IDs:** `IsaacContrib-Velocity-FaultSignal-A2`, `IsaacContrib-Velocity-FaultSignal-AnymalD`, `-Calm` of each, `-A2-Still`,
`-A2-Still-Real`, `-AnymalD-Calm-Real`
**Base:** `A2RobustStockFootRayFastPrivilegedEnvCfg` (`a2_velocity`), `AnymalDRobustStockFootRayFastPrivilegedEnvCfg`
(`anymal_d_robust`) · **Copied from:** none · **Sources:** the user's design, 2026-11-30 (Weekly #8, conditional
rewards)

## 1. Summary

The fast privileged teachers get one more input, a fault signal $s \in [0, 1]$ that is drawn at random and is not
tied to any real fault. Rewards for moving shrink and rewards for not falling grow in proportion to $s$, so the
policy learns what to do when it is told that something is wrong; the behaviour at each $s$ is then watched. Fine-tuned
from `a2_footray_fast_s0` / `anymal_d_footray_fast_s0` (`model_9999.pt`) with the new input's weights at zero.

## 2. Architecture

```mermaid
flowchart LR
    cmd[Command, one per episode] --> obs[policy + privileged + fault]
    sig[Random signal s] --> obs
    sim[(Simulation)] --> sens[Sensors, foot rays] --> obs
    obs --> pi[Actor MLP]
    pi --> act[Joint position action]
    act --> ctl[Actuator: A2 DC motor / ANYdrive LSTM]
    ctl --> sim
```

| Module | Rate [Hz] | Input → output | Notes |
|---|---|---|---|
| Signal | 50 | → $s$ | new target every U(2, 6) s, 0.25 s lag |
| Policy | 50 | $o_t \to a_t$ | base task's |
| Actuator | 200 | $q^{\ast}, q, \dot q \to \tau$ | base task's |

**Networks.** As the base runners (`*RobustStockPrivilegedPPORunnerCfg`), with the input widened by one:

| Network | Input (dim) | Layers | Output (dim) | Trained by |
|---|---|---|---|---|
| Actor | `policy`, `privileged`, `fault` (base + 1) | base MLP | $\mu, \sigma$ (12) | PPO |
| Critic | `policy`, `privileged`, `fault` (base + 1) | base MLP | $V$ (1) | PPO |

Warm start: `scripts/forge/fault_signal/train.py` zero-pads the checkpoint's first layers and normalizers (mean 0,
variance 1) for the new input, so iteration 0 acts and values exactly as the base policy.

## 3. Method

### 3.1 Observations

| Group | Term | Definition | Dim |
|---|---|---|---|
| `fault` | `signal` | $s$, no noise | 1 |

### 3.2 Commands

One command per episode (no resampling, no heading control, no standing envs): $v_x \sim U(0.5, 2.0)$ m/s,
$v_y \sim U(-0.2, 0.2)$ m/s, $\omega_z \sim U(-1, 1)$ rad/s. The base tasks' terrain speed cap and forward-speed
curriculum are removed.

### 3.3 Signal

At every reset and then every $U(2, 6)$ s, a target $s^{\ast}$: 0 with probability 0.5, else $U(0, 1)$. Then
$s \leftarrow s + \frac{\Delta t}{\tau}(s^{\ast} - s)$, $\tau = 0.25$ s, $\Delta t = 0.02$ s; at a reset $s = s^{\ast}$.
Play: `env.events.fault_signal.params.fixed=<value>` holds $s$.

**`-Real`** (`IsaacContrib-Velocity-FaultSignal-{A2-Still,AnymalD-Calm}-Real`, `apply_real_faults`): the target
follows the env's real fault instead (`from_faults`, `real_fault_level`): $s^{\ast} = 1 - h$ of an active motor
fault (power out: 1; power loss: 0.4–0.9) and $s^{\ast} = 1$ while a foot is stuck, the larger of the two, else 0;
same lag. Faults from the shared injectors (`forge/fault_injector`): motor power out / power loss
$h \sim U[0.1, 0.6]$ on one joint, permanent, 40 % of episodes; stuck foot (3 modes, until pulled free), 40 %;
both with onset $U[2, 8]$ s. ANYmal D has motor faults only: its stuck-foot anchor shakes the joints (rms joint
acceleration ×4.7) and the first fine-tune with it collapsed. The motor injector's label group `fault` is replaced by the signal group (the policy's
`fault` input); labels are not needed here.

### 3.4 Rewards

$r_t = \Delta t \sum_i w_i\, r_i$. Changed and added terms:

| Term | $r_i$ | $w_i$ |
|---|---|---|
| `track_lin_vel_xy_exp` | base term $\times (1 - s)$ | 1.0 |
| `track_ang_vel_z_exp` | base term $\times (1 - s)$ | 0.5 |
| `alive` | $(1 + 3s)$ | 0.5 |
| `fall` | $\mathbb{1}[\text{fall}]\,(1 + 3s)$ | −200 |

At $s = 1$ tracking is off and both survival terms are ×4 (the factor the user gave for an imminent failure).
`fall` wraps `terminated_by` (1 on the step the `fall` termination fired).

**`-Calm` variants** (`IsaacContrib-Velocity-FaultSignal-{A2,AnymalD}-Calm`, `apply_calm`): the user's "balance
better as the signal grows" taken further, since v1 still walked at 0.5–0.8 of the command at $s = 1$. On top of
the table above:

| Term | $r_i$ | $w_i$ |
|---|---|---|
| `ang_vel_xy_l2`, `lin_vel_z_l2`, `action_rate_l2` | base penalty $\times (1 + 3s)$ | base |
| `calm_rate` | $s\,\exp(-(\omega_x^2 + \omega_y^2)/0.5^2)$ (base roll-pitch rate) | 1.0 |
| `calm_level` | $s\,\exp(-(g_x^2 + g_y^2)/0.1^2)$ (projected gravity, about 6° at $e^{-1}$) | 1.0 |

At $s = 1$ the two steadiness rewards pay up to 2.0 per second, more than the tracking they replace (1.5).

**`-Still`** (A2 only, `IsaacContrib-Velocity-FaultSignal-A2-Still`, `apply_still`): `-Calm` plus `calm_still`
$= s\,\exp(-(v_x^2 + v_y^2)/0.25^2)$ (horizontal base speed, base frame), weight 1.0. A2 `-Calm`, also with its
steadiness weights ×3, kept walking at 0.8 of the command at $s = 1$ while ANYmal D `-Calm` stopped.

### 3.5 Terminations

`base_contact` (any base contact) is replaced by `fall`: tilt (base z axis to world z) above 45° while the base
touches the terrain (net force > 1 N). Time-out unchanged.

## 4. Deviations

- `alive` 0.5 and `fall` −200: not given by the user. Alive is half the forward-tracking weight, so at $s = 1$
  standing safely (2.0 per second) pays more than perfect tracking at $s = 0$ (1.5); the fall penalty is about two
  seconds of perfect tracking at $s = 0$.
- $p(s^{\ast} = 0) = 0.5$, hold U(2, 6) s, $\tau = 0.25$ s: not given; enough nominal walking to keep the base
  gait, and a smooth signal as asked.
- The particle-filter terrain curriculum is kept. It counts a step as traversed when the robot moves along the
  command, so a robot that stops at a high $s$ is sent to easier tiles. Accepted for this first run.
- The per-leg penalties of the user's first design are left out. Real faults only in `-Real` (§3.3), with no
  reward for freeing a stuck foot yet.
- `-Real`: fault shares 0.4 / 0.4 and the injectors' default severities: not given by the user.

## 5. Changelog

- 2026-11-30: task created. The user, after the lookahead twin test (`results/reports/fault_lookahead/`).
- 2026-11-30: `fall` reward wraps `terminated_by` (`is_terminated_term` is a class term and cannot be wrapped).
- 2026-11-30: `-Calm` variants (steadiness rewards ×s, base penalties ×(1 + 3s)); results in
  `results/reports/fault_signal/20261130_random_signal/`.
- 2026-11-30: `-Still` (A2): a still-base reward ×s.
- 2026-11-30: `-Real` (A2 Still, ANYmal D Calm): the signal driven by real faults; results in
  `results/reports/fault_signal/20261130_real_faults/`.
