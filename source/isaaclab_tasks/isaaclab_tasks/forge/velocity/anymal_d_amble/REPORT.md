# ANYmal D amble

**Gym ID:** `IsaacContrib-Velocity-AnymalDAmble`
**Base:** `velocity/anymal_d_robust` `AnymalDRobustStockEnvCfg` (env), `AnymalDRobustStockPPORunnerCfg` (runner) ·
**Copied from:** `velocity/a2_amble/mdp/gait_rewards.py` · **Sources:** the user's request of 2026-11-23; Margolis &
Agrawal 2022 (Walk These Ways, `go1_gym` code); Hildebrand 1965 for the amble.

## 1. Summary

ANYmal D walking a lateral-sequence amble. The base is the ANYmal D configuration that trained successfully (the
stock task on the Miki et al. 2022 lattice terrains with the particle-filter curriculum, success 0.83); the
Miki-style CPG teacher on ANYmal D never converged (`results/reports/anymal_d_robust/20261121_teacher`). With no CPG,
the gait comes from Walk These Ways' standard method: a clock in time, its phase in the observation, and contact
schedule and foothold rewards.

## 2. Architecture

As the stock task, plus the clock:

```mermaid
flowchart LR
    t[Episode time] --> clock["Clock: u_l = frac(f t - t_l)"] --> obs
    cmd[Velocity command] --> obs[Stock policy observation + clock_inputs 4]
    sim[(Newton, 200 Hz)] --> sens[Joint state, IMU, height scan] --> obs
    obs --> pi[Actor MLP 512-256-128, ELU]
    pi --> act[Joint position offsets x 0.5] --> net[ANYdrive LSTM actuator net] --> sim
    clock --> rew[Gait rewards]
```

| Module | Rate [Hz] | Input → output | Notes |
|---|---|---|---|
| Policy | 50 | stock `policy` group + `clock_inputs` (4) → 12 | stock network and PPO |
| Clock | 50 | episode time → 4 phases | no state; restarts with the episode |

## 3. Method

Only what differs from the stock task.

**Clock.** $u_l = \mathrm{frac}(f t - t_l)$ with $t$ the episode time, $f$ = 1.25 Hz (the ANYmal CPG frequency of
Lee et al. 2020 and Miki et al. 2022), lift-off times $t_l$ = (0.25, 0.75, 0, 0.5) for (LF, RF, LH, RH): LH, LF, RH,
RF a quarter cycle apart. A leg swings while $u_l < 1 - \beta$, $\beta$ = 0.5. The warped phase $p_l$ maps stance onto
$[0, 0.5)$ and swing onto $[0.5, 1)$ (Walk These Ways' `_step_contact_targets`); the desired contact is
$d_l = \Phi(p)(1-\Phi(p-0.5)) + \Phi(p-1)(1-\Phi(p-1.5))$, $\Phi$ the CDF of $\mathcal N(0, 0.07)$.

**Observation.** `clock_inputs` = $\sin(2\pi p_l)$, 4 values (Walk These Ways' `observe_clock_inputs`).

**Rewards** (Walk These Ways' scales; the stock tracking weights 1.0 and 0.5 are its own too):

| Term | Definition | Weight [1/s] |
|---|---|---|
| `gait_contact_force` | $-\frac14\sum_l (1-d_l)(1-e^{-\lVert F_l\rVert^2/100})$ | +4 |
| `gait_contact_vel` | $-\frac14\sum_l d_l(1-e^{-\lVert v_l\rVert^2/10})$ | +4 |
| `raibert_heuristic` | $\sum_l \lVert p^{xy}_l - p^{des}_l\rVert^2$, base yaw frame, nominal $(\pm L/2, \pm W/2)$ plus $s_l v_x T_{st}$ and $s_l (\omega L/2) T_{st}$ | −10 |
| `feet_air_time` (stock) | removed: rewards swings over 0.5 s against the clock's 0.4 s, as Walk These Ways sets it to 0 | – |

$W$ = 0.654 m, $L$ = 1.049 m: ANYmal D's feet relative to the base at the default pose, measured with
`scripts/forge/anymal_d_robust/check_stance.py --stand --no_reset_noise` (Euler job `anymal_footholds`).

## 4. Deviations

* Fixed gait and frequency (no gait command); Walk These Ways commands them.
* No foot-clearance term: Walk These Ways' `feet_clearance_cmd_linear` uses the world height of the feet, which is
  wrong on the lattice terrains.
* Rewards are summed (Isaac Lab), not Walk These Ways' $r_+ \exp(r_-/0.02)$.

## 5. Changelog

2026-11-23: task created.
