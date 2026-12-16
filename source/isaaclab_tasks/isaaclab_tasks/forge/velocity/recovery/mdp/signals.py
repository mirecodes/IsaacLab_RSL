# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Risk and leg-fault signals of the recovery policy, and the danger level that the rewards and the command use.

Two independent families (the user, 2026-11-30):

* **Risk** :math:`p_h \\in [0, 1]` for the horizons :math:`h = 0.5, 1, 2` s: random events, not tied to the robot's
  real state (a stand-in for a future fall predictor). Each horizon has its own events. The rewards read the clean
  :math:`p_h`, so the policy's reaction to the risk is set by the rewards alone.
* **Leg fault** per leg :math:`i` and type :math:`k \\in` (motor, stuck, slip): the rewards read the ground truth
  :math:`g_{i,k} \\in \\{0, 1\\}` (the faults are really injected); the policy sees a detector-like signal made
  from it.

The observed signals carry large, coloured noise (the user: "real noise", not a sine, with short and long
periods).
Noise :math:`n = c\\,(n_s + n_l + n_w)`: two Ornstein-Uhlenbeck processes, a fast one :math:`n_s` (time constant
:math:`\\tau_s`, std :math:`\\sigma_s`) and a slow one :math:`n_l` (:math:`\\tau_l`, :math:`\\sigma_l`), plus white
noise :math:`n_w`, scaled by the curriculum factor :math:`c \\in (0, 1]` (``noise_scale``, written by
:func:`~.curriculums.signal_noise`). The observation is the value plus the noise folded back into [0, 1]
(reflection), so at :math:`c = 1` a value at 0 is seen in about :math:`[0, 2\\sigma]` and a value at 1 in about
:math:`[1 - 2\\sigma, 1]`, :math:`\\sigma` the total std.

The danger :math:`d` comes from the clean risk alone. Each :math:`p_h` is read as the probability of a fall within
:math:`h`, turned into the constant hazard rate that would give it, :math:`\\lambda_h = -\\ln(1 - p_h) / h`, blended
with weights :math:`w_h`, and turned back into the probability of a fall within :math:`T = 0.5` s:

.. math::  d = 1 - \\exp\\big(-T \\sum_h w_h \\lambda_h\\big)

For small :math:`p`, :math:`\\lambda_h \\approx p_h / h`, so the weights :math:`w = (1, 0.8, 0.4)` give the
importance ratio 10 : 4 : 1 the user asked for; a lone :math:`p_{0.5}` gives :math:`d = p_{0.5}`.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import EventTermCfg

EVENT = "recovery_signals"
"""Name of the signal event term in the env cfg."""
HORIZONS = (0.5, 1.0, 2.0)
"""[s] Risk horizons."""
FAULT_TYPES = ("motor", "stuck", "slip")
"""Leg-fault types, the last axis of every per-leg, per-type quantity."""
MOTOR, STUCK_TYPE, SLIP = 0, 1, 2


def leg_of(name: str) -> str:
    """Leg prefix of a joint or body name: ``FL_hip_joint`` -> ``FL``, ``LF_HAA`` -> ``LF``, ``RH_FOOT`` -> ``RH``."""
    return name.split("_")[0]


def reflect(x: torch.Tensor) -> torch.Tensor:
    """Fold ``x`` back into [0, 1] at both ends (a value pushed below 0 by the noise comes back up, and so on)."""
    x = torch.remainder(x, 2.0)
    return torch.where(x > 1.0, 2.0 - x, x)


class recovery_signals(ManagerTermBase):
    """Interval event, every policy step (after the injectors): risk and leg-fault signals per env.

    Risk, per horizon independently: while off, an event starts with rate ``risk_rate`` [1/s]; it lasts
    ``U(risk_hold_s)`` with a target ``U(risk_level)``, then the target is 0 again. Each clean :math:`p_h` follows its
    target with a lag ``risk_tau_s``. Observed: ``reflect(p + n)``, :math:`n` with ``risk_noise`` = (sigma_s, tau_s,
    sigma_l, tau_l, white std) times ``noise_scale``.

    Leg fault, per leg and type: the clean ground truth :attr:`real`. The displayed level follows (lag ``leg_tau_s``)
    a target of ``U(active_level)`` per fault while the fault is on (a detector's confidence), else 0, raised to
    ``U(plateau_level)`` during a plateau: a random (leg, type) hovers in the middle for ``U(plateau_s)``, with rate
    ``plateau_rate`` [1/s] per env, whatever the truth. Observed: ``reflect(level + n)``, :math:`n` with
    ``leg_noise``.

    :attr:`ended` (N, legs, types) marks the step a real fault ended (motor healthy again, foot pulled free, slip
    over), for the recovery bonus. ``fixed_risk`` (play) holds the clean risk.

    With ``gp_path`` the risk is the gated GP of the live state instead of the events; ``gp_events`` takes the larger of
    it and the random events. With ``fault_risk`` there are no random events: :math:`p_{0.5}` follows the injected
    faults (up with ``risk_tau_s``, down with ``risk_decay_s``) and the other horizons stay 0.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        n, dev = env.num_envs, env.device
        self.legs = [leg_of(f) for f in cfg.params["feet"]]
        """Leg order of every per-leg quantity: the order of ``feet``."""
        shape = (n, len(self.legs), len(FAULT_TYPES))
        self.weights = torch.tensor(cfg.params.get("horizon_weights", (1.0, 0.8, 0.4)), device=dev)
        self.horizons = torch.tensor(HORIZONS, device=dev)
        self.risk = torch.zeros(n, len(HORIZONS), device=dev)
        """Clean risk :math:`(p_{0.5}, p_1, p_2)`; the rewards use it."""
        self.risk_target = torch.zeros_like(self.risk)
        self.risk_until = torch.zeros(n, len(HORIZONS), dtype=torch.long, device=dev)
        self.risk_noise = torch.zeros(2, *self.risk.shape, device=dev)
        """Fast and slow OU noise of the observed risk."""
        self.risk_seen = torch.zeros_like(self.risk)
        """Observed risk."""
        self.exposure = torch.zeros(n, device=dev)
        """Accumulated fault exposure in [0, 1] (``exposure_tau_s``): every active (leg, fault) raises it, it decays
        slowly without one. Rewards and critic only."""
        self.real = torch.zeros(shape, dtype=torch.bool, device=dev)
        """Ground-truth faults this step; the rewards use it."""
        self.ended = torch.zeros_like(self.real)
        """Real faults that ended this step."""
        self.confidence = torch.zeros(shape, device=dev)
        """Level the displayed signal approaches while the fault is on, drawn at its start."""
        self.plateau = torch.zeros(shape, device=dev)
        self.plateau_until = torch.zeros(shape, dtype=torch.long, device=dev)
        self.level = torch.zeros(shape, device=dev)
        """Displayed leg-fault level before the noise."""
        self.leg_noise = torch.zeros(2, *shape, device=dev)
        """Fast and slow OU noise of the observed leg-fault signals."""
        self.leg_seen = torch.zeros(shape, device=dev)
        """Observed leg-fault signal."""
        self._motor_leg = None
        self._stuck_leg = None
        self.risk_std = torch.zeros_like(self.risk)
        """GP risk std (``gp_path`` only), else 0."""
        self.gp_risk = torch.zeros_like(self.risk)
        """Gated GP risk (``gp_path`` only)."""
        self.event_risk = torch.zeros_like(self.risk)
        """Random-event risk next to the GP (``gp_events`` only)."""
        self.gp = None
        if cfg.params.get("gp_path"):
            from .gp_risk import GPRisk  # noqa: PLC0415

            self.gp = GPRisk(cfg.params["gp_path"], env, list(cfg.params["feet"]))

    # -- helpers
    def _rand(self, *size: int) -> torch.Tensor:
        return torch.rand(*size, device=self.device)

    def _ou(self, noise: torch.Tensor, sigma: float, tau: float, dt: float) -> None:
        """One Ornstein-Uhlenbeck step in place: mean 0, stationary std ``sigma``, time constant ``tau``."""
        a = math.exp(-dt / tau)
        noise.mul_(a).add_(sigma * math.sqrt(1.0 - a * a) * torch.randn_like(noise))

    def _noise(self, buf: torch.Tensor, spec: tuple[float, ...], scale: float, dt: float) -> torch.Tensor:
        """:math:`c (n_s + n_l + n_w)`: ``buf`` holds the fast and slow OU states, ``spec`` = (sigma_s, tau_s,
        sigma_l, tau_l, white std)."""
        sigma_s, tau_s, sigma_l, tau_l, white = spec
        self._ou(buf[0], sigma_s, tau_s, dt)
        self._ou(buf[1], sigma_l, tau_l, dt)
        return scale * (buf[0] + buf[1] + white * torch.randn_like(buf[0]))

    def _maps(self, env: ManagerBasedRLEnv) -> None:
        """Leg index of every motor-actuator column and of every stuck-injector foot (built once, checked)."""
        names = env.event_manager.active_terms
        names = [x for v in names.values() for x in v] if isinstance(names, dict) else names
        params = self.cfg.params
        self._motor_leg = torch.empty(0, dtype=torch.long, device=self.device)
        if params.get("motor_event") in names:
            motor = env.event_manager.get_term_cfg(params["motor_event"]).func
            joints = [leg_of(j) for j in motor.actuator.joint_names]
            assert set(joints) <= set(self.legs), f"joint legs {set(joints)} not in {self.legs}"
            self._motor_leg = torch.tensor([self.legs.index(j) for j in joints], device=self.device)
        if params.get("stuck_event") in names:
            stuck = env.event_manager.get_term_cfg(params["stuck_event"]).func
            feet = [leg_of(f) for f in stuck.stuck_cfg.feet]
            assert feet == self.legs, f"stuck feet {feet} differ from the signal legs {self.legs}"
            self._stuck_leg = torch.tensor([self.legs.index(f) for f in feet], device=self.device)

    def real_faults(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        """(N, legs, types) bool: the leg has a weakened motor, a stuck foot or a slipping foot now."""
        if self._motor_leg is None:
            self._maps(env)
        params = self.cfg.params
        out = torch.zeros_like(self.real)
        if len(self._motor_leg) > 0:
            motor = env.event_manager.get_term_cfg(params["motor_event"]).func
            # (N, columns) weak joints -> (N, legs): any weak joint of the leg
            one_hot = torch.nn.functional.one_hot(self._motor_leg, len(self.legs)).float()
            out[:, :, MOTOR] = ((motor.actuator.health < 1.0).float() @ one_hot) > 0
        if self._stuck_leg is not None:
            from isaaclab_tasks.forge.fault_injector.foot_stuck import STUCK  # noqa: PLC0415

            stuck = env.event_manager.get_term_cfg(params["stuck_event"]).func
            rows = (stuck.state == STUCK).nonzero().squeeze(-1)
            out[rows, self._stuck_leg[stuck.foot[rows]], STUCK_TYPE] = True
        if params.get("slip_event"):
            out[:, :, SLIP] = env.event_manager.get_term_cfg(params["slip_event"]).func.active
        return out

    def danger(self) -> torch.Tensor:
        """Clean danger :math:`d` per env, from the clean risk alone (module doc)."""
        hazard = -torch.log1p(-self.risk.clamp(max=0.999)) / self.horizons
        return 1.0 - torch.exp(-HORIZONS[0] * (self.weights * hazard).sum(dim=1))

    def fault(self) -> torch.Tensor:
        """Ground truth :math:`g_{i,k}` as floats, shape ``(N, legs, types)``."""
        return self.real.float()

    def flagged(self) -> torch.Tensor:
        """Per leg, 1 if it has any real fault, shape ``(N, legs)``."""
        return self.real.any(dim=2).float()

    # -- manager hooks
    def reset(self, env_ids=None):
        ids = torch.arange(self.num_envs, device=self.device)[env_ids if env_ids is not None else slice(None)]
        bufs = (self.risk, self.risk_std, self.gp_risk, self.event_risk, self.risk_target, self.risk_seen)
        for buf in (*bufs, self.confidence, self.plateau):
            buf[ids] = 0.0
        self.level[ids] = 0.0
        self.exposure[ids] = 0.0
        self.leg_seen[ids] = 0.0
        self.risk_noise[:, ids] = 0.0
        self.leg_noise[:, ids] = 0.0
        self.risk_until[ids] = 0
        self.plateau_until[ids] = 0
        self.real[ids] = False
        self.ended[ids] = False
        if self.cfg.params.get("fixed_risk") is not None:
            self.risk[ids] = self.risk_target[ids] = torch.tensor(self.cfg.params["fixed_risk"], device=self.device)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids,
        feet: list[str],
        horizon_weights: tuple[float, float, float] = (1.0, 0.8, 0.4),
        risk_rate: float = 0.15,
        risk_hold_s: tuple[float, float] = (0.5, 3.0),
        risk_level: tuple[float, float] = (0.1, 1.0),
        risk_tau_s: float = 0.2,
        risk_noise: tuple[float, ...] = (0.14, 0.05, 0.14, 1.0, 0.05),
        active_level: tuple[float, float] = (0.6, 1.0),
        plateau_rate: float = 0.1,
        plateau_level: tuple[float, float] = (0.3, 0.6),
        plateau_s: tuple[float, float] = (0.5, 2.0),
        leg_tau_s: float = 0.1,
        leg_noise: tuple[float, ...] = (0.1, 0.05, 0.1, 1.0, 0.04),
        noise_scale: float = 1.0,
        motor_event: str | None = "motor_fault",
        stuck_event: str | None = "foot_stuck",
        slip_event: str | None = "slip",
        fixed_risk: list[float] | None = None,
        gp_path: str | None = None,
        gp_trust_ratio: float = 0.6,
        gp_decay_s: float = 1.0,
        gp_events: bool = False,
        fault_risk: bool = False,
        risk_decay_s: float = 1.0,
        exposure_tau_s: tuple[float, float] = (2.0, 3.0),
    ) -> None:
        dt, step = env.step_dt, env.episode_length_buf
        n = self.num_envs
        real = self.real_faults(env)
        # exposure e: up with (active faults) / exposure_tau_s[0] towards 1 (one slipping foot 0.63 at 2 s, four at
        # 0.5 s), down with exposure_tau_s[1] without a fault (the user, 2026-12-10)
        count = real.sum(dim=(1, 2)).float()
        up, down = exposure_tau_s
        target = (count > 0).float()
        rate = torch.where(count > 0, dt * count / up, torch.full_like(count, dt / down))
        self.exposure += rate.clamp(max=1.0) * (target - self.exposure)

        def events(risk: torch.Tensor) -> None:
            """Independent random events per horizon, ``risk`` follows their target in place."""
            off = step.unsqueeze(1) >= self.risk_until
            self.risk_target[off] = 0.0
            start = off & (self._rand(n, len(HORIZONS)) < risk_rate * dt)
            if start.any():
                k = int(start.sum())
                lo, hi = risk_level
                self.risk_target[start] = lo + (hi - lo) * self._rand(k)
                lo, hi = risk_hold_s
                hold = ((lo + (hi - lo) * self._rand(k)) / dt).round().long().clamp(min=1)
                self.risk_until[start] = step.unsqueeze(1).expand_as(start)[start] + hold
            risk += min(dt / risk_tau_s, 1.0) * (self.risk_target - risk)

        # risk: independent events per horizon (clean), then the observed copy
        if fixed_risk is not None:
            self.risk[:] = self.risk_target[:] = torch.tensor(fixed_risk, device=self.device)
        elif fault_risk:
            # tied to the injected faults (w10 Q3): p_0.5 rises to 1 with risk_tau_s while any fault is on and falls
            # to 0 with risk_decay_s after it; p_1 = p_2 = 0, so d = p_0.5 (module doc)
            on = real.any(dim=2).any(dim=1)
            rate = dt / torch.where(on, risk_tau_s, risk_decay_s)
            self.risk[:, 0] += rate.clamp(max=1.0) * (on.float() - self.risk[:, 0])
        elif self.gp is not None:
            # GP of the live state (no lag: the policy sees a 0.2 s history); 0 on the first two steps after a reset,
            # whose contact buffers are not yet filled
            mean, std = self.gp(env)
            # the GP saw only the default walker under a 1-1.5 m/s command: there, slow under that command meant a
            # stall, so a robot that slows on purpose reads risky, the command stays cut and standing pays
            # (direct_anymal_d_gp latched at 24,300: d > 0.75 on 85 % of easy-terrain steps, no falls). Off its data
            # (speed along the raw command below gp_trust_ratio of it) the risk may fall with the GP but not stay up:
            # it decays with gp_decay_s.
            raw = env.command_manager.get_term("base_velocity").raw_command[:, :2]
            vel = getattr(env.scene["robot"].data.root_lin_vel_b, "torch", env.scene["robot"].data.root_lin_vel_b)
            speed = raw.norm(dim=1).clamp(min=0.1)
            trusted = ((vel[:, :2] * raw).sum(dim=1) / speed.square() > gp_trust_ratio).unsqueeze(1)
            held = torch.minimum(mean, self.gp_risk * math.exp(-dt / gp_decay_s))
            fresh = (step < 2).unsqueeze(1)
            self.gp_risk = torch.where(fresh, 0.0, torch.where(trusted, mean, held))
            self.risk_std = torch.where(fresh, 0.0, std)
            self.risk = self.gp_risk
            if gp_events:
                # the gated GP is rarely high and drops within ~gp_decay_s of slowing, so "high risk -> stop" is never
                # learned (gate_<robot>_gp, 12-07); random events (ungated, 1-4 s) on top teach it
                events(self.event_risk)
                self.risk = torch.maximum(self.gp_risk, self.event_risk)
        else:
            events(self.risk)
        self.risk_seen = reflect(self.risk + self._noise(self.risk_noise, risk_noise, noise_scale, dt))
        # leg faults: ground truth, then the detector-like displayed level, then the observed copy
        self.ended = self.real & ~real
        began = real & ~self.real
        self.real = real
        if began.any():
            lo, hi = active_level
            self.confidence[began] = lo + (hi - lo) * self._rand(int(began.sum()))
        start = (self._rand(n) < plateau_rate * dt).nonzero().squeeze(-1)
        if len(start) > 0:
            leg = torch.randint(len(self.legs), (len(start),), device=self.device)
            kind = torch.randint(len(FAULT_TYPES), (len(start),), device=self.device)
            lo, hi = plateau_level
            self.plateau[start, leg, kind] = lo + (hi - lo) * self._rand(len(start))
            lo, hi = plateau_s
            length = ((lo + (hi - lo) * self._rand(len(start))) / dt).round().long().clamp(min=1)
            self.plateau_until[start, leg, kind] = step[start] + length
        plateau = torch.where(step[:, None, None] < self.plateau_until, self.plateau, 0.0)
        target = torch.maximum(torch.where(self.real, self.confidence, 0.0), plateau)
        self.level += min(dt / leg_tau_s, 1.0) * (target - self.level)
        self.leg_seen = reflect(self.level + self._noise(self.leg_noise, leg_noise, noise_scale, dt))


def _signals(env: ManagerBasedRLEnv, event_name: str = EVENT) -> recovery_signals:
    return env.event_manager.get_term_cfg(event_name).func


def danger(env: ManagerBasedRLEnv, event_name: str = EVENT) -> torch.Tensor:
    """Clean danger :math:`d` per env, shape ``(N,)``."""
    return _signals(env, event_name).danger()


def risk_obs(env: ManagerBasedRLEnv, event_name: str = EVENT) -> torch.Tensor:
    """Observation: the noisy :math:`(p_{0.5}, p_1, p_2)`, shape ``(N, 3)``."""
    return _signals(env, event_name).risk_seen


def risk_clean_obs(env: ManagerBasedRLEnv, event_name: str = EVENT) -> torch.Tensor:
    """Critic-only observation: the clean :math:`(p_{0.5}, p_1, p_2)` the rewards read, shape ``(N, 3)``."""
    return _signals(env, event_name).risk


def exposure_obs(env: ManagerBasedRLEnv, event_name: str = EVENT) -> torch.Tensor:
    """Critic-only observation: the accumulated fault exposure, shape ``(N, 1)``."""
    return _signals(env, event_name).exposure.unsqueeze(1)


def risk_std_obs(env: ManagerBasedRLEnv, event_name: str = EVENT) -> torch.Tensor:
    """Observation: the GP risk std per horizon, shape ``(N, 3)`` (zeros without ``gp_path``)."""
    return _signals(env, event_name).risk_std


def danger_share(env: ManagerBasedRLEnv, env_ids, threshold: float = 0.5, event_name: str = EVENT) -> float:
    """Curriculum term used as a logger: share of robots with :math:`d >` ``threshold`` this step (how often risky
    states occur; with the GP risk the policy can drive it, so watch it)."""
    return float((_signals(env, event_name).danger() > threshold).float().mean())


def leg_obs(env: ManagerBasedRLEnv, event_name: str = EVENT) -> torch.Tensor:
    """Observation: the noisy leg-fault signals, legs in ``feet`` order, types (motor, stuck, slip) inner,
    shape ``(N, 12)``."""
    return _signals(env, event_name).leg_seen.flatten(1)
