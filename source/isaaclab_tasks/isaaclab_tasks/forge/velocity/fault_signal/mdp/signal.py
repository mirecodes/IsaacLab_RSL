# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Random fault signal, the reward scaling it drives, and the tilt-and-contact fall termination.

The signal :math:`s \\in [0, 1]` is not tied to any real fault (the user, 2026-11-30): it is drawn at random so that
the policy's reaction to it can be watched. The rewards for moving shrink and the reward for not falling grows in
proportion to :math:`s`.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import EventTermCfg


class random_fault_signal(ManagerTermBase):
    """Interval event (every policy step): a random signal :math:`s` per env, smoothed.

    At every reset and then every ``U(hold_s)`` seconds a new target is drawn: 0 with probability ``p_zero``, else
    ``U(0, 1)``. The signal follows its target with a first-order lag of time constant ``tau_s``,
    :math:`s \\leftarrow s + (\\Delta t / \\tau)(s^{\\ast} - s)`; at a reset it starts at the target. ``fixed``
    (play, e.g. ``env.events.fault_signal.params.fixed=0.5``) holds every env at that value instead.

    ``from_faults`` (``-Real`` tasks) replaces the random targets by the env's real fault, read from the injectors
    every step: :math:`1 - h` of an active motor fault (power out: 1) and 1 while a foot is stuck, the larger of
    the two; 0 without a fault. ``binary`` makes it 1 for any active fault.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        n = env.num_envs
        self.value = torch.zeros(n, device=env.device)
        """Current signal :math:`s`."""
        self.target = torch.zeros(n, device=env.device)
        self.next_draw = torch.zeros(n, dtype=torch.long, device=env.device)
        """Episode step of the next target draw."""

    def _draw(self, ids: torch.Tensor, now: torch.Tensor, p_zero: float, hold_s: tuple[float, float]) -> None:
        k, dt = len(ids), self._env.step_dt
        u = torch.rand(k, device=self.device)
        self.target[ids] = torch.where(torch.rand(k, device=self.device) < p_zero, 0.0, u)
        hold = hold_s[0] + (hold_s[1] - hold_s[0]) * torch.rand(k, device=self.device)
        self.next_draw[ids] = now + (hold / dt).round().long().clamp(min=1)

    def reset(self, env_ids=None):
        ids = torch.arange(self.num_envs, device=self.device)[env_ids if env_ids is not None else slice(None)]
        params = self.cfg.params
        # the episode counter of these envs restarts at 0
        self._draw(ids, torch.zeros_like(ids), params.get("p_zero", 0.5), params.get("hold_s", (2.0, 6.0)))
        if params.get("from_faults"):
            self.target[ids] = 0.0
        self.value[ids] = self.target[ids]
        if params.get("fixed") is not None:
            self.value[ids] = self.target[ids] = float(params["fixed"])

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids,
        p_zero: float = 0.5,
        hold_s: tuple[float, float] = (2.0, 6.0),
        tau_s: float = 0.25,
        fixed: float | None = None,
        from_faults: bool = False,
        binary: bool = False,
    ) -> None:
        if fixed is not None:
            self.value[:] = self.target[:] = float(fixed)
            return
        if from_faults:
            level = real_fault_level(env)
            self.target[:] = (level > 0).float() if binary else level
        else:
            due = (env.episode_length_buf >= self.next_draw).nonzero().squeeze(-1)
            if len(due) > 0:
                self._draw(due, env.episode_length_buf[due], p_zero, hold_s)
        self.value += min(env.step_dt / tau_s, 1.0) * (self.target - self.value)


def real_fault_level(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Per env: :math:`1 - h` of an active motor fault (``motor_fault`` event), 1 while a foot is stuck
    (``foot_stuck`` event), the larger of the two; 0 without a fault or without the injectors."""
    level = torch.zeros(env.num_envs, device=env.device)
    terms = env.event_manager.active_terms
    terms = [name for names in terms.values() for name in names] if isinstance(terms, dict) else terms
    step = env.episode_length_buf
    if "motor_fault" in terms:
        motor = env.event_manager.get_term_cfg("motor_fault").func
        active = (motor.fault_type > 0) & (motor.onset_step >= 0) & (step >= motor.onset_step)
        level = torch.where(active, 1.0 - motor.severity, level)
    if "foot_stuck" in terms:
        from isaaclab_tasks.forge.fault_injector.foot_stuck import STUCK

        level = torch.where(env.event_manager.get_term_cfg("foot_stuck").func.state == STUCK, 1.0, level)
    return level


def _signal(env: ManagerBasedRLEnv, event_name: str) -> torch.Tensor:
    return env.event_manager.get_term_cfg(event_name).func.value


def fault_signal(env: ManagerBasedRLEnv, event_name: str = "fault_signal") -> torch.Tensor:
    """Observation: the signal :math:`s`, shape ``(N, 1)``."""
    return _signal(env, event_name).unsqueeze(1)


def signal_scaled(
    env: ManagerBasedRLEnv,
    term_func,
    term_params: dict,
    gain: float,
    bias: float = 1.0,
    event_name: str = "fault_signal",
) -> torch.Tensor:
    """Reward ``term_func(env, **term_params)`` times :math:`b + g\\, s` (``bias`` :math:`b`, ``gain`` :math:`g`).

    The reward manager does not resolve :class:`SceneEntityCfg` values nested in ``term_params``; the wrapped terms
    here (velocity tracking, alive, termination) take none.
    """
    return term_func(env, **term_params) * (bias + gain * _signal(env, event_name))


def steady_base_rate(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    """:math:`\\exp(-(\\omega_x^2 + \\omega_y^2) / \\sigma^2)`: 1 when the base does not roll or pitch."""
    ang = env.scene["robot"].data.root_ang_vel_b
    ang = getattr(ang, "torch", ang)
    return torch.exp(-(ang[:, :2] ** 2).sum(dim=1) / std**2)


def level_base(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    """:math:`\\exp(-(g_x^2 + g_y^2) / \\sigma^2)` of the projected gravity: 1 when the base is level."""
    grav = env.scene["robot"].data.projected_gravity_b
    grav = getattr(grav, "torch", grav)
    return torch.exp(-(grav[:, :2] ** 2).sum(dim=1) / std**2)


def still_base(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    """:math:`\\exp(-(v_x^2 + v_y^2) / \\sigma^2)` of the base velocity in the base frame: 1 when the base does not
    move horizontally."""
    vel = env.scene["robot"].data.root_lin_vel_b
    vel = getattr(vel, "torch", vel)
    return torch.exp(-(vel[:, :2] ** 2).sum(dim=1) / std**2)


def terminated_by(env: ManagerBasedRLEnv, term_name: str) -> torch.Tensor:
    """1 on the step the termination term ``term_name`` fired, else 0 (``is_terminated_term`` is a class term and
    cannot be wrapped by :func:`signal_scaled`)."""
    return env.termination_manager.get_term(term_name).float()


def fall_tilt_contact(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float = 1.0, tilt_deg: float = 45.0
) -> torch.Tensor:
    """Fall: base tilt (angle of the base z axis to the world z axis) above ``tilt_deg`` while the bodies of
    ``sensor_cfg`` touch the terrain (net normal contact force above ``threshold`` [N] in the sensor history, as
    :func:`isaaclab.envs.mdp.illegal_contact`)."""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w_history
    forces = getattr(forces, "torch", forces)
    contact = (forces[:, :, sensor_cfg.body_ids].norm(dim=-1).amax(dim=1) > threshold).any(dim=1)
    gravity = env.scene["robot"].data.projected_gravity_b
    gravity = getattr(gravity, "torch", gravity)
    return contact & (-gravity[:, 2] < math.cos(math.radians(tilt_deg)))
