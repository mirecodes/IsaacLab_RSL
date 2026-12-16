# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Fall risk from the snapshot GP (``scripts/forge/state_est/gp.py``, report
``results/reports/state_est/20261205_fail_risk_gp``), evaluated on the live robot state every policy step.

Inference only, copied from ``gp.py`` (``SVGP.forward``, ``prob_mean_std``) with the parts that do not depend on the
input computed once at load. For each horizon :math:`t`, inducing inputs :math:`Z`, kernel :math:`k` (ARD RBF),
whitened posterior :math:`u = L_z v`, :math:`v \\sim N(m, S)`, :math:`S = L_q L_q^T`:

.. math::
    \\mu(x) = c + k_{xz} L_z^{-T} m, \\qquad
    \\sigma^2(x) = k_{xx} - k_{xz} L_z^{-T} (I - S) L_z^{-1} k_{zx}

and the probability mean and std of :math:`\\mathrm{sigmoid}(f)`, :math:`f \\sim N(\\mu, \\sigma^2)`, by 20-point
Gauss-Hermite quadrature.

The 55 features follow ``snapshots.py`` and ``collect.py``: base linear and angular velocity (base frame), projected
gravity, joint positions minus the default, joint velocities, applied torques, the raw command (v_x, omega_z), foot
contact-force magnitudes and contact flags (> 1 N). The names are checked against the model's at load.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

GH_X, GH_W = (torch.tensor(a, dtype=torch.float32) for a in np.polynomial.hermite.hermgauss(20))
GH_W = GH_W / math.sqrt(math.pi)


class GPRisk:
    """Loads ``model.pt`` of ``gp.py`` and maps the env state to the probability mean and std, shape ``(N, 3)``."""

    def __init__(self, path: str, env: ManagerBasedRLEnv, feet: list[str], command_name: str = "base_velocity"):
        dev = env.device
        ck = torch.load(path, map_location=dev, weights_only=False)
        s = {k: v.to(dev).float() for k, v in ck["state"].items()}
        t, m, _ = s["z"].shape
        self.ls = s["log_ls"].exp()  # [T, 1, D]
        self.zs = s["z"] / self.ls  # [T, M, D]
        self.os = s["log_os"].exp()  # [T]
        self.c = s["c"]
        kzz = self._k(self.zs) + 1e-3 * self.os[:, None, None] * torch.eye(m, device=dev)
        lz = torch.linalg.cholesky(kzz)
        eye = torch.eye(m, device=dev).expand(t, m, m)
        lz_inv = torch.linalg.solve_triangular(lz, eye, upper=False)  # L_z^{-1}
        lq = torch.tril(s["l_raw"], -1) + torch.diag_embed(
            torch.nn.functional.softplus(torch.diagonal(s["l_raw"], dim1=1, dim2=2)) + 1e-5
        )
        self.alpha = (lz_inv.transpose(1, 2) @ s["m"][..., None]).squeeze(-1)  # [T, M]
        self.b = lz_inv.transpose(1, 2) @ (eye - lq @ lq.transpose(1, 2)) @ lz_inv  # [T, M, M]
        self.mean = torch.as_tensor(np.asarray(ck["mean"]), dtype=torch.float32, device=dev)
        self.std = torch.as_tensor(np.asarray(ck["std"]), dtype=torch.float32, device=dev)
        self.horizons = [float(h) for h in ck["horizons"]]

        self.robot = env.scene["robot"]
        self.sensor = env.scene.sensors["contact_forces"]
        self.foot_ids = self.sensor.find_bodies(feet, preserve_order=True)[0]
        self.command_name = command_name
        joints = list(self.robot.joint_names)
        names = (
            [f"{q}_{a}" for q in ("lin_vel_b", "ang_vel_b", "gravity_b") for a in "xyz"]
            + [f"{q}_{j}" for q in ("joint_pos", "joint_vel", "torque") for j in joints]
            + ["command_vx", "command_wz"]
            + [f"force_norm_{f}" for f in feet]
            + [f"contact_{f}" for f in feet]
        )
        model_names = [str(n) for n in ck["names"]]
        assert names == model_names, f"GP features differ from the env's:\n{model_names}\n{names}"

    def _k(self, a: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        """RBF kernel on inputs already divided by the length scales: [T, A, D] x [T, B, D] -> [T, A, B]."""
        b = a if b is None else b
        sq = (a.square().sum(-1)[..., None] + b.square().sum(-1)[..., None, :] - 2 * a @ b.transpose(1, 2)).clamp(min=0)
        return self.os[:, None, None] * torch.exp(-0.5 * sq)

    def features(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        """Raw features [N, 55] as ``snapshots.py`` builds them from ``collect.py``'s records."""
        d = self.robot.data
        forces = self.sensor.data.net_forces_w
        forces = (forces if forces is not None else self.sensor.data.net_normal_forces_w)[:, self.foot_ids]
        force_norm = forces.norm(dim=-1)
        # the raw command: get_command is (1 - d) v_cmd here, which would feed the risk back into its own input
        cmd = env.command_manager.get_term(self.command_name).raw_command
        return torch.cat(
            [
                d.root_lin_vel_b,
                d.root_ang_vel_b,
                d.projected_gravity_b,
                d.joint_pos - d.default_joint_pos,
                d.joint_vel,
                d.applied_torque,
                cmd[:, [0, 2]],
                force_norm,
                (force_norm > 1.0).float(),
            ],
            dim=1,
        )

    @torch.no_grad()
    def __call__(self, env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor]:
        x = ((self.features(env) - self.mean) / self.std).clamp(-10.0, 10.0)
        xs = x.unsqueeze(0) / self.ls  # [T, N, D]
        kxz = self._k(xs, self.zs)  # [T, N, M]
        mu = self.c[:, None] + (kxz @ self.alpha[..., None]).squeeze(-1)  # [T, N]
        var = (self.os[:, None] - ((kxz @ self.b) * kxz).sum(-1)).clamp(min=1e-6)  # [T, N]
        f = mu[..., None] + (2 * var[..., None]).sqrt() * GH_X.to(x.device)
        p = torch.sigmoid(f)
        w = GH_W.to(x.device)
        mean = (p * w).sum(-1)
        std = ((p.square() * w).sum(-1) - mean.square()).clamp(min=0).sqrt()
        return mean.T, std.T
