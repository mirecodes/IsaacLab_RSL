# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sparse variational GP classifier of the fail risk within 0.5 / 1 / 2 s from one state snapshot (2026-12-05).

One independent GP per horizon (batched): constant mean, ARD RBF kernel, ``--inducing`` whitened inducing points,
Bernoulli likelihood with a logistic link, ELBO by Gauss-Hermite quadrature, minibatch Adam (SVGP, Hensman et al.
2015). Plain torch: the container has no gpytorch. The output per horizon is the posterior mean and std of the
probability ``sigmoid(f)`` over the latent ``f ~ N(mu, var)``; the std is the model's uncertainty, not the Bernoulli
spread ``p (1 - p)``.

Input: ``snapshots.py``'s npz. Writes ``<out>/model.pt`` (load with :func:`load`, then :func:`predict`),
``<out>/metrics.json`` and prints the evaluation (overall and per set, logistic-regression baseline, std checks)::

    python scripts/forge/state_est/gp.py logs/state_est/v4/a2/snapshots.npz logs/state_est/v4/a2/gp
    python scripts/forge/state_est/gp.py --selftest
"""

import argparse
import json
import math
import os

import numpy as np
import torch

GH_X, GH_W = (torch.tensor(a, dtype=torch.float32) for a in np.polynomial.hermite.hermgauss(20))
GH_W = GH_W / math.sqrt(math.pi)


class SVGP(torch.nn.Module):
    """``T`` independent sparse variational GPs on the same ``D`` inputs."""

    def __init__(self, z: torch.Tensor, tasks: int):
        super().__init__()
        m, d = z.shape
        self.z = torch.nn.Parameter(z.expand(tasks, m, d).clone())
        self.log_ls = torch.nn.Parameter(torch.full((tasks, 1, d), math.log(math.sqrt(d))))
        self.log_os = torch.nn.Parameter(torch.zeros(tasks))
        self.c = torch.nn.Parameter(torch.zeros(tasks))
        self.m = torch.nn.Parameter(torch.zeros(tasks, m))
        self.l_raw = torch.nn.Parameter(torch.eye(m).expand(tasks, m, m).clone())

    def kern(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        ls = self.log_ls.exp()
        a, b = a / ls, b / ls
        # explicit squared distance: cdist's gradient is undefined at zero distance (z against z)
        sq = (a.square().sum(-1)[..., None] + b.square().sum(-1)[..., None, :] - 2 * a @ b.transpose(1, 2)).clamp(min=0)
        return self.log_os.exp()[:, None, None] * torch.exp(-0.5 * sq)

    def chol_q(self) -> torch.Tensor:
        lq = torch.tril(self.l_raw, -1)
        return lq + torch.diag_embed(torch.nn.functional.softplus(torch.diagonal(self.l_raw, dim1=1, dim2=2)) + 1e-5)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x [B, D] -> latent mean and variance [T, B]."""
        t, m, _ = self.z.shape
        kzz = self.kern(self.z, self.z) + 1e-3 * self.log_os.exp()[:, None, None] * torch.eye(m, device=x.device)
        lz = torch.linalg.cholesky(kzz)
        a = torch.linalg.solve_triangular(lz, self.kern(self.z, x.expand(t, *x.shape)), upper=False)  # [T, M, B]
        mu = self.c[:, None] + (a * self.m[:, :, None]).sum(1)
        var = self.log_os.exp()[:, None] - a.square().sum(1) + (self.chol_q().transpose(1, 2) @ a).square().sum(1)
        return mu, var.clamp(min=1e-6)

    def kl(self) -> torch.Tensor:
        lq = self.chol_q()
        m = lq.shape[-1]
        logdet = 2 * torch.log(torch.diagonal(lq, dim1=1, dim2=2)).sum(1)
        return 0.5 * (lq.square().sum((1, 2)) + self.m.square().sum(1) - m - logdet).sum()


def gh(mu: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
    """Quadrature points of f ~ N(mu, var): [..., 20]."""
    return mu[..., None] + (2 * var[..., None]).sqrt() * GH_X.to(mu.device)


def prob_mean_std(mu: torch.Tensor, var: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    p = torch.sigmoid(gh(mu, var))
    w = GH_W.to(mu.device)
    mean = (p * w).sum(-1)
    return mean, ((p.square() * w).sum(-1) - mean.square()).clamp(min=0).sqrt()


def fit(x, y, inducing=512, steps=20000, batch=2048, lr=0.01, device="cpu", log_every=1000, seed=0):
    """x [N, D] normalized float32, y [N, T] 0/1 -> trained SVGP."""
    g = torch.Generator().manual_seed(seed)
    n = len(x)
    pos, neg = np.flatnonzero(y[:, -1]), np.flatnonzero(y[:, -1] == 0)
    k = min(inducing // 2, len(pos))
    z_idx = np.concatenate([pos[torch.randperm(len(pos), generator=g)[:k].numpy()],
                            neg[torch.randperm(len(neg), generator=g)[: inducing - k].numpy()]])
    model = SVGP(torch.tensor(x[z_idx]), y.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    xt, yt = torch.tensor(x), torch.tensor(y, dtype=torch.float32)
    w = GH_W.to(device)
    for step in range(1, steps + 1):
        idx = torch.randint(n, (batch,), generator=g)
        xb, yb = xt[idx].to(device), yt[idx].to(device).T[..., None]  # [T, B, 1]
        mu, var = model(xb)
        f = gh(mu, var)
        ll = ((yb * torch.nn.functional.logsigmoid(f) + (1 - yb) * torch.nn.functional.logsigmoid(-f)) * w).sum(-1)
        loss = -(ll.sum() * n / batch - model.kl()) / n
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % log_every == 0 or step == 1:
            print(f"step {step}: loss {loss.item():.4f}, kl/n {model.kl().item() / n:.4f}", flush=True)
    return model


@torch.no_grad()
def predict_raw(model, x: np.ndarray, device="cpu", batch=8192) -> dict:
    out = {k: [] for k in ("p_mean", "p_std", "f_mean", "f_std")}
    for s in range(0, len(x), batch):
        mu, var = model(torch.tensor(x[s : s + batch]).to(device))
        pm, ps = prob_mean_std(mu, var)
        for k, v in zip(out, (pm, ps, mu, var.sqrt())):
            out[k].append(v.T.cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def load(path: str, device="cpu") -> dict:
    """Load ``model.pt``: a dict with ``model``, ``mean``, ``std``, ``names``, ``horizons``."""
    ck = torch.load(path, map_location=device, weights_only=False)
    t, m, d = ck["state"]["z"].shape
    model = SVGP(torch.zeros(m, d), t).to(device)
    model.load_state_dict(ck["state"])
    return {**ck, "model": model.eval()}


def predict(bundle: dict, features: np.ndarray, device="cpu") -> tuple[np.ndarray, np.ndarray]:
    """Raw snapshot features [N, 55] (``snapshots.py`` order) -> probability mean and std [N, 3] (0.5 / 1 / 2 s)."""
    x = np.clip((features - bundle["mean"]) / bundle["std"], -10, 10).astype(np.float32)
    r = predict_raw(bundle["model"], x, device)
    return r["p_mean"], r["p_std"]


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any()))


def evaluate(r: dict, y: np.ndarray, d: dict, test: np.ndarray, baseline: np.ndarray | None) -> dict:
    from sklearn.metrics import roc_auc_score

    sets, horizons = list(d["sets"]), list(d["horizons"])
    res = {}
    for k, h in enumerate(horizons):
        p, s, yy = r["p_mean"][:, k], r["p_std"][:, k], y[:, k]
        err = np.abs(yy - p)
        row = {
            "auroc": float(roc_auc_score(yy, p)),
            "brier": float(np.mean((p - yy) ** 2)),
            "nll": float(-np.mean(yy * np.log(p + 1e-7) + (1 - yy) * np.log(1 - p + 1e-7))),
            "ece": ece(p, yy),
            "pos_rate": float(yy.mean()),
            "std_mean": float(s.mean()),
            "std_err_corr": float(np.corrcoef(s, err)[0, 1]),
            "std_auroc_for_wrong": float(roc_auc_score(err > 0.5, s)) if 0 < (err > 0.5).mean() < 1 else None,
        }
        if baseline is not None:
            row["logreg_auroc"] = float(roc_auc_score(yy, baseline[:, k]))
        groups = {}
        for si, name in enumerate(sets):
            for tw in (0, 1):
                sel = (d["set"][test] == si) & (d["twin"][test] == tw)
                if not sel.any():
                    continue
                g = {"n": int(sel.sum()), "pos": int(yy[sel].sum()), "p_mean": float(p[sel].mean()),
                     "std_mean": float(s[sel].mean())}
                if 0 < yy[sel].mean() < 1:
                    g["auroc"] = float(roc_auc_score(yy[sel], p[sel]))
                groups[name + ("_twin" if tw else "")] = g
        row["groups"] = groups
        res[f"{h:g}s"] = row
        print(f"horizon {h:g} s: AUROC {row['auroc']:.3f} (logreg {row.get('logreg_auroc', float('nan')):.3f}), "
              f"Brier {row['brier']:.4f}, NLL {row['nll']:.4f}, ECE {row['ece']:.4f}, positives {row['pos_rate']:.3f}, "
              f"std mean {row['std_mean']:.4f}, corr(std, |err|) {row['std_err_corr']:.3f}, "
              f"AUROC(std -> wrong) {row['std_auroc_for_wrong']}")
        for name, g in groups.items():
            print(f"    {name:14s} n {g['n']:6d} pos {g['pos']:6d} p_mean {g['p_mean']:.3f} "
                  f"std {g['std_mean']:.4f} AUROC {g.get('auroc', float('nan')):.3f}")
    return res


def selftest() -> None:
    """Three nested discs in 2-D: accuracy > 0.9 each, and the std is larger far from the data."""
    rng = np.random.default_rng(0)
    x = rng.uniform(-2, 2, (6000, 2)).astype(np.float32)
    r = np.linalg.norm(x, axis=1)
    y = np.stack([r < rad for rad in (0.6, 0.9, 1.2)], 1).astype(np.float32)
    y = np.where(rng.random(y.shape) < 0.03, 1 - y, y)
    model = fit(x[:5000], y[:5000], inducing=64, steps=1500, batch=512, lr=0.03, log_every=500)
    out = predict_raw(model, x[5000:])
    acc = ((out["p_mean"] > 0.5) == (y[5000:] > 0.5)).mean(0)
    far = predict_raw(model, np.full((10, 2), 6.0, np.float32))
    print(f"selftest: accuracy {acc.round(3)}, std at data {out['p_std'].mean():.3f}, far {far['p_std'].mean():.3f}")
    assert (acc > 0.9).all(), acc
    assert far["p_std"].mean() > 2 * out["p_std"].mean()
    print("selftest PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", nargs="?")
    parser.add_argument("out", nargs="?")
    parser.add_argument("--inducing", type=int, default=512)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument(
        "--fall_only",
        action="store_true",
        help="Label falls only (kind 1); stalls become negatives. For the recovery policy, which fails only by"
        " falling: with stalls a robot standing still reads ~0.9 risk at 1-2 s and the risk latches.",
    )
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = dict(np.load(args.data))
    test = d["test"].astype(bool)
    x_raw, y = d["x"], d["y"].astype(np.float32)
    if args.fall_only:
        y *= (d["kind"] == 1)[:, None]
        d["y"] = y
    mean, std = x_raw[~test].mean(0), x_raw[~test].std(0) + 1e-6
    x = np.clip((x_raw - mean) / std, -10, 10).astype(np.float32)
    print(f"{len(x)} snapshots ({(~test).sum()} train, {test.sum()} test), {x.shape[1]} features, device {device}")
    model = fit(x[~test], y[~test], args.inducing, args.steps, args.batch, device=device)
    os.makedirs(args.out, exist_ok=True)
    torch.save({"state": model.state_dict(), "mean": mean, "std": std, "names": list(d["names"]),
                "horizons": list(d["horizons"])}, os.path.join(args.out, "model.pt"))
    r = predict_raw(model, x[test], device)
    baseline = None
    try:
        from sklearn.linear_model import LogisticRegression

        sub = np.flatnonzero(~test)[np.random.default_rng(0).permutation((~test).sum())[:200000]]
        baseline = np.stack([LogisticRegression(max_iter=500).fit(x[sub], y[sub, k]).predict_proba(x[test])[:, 1]
                             for k in range(y.shape[1])], 1)
    except ImportError:
        pass
    res = evaluate(r, y[test], {k: d[k] for k in ("sets", "horizons", "set", "twin")}, test, baseline)
    # off-manifold check: every feature column shuffled on its own across the test snapshots
    shuf = np.stack([np.random.default_rng(i).permutation(x[test][:, i]) for i in range(x.shape[1])], 1)
    r_shuf = predict_raw(model, shuf, device)
    res["std_test_vs_shuffled"] = [float(r["p_std"].mean()), float(r_shuf["p_std"].mean())]
    ls = model.log_ls.exp().detach().cpu().numpy()[:, 0]
    res["shortest_lengthscales"] = {f"{h:g}s": [str(d["names"][i]) for i in np.argsort(ls[k])[:10]]
                                    for k, h in enumerate(d["horizons"])}
    print(f"std mean: test {res['std_test_vs_shuffled'][0]:.4f}, columns shuffled {res['std_test_vs_shuffled'][1]:.4f}")
    print(f"shortest length scales (most relevant inputs): {res['shortest_lengthscales']}")
    with open(os.path.join(args.out, "metrics.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
