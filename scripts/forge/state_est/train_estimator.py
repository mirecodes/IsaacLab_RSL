# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train the proprioceptive state estimator on the ``collect.py`` sets of one robot and evaluate it.

Input per policy step (50 Hz), proprioception only: base angular velocity, projected gravity, joint positions (minus
the default), joint velocities, last action, command (45 values for 12 joints). A GRU reads the history; heads:

* privileged state: base linear velocity (3, MSE), foot contact (4, BCE), foot contact force |F| / (m g) (4, MSE);
* fail risk: a failure (fall or stall) within 0.5 / 1 / 2 s (3, BCE); steps after the failure are masked;
* per-foot fault: any fault (motor, slip, stuck) on that leg now (4, BCE).

Data (``--data``/<robot>_<case>/shard_*.npz): ``terrain`` failures, the fault leads (``motor``, ``slip``, ``stuck``)
and their fault-free twins (``data_nominal``). Split by shard (rounds): the last ``--test_frac`` of each set's shards is
held out. Training samples random ``--chunk`` windows; the loss skips the first ``--warmup`` steps of each window.
Evaluation runs every held-out sequence from its start. Writes ``<out>/model.pt``, ``metrics.json``, ``eval.txt``::

    euler enqueue se_train_a2 -- python scripts/forge/state_est/train_estimator.py --robot a2 \\
        --data logs/state_est/v2 --out logs/state_est/v2/estimator_a2
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

SETS = ("terrain", "terrain_ok", "motor", "slip", "stuck")
HORIZONS = (0.5, 1.0, 2.0)


def load(path: str, nominal: bool, limit: int, rng: np.random.Generator, test_frac: float):
    """Inputs, targets and masks of one set, as float16 arrays [N, L, *], split into (train, test)."""
    files = sorted(glob.glob(os.path.join(path, "shard_*.npz")))
    if not files:
        return None
    z0 = np.load(files[0])
    fields = list(z0["fields"])
    feet = list(z0["feet"])
    joints = list(z0["joint_names"])
    default = z0["default_joint_pos"].astype(np.float32)
    dt, pre = float(z0["dt"]), int(z0["pre_steps"])
    ix = lambda names: [fields.index(x) for x in names]  # noqa: E731
    obs_ix = (
        ix([f"ang_vel_b_{a}" for a in "xyz"] + [f"gravity_b_{a}" for a in "xyz"])
        + ix([f"joint_pos_{j}" for j in joints])
        + ix([f"joint_vel_{j}" for j in joints])
        + ix([f"action_{j}" for j in joints])
        + ix([f"command_{a}" for a in ("vx", "vy", "wz")])
    )
    jp = slice(6, 6 + len(joints))
    vel_ix = ix([f"lin_vel_b_{a}" for a in "xyz"])
    con_ix = ix([f"contact_{f}" for f in feet])
    frc_ix = [ix([f"foot_force_w_{f}_{a}" for a in "xyz"]) for f in feet]
    flt_ix = [ix([f"fault_{f}_{k}" for k in ("motor", "slip", "stuck")]) for f in feet]
    counts = [len(np.load(f)["env"]) for f in files]
    # held out: the last shards (rounds); with fewer than 3 shards, the last sequences of each shard
    if len(files) >= 3:
        # shards from the end until they hold test_frac of the sequences (the last shard can be a small remainder)
        n_test = next(i for i in range(1, len(files)) if sum(counts[-i:]) >= test_frac * sum(counts))
        rows = {
            "train": [(f, np.arange(c)) for f, c in zip(files[:-n_test], counts[:-n_test])],
            "test": [(f, np.arange(c)) for f, c in zip(files[-n_test:], counts[-n_test:])],
        }
    else:
        cut = [max(1, round(c * (1 - test_frac))) for c in counts]
        rows = {
            "train": [(f, np.arange(k)) for f, k in zip(files, cut)],
            "test": [(f, np.arange(k, c)) for f, k, c in zip(files, cut, counts)],
        }
    out = {}
    for part, items in rows.items():
        # subsample per shard while loading, so the full set never sits in memory
        cap = limit if part == "train" else max(limit // 4, 200)
        total = sum(len(r) for _, r in items)
        xs, ys, fails = [], [], []
        for f, r in items:
            if len(r) == 0:
                continue
            if total > cap:
                r = np.sort(rng.choice(r, max(1, round(len(r) * cap / total)), replace=False))
            z = np.load(f)
            data = z["data_nominal" if nominal else "data"][r]
            fail = z["nominal_fail_time" if nominal else "fail_time"][r].astype(np.float32)
            event = z["event_time"][r].astype(np.float32)
            # failure step inside the window (-1: none in it)
            k = np.where(fail >= 0, np.round((fail - event) / dt).astype(np.int64) + pre, -1)
            k = np.where((k >= 0) & (k < data.shape[1]), k, -1)
            x = data[:, :, obs_ix].astype(np.float32)
            x[:, :, jp] -= default
            force = np.stack([np.linalg.norm(data[:, :, c].astype(np.float32), axis=-1) for c in frc_ix], axis=-1)
            fault = np.stack([data[:, :, c].astype(np.float32).max(axis=-1) for c in flt_ix], axis=-1)
            # last two columns for evaluation masks only: speed along the command (2 s mean), tilt
            extra = data[:, :, ix(["speed_along_cmd", "tilt_deg"])].astype(np.float32)
            y = np.concatenate([data[:, :, vel_ix], data[:, :, con_ix], force, fault, extra], axis=-1).astype(
                np.float16
            )
            xs.append(x.astype(np.float16))
            ys.append(y)
            fails.append(k)
        out[part] = (np.concatenate(xs), np.concatenate(ys), np.concatenate(fails))
    return out, dt, len(feet)


def risk_targets(fail: torch.Tensor, length: int, offset: torch.Tensor, dt: float):
    """Labels [B, T, 3] (failure within h of step t) and the mask [B, T] (steps before the failure)."""
    t = offset.unsqueeze(1) + torch.arange(length, device=fail.device).unsqueeze(0)
    to_fail = (fail.unsqueeze(1) - t).float() * dt
    has = (fail >= 0).unsqueeze(1)
    labels = torch.stack([(has & (to_fail <= h)).float() for h in HORIZONS], dim=-1)
    mask = ~has | (to_fail > 0)
    return labels, mask


class Estimator(nn.Module):
    def __init__(self, n_in: int, n_feet: int, hidden: int = 256, layers: int = 2):
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, num_layers=layers, batch_first=True)
        self.trunk = nn.Sequential(nn.Linear(hidden, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU())
        self.priv = nn.Linear(128, 3 + 2 * n_feet)
        self.risk = nn.Linear(128, len(HORIZONS))
        self.fault = nn.Linear(128, n_feet)
        self.register_buffer("mean", torch.zeros(n_in))
        self.register_buffer("std", torch.ones(n_in))

    def forward(self, x, h=None):
        out, h = self.gru((x - self.mean) / self.std, h)
        z = self.trunk(out)
        return self.priv(z), self.risk(z), self.fault(z), h


def auroc(score: torch.Tensor, label: torch.Tensor) -> float:
    score, label = score.flatten().float(), label.flatten().bool()
    pos, neg = int(label.sum()), int((~label).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = torch.argsort(score)
    ranks = torch.empty_like(order, dtype=torch.float64)
    ranks[order] = torch.arange(1, len(score) + 1, device=score.device, dtype=torch.float64)
    return float((ranks[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", required=True)
    parser.add_argument("--data", required=True, help="Folder holding <robot>_<set>/ shard folders.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=4000, help="Training sequences per set (lead or twin).")
    parser.add_argument("--test_frac", type=float, default=0.15)
    parser.add_argument("--chunk", type=int, default=400, help="Training window [steps].")
    parser.add_argument("--warmup", type=int, default=100, help="Steps without loss at the window start.")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--iters", type=int, default=15000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--with_ok", action="store_true", help="Also use terrain_ok (hard-terrain windows without a failure)."
    )
    parser.add_argument("--eval_only", action="store_true", help="Load <out>/model.pt and only evaluate.")
    parser.add_argument(
        "--wait",
        type=float,
        default=0.0,
        help="Wait up to this many hours until every set is complete (a DONE file, or its summary.txt lists at least "
        "10000 terrain / 5000 fault sequences), then train on what exists.",
    )
    args = parser.parse_args()
    deadline = time.time() + 3600.0 * args.wait
    while time.time() < deadline:
        missing = []
        for s in SETS:
            folder = os.path.join(args.data, f"{args.robot}_{s}")
            need = 10000 if s == "terrain" else 5000
            if s == "terrain_ok" and not args.with_ok:
                continue
            try:
                with open(os.path.join(folder, "summary.txt")) as fh:
                    n = int(fh.read().splitlines()[1].split()[0])
            except (OSError, IndexError, ValueError):
                n = 0
            if not os.path.exists(os.path.join(folder, "DONE")) and n < need:
                missing.append(f"{s} ({n})")
        if not missing:
            break
        print(f"waiting for {', '.join(missing)}", flush=True)
        time.sleep(120)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    parts = {}
    dt = n_feet = None
    for s in SETS:
        if s == "terrain_ok" and not args.with_ok:
            continue
        for nominal in (False, True) if not s.startswith("terrain") else (False,):
            name = f"{s}_twin" if nominal else s
            res = load(os.path.join(args.data, f"{args.robot}_{s}"), nominal, args.limit, rng, args.test_frac)
            if res is None:
                print(f"no data for {name}", flush=True)
                continue
            parts[name], dt, n_feet = res
            print(f"{name}: train {len(parts[name]['train'][0])}, test {len(parts[name]['test'][0])}", flush=True)
    names = list(parts)
    if args.eval_only:
        ckpt = torch.load(os.path.join(args.out, "model.pt"), map_location=device)
        model = Estimator(parts[names[0]]["test"][0].shape[-1], n_feet).to(device)
        model.load_state_dict(ckpt["model"])
        evaluate(args, model, parts, names, dt, n_feet, ckpt["weight"], device)
        return
    train = [parts[n]["train"] for n in names]
    x_all = np.concatenate([t[0][:, ::10].reshape(-1, t[0].shape[-1]) for t in train]).astype(np.float32)
    model = Estimator(x_all.shape[1], n_feet).to(device)
    model.mean.copy_(torch.tensor(x_all.mean(0)))
    model.std.copy_(torch.tensor(x_all.std(0) + 1e-3))
    del x_all
    # weight m g: median total foot force over all training steps with all feet loaded is noisy; use the mean total
    tot = np.concatenate([t[1][:, ::10, 3 + n_feet : 3 + 2 * n_feet].astype(np.float32).sum(-1).ravel() for t in train])
    weight = float(np.median(tot[tot > 1.0]))
    print(f"weight estimate {weight:.1f} N", flush=True)
    gpu = [
        (torch.tensor(x, device=device), torch.tensor(y, device=device), torch.tensor(k, device=device))
        for x, y, k in train
    ]
    probs = np.full(len(gpu), 1.0 / len(gpu))  # sets equally often, whatever their size
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    start = time.time()
    for it in range(args.iters):
        which = rng.choice(len(gpu), args.batch, p=probs)
        xb, yb, kb, ob = [], [], [], []
        for s in range(len(gpu)):
            b = int((which == s).sum())
            if b == 0:
                continue
            x, y, k = gpu[s]
            seq = torch.randint(len(x), (b,), device=device)
            L = x.shape[1]
            off = torch.randint(0, L - args.chunk + 1, (b,), device=device)
            t = off.unsqueeze(1) + torch.arange(args.chunk, device=device).unsqueeze(0)
            xb.append(x[seq.unsqueeze(1), t])
            yb.append(y[seq.unsqueeze(1), t])
            kb.append(k[seq])
            ob.append(off)
        x, y, k, off = (torch.cat(v).float() if i < 2 else torch.cat(v) for i, v in enumerate((xb, yb, kb, ob)))
        priv, risk, fault, _ = model(x)
        w = slice(args.warmup, None)
        r_lab, r_mask = risk_targets(k, args.chunk, off, dt)
        alive = r_mask[:, w].float()
        vel = ((priv[:, w, :3] - y[:, w, :3]) ** 2).mean(-1)
        con = bce(priv[:, w, 3 : 3 + n_feet], y[:, w, 3 : 3 + n_feet]).mean(-1)
        frc = ((priv[:, w, 3 + n_feet :] - y[:, w, 3 + n_feet : 3 + 2 * n_feet] / weight) ** 2).mean(-1)
        rsk = bce(risk[:, w], r_lab[:, w]).mean(-1)
        flt = bce(fault[:, w], (y[:, w, 3 + 2 * n_feet : 3 + 3 * n_feet] > 0).float()).mean(-1)
        loss = ((vel + con + frc + flt) * alive).sum() / alive.sum().clamp(min=1) + (
            rsk * alive
        ).sum() / alive.sum().clamp(min=1)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 500 == 0 or it == args.iters - 1:
            print(
                f"it {it}: loss {loss.item():.4f} (vel {vel.mean().item():.4f}, contact {con.mean().item():.3f}, force "
                f"{frc.mean().item():.4f}, risk {rsk.mean().item():.4f}, fault {flt.mean().item():.4f}); "
                f"{(time.time() - start) / 60:.1f} min",
                flush=True,
            )
    torch.save(
        {"model": model.state_dict(), "weight": weight, "n_feet": n_feet, "dt": dt}, os.path.join(args.out, "model.pt")
    )
    del gpu
    evaluate(args, model, parts, names, dt, n_feet, weight, device)


@torch.no_grad()
def evaluate(args, model, parts, names, dt, n_feet, weight, device) -> None:
    model.eval()
    metrics, lines, examples = {}, [], {}
    pooled = {k: [[] for _ in HORIZONS] for k in ("risk", "risk_lab", "up", "up_lab")}
    for name in names:
        x, y, k = parts[name]["test"]
        res = {"n": len(x)}
        outs = []
        for i in range(0, len(x), 64):
            xb = torch.tensor(x[i : i + 64], device=device).float()
            p, r, f, _ = model(xb)
            outs.append((p, r, f))
        p = torch.cat([o[0] for o in outs])
        r = torch.cat([o[1] for o in outs])
        f = torch.cat([o[2] for o in outs])
        yt = torch.tensor(y, device=device).float()
        kt = torch.tensor(k, device=device)
        lab, mask = risk_targets(kt, x.shape[1], torch.zeros_like(kt), dt)
        mask[:, :50] = False  # the GRU's first second
        m = mask
        res["vel_rmse"] = float(((p[..., :3] - yt[..., :3]) ** 2)[m].mean().sqrt())
        res["vel_rmse_xyz"] = [float(((p[..., a] - yt[..., a]) ** 2)[m].mean().sqrt()) for a in range(3)]
        con = (p[..., 3 : 3 + n_feet] > 0) == (yt[..., 3 : 3 + n_feet] > 0.5)
        res["contact_acc"] = float(con[m].float().mean())
        res["force_mae_mg"] = float(
            (p[..., 3 + n_feet :] - yt[..., 3 + n_feet : 3 + 2 * n_feet] / weight).abs()[m].mean()
        )
        for j, h in enumerate(HORIZONS):
            res[f"risk_auroc_{h:g}s"] = auroc(r[..., j][m], lab[..., j][m])
            res[f"risk_pos_{h:g}s"] = float(lab[..., j][m].mean())
            pooled["risk"][j].append(r[..., j][m][::5].cpu())
            pooled["risk_lab"][j].append(lab[..., j][m][::5].cpu())
        g = (yt[..., 3 + 2 * n_feet : 3 + 3 * n_feet] > 0).float()
        # early warning: steps while the robot still walks upright: forward speed now and its 2 s mean along the
        # command > 0.5 m/s, tilt < 30 deg
        upright = m & (yt[..., 0] > 0.5) & (yt[..., -2] > 0.5) & (yt[..., -1] < 30.0)
        for j, h in enumerate(HORIZONS):
            res[f"risk_auroc_upright_{h:g}s"] = auroc(r[..., j][upright], lab[..., j][upright])
            res[f"risk_pos_upright_{h:g}s"] = float(lab[..., j][upright].mean())
            pooled["up"][j].append(r[..., j][upright][::5].cpu())
            pooled["up_lab"][j].append(lab[..., j][upright][::5].cpu())
        if g.sum() > 0:
            res["fault_auroc"] = auroc(f[m], g[m])
            res["fault_pos"] = float(g[m].mean())
            # leg identification: on faulty steps, is the top-scoring leg the faulty one
            faulty = m & (g.sum(-1) > 0)
            res["fault_leg_acc"] = float((f.argmax(-1) == g.argmax(-1))[faulty].float().mean())
            # detection delay: first step with p > 0.5 on the faulty leg after its fault starts
            onset = (g.sum(-1) > 0).float().argmax(1)
            leg = g.max(1).values.argmax(-1)
            prob = torch.sigmoid(f[torch.arange(len(f), device=device), :, leg])
            t = torch.arange(x.shape[1], device=device).unsqueeze(0)
            hit = (prob > 0.5) & (t >= onset.unsqueeze(1))
            has_fault = g.sum((1, 2)) > 0
            delay = torch.where(hit.any(1), (hit.float().argmax(1) - onset).float() * dt, float("nan"))[has_fault]
            res["detect_rate"] = float(hit.any(1)[has_fault].float().mean())
            res["detect_delay_median_s"] = float(delay.nanmedian()) if (~delay.isnan()).any() else float("nan")
            ok = delay[~delay.isnan()]
            if len(ok):
                res["detect_delay_p10_s"] = float(torch.quantile(ok, 0.1))
                res["detect_delay_p90_s"] = float(torch.quantile(ok, 0.9))
            # alarms in the second before the onset (any leg)
            before = (t >= (onset - 50).unsqueeze(1)) & (t < onset.unsqueeze(1)) & (t >= 50)
            alarm = ((torch.sigmoid(f).amax(-1) > 0.5) & before).any(1)[has_fault]
            res["pre_onset_alarm"] = float(alarm.float().mean())
        else:
            res["fault_false_rate"] = float((torch.sigmoid(f) > 0.5).any(-1)[m].float().mean())
        # warning lead time: on sequences that fail, the first step of the last continuous run of p(2 s) > 0.5
        # before the failure; on sequences that do not fail, the share with any p(2 s) > 0.5
        p2 = torch.sigmoid(r[..., 2]) > 0.5
        tt = torch.arange(x.shape[1], device=device).unsqueeze(0)
        fails = kt >= 0
        if fails.any():
            below = (~p2) & (tt < kt.unsqueeze(1)) & (tt >= 50)
            last_off = torch.where(below.any(1), (below * tt).amax(1), 49)
            warned = p2[torch.arange(len(kt), device=device), (kt - 1).clamp(min=0)] & fails
            lead = ((kt - last_off - 1).float() * dt)[warned]
            res["warned_share"] = float(warned[fails].float().mean())
            res["warn_lead_median_s"] = float(lead.median()) if len(lead) else float("nan")
            res["warn_lead_ge_0.5s"] = (
                float(((kt - last_off - 1).float() * dt >= 0.5)[warned].float().mean()) if len(lead) else float("nan")
            )
        if (~fails).any():
            res["false_warning_share"] = float((p2 & m).any(1)[~fails].float().mean())
        # example traces for figures: the first 4 held-out sequences of each set (sigmoid outputs, targets)
        examples[f"{name}_priv"] = p[:4].cpu().numpy()
        examples[f"{name}_risk"] = torch.sigmoid(r[:4]).cpu().numpy()
        examples[f"{name}_fault"] = torch.sigmoid(f[:4]).cpu().numpy()
        examples[f"{name}_target"] = y[:4].astype(np.float32)
        examples[f"{name}_fail_step"] = k[:4]
        metrics[name] = res
        lines.append(
            f"{name}: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in res.items())
        )
    pooled_res = {}
    for j, h in enumerate(HORIZONS):
        pooled_res[f"risk_auroc_{h:g}s"] = auroc(torch.cat(pooled["risk"][j]), torch.cat(pooled["risk_lab"][j]))
        pooled_res[f"risk_auroc_upright_{h:g}s"] = auroc(torch.cat(pooled["up"][j]), torch.cat(pooled["up_lab"][j]))
    metrics["pooled"] = pooled_res
    lines.append("pooled: " + ", ".join(f"{k} {v:.3f}" for k, v in pooled_res.items()))
    np.savez(os.path.join(args.out, "examples.npz"), weight=weight, dt=dt, **examples)
    with open(os.path.join(args.out, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=1)
    with open(os.path.join(args.out, "eval.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
