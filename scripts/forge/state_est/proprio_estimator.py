# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Proprioceptive fall-risk and fault estimator on the v4 sets of one robot, with a GRU size ablation (2026-12-07).

Separate from the snapshot GP (``gp.py``): it reads proprioception only, keeps a history (GRU) and runs every policy
step (50 Hz). Input (45 for 12 joints): base angular velocity, projected gravity, joint positions minus the default,
joint velocities, last action, command. Outputs, all sigmoid:

* ``risk`` [3]: a fall within 0.5 / 1 / 2 s. Fall = tilt > 45 deg with base contact, found per step in the data
  (stalls are not failures here). Steps from the fall on are masked.
* ``fault`` [4 feet x (motor, slip, stuck)]: that fault is on at that foot now (motor: health < 0.95).
* ``foot`` [4]: any fault on that foot now.

Data (``<dir>/<set>.h5`` of ``collect.py``): groups ``fall``, ``stall``, ``terrain_ok``, the fault leads ``motor``,
``slip``, ``stuck`` and their twins ``<fault>_twin`` (``data_nominal``). Each sequence is cropped to 15 s around its
event (failure: 12 s before, 3 s after; fault onset: 5 s before, 10 s after; terrain_ok: centred). Test = rounds with
``round % 7 == 0`` (as ``snapshots.py``; leads and twins together). Training draws the groups equally often, up to
``--cap`` sequences each (the data ratio is not balanced further yet: see README.md "Known data issues"). Random
``--chunk`` windows, loss after the first ``--warmup`` steps. ``--crop long --chunk 400,1000`` (README issue 7):
crops from 15 s before the event and alternating 8 s / 20 s windows, so faults start 0-15 s after a zero hidden
state instead of always 5 s. ``--v4 <v4 dir>``: ``dir`` holds the v5 sets (``collect_v5.py``: faults and falls on
every terrain group); ``fall`` / ``terrain_ok`` are the fall / no-failure rows of ``none.h5``, ``stall`` comes from
v4.

Evaluation runs each held-out sequence from its start (zero hidden state, first ``--warmup`` steps not scored); with
``--deploy`` also the whole rounds of ``collect.py --case deploy`` (last 2 s of a round not scored for risk: the future
is unknown). Metrics: AUROC, average precision, Brier, ECE; precision / recall / false-positive rate / F1 at
thresholds; event level: falls warned and lead time, fault events detected, delay and foot, false alarms per minute.

``--sizes 64x1,128x2,...`` (hidden x layers) trains one model per size on the same data. Writes per size
``<out>/h<hidden>_l<layers>/{model.pt,metrics.json,eval.txt}`` and ``<out>/ablation.{json,txt}``::

    python scripts/forge/state_est/proprio_estimator.py logs/state_est/v4/a2 logs/state_est/v4/a2/proprio \\
        --sizes 32x1,64x1,128x1,256x1,64x2,128x2,256x2,512x2 --deploy logs/state_est/v4/a2/deploy/deploy.h5
"""

import argparse
import json
import os
import time

import h5py
import numpy as np
import torch
import torch.nn as nn

HORIZONS = (0.5, 1.0, 2.0)
FAULTS = ("motor", "slip", "stuck")
SETS = ("fall", "stall", "terrain_ok", "motor", "slip", "stuck")
# crop around the event index (pre_steps) [s before, s after]
CROP = {"fall": (12.0, 3.0), "stall": (12.0, 3.0), "terrain_ok": (7.5, 7.5), "fault": (5.0, 10.0)}
# --crop long (README "Known data issues" 7): the whole recorded lead-up (15 s), so that with --chunk 400,1000 a fault
# starts anywhere 0-15 s after a zero hidden state and the GRU runs up to 20 s, not always 5 s and 8 s
# (one length for all groups: the pooled test set concatenates them; steps after a fall are masked for risk)
CROP_LONG = {"fall": (15.0, 10.0), "stall": (15.0, 10.0), "terrain_ok": (15.0, 10.0), "fault": (15.0, 10.0)}
THRESHOLDS = (0.3, 0.5, 0.7, 0.9)
VIEWS = ("all_test", "all_test_walking", "deploy", "deploy_walking")
"""Ablation summary views: pooled held-out windows and deploy rounds, all steps and walking steps only."""
ACTION_CLIP = 10.0
"""Clip of the last-action inputs (A2 runner clips at 5; ANYmal D's runner does not clip)."""


def columns(f: h5py.File):
    """Column indices of the input, the 12 fault labels, tilt, base contact, speed along the command."""
    fields = [s.decode() if isinstance(s, bytes) else str(s) for s in f.attrs["fields"]]
    col = {name: i for i, name in enumerate(fields)}
    joints = [s.decode() if isinstance(s, bytes) else str(s) for s in f.attrs["joint_names"]]
    feet = [s.decode() if isinstance(s, bytes) else str(s) for s in f.attrs["feet"]]
    inp = (
        [col[f"ang_vel_b_{a}"] for a in "xyz"]
        + [col[f"gravity_b_{a}"] for a in "xyz"]
        + [col[f"joint_pos_{j}"] for j in joints]
        + [col[f"joint_vel_{j}"] for j in joints]
        + [col[f"action_{j}"] for j in joints]
        + [col[f"command_{a}"] for a in ("vx", "vy", "wz")]
    )
    flt = [col[f"fault_{ft}_{k}"] for ft in feet for k in FAULTS]
    default = np.asarray(f.attrs["default_joint_pos"], np.float32).reshape(-1)[: len(joints)]
    return np.array(inp), np.array(flt), col["tilt_deg"], col["base_contact"], col["speed_along_cmd"], default, feet


def prepare(block: np.ndarray, cols, crop: tuple[int, int] | None, tilt_deg: float = 45.0):
    """block [B, L, D] float16 -> x [B, T, 45] f16, fault [B, T, 12] bool, extra [B, T, 2] f16 (tilt, speed), fall
    index in the crop [B] (-1: none in the recorded window; can lie beyond the crop end)."""
    inp, flt, c_tilt, c_contact, c_speed, default, _ = cols
    fall = (block[:, :, c_tilt] > tilt_deg) & (block[:, :, c_contact] > 0.5)
    first = np.where(fall.any(1), fall.argmax(1), -1)
    lo, hi = crop if crop is not None else (0, block.shape[1])
    b = block[:, lo:hi]
    x = b[:, :, inp].astype(np.float32)
    n_j = len(default)
    x[:, :, 6 : 6 + n_j] -= default
    # ANYmal D's runner does not clip actions: its raw actions pass the float16 range (inf) around half of the falls
    # (from ~1 s before). Clip the action inputs as a deployed controller would; the robot's joint targets are bounded.
    act = slice(6 + 2 * n_j, 6 + 3 * n_j)
    x[:, :, act] = np.clip(np.nan_to_num(x[:, :, act], nan=0.0), -ACTION_CLIP, ACTION_CLIP)
    # anything still non-finite or absurd (sim blow-ups): drop the sequence
    ok = (np.isfinite(x) & (np.abs(x) < 1.0e3)).all(axis=(1, 2))
    DROPPED[0] += int((~ok).sum())
    x, b, first = x[ok], b[ok], first[ok]
    fault = b[:, :, flt].astype(np.float32) > 0.05  # motor label = 1 - health; >= 0.4 while on
    extra = b[:, :, [c_tilt, c_speed]]
    return x.astype(np.float16), fault, extra, np.where(first >= 0, first - lo, -1)


DROPPED = [0]
"""Sequences dropped by ``prepare`` for non-finite or absurd inputs."""


def load_group(path: str, key: str, crop_s, cap_train: int, cap_test: int, rng, max_seq=None, outcome=None):
    """Return {part: (x, fault, extra, fall)} of one set (lead ``data`` or twin ``data_nominal``); ``outcome``: only
    the rows with that ``outcome`` (v5: 1 fall, 0 no failure)."""
    with h5py.File(path, "r") as f:
        cols = columns(f)
        dt, pre = float(f.attrs["dt"]), int(f.attrs["pre_steps"])
        rounds = f["round"][:] + 1000 * (f["source"][:] if "source" in f else 0)
        rows = np.arange(len(rounds))
        if outcome is not None:
            rows = rows[f["outcome"][:] == outcome]
        if max_seq is not None and max_seq < len(rows):  # smoke: a random subset across rounds
            rows = np.sort(rng.choice(rows, max_seq, replace=False))
        crop = (pre - round(crop_s[0] / dt), pre + round(crop_s[1] / dt))
        out = {}
        for part, sel, cap in (("train", rounds[rows] % 7 != 0, cap_train), ("test", rounds[rows] % 7 == 0, cap_test)):
            idx = rows[sel]
            if len(idx) > cap:
                idx = np.sort(rng.choice(idx, cap, replace=False))
            pieces = [prepare(f[key][idx[s : s + 256]], cols, crop) for s in range(0, len(idx), 256)]
            out[part] = tuple(np.concatenate([p[k] for p in pieces]) for k in range(4))
    return out, dt, cols


def load_deploy(path: str, max_seq=None):
    with h5py.File(path, "r") as f:
        cols = columns(f)
        n = len(f["round"]) if max_seq is None else min(max_seq, len(f["round"]))
        pieces = [prepare(f["data"][s : min(s + 128, n)], cols, None) for s in range(0, n, 128)]
    return tuple(np.concatenate([p[k] for p in pieces]) for k in range(4))


class Estimator(nn.Module):
    def __init__(self, n_in: int, n_feet: int, hidden: int, layers: int):
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, num_layers=layers, batch_first=True)
        self.trunk = nn.Sequential(nn.Linear(hidden, 128), nn.ELU())
        self.head = nn.Linear(128, len(HORIZONS) + n_feet * len(FAULTS) + n_feet)
        self.n_feet = n_feet
        self.register_buffer("mean", torch.zeros(n_in))
        self.register_buffer("std", torch.ones(n_in))

    def forward(self, x, h=None):
        """x [B, T, n_in] -> logits risk [B, T, 3], fault [B, T, feet * 3], foot [B, T, feet], h."""
        out, h = self.gru((x - self.mean) / self.std, h)
        z = self.head(self.trunk(out))
        r, k = len(HORIZONS), self.n_feet * len(FAULTS)
        return z[..., :r], z[..., r : r + k], z[..., r + k :], h


def risk_labels(fall: torch.Tensor, start: torch.Tensor, length: int, dt: float):
    """Labels [B, T, 3] (fall within h of step t) and mask [B, T] (steps before the fall)."""
    t = start.unsqueeze(1) + torch.arange(length, device=fall.device).unsqueeze(0)
    has = (fall >= 0).unsqueeze(1)
    to_fall = (fall.unsqueeze(1) - t).float() * dt
    labels = torch.stack([(has & (to_fall <= h)).float() for h in HORIZONS], dim=-1)
    return labels, ~has | (to_fall > 0)


# ---------------------------------------------------------------- metrics


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    pos, neg = int(label.sum()), int((~label).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(score, kind="stable")
    # average rank of each run of equal scores (ties)
    s = score[order]
    new = np.r_[True, s[1:] != s[:-1]]
    run = np.cumsum(new) - 1
    end = np.r_[np.flatnonzero(new)[1:], len(s)]  # exclusive end index of each run
    start = np.flatnonzero(new)
    ranks = np.empty(len(score), np.float64)
    ranks[order] = (0.5 * (start + 1 + end))[run]
    return float((ranks[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def average_precision(score: np.ndarray, label: np.ndarray) -> float:
    if label.sum() == 0:
        return float("nan")
    order = np.argsort(-score, kind="stable")
    hit = label[order]
    tp = np.cumsum(hit)
    precision = tp / np.arange(1, len(hit) + 1)
    return float(precision[hit].mean())


def binary(score: np.ndarray, label: np.ndarray) -> dict:
    """AUROC, AP, Brier, ECE, base rate and precision / recall / FPR / F1 per threshold."""
    score, label = score.ravel().astype(np.float64), label.ravel()
    out ={"n": int(len(label)), "pos_rate": float(label.mean()) if len(label) else float("nan")}
    if len(label) == 0:
        return out
    out["auroc"], out["ap"] = auroc(score, label), average_precision(score, label)
    out["brier"] = float(((score - label) ** 2).mean())
    bins = np.minimum((score * 10).astype(int), 9)
    w = np.bincount(bins, minlength=10) / len(score)
    conf = np.bincount(bins, score, 10) / np.maximum(np.bincount(bins, minlength=10), 1)
    acc = np.bincount(bins, label.astype(float), 10) / np.maximum(np.bincount(bins, minlength=10), 1)
    out["ece"] = float((w * np.abs(conf - acc)).sum())
    pos, neg = label.sum(), (~label).sum()
    for th in THRESHOLDS:
        alarm = score > th
        tp, fp = int((alarm & label).sum()), int((alarm & ~label).sum())
        prec = tp / max(tp + fp, 1) if tp + fp else float("nan")
        rec = tp / pos if pos else float("nan")
        out[f"@{th}"] = {
            "precision": prec,
            "recall": rec,
            "fpr": fp / neg if neg else float("nan"),
            "f1": 2 * prec * rec / (prec + rec) if tp else 0.0,
        }
    return out


def rising(alarm: np.ndarray) -> np.ndarray:
    """[B, T] bool -> steps where the alarm turns on."""
    return alarm & ~np.pad(alarm, ((0, 0), (1, 0)))[:, :-1]


def fall_events(p2: np.ndarray, fall: np.ndarray, valid: np.ndarray, neg: np.ndarray, dt: float, th: float) -> dict:
    """Event level for the 2 s head. Warned = above ``th`` at the step before the fall; lead = length of that last
    alarm run. False alarms: alarm onsets on steps with no fall within 2 s, per minute of such steps; false-warning
    share = sequences that never fall in the scored part but raise an alarm."""
    alarm = (p2 > th) & valid
    out = {}
    falls = np.flatnonzero((fall >= 1) & (fall < p2.shape[1]))
    falls = falls[valid[falls, fall[falls] - 1]]
    if len(falls):
        before = alarm[falls, fall[falls] - 1]
        leads = []
        for i in falls[before]:
            k = fall[i] - 1
            run = np.flatnonzero(~alarm[i, : k + 1])
            leads.append((k - (run[-1] if len(run) else -1)) * dt)
        out["falls"] = int(len(falls))
        out["warned"] = float(before.mean())
        out["lead_median_s"] = float(np.median(leads)) if leads else float("nan")
    onsets = rising(alarm) & neg
    out["false_alarms_per_min"] = float(onsets.sum() / max(neg.sum() * dt / 60.0, 1e-9))
    never = (fall < 0) | (fall >= p2.shape[1])
    out["false_warning_share"] = float(alarm[never].any(1).mean()) if never.any() else float("nan")
    return out


def fault_events(foot_p: np.ndarray, fault: np.ndarray, valid: np.ndarray, dt: float, th: float) -> dict:
    """Event level per fault type. An event = a run of one (foot, type) label. Detected = the foot head of that foot
    crosses ``th`` during the run (slip: run + 0.5 s); delay from the run start; foot correct = that foot has the
    highest foot probability at detection. False alarms per minute on steps with no fault on any foot within 1 s."""
    b, t, n_feet, _ = fault.shape
    alarm = foot_p > th  # [B, T, feet]
    out = {}
    for k, name in enumerate(FAULTS):
        lab = fault[..., k]  # [B, T, feet]
        det, delay, right = [], [], []
        on = lab & ~np.pad(lab, ((0, 0), (1, 0), (0, 0)))[:, :-1]
        for i, s, ft in zip(*np.nonzero(on & valid[..., None])):
            run_end = s + np.argmin(lab[i, s:, ft]) if not lab[i, s:, ft].all() else t
            end = min(t, run_end + (round(0.5 / dt) if name == "slip" else 0))
            hit = np.flatnonzero(alarm[i, s:end, ft])
            det.append(len(hit) > 0)
            if len(hit):
                delay.append(hit[0] * dt)
                right.append(int(np.argmax(foot_p[i, s + hit[0]])) == ft)
        if det:
            out[name] = {
                "events": len(det),
                "detected": float(np.mean(det)),
                "delay_median_s": float(np.median(delay)) if delay else float("nan"),
                "delay_p90_s": float(np.percentile(delay, 90)) if delay else float("nan"),
                "foot_correct": float(np.mean(right)) if right else float("nan"),
            }
    near = fault.any(axis=(2, 3))
    w = round(1.0 / dt)
    kernel = np.ones(2 * w + 1)
    near = np.stack([np.convolve(r, kernel, "same") > 0 for r in near.astype(float)]) if b else near
    free = valid & ~near
    onsets = rising(alarm.any(2)) & free
    out["false_alarms_per_min"] = float(onsets.sum() / max(free.sum() * dt / 60.0, 1e-9))
    out["free_minutes"] = float(free.sum() * dt / 60.0)
    return out


@torch.no_grad()
def predict(model, x: np.ndarray, device):
    # the GRU workspace grows with batch x steps x hidden x layers (256 x 3000 x 128 needed 6 GB on an 11 GB card)
    gru = model.gru
    batch = max(1, int(2.5e7 / (x.shape[1] * gru.hidden_size * gru.num_layers)))
    risk, fault, foot = [], [], []
    for s in range(0, len(x), batch):
        r, f, ft, _ = model(torch.from_numpy(x[s : s + batch]).to(device).float())
        risk.append(torch.sigmoid(r).cpu().numpy())
        fault.append(torch.sigmoid(f).cpu().numpy())
        foot.append(torch.sigmoid(ft).cpu().numpy())
    return np.concatenate(risk), np.concatenate(fault), np.concatenate(foot)


def evaluate_group(model, data, dt, warmup, device, tail_mask: bool) -> dict:
    """All metrics of one group of whole sequences, on all scored steps and (``walking``) only on the steps before
    the robot's first failure, fall or stall (2 s speed along the command < 0.1 m/s; in a deploy round from 3 s
    after the reset, when the 2 s mean is full): the estimator serves a walking robot, and the data hold no standing
    robot (README "Known data issues" 6)."""
    x, fault, extra, fall = data
    b, t = x.shape[:2]
    preds = predict(model, x, device)
    speed = extra[..., 1].astype(np.float32)
    # v5 commands include 0 (standing on command is not a stall); v4 commands are always 1-1.5 m/s
    slow = (speed < 0.1) & (np.linalg.norm(x[..., -3:-1].astype(np.float32), axis=-1) >= 0.3)
    if tail_mask:
        slow[:, : round(3.0 / dt)] = False
    stall = np.where(slow.any(1), slow.argmax(1), t)
    end = np.minimum(np.where(fall >= 0, fall, t), stall)
    walking = np.arange(t)[None, :] < end[:, None]
    out = _metrics(preds, data, dt, warmup, tail_mask, np.ones((b, t), bool))
    out["walking"] = _metrics(preds, data, dt, warmup, tail_mask, walking)
    return out


def _metrics(preds, data, dt, warmup, tail_mask: bool, keep: np.ndarray) -> dict:
    """Metrics on the steps in ``keep`` [B, T] (and after the warmup)."""
    x, fault, extra, fall = data
    b, t = x.shape[:2]
    n_feet = fault.shape[2] // len(FAULTS)
    risk_p, fault_p, foot_p = preds
    lab, alive = risk_labels(torch.from_numpy(fall), torch.zeros(b, dtype=torch.long), t, dt)
    lab, alive = lab.numpy() > 0.5, alive.numpy()
    valid = np.zeros((b, t), bool)
    valid[:, warmup:] = True
    valid &= keep
    r_valid = valid & alive
    if tail_mask:  # unknown future at the end of a deploy round
        r_valid[:, t - round(max(HORIZONS) / dt) :] = False
    tilt, speed = extra[..., 0].astype(np.float32), extra[..., 1].astype(np.float32)
    upright = r_valid & (tilt < 30.0) & (speed > 0.5)
    out = {"sequences": int(b), "steps_scored": int(valid.sum()), "risk": {}, "fault": {}}
    for k, h in enumerate(HORIZONS):
        out["risk"][f"{h:g}s"] = binary(risk_p[..., k][r_valid], lab[..., k][r_valid])
        out["risk"][f"{h:g}s_upright"] = binary(risk_p[..., k][upright], lab[..., k][upright])
    neg = r_valid & ~lab[..., -1]
    out["risk"]["events"] = {f"@{th}": fall_events(risk_p[..., -1], fall, r_valid, neg, dt, th) for th in (0.5, 0.7)}
    fl = fault.reshape(b, t, n_feet, len(FAULTS))
    fp = fault_p.reshape(b, t, n_feet, len(FAULTS))
    for k, name in enumerate(FAULTS):
        out["fault"][name] = binary(fp[..., k][valid], fl[..., k][valid])
    out["fault"]["foot_any"] = binary(foot_p[valid], fl.any(-1)[valid])
    out["fault"]["events"] = {f"@{th}": fault_events(foot_p, fl, valid, dt, th) for th in (0.5, 0.7)}
    return out


# ---------------------------------------------------------------- report text


def fmt(v) -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def text_report(name: str, metrics: dict) -> str:
    lines = [f"== {name}"]
    items = [(g, m) for group, mm in metrics.items() for g, m in ((group, mm), (f"{group} walking", mm["walking"]))]
    for group, m in items:
        lines.append(f"-- {group}: {m['sequences']} sequences, {m['steps_scored']} scored steps")
        for key in ("0.5s", "1s", "2s", "0.5s_upright", "1s_upright", "2s_upright"):
            r = m["risk"][key]
            if "auroc" not in r:
                continue
            a = r["@0.5"]
            lines.append(
                f"  risk {key:12s} pos {fmt(r['pos_rate'])} AUROC {fmt(r['auroc'])} AP {fmt(r['ap'])} "
                f"ECE {fmt(r['ece'])} | @0.5 P {fmt(a['precision'])} R {fmt(a['recall'])} "
                f"FPR {fmt(a['fpr'])} F1 {fmt(a['f1'])}"
            )
        e = m["risk"]["events"]["@0.5"]
        lines.append(
            f"  fall events @0.5: falls {e.get('falls', 0)} warned {fmt(e.get('warned'))} lead "
            f"{fmt(e.get('lead_median_s'))} s | false alarms/min {fmt(e['false_alarms_per_min'])} "
            f"false-warning share {fmt(e['false_warning_share'])}"
        )
        for key in (*FAULTS, "foot_any"):
            r = m["fault"][key]
            if "auroc" not in r:
                continue
            a = r["@0.5"]
            lines.append(
                f"  fault {key:9s} pos {fmt(r['pos_rate'])} AUROC {fmt(r['auroc'])} AP {fmt(r['ap'])} | @0.5 "
                f"P {fmt(a['precision'])} R {fmt(a['recall'])} FPR {fmt(a['fpr'])} F1 {fmt(a['f1'])}"
            )
        e = m["fault"]["events"]["@0.5"]
        for k in FAULTS:
            if k in e:
                v = e[k]
                lines.append(
                    f"  fault events {k:5s} @0.5: {v['events']} detected {fmt(v['detected'])} delay "
                    f"{fmt(v['delay_median_s'])} s (p90 {fmt(v['delay_p90_s'])}) foot {fmt(v['foot_correct'])}"
                )
        lines.append(
            f"  fault false alarms/min @0.5 {fmt(e['false_alarms_per_min'])} over {e['free_minutes']:.0f} "
            "fault-free min"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------- main


def main() -> None:  # noqa: C901
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dir", help="logs/state_est/v4/<robot>")
    parser.add_argument("out")
    parser.add_argument("--sizes", default="256x2", help="hidden x layers, comma separated.")
    parser.add_argument("--cap", type=int, default=4000, help="Training sequences per group.")
    parser.add_argument("--test_cap", type=int, default=1500, help="Held-out sequences per group.")
    parser.add_argument("--chunk", default="400", help="Training window [steps]; a comma list draws one per iteration.")
    parser.add_argument("--crop", choices=("short", "long"), default="short", help="CROP (15 s) or CROP_LONG (20-25 s).")
    parser.add_argument("--warmup", type=int, default=100, help="Steps without loss / not scored at a start.")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--iters", type=int, default=15000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deploy", default=None, help="deploy.h5 of collect.py --case deploy (evaluation only).")
    parser.add_argument("--max_seq", type=int, default=None, help="Sequences read per file (smoke tests).")
    parser.add_argument("--v4", default=None, help="dir is a v5 dir; stall.h5 (and --from_v4 sets) come from this v4 dir.")
    parser.add_argument("--from_v4", nargs="*", default=(), help="Fault sets to read from --v4 (v5 run incomplete).")
    parser.add_argument("--eval_only", action="store_true", help="Load each size's model.pt and only evaluate.")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    groups, dt = {}, None
    for name in SETS:
        # v5 (collect_v5.py, faults and falls on every terrain group): fall / terrain_ok = none.h5 rows by outcome,
        # stall and the --from_v4 sets from --v4
        path, outcome = os.path.join(args.dir, f"{name}.h5"), None
        if args.v4 and (name == "stall" or name in args.from_v4):
            path = os.path.join(args.v4, f"{name}.h5")
        elif args.v4 and name in ("fall", "terrain_ok"):
            path, outcome = os.path.join(args.dir, "none.h5"), int(name == "fall")
        keys = [("data", name)] + ([("data_nominal", f"{name}_twin")] if name in FAULTS else [])
        for key, group in keys:
            table = CROP_LONG if args.crop == "long" else CROP
            crop = table["fault"] if name in FAULTS else table[name]
            groups[group], dt, cols = load_group(
                path, key, crop, args.cap, args.test_cap, rng, args.max_seq, outcome
            )
            tr, te = groups[group]["train"], groups[group]["test"]
            print(
                f"{group}: train {len(tr[0])} test {len(te[0])} (dropped so far {DROPPED[0]}), fall in crop {np.mean(tr[3] >= 0):.3f}, fault-on "
                f"steps {tr[1].any(2).mean():.3f}; {time.time() - t0:.0f} s",
                flush=True,
            )
    n_feet = len(cols[6])
    # check: the fall found in the data matches the collector's fall time (fall set: event = failure step)
    fall_k = groups["fall"]["train"][3]
    lo = round((CROP_LONG if args.crop == "long" else CROP)["fall"][0] / dt)
    print(f"fall.h5: data fall index == event in {np.mean(np.abs(fall_k - lo) <= 1):.3f} of sequences", flush=True)

    # step-level label ratios the loss sees (train crops)
    ratio = {}
    for g, d in groups.items():
        x, fault, _, fall = d["train"]
        lab, alive = risk_labels(torch.from_numpy(fall), torch.zeros(len(x), dtype=torch.long), x.shape[1], dt)
        alive = alive.numpy()
        ratio[g] = {
            "sequences": int(len(x)),
            "fall_seq_share": float(np.mean(fall >= 0)),
            **{f"risk_pos_{h:g}s": float(lab[..., k].numpy()[alive].mean()) for k, h in enumerate(HORIZONS)},
            **{
                f"fault_{name}_on": float(fault.reshape(*fault.shape[:2], n_feet, 3)[..., k].any(2).mean())
                for k, name in enumerate(FAULTS)
            },
        }
    with open(os.path.join(args.out, "ratios.json"), "w") as f:
        json.dump(ratio, f, indent=1)
    print("step ratios (train):\n" + json.dumps(ratio, indent=1), flush=True)

    names = list(groups)
    gx = [torch.from_numpy(groups[g]["train"][0]).to(device) for g in names]
    gf = [torch.from_numpy(groups[g]["train"][1]).to(device) for g in names]
    gk = [torch.from_numpy(groups[g]["train"][3]).to(device) for g in names]
    flat = torch.cat([x.reshape(-1, x.shape[-1])[:: 7].float() for x in gx])
    mean, std = flat.mean(0), flat.std(0).clamp(min=1e-3)
    del flat
    deploy = None
    if args.deploy and os.path.exists(args.deploy):
        deploy = load_deploy(args.deploy, args.max_seq)
        print(f"deploy: {len(deploy[0])} rounds of {deploy[0].shape[1] * dt:.0f} s (dropped so far {DROPPED[0]})")

    summary = {}
    for size in args.sizes.split(","):
        hidden, layers = (int(v) for v in size.split("x"))
        tag = f"h{hidden}_l{layers}"
        sub = os.path.join(args.out, tag)
        os.makedirs(sub, exist_ok=True)
        model = Estimator(gx[0].shape[-1], n_feet, hidden, layers).to(device)
        model.mean.copy_(mean)
        model.std.copy_(std)
        n_param = sum(p.numel() for p in model.parameters())
        if args.eval_only or os.path.exists(os.path.join(sub, "model.pt")):  # a rerun resumes: trained sizes load
            model.load_state_dict(torch.load(os.path.join(sub, "model.pt"), map_location=device)["model"])
            print(f"{tag}: loaded {sub}/model.pt", flush=True)
        else:
            opt = torch.optim.Adam(model.parameters(), lr=args.lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters, eta_min=args.lr * 0.1)
            bce = nn.BCEWithLogitsLoss(reduction="none")
            t1 = time.time()
            chunks = [int(c) for c in args.chunk.split(",")]
            for it in range(args.iters):
                chunk = chunks[it % len(chunks)]
                which = torch.randint(len(names), (args.batch,))
                xs, fs, rl, rm = [], [], [], []
                for g in range(len(names)):
                    rows = (which == g).nonzero().squeeze(1)
                    if len(rows) == 0:
                        continue
                    seq = torch.randint(len(gx[g]), (len(rows),), device=device)
                    off = torch.randint(gx[g].shape[1] - chunk + 1, (len(rows),), device=device)
                    steps = off.unsqueeze(1) + torch.arange(chunk, device=device)
                    xs.append(gx[g][seq.unsqueeze(1), steps].float())
                    fs.append(gf[g][seq.unsqueeze(1), steps].float())
                    lab, alive = risk_labels(gk[g][seq], off, chunk, dt)
                    rl.append(lab)
                    rm.append(alive)
                x, fault, lab, alive = torch.cat(xs), torch.cat(fs), torch.cat(rl), torch.cat(rm)
                r, f, ft, _ = model(x)
                w = slice(args.warmup, None)
                m = alive[:, w].float()
                loss_r = (bce(r[:, w], lab[:, w]).mean(-1) * m).sum() / m.sum().clamp(min=1.0)
                loss_f = bce(f[:, w], fault[:, w]).mean()
                foot = fault.reshape(*fault.shape[:2], n_feet, 3).amax(-1)
                loss_ft = bce(ft[:, w], foot[:, w]).mean()
                loss = loss_r + loss_f + loss_ft
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                if it % 1000 == 0 or it == args.iters - 1:
                    print(
                        f"{tag} it {it}: risk {loss_r.item():.4f} fault {loss_f.item():.4f} foot "
                        f"{loss_ft.item():.4f}; {time.time() - t1:.0f} s",
                        flush=True,
                    )
            torch.save(
                {"model": model.state_dict(), "hidden": hidden, "layers": layers, "n_feet": n_feet, "dt": dt},
                os.path.join(sub, "model.pt"),
            )
        model.eval()
        metrics = {}
        for g in names:
            metrics[g] = evaluate_group(model, groups[g]["test"], dt, args.warmup, device, tail_mask=False)
        # pooled over the held-out groups
        pooled = tuple(np.concatenate([groups[g]["test"][k] for g in names]) for k in range(4))
        metrics["all_test"] = evaluate_group(model, pooled, dt, args.warmup, device, tail_mask=False)
        if deploy is not None:
            metrics["deploy"] = evaluate_group(model, deploy, dt, args.warmup, device, tail_mask=True)
        # inference cost: one robot, one step, CPU (deployment case)
        cpu = Estimator(gx[0].shape[-1], n_feet, hidden, layers)
        cpu.load_state_dict(model.state_dict())
        cpu.eval()
        with torch.no_grad():
            h, x1 = None, torch.zeros(1, 1, gx[0].shape[-1])
            for _ in range(20):
                *_, h = cpu(x1, h)
            t2 = time.perf_counter()
            for _ in range(500):
                *_, h = cpu(x1, h)
            cpu_ms = (time.perf_counter() - t2) / 500 * 1e3
        info = {"params": n_param, "cpu_ms_per_step": cpu_ms}
        with open(os.path.join(sub, "metrics.json"), "w") as f:
            json.dump({"info": info, "ratios": ratio, "metrics": metrics}, f, indent=1)
        text = text_report(f"{tag} ({n_param} params, {cpu_ms:.3f} ms/step CPU)", metrics)
        with open(os.path.join(sub, "eval.txt"), "w") as f:
            f.write(text + "\n")
        print(text, flush=True)
        summary[tag] = {"info": info}
        for g in VIEWS:
            base = g.removesuffix("_walking")
            if base not in metrics:
                continue
            m = metrics[base]["walking"] if g.endswith("_walking") else metrics[base]
            summary[tag][g] = {
                **{f"risk_auroc_{h:g}s": m["risk"][f"{h:g}s"].get("auroc") for h in HORIZONS},
                **{f"risk_ap_{h:g}s": m["risk"][f"{h:g}s"].get("ap") for h in HORIZONS},
                "risk_upright_auroc_2s": m["risk"]["2s_upright"].get("auroc"),
                "fall_warned": m["risk"]["events"]["@0.5"].get("warned"),
                "fall_lead_s": m["risk"]["events"]["@0.5"].get("lead_median_s"),
                "risk_false_alarms_per_min": m["risk"]["events"]["@0.5"]["false_alarms_per_min"],
                **{f"fault_auroc_{k}": m["fault"][k].get("auroc") for k in (*FAULTS, "foot_any")},
                **{f"fault_ap_{k}": m["fault"][k].get("ap") for k in (*FAULTS, "foot_any")},
                **{
                    f"detected_{k}": m["fault"]["events"]["@0.5"].get(k, {}).get("detected")
                    for k in FAULTS
                },
                "fault_false_alarms_per_min": m["fault"]["events"]["@0.5"]["false_alarms_per_min"],
            }
    with open(os.path.join(args.out, "ablation.json"), "w") as f:
        json.dump(summary, f, indent=1)
    keys = sorted({k for v in summary.values() for g in VIEWS if g in v for k in v[g]})
    lines = []
    for g in VIEWS:
        lines.append(f"== {g}")
        lines.append("size        params   cpu_ms " + " ".join(f"{k}" for k in keys))
        for tag, v in summary.items():
            if g in v:
                lines.append(
                    f"{tag:10s} {v['info']['params']:8d} {v['info']['cpu_ms_per_step']:7.3f} "
                    + " ".join(fmt(v[g].get(k)) for k in keys)
                )
    with open(os.path.join(args.out, "ablation.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
