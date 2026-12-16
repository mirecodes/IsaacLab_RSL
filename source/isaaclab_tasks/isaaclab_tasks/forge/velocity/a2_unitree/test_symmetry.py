# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The left-right mirror of ``mdp/symmetry.py`` on this task's term layout: mirroring twice is the identity, every
term follows its own definition (gravity y, command v_y and w_z, joints by name, scan by offset), and the mirrored
gait clock keeps the trot of ``feet_gait`` valid. Pure torch on a fake layout (the module is loaded by path, so
neither Isaac Lab nor the simulator is needed): ``pytest test_symmetry.py``."""

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import torch

_spec = importlib.util.spec_from_file_location("a2u_symmetry", Path(__file__).parent / "mdp" / "symmetry.py")
sym = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sym)

# not the real order on purpose: type-major joints, Unitree's feet order
JOINTS = [f"{leg}_{kind}_joint" for kind in ("hip", "thigh", "calf") for leg in ("FR", "RL", "FL", "RR")]
FEET = ["FR_foot", "FL_foot", "RR_foot", "RL_foot"]
SCANNERS = [f"foot_scanner_{f[:2]}" for f in FEET]
BODIES = ["base_link"] + [f"{leg}_{part}" for leg in ("FL", "FR", "RL", "RR") for part in ("thigh", "calf", "foot")]
GRID = [(x * 0.1, y * 0.1) for x in range(-3, 4) for y in range(-2, 3)]  # 7 x 5, row-major in x
PERIOD, THRESHOLD, OFFSET = 0.6, 0.56, [0.0, 0.5, 0.5, 0.0]  # env_cfg ``foot_gait``, feet in FEET order


class Env(SimpleNamespace):
    __hash__ = object.__hash__


def _cfg(params=None, clip=None, scale=None, noise=None):
    return SimpleNamespace(params=params or {}, history_length=0, clip=clip, scale=scale, noise=noise, modifiers=None)


def _grid(cfg, device):
    starts = torch.tensor([[x, y, 0.0] for x, y in GRID])
    return starts, torch.zeros_like(starts)


def make_env():
    feet = SimpleNamespace(name="contact_forces", body_ids=[BODIES.index(n) for n in FEET])
    hip = {"FL": -0.1, "FR": 0.1, "RL": -0.1, "RR": 0.1}
    q0 = torch.tensor([hip[n[:2]] if "hip" in n else (0.9 if "thigh" in n else -1.8) for n in JOINTS])[None]
    robot = SimpleNamespace(
        joint_names=JOINTS,
        find_joints=lambda keys, preserve_order=False: (list(range(12)), JOINTS),
        data=SimpleNamespace(default_joint_pos=q0),
    )
    scan = SimpleNamespace(
        cfg=SimpleNamespace(
            pattern_cfg=SimpleNamespace(func=_grid), offset=SimpleNamespace(pos=(0, 0, 20)), ray_alignment="yaw"
        )
    )
    scene = type("Scene", (dict,), {})(robot=robot)
    scene.sensors = {"contact_forces": SimpleNamespace(body_names=BODIES), "height_scanner": scan}
    unoise = SimpleNamespace(n_min=-0.1, n_max=0.1)
    proprio = [
        ("base_ang_vel", 3, _cfg(noise=unoise)),
        ("projected_gravity", 3, _cfg(noise=unoise)),
        ("velocity_commands", 3, _cfg()),
        ("phase", 2, _cfg()),
        ("joint_pos", 12, _cfg(noise=unoise)),
        ("joint_vel", 12, _cfg(noise=unoise)),
        ("actions", 12, _cfg()),
    ]
    scan_term = (
        "height_scan",
        len(GRID),
        _cfg({"sensor_cfg": SimpleNamespace(name="height_scanner")}, (-5.0, 5.0), 0.2),
    )
    groups = {
        "policy": proprio + [scan_term],
        "critic": [("base_lin_vel", 3, _cfg())]
        + proprio
        + [
            scan_term,
            ("foot_height", 4, _cfg({"sensor_names": SCANNERS})),
            ("foot_air_time", 4, _cfg({"sensor_cfg": feet})),
            ("foot_contact", 4, _cfg({"sensor_cfg": feet})),
            ("foot_contact_forces", 12, _cfg({"sensor_cfg": feet})),
        ],
    }
    manager = SimpleNamespace(
        active_terms={g: [t[0] for t in terms] for g, terms in groups.items()},
        group_obs_term_dim={g: [(t[1],) for t in terms] for g, terms in groups.items()},
        _group_obs_term_cfgs={g: [t[2] for t in terms] for g, terms in groups.items()},
        _group_obs_concatenate={g: True for g in groups},
    )
    action_cfg = SimpleNamespace(asset_name="robot", joint_names=[".*"], preserve_order=False)
    return Env(
        device="cpu",
        scene=scene,
        observation_manager=manager,
        action_manager=SimpleNamespace(
            active_terms=["joint_pos"], get_term=lambda name: SimpleNamespace(cfg=action_cfg)
        ),
    )


def _slice(env, group, term):
    """Slice of ``term`` in the flat ``group``."""
    names, dims = env.observation_manager.active_terms[group], env.observation_manager.group_obs_term_dim[group]
    start = sum(d[0] for d in dims[: names.index(term)])
    return slice(start, start + dims[names.index(term)][0])


def _stance(t):
    """``feet_gait`` stance of the four feet (FEET order) at time ``t`` [s]."""
    return torch.tensor([((t / PERIOD + o) % 1.0) < THRESHOLD for o in OFFSET])


def test_mirror_twice_is_identity():
    env = make_env()
    obs = {g: torch.randn(5, sum(d[0] for d in dims)) for g, dims in env.observation_manager.group_obs_term_dim.items()}
    actions = torch.randn(5, 12)
    aug, actions_aug = sym.compute_symmetric_states(env, obs, actions)
    for g, x in obs.items():
        assert torch.equal(aug[g][:5], x) and not torch.allclose(aug[g][5:], x), g
        again, _ = sym.compute_symmetric_states(env, {k: v[5:] for k, v in aug.items()}, None)
        assert torch.allclose(again[g][5:], x), g
    assert torch.equal(actions_aug[:5], actions)
    _, twice = sym.compute_symmetric_states(env, None, actions_aug[5:])
    assert torch.allclose(twice[5:], actions)


def test_terms_follow_their_definition():
    env = make_env()
    obs = {g: torch.randn(1, sum(d[0] for d in dims)) for g, dims in env.observation_manager.group_obs_term_dim.items()}
    actions = torch.randn(1, 12)
    aug, actions_aug = sym.compute_symmetric_states(env, obs, actions)
    for g in obs:
        x, m = obs[g][0], aug[g][1]
        s = lambda term: _slice(env, g, term)  # noqa: E731
        assert torch.equal(m[s("projected_gravity")], x[s("projected_gravity")] * torch.tensor([1.0, -1, 1]))
        assert torch.equal(m[s("velocity_commands")], x[s("velocity_commands")] * torch.tensor([1.0, -1, -1]))
        assert torch.equal(m[s("base_ang_vel")], x[s("base_ang_vel")] * torch.tensor([-1.0, 1, -1]))
        for term in ("joint_pos", "joint_vel", "actions"):
            for i, name in enumerate(JOINTS):
                j = JOINTS.index(sym.mirror_name(name))
                sign = -1.0 if "hip" in name else 1.0
                assert m[s(term)][i] == sign * x[s(term)][j], (term, name)
        # scan: the ray at (x, y) holds what the ray at (x, -y) held
        for r, (px, py) in enumerate(GRID):
            assert m[s("height_scan")][r] == x[s("height_scan")][GRID.index((px, -py))]
    # per-foot terms of the critic swap FR <-> FL and RR <-> RL
    c, mc = obs["critic"][0], aug["critic"][1]
    for term, width, signs in (("foot_height", 1, (1.0,)), ("foot_contact_forces", 3, (1.0, -1.0, 1.0))):
        a, b = c[_slice(env, "critic", term)].view(4, width), mc[_slice(env, "critic", term)].view(4, width)
        for i, foot in enumerate(FEET):
            assert torch.equal(b[i], a[FEET.index(sym.mirror_name(foot))] * torch.tensor(signs)), (term, foot)
    assert torch.equal(actions_aug[1, JOINTS.index("FL_hip_joint")], -actions[0, JOINTS.index("FR_hip_joint")])


def test_mirrored_phase_keeps_the_trot():
    """Mirror the stance pattern (swap FR <-> FL, RR <-> RL): it must be the pattern of the clock the mirror feeds."""
    swap = [FEET.index(sym.mirror_name(f)) for f in FEET]
    for t in torch.linspace(0.0, 3.0, 61).tolist():
        angle = t % PERIOD / PERIOD * 2.0 * math.pi
        clock = torch.tensor([math.sin(angle), math.cos(angle)])
        mirrored = clock * torch.tensor(sym._PHASE)  # what the policy sees after the mirror
        t_seen = (math.atan2(mirrored[0], mirrored[1]) % (2.0 * math.pi)) / (2.0 * math.pi) * PERIOD
        assert torch.equal(_stance(t)[swap], _stance(t_seen)), (t, t_seen)
