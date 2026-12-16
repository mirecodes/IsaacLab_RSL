# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The left-right mirror tables must be built from names: mirroring twice is the identity, every joint and ray maps
to its counterpart, and an unknown term, group or asymmetric pattern raises. Pure torch on fake layouts (the module
is loaded by path, so neither Isaac Lab nor the simulator is needed)."""

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_spec = importlib.util.spec_from_file_location("a2_symmetry", Path(__file__).parent / "mdp" / "symmetry.py")
sym = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sym)

# deliberately not the A2 order: type-major joints, and feet / legs / scanners in shuffled orders
JOINTS = [f"{leg}_{kind}_joint" for kind in ("hip", "thigh", "calf") for leg in ("FR", "RL", "FL", "RR")]
FEET = ["RL_foot", "FL_foot", "RR_foot", "FR_foot"]
LEGS = ["FR_thigh", "RL_thigh", "FL_thigh", "RR_thigh", "FL_calf", "RR_calf", "FR_calf", "RL_calf"]
SCANNERS = ["foot_scanner_RR", "foot_scanner_FL", "foot_scanner_RL", "foot_scanner_FR"]
BODIES = ["base_link"] + [f"{leg}_{part}" for leg in ("FL", "FR", "RL", "RR") for part in ("thigh", "calf", "foot")]


class Env(SimpleNamespace):
    """A fake env the tables can be cached on (weak-referenceable and hashable, like the real one)."""

    __hash__ = object.__hash__


def _pattern(cfg, device):
    """Center ray plus 8 rays on a circle, as ``concentric_circles_pattern`` (in the order of its angles)."""
    angles = torch.arange(8) * (2.0 * math.pi / 8)
    ring = torch.stack((cfg.radius * torch.cos(angles), cfg.radius * torch.sin(angles), torch.zeros(8)), -1)
    starts = torch.cat((torch.zeros(1, 3), ring), 0)
    return starts, torch.zeros_like(starts)


def _sensor(radius=0.1, num_rays=None):
    pattern = SimpleNamespace(func=_pattern, radius=radius)
    return SimpleNamespace(cfg=SimpleNamespace(pattern_cfg=pattern, offset=SimpleNamespace(pos=(0, 0, 0.5)), ray_alignment="yaw"))


def _cfg(params=None, history=0, clip=None, scale=None, noise=None):
    return SimpleNamespace(
        params=params or {}, history_length=history, clip=clip, scale=scale, noise=noise, modifiers=None
    )


def _ids(names, selected):
    return [names.index(n) for n in selected]


def make_env(extra_terms=None):
    contact = SimpleNamespace(body_names=BODIES)
    feet = SimpleNamespace(name="contact_forces", body_ids=_ids(BODIES, FEET))
    legs = SimpleNamespace(name="contact_forces", body_ids=_ids(BODIES, LEGS))
    robot = SimpleNamespace(
        joint_names=JOINTS,
        body_names=BODIES,
        find_joints=lambda keys, preserve_order=False: (list(range(12)), JOINTS),
        data=SimpleNamespace(default_joint_pos=_default_pose()),
    )
    friction_cfg = SimpleNamespace(
        params={"asset_cfg": SimpleNamespace(name="robot", body_ids=_ids(BODIES, FEET))},
    )
    groups = {
        "policy": [
            ("base_lin_vel", 3, _cfg()),
            ("base_ang_vel", 3, _cfg()),
            ("projected_gravity", 3, _cfg()),
            ("velocity_commands", 3, _cfg()),
            ("joint_pos", 12, _cfg()),
            ("joint_vel", 12, _cfg()),
            ("actions", 12, _cfg()),
        ],
        "privileged": [
            ("foot_contact", 4, _cfg({"sensor_cfg": feet})),
            ("foot_contact_forces", 12, _cfg({"sensor_cfg": feet}, clip=(-1500.0, 1500.0), scale=0.01)),
            ("foot_contact_normals", 12, _cfg({"sensor_cfg": feet})),
            ("foot_friction", 4, _cfg({"event_name": "foot_friction"})),
            ("leg_contact", 8, _cfg({"sensor_cfg": legs})),
            ("external_wrench", 6, _cfg({"asset_cfg": SimpleNamespace(body_ids=[0])}, scale=0.05)),
        ],
        "terrain": [
            ("foot_heights", 36, _cfg({"sensor_names": SCANNERS}, clip=(-1.0, 1.0))),
            ("time_since_touchdown", 4, _cfg({"sensor_cfg": feet})),
            ("joint_pos_history", 24, _cfg(history=2)),
        ],
    }
    groups.update(extra_terms or {})
    manager = SimpleNamespace(
        active_terms={g: [t[0] for t in terms] for g, terms in groups.items()},
        group_obs_term_dim={g: [(t[1],) for t in terms] for g, terms in groups.items()},
        _group_obs_term_cfgs={g: [t[2] for t in terms] for g, terms in groups.items()},
        _group_obs_concatenate={g: True for g in groups},
    )
    action_cfg = SimpleNamespace(asset_name="robot", joint_names=[".*"], preserve_order=False)
    return Env(
        device="cpu",
        scene=SimpleNamespace(sensors={"contact_forces": contact, **{name: _sensor() for name in SCANNERS}}),
        observation_manager=manager,
        action_manager=SimpleNamespace(
            active_terms=["joint_pos"], get_term=lambda name: SimpleNamespace(cfg=action_cfg)
        ),
        event_manager=SimpleNamespace(get_term_cfg=lambda name: friction_cfg),
    ), robot


def _default_pose():
    hip = {"FL": -0.1, "FR": 0.1, "RL": -0.1, "RR": 0.1}
    q = [hip[n[:2]] if "hip" in n else (0.9 if "thigh" in n else -1.8) for n in JOINTS]
    return torch.tensor(q)[None]


class Scene(dict):
    """``scene["robot"]`` plus ``scene.sensors``."""


def build(extra_terms=None):
    env, robot = make_env(extra_terms)
    scene = Scene(robot=robot)
    scene.sensors = env.scene.sensors
    env.scene = scene
    return env


def random_obs(env, batch=5):
    manager = env.observation_manager
    return {g: torch.randn(batch, sum(d[0] for d in dims)) for g, dims in manager.group_obs_term_dim.items()}


def test_mirror_twice_is_identity():
    env = build()
    obs, actions = random_obs(env), torch.randn(5, 12)
    obs_aug, actions_aug = sym.compute_symmetric_states(env, obs, actions)
    for group, x in obs.items():
        assert obs_aug[group].shape[0] == 10 and torch.equal(obs_aug[group][:5], x)
        assert not torch.allclose(obs_aug[group][5:], x), group
        again, _ = sym.compute_symmetric_states(env, {g: v[5:] for g, v in obs_aug.items()}, None)
        assert torch.allclose(again[group][5:], x), group
    assert torch.equal(actions_aug[:5], actions)
    _, twice = sym.compute_symmetric_states(env, None, actions_aug[5:])
    assert torch.allclose(twice[5:], actions)


def test_joint_map_follows_names():
    perm, sign = sym._joint_map(JOINTS)
    for i, name in enumerate(JOINTS):
        assert JOINTS[perm[i]] == sym.mirror_name(name)
        assert sym.mirror_name(JOINTS[perm[i]]) == name
        assert sign[i] == (-1.0 if "hip" in name else 1.0)
    assert JOINTS[perm[JOINTS.index("FL_hip_joint")]] == "FR_hip_joint"
    assert JOINTS[perm[JOINTS.index("RR_calf_joint")]] == "RL_calf_joint"


def test_term_rules():
    env = build()
    obs = {g: torch.zeros(1, sum(d[0] for d in dims)) for g, dims in env.observation_manager.group_obs_term_dim.items()}
    obs["policy"][0, :12] = torch.tensor([1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    aug, _ = sym.compute_symmetric_states(env, obs, None)
    # lin vel vector, ang vel pseudo-vector, gravity vector, command (vx, -vy, -wz)
    assert aug["policy"][1, :12].tolist() == [1, -2, 3, -4, 5, -6, 7, -8, 9, 10, -11, -12]
    # wrench: force vector, torque pseudo-vector
    obs["privileged"][0, -6:] = torch.tensor([1.0, 2, 3, 4, 5, 6])
    aug, _ = sym.compute_symmetric_states(env, obs, None)
    assert aug["privileged"][1, -6:].tolist() == [1, -2, 3, -4, 5, -6]
    # per-foot scalars swap: feet are ordered RL FL RR FR
    obs["privileged"][0, :4] = torch.tensor([1.0, 2, 3, 4])
    aug, _ = sym.compute_symmetric_states(env, obs, None)
    assert aug["privileged"][1, :4].tolist() == [3, 4, 1, 2]


def test_ray_permutation_maps_offsets():
    env = build()
    perm, sign = sym._ray_maps(env, SCANNERS)
    offsets = {name: sym._ray_offsets(env.scene.sensors[name]) for name in SCANNERS}
    assert sorted(perm) == list(range(36)) and set(sign) == {1.0}
    for i, name in enumerate(SCANNERS):
        for r in range(9):
            src = perm[i * 9 + r]
            src_name, src_ray = SCANNERS[src // 9], src % 9
            assert src_name == sym.mirror_name(name)
            x, y = offsets[name][r].tolist()
            sx, sy = offsets[src_name][src_ray].tolist()
            assert abs(sx - x) < 1e-6 and abs(sy + y) < 1e-6


def test_history_blocks():
    env = build()
    perm, sign = sym._group_table(env, "terrain")
    # the last 24 entries are two blocks of the joint map
    block, bsign = sym._joint_map(JOINTS)
    assert perm[-24:-12].tolist() == [40 + p for p in block] and perm[-12:].tolist() == [52 + p for p in block]
    assert sign[-24:].tolist() == bsign * 2


def test_unknown_term_group_and_pattern_raise():
    with pytest.raises(NotImplementedError, match="mystery"):
        sym.compute_symmetric_states(build({"policy": [("mystery", 3, _cfg())]}), {"policy": torch.zeros(2, 3)}, None)
    env = build()
    with pytest.raises(KeyError, match="nope"):
        sym.compute_symmetric_states(env, {"nope": torch.zeros(2, 3)}, None)
    env = build()
    env.scene.sensors["foot_scanner_FL"].cfg.pattern_cfg.func = lambda cfg, device: (
        torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.05, 0.0]] + [[0.0, 0.0, 0.0]] * 7),
        torch.zeros(9, 3),
    )
    with pytest.raises(ValueError, match="not y-symmetric"):
        sym._ray_maps(env, SCANNERS)
    # asymmetric clip on a sign-flipped term
    with pytest.raises(ValueError, match="asymmetric clip"):
        sym.compute_symmetric_states(
            build({"policy": [("base_lin_vel", 3, _cfg(clip=(0.0, 1.0)))]}), {"policy": torch.zeros(2, 3)}, None
        )
