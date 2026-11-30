# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play a trained RSL-RL locomotion policy on many robots and save the seconds before every failure.

Every robot keeps a ring buffer of the last ``--buffer_s`` seconds of its state. An event saves that buffer to
``events/<id>.npz`` and indexes it in ``index.csv``. Events are:

* a task termination other than a time-out, always; the robot is reset. Only the ``--terminations`` terms
  (default: base contact) stay active, the task's other failure terms (e.g. large tilt) are removed;
* with ``--contact_onsets``, also the onset of contact on a non-foot body (base, hip, thigh, calf), after a
  ``--grace_s`` spawn grace and at most once per robot per buffer length; the robot keeps walking.

With ``--max_triggers`` and a task that sets ``event_trigger`` (``forge/surveillance``), windows of the same length
centered on the trigger's rising edges (the terrain event acting on the robot, or random normal walking) are saved
apart from the failures, into ``triggers/events/`` and ``triggers/index.csv``, spread evenly over ``--max_steps``.
They do not stop the collection.

Every finished episode (failure, time-out, or leaving its tile on a terrain map) is listed in ``episodes.csv``, and
``summary.json`` holds the success rate and play time per difficulty row. See ``README.md`` next to this file for
the data layout. Runs headless until ``--max_events`` events or ``--max_steps`` env steps, e.g. on Euler::

    euler enqueue fault_a2_robust -- python scripts/forge/surveillance/collect.py \\
        --task IsaacContrib-Velocity-A2Study-RobustTeacher \\
        --checkpoint /workspace/isaaclab/logs/rsl_rl/a2_study_robust_teacher/<run>/model_2999.pt
"""

# set before importing anything that defines Warp kernels (see play.py)
import warp as wp

wp.config.enable_backward = False

import argparse  # noqa: E402
import contextlib  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from campaign import summarize  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab.managers import RecorderTerm, RecorderTermCfg  # noqa: E402
from isaaclab.managers import ObservationTermCfg as ObsTerm  # noqa: E402
from isaaclab.managers import TerminationTermCfg as DoneTerm  # noqa: E402
from isaaclab.managers.recorder_manager import DatasetExportMode, RecorderManagerBaseCfg  # noqa: E402
from isaaclab.utils import configclass, to_dict  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402

from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args  # noqa: E402
from isaaclab_rl.entrypoints.backends.play_rsl_rl import _parse_args, _resolve_checkpoint  # noqa: E402
from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

logger = logging.getLogger(__name__)

RUNNERS = {"OnPolicyRunner": OnPolicyRunner, "DistillationRunner": DistillationRunner}
EPISODE_FIELDS = ["episode", "env_id", "end_step", "end_time_s", "duration_s", "terrain_level", "terrain_type",
                  "outcome", "failure"]  # fmt: skip
STREAM_KEYS = {
    "root_pos_w", "root_quat_w", "root_lin_vel_w", "root_lin_vel_b", "root_ang_vel_b", "projected_gravity_b",
    "root_acc_w", "joint_pos", "joint_vel", "joint_pos_target", "computed_torque", "applied_torque", "body_pos_w",
    "body_lin_vel_w", "contact_force_w", "base_terrain_height", "command_base_velocity", "action",
    "action_joint_pos_phase", "value", "episode_step", "terminated", "time_out",
}  # fmt: skip
"""Fields of the ``--stream_s`` chunks (plus the label groups ``obs_fault``, ``obs_foot_stuck`` and ``terrain_*``)."""


class FaultRecorder(RecorderTerm):
    """Keeps the last ``buffer_s`` seconds of every robot on the GPU and saves them on events (see module doc).

    Frame ``t`` is sampled at the end of env step ``t``, before resets: the state ``s_t``, the observation
    ``o_t`` computed from it, the critic value ``V(o_t)``, and the action ``a_{t-1}`` that led to ``s_t``.
    """

    def __init__(self, cfg: "FaultRecorderCfg", env):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.contact = env.scene["contact_forces"]
        self.scanner = env.scene.sensors.get("height_scanner")
        self.trigger_ids, self.trigger_names = self.contact.find_bodies(cfg.trigger_bodies, preserve_order=True)
        self.num_frames = round(cfg.buffer_s / env.step_dt)
        self.value_fn = None
        """Critic ``obs_buf -> V`` [num_envs]; set by the script once the policy is loaded."""
        self.num_events = 0
        self.num_terminal = 0
        self._buffers: dict[str, torch.Tensor] | None = None
        self._terrain_event = None
        """The terrain event term (``forge/terrain`` maps), False without one; looked up at the first sample."""
        self._ptr = 0
        self.grace_frames = round(cfg.grace_s / env.step_dt)
        self._length = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._since_event = torch.full_like(self._length, self.num_frames)
        self._in_contact = torch.zeros(env.num_envs, len(self.trigger_ids), dtype=torch.bool, device=env.device)
        self._new_index(cfg.output_dir)
        # event triggers: the task's env -> bool [num_envs], a window centered on each rising edge
        self.trigger = getattr(env.cfg, "event_trigger", None) if cfg.max_triggers > 0 else None
        self.num_triggers = 0
        self.post_frames = self.num_frames // 2
        self._trigger_dir = os.path.join(cfg.output_dir, "triggers")
        self._signal = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._wait = torch.full_like(self._length, -1)
        """Frames until a started trigger window is saved; -1: none."""
        self._since_trigger = torch.full_like(self._length, self.num_frames)
        self.quiet_frames = round(cfg.trigger_quiet_s / env.step_dt)
        self._quiet = torch.zeros_like(self._length)
        """Frames the trigger has been off."""
        if self.trigger is not None:
            self._new_index(self._trigger_dir)
        self.episodes: list[dict] = []
        self._episodes_path = os.path.join(cfg.output_dir, "episodes.csv")
        with open(self._episodes_path, "w", newline="") as f:
            csv.writer(f).writerow(EPISODE_FIELDS)

    @staticmethod
    def _new_index(root: str) -> None:
        os.makedirs(os.path.join(root, "events"), exist_ok=True)
        with open(os.path.join(root, "index.csv"), "w", newline="") as f:
            csv.writer(f).writerow(
                ["event", "env_id", "step", "sim_time_s", "episode_step", "num_frames", "terrain_level",
                 "terrain_type", "terminal", "terminations", "base_contact", "contact_bodies"]
            )  # fmt: skip

    def sample(self) -> dict[str, torch.Tensor]:
        """Everything logged per step, each of shape (num_envs, ...)."""
        env, d, c = self._env, self.robot.data, self.contact.data
        frame = {
            # base
            "root_pos_w": d.root_link_pos_w,
            "root_quat_w": d.root_link_quat_w,
            "root_lin_vel_w": d.root_link_lin_vel_w,
            "root_ang_vel_w": d.root_link_ang_vel_w,
            "root_lin_vel_b": d.root_link_lin_vel_b,
            "root_ang_vel_b": d.root_link_ang_vel_b,
            "projected_gravity_b": d.projected_gravity_b,
            # IMU-like base acceleration (linear, angular) at the base CoM
            "root_acc_w": d.body_com_acc_w.torch[:, 0],
            # joints
            "joint_pos": d.joint_pos,
            "joint_vel": d.joint_vel,
            "joint_acc": d.joint_acc,
            "joint_pos_target": d.joint_pos_target,
            "computed_torque": d.computed_torque,
            "applied_torque": d.applied_torque,
            # bodies (articulation body order)
            "body_pos_w": d.body_link_pos_w,
            "body_quat_w": d.body_link_quat_w,
            "body_lin_vel_w": d.body_link_lin_vel_w,
            "body_com_pos_w": d.body_com_pos_w,
            # contacts (contact-sensor body order)
            "contact_force_w": c.net_forces_w,
            "contact_normal_force_w": c.net_normal_forces_w,
            "contact_friction_force_w": c.net_friction_forces_w,
            "contact_air_time": c.current_air_time,
            "contact_time": c.current_contact_time,
            # policy
            "action": env.action_manager.action,
            # episode bookkeeping (for --stream_s): steps since the reset, and the end flags of this step
            "episode_step": env.episode_length_buf,
            "terminated": env.reset_terminated,
            "time_out": env.reset_time_outs,
        }
        frame = {k: v.torch if hasattr(v, "torch") else v for k, v in frame.items() if v is not None}
        if self.scanner is not None:
            # terrain height below the base: mean of the height-scanner hits, as in mdp.base_height_l2
            frame["base_terrain_height"] = self.scanner.data.ray_hits_w.torch[..., 2].mean(dim=1)
        for name in env.command_manager.active_terms:
            frame[f"command_{name}"] = env.command_manager.get_command(name)
        for name in env.action_manager.active_terms:
            term = env.action_manager.get_term(name)
            if hasattr(term, "phase"):
                frame[f"action_{name}_phase"] = term.phase
        for group, obs in env.obs_buf.items():
            if isinstance(obs, dict):
                frame.update({f"obs_{group}_{term}": value for term, value in obs.items()})
            else:
                frame[f"obs_{group}"] = obs
        if self.value_fn is not None:
            frame["value"] = self.value_fn(env.obs_buf)
        # privileged state of the terrain event (forge/terrain's terrain_step), per foot: labels and the stone replay
        if self._terrain_event is None:
            terms = [name for names in env.event_manager.active_terms.values() for name in names]
            self._terrain_event = env.event_manager.get_term_cfg("terrain").func if "terrain" in terms else False
        event = self._terrain_event
        if event:
            frame.update(terrain_foot_mu=event.foot_mu, terrain_low_mu=event.low_mu, terrain_on_ice=event.on_ice,
                         terrain_in_sand=event.in_sand, terrain_collapse=event.collapse_event)  # fmt: skip
            if event.rocks is not None:
                frame["rock_pose_w"] = event.rocks.data.body_link_pose_w.torch
        return frame

    def record_post_step(self):
        env = self._env
        frame = self.sample()
        if self._buffers is None:
            n = (env.num_envs, self.num_frames)
            self._buffers = {k: torch.zeros(n + v.shape[1:], dtype=v.dtype, device=v.device) for k, v in frame.items()}
        for key, value in frame.items():
            self._buffers[key][:, self._ptr] = value
        self._ptr = (self._ptr + 1) % self.num_frames
        self._length += 1
        if self.cfg.stream:
            # continuous log: every full buffer of every robot is a chunk; no event or trigger windows
            if self._ptr == 0:
                self._save_stream()
            return None, None
        self._since_event += 1
        # non-foot contact over the sensor history, as in mdp.illegal_contact
        history = self.contact.data.net_normal_forces_w_history.torch[:, :, self.trigger_ids]
        in_contact = history.norm(dim=-1).amax(dim=1) > self.cfg.threshold
        onset = (in_contact & ~self._in_contact).any(dim=1)
        self._in_contact = in_contact
        # reset_terminated excludes time-outs; it is computed before this hook within env.step
        save = env.reset_terminated.clone()
        if self.cfg.contact_onsets:
            save |= onset & (self._length > self.grace_frames) & (self._since_event >= self.num_frames)
        ids = save.nonzero().squeeze(-1)
        if len(ids) > 0:
            self._save(ids, in_contact[ids])
            self._since_event[ids] = 0
        if self.trigger is not None:
            self._update_triggers(in_contact)
        return None, None

    def _update_triggers(self, in_contact: torch.Tensor) -> None:
        """Save the trigger windows that are complete; start one on a rising edge of the trigger after it has been off
        for ``trigger_quiet_s`` (an onset, not a foot re-entering an ice cell or a sand patch the robot is already
        crossing), for robots with enough history for a full window, at least a window after their last trigger,
        within the budget: at most
        ``max_triggers``, and with ``pace_steps`` at most ``max_triggers * step / pace_steps`` so far (spread over
        the play)."""
        env, cfg = self._env, self.cfg
        self._since_trigger += 1
        self._wait[self._wait > 0] -= 1
        due = (self._wait == 0).nonzero().squeeze(-1)
        if len(due) > 0:
            self._save(due, in_contact[due], triggers=True)
            self._wait[due] = -1
        signal = self.trigger(env)
        rising = signal & ~self._signal & (self._quiet >= self.quiet_frames)
        self._signal = signal
        self._quiet = torch.where(signal, 0, self._quiet + 1)
        budget = cfg.max_triggers
        if cfg.pace_steps:
            budget = min(budget, math.ceil(cfg.max_triggers * env.common_step_counter / cfg.pace_steps))
        budget -= self.num_triggers + int((self._wait >= 0).sum())
        start = rising & (self._wait < 0) & (self._since_trigger >= self.num_frames)
        start &= self._length >= self.num_frames - self.post_frames
        ids = start.nonzero().squeeze(-1)
        if budget <= 0 or len(ids) == 0:
            return
        ids = ids[torch.randperm(len(ids), device=ids.device)[:budget]]
        self._wait[ids] = self.post_frames
        self._since_trigger[ids] = 0

    def record_pre_reset(self, env_ids):
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self._env.device)
        self._log_episodes(ids[self._length[ids] > 0])
        self._length[ids] = 0
        self._since_event[ids] = self.num_frames
        # a trigger window cut by the reset is dropped (a fall inside it is a failure event)
        self._wait[ids] = -1
        self._signal[ids] = False
        self._quiet[ids] = 0
        return None, None

    def _log_episodes(self, ids: torch.Tensor, running: bool = False) -> None:
        """Append the episodes of ``ids`` (ending now) to ``episodes.csv``; outcome = the first termination hit,
        failure terms before time-outs, or ``running`` for the episodes still going when the collection stops."""
        if len(ids) == 0:
            return
        env = self._env
        manager = env.termination_manager
        names = sorted(manager.active_terms, key=lambda name: manager.get_term_cfg(name).time_out)
        hits = torch.stack([manager.get_term(name)[ids] for name in names], dim=1).cpu().numpy()
        levels = getattr(env.scene.terrain, "terrain_levels", None)
        types = getattr(env.scene.terrain, "terrain_types", None)
        lengths = self._length[ids].tolist()
        rows = []
        for i, env_id in enumerate(ids.tolist()):
            hit = [name for name, h in zip(names, hits[i]) if h]
            row = {
                "episode": len(self.episodes),
                "env_id": env_id,
                "end_step": env.common_step_counter,
                "end_time_s": round(env.common_step_counter * env.step_dt, 2),
                "duration_s": round(lengths[i] * env.step_dt, 2),
                "terrain_level": int(levels[env_id]) if levels is not None else -1,
                "terrain_type": int(types[env_id]) if types is not None else -1,
                "outcome": "running" if running else (hit[0] if hit else "reset"),
                "failure": not running and bool(hit) and not manager.get_term_cfg(hit[0]).time_out,
            }
            self.episodes.append(row)
            rows.append([row[k] for k in EPISODE_FIELDS])
        with open(self._episodes_path, "a", newline="") as f:
            csv.writer(f).writerows(rows)

    def finish(self) -> None:
        """Log the running episodes as ``running``."""
        self._log_episodes((self._length > 0).nonzero().squeeze(-1), running=True)

    def _save_stream(self) -> None:
        """Save the full buffer of every robot (oldest frame first, since ``_ptr`` is 0) to
        ``stream/<chunk>.npz``, fields of :data:`STREAM_KEYS` only, as (num_envs, num_frames, ...). Float fields are
        float16, except positions and the label groups (float32)."""
        env = self._env
        out = {}
        for key, value in self._buffers.items():
            if key not in STREAM_KEYS and not key.startswith(("obs_fault", "obs_foot_stuck", "terrain_")):
                continue
            value = value.cpu().numpy()
            if value.dtype == np.float32 and not (key.endswith("pos_w") or key.startswith("obs_")
                                                  or key in ("base_terrain_height", "episode_step")):  # fmt: skip
                value = value.astype(np.float16)
            out[key] = value
        terrain = env.scene.terrain
        levels = getattr(terrain, "terrain_levels", None)
        os.makedirs(os.path.join(self.cfg.output_dir, "stream"), exist_ok=True)
        np.savez_compressed(
            os.path.join(self.cfg.output_dir, "stream", f"{self.num_events:05d}.npz"),
            **out,
            end_step=env.common_step_counter,
            terrain_level=levels.cpu().numpy() if levels is not None else np.full(env.num_envs, -1),
            env_origin=terrain.env_origins.cpu().numpy(),
        )
        # chunks count as events (stops the run at --max_events chunks)
        self.num_events += 1
        self.num_terminal += int(self._buffers["terminated"].sum())

    def _save(self, ids: torch.Tensor, in_contact: torch.Tensor, triggers: bool = False) -> None:
        """Save the windows of ``ids``: failures into ``events/``, trigger windows into ``triggers/events/``."""
        env = self._env
        root = self._trigger_dir if triggers else self.cfg.output_dir
        first = self.num_triggers if triggers else self.num_events
        manager = env.termination_manager
        # oldest -> newest; _ptr is the next slot to write, i.e. the oldest frame
        order = (torch.arange(self.num_frames, device=env.device) + self._ptr) % self.num_frames
        data = {k: v[ids][:, order].cpu().numpy() for k, v in self._buffers.items()}
        lengths = self._length[ids].clamp(max=self.num_frames).tolist()
        in_contact = in_contact.cpu().numpy()
        failures = {
            name: manager.get_term(name)[ids].cpu().numpy()
            for name in manager.active_terms
            if not manager.get_term_cfg(name).time_out
        }
        terrain = env.scene.terrain
        levels = getattr(terrain, "terrain_levels", None)
        types = getattr(terrain, "terrain_types", None)
        rows = []
        for i, env_id in enumerate(ids.tolist()):
            n = lengths[i]
            bodies = [name for name, hit in zip(self.trigger_names, in_contact[i]) if hit]
            terminations = [name for name, hit in failures.items() if hit[i]]
            level = int(levels[env_id]) if levels is not None else -1
            col = int(types[env_id]) if types is not None else -1
            np.savez_compressed(
                os.path.join(root, "events", f"{first + i:06d}.npz"),
                **{k: v[i, -n:] for k, v in data.items()},
                env_id=env_id,
                step=env.common_step_counter,
                env_origin=terrain.env_origins[env_id].cpu().numpy(),
                terrain_level=level,
                terrain_type=col,
                terminations=np.array(terminations),
                contact_bodies=np.array(bodies),
            )
            rows.append(
                [first + i, env_id, env.common_step_counter, f"{env.common_step_counter * env.step_dt:.2f}",
                 int(env.episode_length_buf[env_id]), n, level, col, bool(terminations), "|".join(terminations),
                 self.robot.body_names[0] in bodies, "|".join(bodies)]
            )  # fmt: skip
            if not triggers:
                self.num_terminal += bool(terminations)
        if triggers:
            self.num_triggers += len(rows)
        else:
            self.num_events += len(rows)
        with open(os.path.join(root, "index.csv"), "a", newline="") as f:
            csv.writer(f).writerows(rows)


@configclass
class FaultRecorderCfg(RecorderTermCfg):
    class_type: type = FaultRecorder
    output_dir: str = ""
    buffer_s: float = 5.0
    trigger_bodies: str = ""
    threshold: float = 1.0
    grace_s: float = 1.0
    contact_onsets: bool = False
    max_triggers: int = 0
    trigger_quiet_s: float = 1.0
    pace_steps: int | None = None
    stream: bool = False


@configclass
class FaultRecorderManagerCfg(RecorderManagerBaseCfg):
    # the term keeps its own files; the manager's episode export stays off
    dataset_export_mode: DatasetExportMode = DatasetExportMode.EXPORT_NONE
    export_in_record_pre_reset: bool = False
    fault: FaultRecorderCfg = FaultRecorderCfg()


def left_tile(env, half_size: float) -> torch.Tensor:
    """The base is more than ``half_size`` (along x or y) from its spawn tile's origin."""
    offset = env.scene["robot"].data.root_link_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
    return offset.abs().amax(dim=1) > half_size


def zero_input(env, dim: int) -> torch.Tensor:
    return torch.zeros(env.num_envs, dim, device=env.device)


def configure_env(env_cfg, fault_args: argparse.Namespace, output_dir: str) -> None:
    """Training env on a fixed terrain, with only the ``--terminations`` failure terms, without disturbances, with
    the fault recorder. On a terrain map, leaving the spawn tile ends the episode as a success (a time-out), so every
    episode belongs to one difficulty row."""
    configure_terrain(env_cfg, env_cfg.seed, fault_args.sub_terrains)
    for name, term in vars(env_cfg.terminations).items():
        if term is not None and not term.time_out and name not in fault_args.terminations:
            setattr(env_cfg.terminations, name, None)
    world = getattr(env_cfg, "terrain_world", None)
    if world is not None:
        env_cfg.scene.terrain.meta_path = os.path.join(output_dir, "terrain_map.yaml")
        half_size = world.tile_size / 2
        env_cfg.terminations.left_tile = DoneTerm(func=left_tile, params={"half_size": half_size}, time_out=True)
    # disturbances: off unless asked for, so failures come from policy and terrain
    if not fault_args.disturbances:
        for name in ("push_robot", "base_external_force_torque"):
            if hasattr(env_cfg.events, name):
                setattr(env_cfg.events, name, None)
    env_cfg.recorders = FaultRecorderManagerCfg(
        fault=FaultRecorderCfg(
            output_dir=output_dir,
            buffer_s=fault_args.stream_s or fault_args.buffer_s,
            trigger_bodies=f"(?!{fault_args.foot_bodies}$).*",
            threshold=fault_args.contact_threshold,
            grace_s=fault_args.grace_s,
            contact_onsets=fault_args.contact_onsets,
            max_triggers=fault_args.max_triggers,
            trigger_quiet_s=fault_args.trigger_quiet_s,
            pace_steps=fault_args.max_steps,
            stream=fault_args.stream_s > 0,
        )
    )


def configure_terrain(env_cfg, seed: int, sub_terrains: list[str] | None = None) -> None:
    """Training terrain grid, optionally only the given sub-terrains, with robots spread over all levels and
    kept on their tile. The generator is seeded, so the same arguments give the same mesh. Terrain maps
    (``forge/terrain`` and the tasks built on them) keep their own spawn rules and curriculum."""
    if not hasattr(env_cfg, "terrain_world"):
        env_cfg.curriculum = None
        env_cfg.scene.terrain.max_init_terrain_level = None
    generator = env_cfg.scene.terrain.terrain_generator
    if generator is not None:
        generator.seed = seed
        if sub_terrains:
            generator.sub_terrains = {name: generator.sub_terrains[name] for name in sub_terrains}


def terrain_mesh(prim_path: str = "/World/ground") -> tuple[np.ndarray, np.ndarray] | None:
    """World-frame vertices and triangles of the terrain mesh on the stage, or None for a ground plane."""
    from pxr import Usd, UsdGeom

    import isaaclab.sim as sim_utils

    prim = sim_utils.get_first_matching_child_prim(prim_path, lambda p: p.GetTypeName() == "Mesh")
    if prim is None:
        return None
    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    transform = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    points = points @ transform[:3, :3].T + transform[:3, 3]
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32).reshape(-1, 3)
    return points.astype(np.float32), faces


def terrain_columns(generator_cfg) -> list[str]:
    """Sub-terrain name of each column of a curriculum terrain (same rule as TerrainGenerator)."""
    names = list(generator_cfg.sub_terrains)
    proportions = np.array([cfg.proportion for cfg in generator_cfg.sub_terrains.values()])
    cumulative = np.cumsum(proportions / proportions.sum())
    return [
        names[np.min(np.where(col / generator_cfg.num_cols + 0.001 < cumulative)[0])]
        for col in range(generator_cfg.num_cols)
    ]


def write_metadata(env, recorder: FaultRecorder, output_dir: str, info: dict) -> None:
    """meta.json (names, limits, run info), env.yaml (full config) and terrain.npz (mesh, origins)."""
    robot = recorder.robot
    terrain = env.scene.terrain
    generator = env.cfg.scene.terrain.terrain_generator
    meta = {
        **info,
        "step_dt": env.step_dt,
        "num_frames": recorder.num_frames,
        "joint_names": robot.joint_names,
        "body_names": robot.body_names,
        "contact_body_names": recorder.contact.body_names,
        "trigger_body_names": recorder.trigger_names,
        "body_mass": robot.data.body_mass.torch[0].cpu().tolist(),
        "joint_pos_limits": robot.data.joint_pos_limits.torch[0].cpu().tolist(),
        "joint_effort_limits": robot.data.joint_effort_limits.torch[0].cpu().tolist(),
        "terrain_columns": terrain_columns(generator) if generator is not None and generator.curriculum else None,
        "quat_convention": "xyzw",
        "fields": {k: list(v.shape[2:]) for k, v in recorder._buffers.items()},
    }
    with open(os.path.join(output_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    dump_yaml(os.path.join(output_dir, "env.yaml"), env.cfg)
    mesh = terrain_mesh()
    arrays = {"env_origins": terrain.env_origins.cpu().numpy()}
    if terrain.terrain_origins is not None:
        arrays["terrain_origins"] = terrain.terrain_origins.cpu().numpy()
    if mesh is not None:
        arrays["vertices"], arrays["faces"] = mesh
    np.savez_compressed(os.path.join(output_dir, "terrain.npz"), **arrays)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect the motion before failures of a trained policy.")
    parser.add_argument("--buffer_s", type=float, default=5.0, help="Seconds kept before each failure.")
    parser.add_argument("--max_events", type=int, default=1000, help="Stop after this many events.")
    parser.add_argument("--max_steps", type=int, default=None, help="Stop after this many env steps.")
    parser.add_argument("--foot_bodies", default=".*_foot", help="Regex of the foot bodies; all others trigger.")
    parser.add_argument("--contact_threshold", type=float, default=1.0, help="Trigger contact force [N].")
    parser.add_argument("--grace_s", type=float, default=1.0, help="Ignore contact onsets this long after a reset.")
    parser.add_argument(
        "--terminations", nargs="+", default=["base_contact"], help="Failure terms kept (the others are removed)."
    )
    parser.add_argument("--contact_onsets", action="store_true", help="Also record non-foot contact onsets.")
    parser.add_argument(
        "--max_triggers", type=int, default=0, help="Also record up to this many event-trigger windows (triggers/)."
    )
    parser.add_argument(
        "--trigger_quiet_s", type=float, default=1.0, help="A trigger counts only after being off this long [s]."
    )
    parser.add_argument("--disturbances", action="store_true", help="Keep the task's pushes and external wrench.")
    parser.add_argument("--sub_terrains", nargs="+", default=None, help="Keep only these sub-terrains.")
    parser.add_argument("--output_dir", default=None, help="Default: logs/surveillance/<experiment>/<time>_<run>.")
    parser.add_argument("--extra_obs", type=int, default=0, help="Append this many zeros to the policy input, for a "
                        "policy trained with a flag or mode input (forge/velocity/a2_leg_guard).")  # fmt: skip
    parser.add_argument("--stream_s", type=float, default=0.0, help="Instead of event windows, log every robot at "
                        "every step, in chunks of this many seconds (stream/<chunk>.npz, STREAM_KEYS).")  # fmt: skip
    fault_args, argv = parser.parse_known_args(sys.argv[1:])
    args_cli = _parse_args(argv)

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=False)
    with launch_simulation(env_cfg, args_cli):
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed

        log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        resume_path = _resolve_checkpoint(args_cli, agent_cfg, env_cfg, log_root_path)
        if resume_path is None:
            return
        run_name = os.path.basename(os.path.dirname(resume_path))
        checkpoint = os.path.splitext(os.path.basename(resume_path))[0]
        output_dir = os.path.abspath(
            fault_args.output_dir
            or os.path.join(
                "logs", "surveillance", agent_cfg.experiment_name,
                f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{run_name}_{checkpoint}",
            )
        )  # fmt: skip
        configure_env(env_cfg, fault_args, output_dir)
        if fault_args.extra_obs:
            env_cfg.observations.policy.extra_zeros = ObsTerm(func=zero_input, params={"dim": fault_args.extra_obs})

        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        try:
            env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
            runner = RUNNERS[agent_cfg.class_name](env, to_dict(agent_cfg), log_dir=None, device=agent_cfg.device)
            runner.load(resume_path)
            policy = runner.get_inference_policy(device=env.unwrapped.device)
            # private access: the recorder manager has no public term getter
            recorder: FaultRecorder = env.unwrapped.recorder_manager._terms["fault"]
            critic = getattr(runner.alg, "critic", None)
            if critic is not None:
                recorder.value_fn = lambda obs: critic(TensorDict(obs, batch_size=[env.num_envs])).squeeze(-1)

            logger.info(f"Collecting failures of {resume_path} into {output_dir}")
            obs = env.get_observations()
            step, start = 0, time.time()
            with contextlib.suppress(KeyboardInterrupt), torch.inference_mode():
                while recorder.num_events < fault_args.max_events and step != fault_args.max_steps:
                    obs, _, dones, _ = env.step(policy(obs))
                    policy.reset(dones)
                    step += 1
                    if step == 1:
                        info = {
                            "task": args_cli.task,
                            "checkpoint": resume_path,
                            "seed": env_cfg.seed,
                            "num_envs": env.num_envs,
                            "args": vars(fault_args),
                            "argv": sys.argv[1:],
                        }
                        write_metadata(env.unwrapped, recorder, output_dir, info)
                    if step % 500 == 0:
                        sim_s = step * env.unwrapped.step_dt
                        robot_h = sim_s * env.num_envs / 3600
                        print(
                            f"[fault] step {step} ({sim_s:.0f} s sim, {robot_h:.1f} robot-h, "
                            f"{time.time() - start:.0f} s wall): {recorder.num_events} events "
                            f"({recorder.num_terminal} terminal), {recorder.num_triggers} triggers",
                            flush=True,
                        )
            recorder.finish()
            generator = env_cfg.scene.terrain.terrain_generator
            summary = summarize(
                recorder.episodes,
                generator.difficulty_range if generator is not None else None,
                generator.num_rows if generator is not None else 0,
            )
            summary.update(
                steps=step,
                sim_s=round(step * env.unwrapped.step_dt, 2),
                wall_s=round(time.time() - start, 1),
                num_envs=env.num_envs,
                events=recorder.num_events,
                triggers=recorder.num_triggers,
                event_trigger=getattr(recorder.trigger, "__name__", None),
                stopped_by="max_events" if recorder.num_events >= fault_args.max_events else "max_steps",
            )
            with open(os.path.join(output_dir, "summary.json"), "w") as f:
                json.dump(summary, f, indent=2)
            print(
                f"[fault] done: {recorder.num_events} events ({recorder.num_terminal} terminal) in {step} steps,"
                f" success rate {summary['total']['success_rate']} -> {output_dir}",
                flush=True,
            )
        finally:
            close_env(env)


if __name__ == "__main__":
    main()
