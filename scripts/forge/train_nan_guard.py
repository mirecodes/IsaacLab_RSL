# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run ``scripts/reinforcement_learning/train.py`` with a NaN guard on the environment step.

Rule, checked after every ``env.step`` of the PPO rollout:

* A few envs (at most ``NAN_GUARD_MAX_FRACTION`` of all, default 1 %) return non-finite observations or rewards, or a
  step reward larger than ``NAN_GUARD_REWARD_LIMIT`` in magnitude (default 1000; a finite simulation blow-up), while
  the actions and every network parameter are finite: those envs are reset, the iteration's rollout so far is
  discarded (the rollout storage is cleared before any update has seen it), and the same iteration is collected
  again from the envs' current states. No corrupted step enters training, so there is no reward to fake for it.
  The reset envs' first observation is recomputed from their reset state with empty history buffers.
* Training stops if the same env fails again within 10 steps of its reset (the reset did not clear it), if one
  iteration has to be redone more than 5 times, or on anything else non-finite (more envs, the actions, the network).

Every event is printed and appended to ``<run log dir>/nan_events.txt``: iteration, step, env ids, the non-finite
observation terms, which simulation quantities are non-finite, and the env's inputs and state over the 5 steps
before. ``NAN_GUARD_TEST=1`` writes NaN joint velocities into env 0's simulation at step 20 to test the rule::

    euler enqueue <run> -- python scripts/forge/train_nan_guard.py --rl_library rsl_rl --logger wandb \\
        --task <task> --run_name <run>
"""

# as train.py: set before importing anything that defines Warp kernels
import warp as wp

wp.config.enable_backward = False

import collections  # noqa: E402
import os  # noqa: E402
import runpy  # noqa: E402
import sys  # noqa: E402

import rsl_rl.runners.on_policy_runner as opr  # noqa: E402
import torch  # noqa: E402

MAX_FRACTION = float(os.environ.get("NAN_GUARD_MAX_FRACTION", "0.01"))
REWARD_LIMIT = float(os.environ.get("NAN_GUARD_REWARD_LIMIT", "1000"))
HISTORY = 5
RECUR_STEPS = 10
MAX_REDOS = 5
_original_learn = opr.OnPolicyRunner.learn


class _Redo(Exception):
    """Raised from the env step to discard the current rollout and collect the iteration again."""


def _t(x):
    return getattr(x, "torch", x)


def _snapshot(env) -> dict[str, torch.Tensor]:
    """Inputs to and state of the simulation of all envs after a step, (num_envs, k) each."""
    n = env.num_envs
    robot = env.scene["robot"]
    d = robot.data

    def f(x):
        return _t(x).reshape(n, -1).detach().float().clone()

    s = {
        "action": f(env.action_manager.action),
        "root_pos_w": f(d.root_pos_w),
        "root_quat_w": f(d.root_quat_w),
        "root_lin_vel_w": f(d.root_lin_vel_w),
        "root_ang_vel_w": f(d.root_ang_vel_w),
        "joint_pos": f(d.joint_pos),
        "joint_vel": f(d.joint_vel),
        "applied_torque": f(d.applied_torque),
        "episode_step": f(env.episode_length_buf),
    }
    term = env.action_manager.get_term("joint_pos") if "joint_pos" in env.action_manager.active_terms else None
    if term is not None:
        s["joint_target"] = f(term.processed_actions)
    base = robot.find_bodies(".*base.*")[0][:1]
    composer = robot.permanent_wrench_composer
    s["ext_force_b(base)"] = f(_t(composer.out_force_b)[:, base])
    s["ext_torque_b(base)"] = f(_t(composer.out_torque_b)[:, base])
    if "contact_forces" in env.scene.sensors:
        forces = _t(env.scene["contact_forces"].data.net_forces_w)
        s["max_contact_force_norm"] = forces.norm(dim=-1).max(dim=-1).values.reshape(n, 1).float().clone()
    terrain = getattr(env.scene, "terrain", None)
    if terrain is not None and getattr(terrain, "terrain_levels", None) is not None:
        s["terrain_level"] = f(terrain.terrain_levels)
    return s


def _bad_rows(x: torch.Tensor) -> torch.Tensor:
    return ~torch.isfinite(x.reshape(x.shape[0], -1)).all(dim=1)


class _Guard:
    def __init__(self, runner):
        self.runner = runner
        self.wrapper = runner.env
        self.env = runner.env.unwrapped
        self.step_fn = runner.env.step
        self.history = collections.deque(maxlen=HISTORY)
        self.last_reset = {}  # env id -> step counter of its guard reset
        self.events = 0
        log_dir = getattr(runner, "log_dir", None) or getattr(getattr(runner, "logger", None), "log_dir", None)
        self.path = os.path.join(log_dir or os.path.join("logs", "nan_guard"), "nan_events.txt")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)

    def networks(self):
        alg = self.runner.alg
        return [
            (f"{owner}.{n}", p)
            for owner, mod in vars(alg).items()
            if isinstance(mod, torch.nn.Module)
            for n, p in mod.named_parameters()
        ]

    def describe(self, obs, rew, ids) -> list[str]:
        env = self.env
        lines = [
            f"iteration {getattr(self.runner, 'current_learning_iteration', '?')}, step {env.common_step_counter}, "
            f"envs {ids[:16].tolist()} ({len(ids)} of {env.num_envs})"
        ]
        om = env.observation_manager
        for group in obs.keys():
            x = obs[group]
            rows = _bad_rows(x)
            if not rows.any():
                continue
            cols = ~torch.isfinite(x[rows]).all(dim=0)
            start = 0
            for name, dim in zip(om._group_obs_term_names.get(group, []), om._group_obs_term_dim.get(group, [])):
                width = int(torch.tensor(dim).prod())
                n_bad = int(cols[start : start + width].sum())
                if n_bad:
                    lines.append(f"  obs {group}/{name}: {n_bad} of {width} columns non-finite")
                start += width
        lines.append(
            f"  rewards non-finite in {int(_bad_rows(rew).sum())} envs; rewards of these envs: "
            + ", ".join(f"{x:.4g}" for x in rew.reshape(-1)[ids[:16]].tolist())
        )
        now = _snapshot(env)
        bad = [k for k, v in now.items() if _bad_rows(v)[ids].any()]
        lines.append(f"  non-finite in these envs: {bad}")
        e = int(ids[0])
        steps = list(self.history) + [now]
        lines.append(f"  history of env {e}, oldest first (t{1 - len(steps):+d} .. t0 = this step):")
        for key in now:
            lines.append(f"  == {key}")
            for i, h in enumerate(steps):
                lines.append(f"    t{i - len(steps) + 1:+d}: " + ", ".join(f"{x:.4g}" for x in h[key][e].tolist()))
        return lines

    def write(self, lines: list[str]) -> None:
        text = "\n".join(lines)
        print(text, flush=True)
        with open(self.path, "a") as f:
            f.write(text + "\n\n")

    def step(self, actions):
        env = self.env
        if os.environ.get("NAN_GUARD_TEST") and env.common_step_counter == 20:
            robot = env.scene["robot"]
            nan = torch.full((1, robot.num_joints), float("nan"), device=env.device)
            robot.write_joint_velocity_to_sim_index(velocity=nan, env_ids=torch.tensor([0], device=env.device))
        obs, rew, dones, extras = self.step_fn(actions)
        rows = _bad_rows(rew.reshape(-1, 1)) | (rew.reshape(-1).abs() > REWARD_LIMIT)
        for group in obs.keys():
            rows |= _bad_rows(obs[group])
        if not rows.any():
            self.history.append(_snapshot(env))
            return obs, rew, dones, extras
        ids = torch.nonzero(rows).flatten()
        self.events += 1
        lines = [f"[nan_guard] event {self.events}"] + self.describe(obs, rew, ids)
        # stop: the network or the actions are bad, too many envs, or a reset env failed again
        fatal = []
        bad_params = [n for n, p in self.networks() if not torch.isfinite(p).all()]
        if bad_params:
            fatal.append(f"network parameters non-finite: {bad_params[:10]}")
        if _bad_rows(actions).any():
            fatal.append(f"actions non-finite in {int(_bad_rows(actions).sum())} envs")
        if len(ids) > MAX_FRACTION * env.num_envs:
            fatal.append(f"{len(ids)} envs exceed {MAX_FRACTION:.0%} of {env.num_envs}")
        recur = [
            int(i) for i in ids.tolist() if env.common_step_counter - self.last_reset.get(int(i), -1e9) <= RECUR_STEPS
        ]
        if recur:
            fatal.append(f"envs {recur} non-finite again within {RECUR_STEPS} steps of their reset")
        if fatal:
            self.write(lines + [f"  STOP: {'; '.join(fatal)}"])
            raise ValueError(f"[nan_guard] stopped training: {'; '.join(fatal)}")
        # recover: reset the envs and give them the observation of their reset state (the history buffers were cleared
        # by the reset, so update_history=False reads zeros there; the next step's first push back-fills them); the
        # other envs' observations are unchanged. Then discard the iteration's rollout and collect it again.
        env._reset_idx(ids)
        fresh = env.observation_manager.compute(update_history=False)
        for group, value in env.obs_buf.items():
            value[ids] = fresh[group][ids]
        for i in ids.tolist():
            self.last_reset[int(i)] = env.common_step_counter
        self.history.clear()
        self.write(lines + [f"  REDO: reset envs {ids[:16].tolist()}; this iteration's rollout is discarded"])
        raise _Redo()


def _learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):
    """``OnPolicyRunner.learn`` that collects an iteration again when the guard discards its rollout."""
    guard = _Guard(self)
    self.env.step = guard.step
    print(f"[nan_guard] active; events go to {guard.path}", flush=True)
    # count finished updates: rsl_rl sets current_learning_iteration to the iteration that just finished
    start, updates = self.current_learning_iteration, 0
    update = self.alg.update

    def counted_update(*args, **kwargs):
        nonlocal updates
        out = update(*args, **kwargs)
        updates += 1
        return out

    self.alg.update = counted_update
    redos, redo_at = 0, None
    while True:
        try:
            # the next iteration to collect is start + updates
            self.current_learning_iteration = start + updates
            return _original_learn(
                self, num_learning_iterations - updates, init_at_random_ep_len=init_at_random_ep_len and redo_at is None
            )
        except _Redo:
            redos = redos + 1 if redo_at == updates else 1
            redo_at = updates
            if redos > MAX_REDOS:
                raise ValueError(f"[nan_guard] iteration {start + updates} redone more than {MAX_REDOS} times")
            self.alg.storage.clear()
            # the writer exists already; a second init would open a new logging run
            self.logger.init_logging_writer = lambda: None


opr.OnPolicyRunner.learn = _learn

if __name__ == "__main__":
    sys.argv = ["scripts/reinforcement_learning/train.py"] + sys.argv[1:]
    runpy.run_path("scripts/reinforcement_learning/train.py", run_name="__main__")
