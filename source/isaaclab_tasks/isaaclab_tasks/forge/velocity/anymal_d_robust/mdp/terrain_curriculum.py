# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Adaptive terrain curriculum with a particle filter (Lee et al. 2020, Sec. "Adaptive terrain curriculum" and
Algorithm S1; used by Miki et al. 2022, Sec. 4 "Curriculum").

Per terrain type, ``N_particle`` particles hold lattice indices of the terrain parameters. An episode on a
particle's tile is labeled per step: 1 if the base velocity along the commanded direction exceeds 0.2 m/s, else 0
(and 0 for a termination). Its traversability ``Tr`` is the mean label. A particle's measurement is the share of
its episodes with ``Tr`` in [0.5, 0.9]. Every ``N_evaluate`` iterations, per type: resample the particles with
weights proportional to the measurements, append them to a replay memory, then replace each particle by a replay
sample with probability ``p_replay`` and move each of its parameters to a neighboring lattice value with
probability ``p_transition``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import CurriculumTermCfg, ManagerTermBase

from .terrains import lattice_tiles

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


class TerrainParticleFilter:
    """Particle filter over discretized terrain parameters, one particle set per terrain type.

    Args:
        lattice_shapes: Number of values of each parameter, per terrain type.
        num_particles: Particles per terrain type (Lee et al. 2020 Table S3: 10).
        p_transition: Probability that a parameter moves to a neighboring value (0.8).
        p_replay: Probability that a particle is replaced by a replay-memory sample (0.05).
        generator: Random generator, for tests.
    """

    def __init__(
        self,
        lattice_shapes: list[tuple[int, ...]],
        num_particles: int = 10,
        p_transition: float = 0.8,
        p_replay: float = 0.05,
        device: str = "cpu",
        generator: torch.Generator | None = None,
    ):
        self.shapes = [torch.tensor(s, dtype=torch.long, device=device) for s in lattice_shapes]
        self.num_particles = num_particles
        self.p_transition = p_transition
        self.p_replay = p_replay
        self.device = device
        self.generator = generator
        # Lee et al. 2020: initial particles uniform in C or concentrated on almost flat terrain; here the easiest
        # lattice point, spread by one random-walk step
        self.particles = [
            self._walk(torch.zeros(num_particles, len(s), dtype=torch.long, device=device), shape)
            for s, shape in zip(lattice_shapes, self.shapes)
        ]
        self.replay = [[p.clone()] for p in self.particles]

    def _rand(self, *size: int) -> torch.Tensor:
        return torch.rand(*size, device=self.device, generator=self.generator)

    def _walk(self, particles: torch.Tensor, shape: torch.Tensor) -> torch.Tensor:
        """Move each parameter by +-1 with probability ``p_transition``, within the lattice."""
        move = self._rand(*particles.shape) < self.p_transition
        step = torch.where(self._rand(*particles.shape) < 0.5, -1, 1)
        return torch.clamp(particles + move * step, min=torch.zeros_like(shape), max=shape - 1)

    def update(self, type_index: int, measurement: torch.Tensor) -> None:
        """Resample, record and move the particles of one type given each particle's measurement in [0, 1].

        NaN marks a particle without data; it takes the mean of the measured ones. If no particle has weight,
        all are kept with equal weight.
        """
        m = measurement.to(self.device, torch.float).clone()
        measured = ~torch.isnan(m)
        m[~measured] = m[measured].mean() if measured.any() else 0.0
        weights = m if m.sum() > 0 else torch.ones_like(m)
        picks = torch.multinomial(weights, self.num_particles, replacement=True, generator=self.generator)
        particles = self.particles[type_index][picks]
        self.replay[type_index].append(particles.clone())
        memory = torch.cat(self.replay[type_index])
        from_replay = self._rand(self.num_particles) < self.p_replay
        draws = torch.randint(len(memory), (self.num_particles,), device=self.device, generator=self.generator)
        particles = torch.where(from_replay[:, None], memory[draws], particles)
        self.particles[type_index] = self._walk(particles, self.shapes[type_index])

    def flat_index(self, type_index: int, particle: torch.Tensor) -> torch.Tensor:
        """Row-major index of the given particles' lattice points within their type."""
        shape = self.shapes[type_index]
        strides = torch.ones_like(shape)
        for d in range(len(shape) - 2, -1, -1):
            strides[d] = strides[d + 1] * shape[d + 1]
        return (self.particles[type_index][particle] * strides).sum(-1)

    def level(self, type_index: int) -> float:
        """Mean lattice position of the particles of one type, 0 (easiest) to 1 (hardest)."""
        denom = (self.shapes[type_index] - 1).clamp(min=1)
        return (self.particles[type_index] / denom).mean().item()


class terrain_particle_filter(ManagerTermBase):
    """Curriculum term: assigns each resetting env a terrain type and particle, and runs the particle filter.

    Requires the terrain from :func:`~.terrains.lattice_terrain_generator`. Traversability labels are collected
    every step by :func:`terrain_traversability_step` (an interval event) through :meth:`record_step`.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        p = cfg.params
        terrain = env.scene.terrain
        gen_cfg = terrain.cfg.terrain_generator
        self.type_names = list(gen_cfg.sub_terrains.keys())
        shapes = [tuple(len(v) for v in gen_cfg.sub_terrains[n].lattice.values()) for n in self.type_names]
        self.filter = TerrainParticleFilter(
            shapes, p["num_particles"], p["p_transition"], p["p_replay"], device=env.device
        )
        # first tile of each type in the generator's layout
        tiles = lattice_tiles(gen_cfg.sub_terrains)
        self.type_offset = [next(i for i, (n, _) in enumerate(tiles) if n == name) for name in self.type_names]
        # spawn points of each tile (Lee et al. 2020: random start position), indexed by tile
        self.spawn = terrain.flat_patches["spawn"].flatten(0, 1)
        self.centers = terrain.terrain_origins.reshape(-1, 3)
        self.tile_center = terrain.env_origins.clone()
        self.tile_half_size = 0.5 * gen_cfg.size[0]

        n = env.num_envs
        self.env_type = torch.zeros(n, dtype=torch.long, device=env.device)
        self.env_particle = torch.zeros(n, dtype=torch.long, device=env.device)
        # difficulty of each env's tile, 0 (easiest) to 1 (hardest): mean lattice position of its particle
        self.env_level = torch.zeros(n, device=env.device)
        # the difficulty of the episode that just ended, for terms that run after this one in the same reset
        self.last_env_level = torch.zeros(n, device=env.device)
        self.good_steps = torch.zeros(n, device=env.device)
        self.counted_steps = torch.zeros(n, device=env.device)
        num_cells = len(self.type_names) * self.filter.num_particles
        self.episodes = torch.zeros(num_cells, device=env.device)
        self.in_band = torch.zeros(num_cells, device=env.device)
        self.last_update = 0

    def record_step(
        self, env: ManagerBasedRLEnv, command_name: str, speed_threshold: float, min_command_speed: float
    ) -> None:
        """Label the current step of every env (Lee et al. 2020, Eq. 2)."""
        asset: Articulation = env.scene["robot"]
        command = env.command_manager.get_command(command_name)[:, :2]
        speed = torch.linalg.norm(command, dim=1)
        along = (asset.data.root_lin_vel_b.torch[:, :2] * command).sum(1) / speed.clamp(min=1e-6)
        offset = asset.data.root_pos_w.torch[:, :2] - self.tile_center[:, :2]
        on_tile = offset.abs().amax(dim=1) < self.tile_half_size
        # the 0.2 m/s test needs a command above it; slower commands and steps off the tile do not count
        counted = (speed >= min_command_speed) & on_tile
        self.counted_steps += counted.float()
        self.good_steps += (counted & (along > speed_threshold)).float()

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        num_particles: int,
        p_transition: float,
        p_replay: float,
        band: tuple[float, float],
        min_counted_steps: int,
        num_steps_per_env: int,
        update_every: int,
        command_name: str,
        speed_threshold: float,
        min_command_speed: float,
        warmup_iterations: int = 0,
    ) -> dict[str, float]:
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids if isinstance(env_ids, slice) else None]
        env_ids = torch.as_tensor(env_ids, device=env.device).flatten()
        iteration = env.common_step_counter // num_steps_per_env
        # warm start (from the A2 lattice task): for the first warmup_iterations, every reset goes to the easiest
        # lattice tile of a random type and the filter neither measures nor moves; its first update comes
        # update_every iterations after
        warmup = iteration < warmup_iterations
        if warmup:
            self.last_update = iteration
        # 1) finish the episodes of the resetting envs; a termination adds a failed step
        failed = env.termination_manager.terminated[env_ids].float()
        counted = self.counted_steps[env_ids] + failed
        valid = (counted >= min_counted_steps) & (not warmup)
        tr = self.good_steps[env_ids] / counted.clamp(min=1.0)
        hit = valid & (tr >= band[0]) & (tr <= band[1])
        cell = self.env_type[env_ids] * self.filter.num_particles + self.env_particle[env_ids]
        self.episodes.index_add_(0, cell, valid.float())
        self.in_band.index_add_(0, cell, hit.float())

        # 2) every update_every iterations, update the particles of every type
        if iteration - self.last_update >= update_every:
            self.last_update = iteration
            episodes = self.episodes.view(len(self.type_names), -1)
            in_band = self.in_band.view(len(self.type_names), -1)
            measurement = torch.where(episodes > 0, in_band / episodes.clamp(min=1.0), math.nan)
            for t in range(len(self.type_names)):
                self.filter.update(t, measurement[t])
            self.episodes.zero_()
            self.in_band.zero_()

        # 3) send the resetting envs to the tile of a random particle of a random type
        types = torch.randint(len(self.type_names), (len(env_ids),), device=env.device)
        particles = torch.randint(self.filter.num_particles, (len(env_ids),), device=env.device)
        tiles = torch.zeros_like(types)
        levels = torch.zeros(len(env_ids), device=env.device)
        for t in range(len(self.type_names)):
            mask = types == t
            tiles[mask] = self.type_offset[t] + (0 if warmup else self.filter.flat_index(t, particles[mask]))
            if not warmup:
                denom = (self.filter.shapes[t] - 1).clamp(min=1)
                levels[mask] = (self.filter.particles[t][particles[mask]] / denom).mean(-1)
        self.last_env_level[env_ids] = self.env_level[env_ids]
        self.env_level[env_ids] = levels
        self.env_type[env_ids] = types
        self.env_particle[env_ids] = particles
        points = torch.randint(self.spawn.shape[1], (len(env_ids),), device=env.device)
        env.scene.terrain.env_origins[env_ids] = self.spawn[tiles, points]
        self.tile_center[env_ids] = self.centers[tiles]
        self.good_steps[env_ids] = 0.0
        self.counted_steps[env_ids] = 0.0
        return {name: 0.0 if warmup else self.filter.level(t) for t, name in enumerate(self.type_names)}


def terrain_traversability_step(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    curriculum_term: str,
    command_name: str = "base_velocity",
    speed_threshold: float = 0.2,
    min_command_speed: float = 0.3,
) -> None:
    """Interval event (every step): label each env's step for :class:`terrain_particle_filter`."""
    manager = env.curriculum_manager
    term: terrain_particle_filter = manager._term_cfgs[manager.active_terms.index(curriculum_term)].func
    term.record_step(env, command_name, speed_threshold, min_command_speed)
