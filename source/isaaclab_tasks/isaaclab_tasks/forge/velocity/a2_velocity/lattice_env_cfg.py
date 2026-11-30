# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A2 robust teacher on the lattice terrains and particle-filter curriculum of the ANYmal D teacher.

:class:`~.robust_env_cfg.A2RobustTeacherEnvCfg` with its terrain replaced: the Sec. S4 terrain types of Miki et al.
2022 on parameter lattices (one 8 m tile per lattice point, 448 tiles) and the particle-filter terrain curriculum of
Lee et al. 2020 instead of Isaac Lab's distance-based terrain levels. Generators and curriculum are copied from
``forge/velocity/anymal_d_robust`` (``mdp/lattice_terrains.py``, ``mdp/terrain_curriculum.py``); the lattice values
are the ANYmal D task's, with heights and horizontal step sizes scaled to A2 by :data:`~.base_env_cfg.A2_SCALE`.

Added after run ``a2_lattice_s1`` (2026-11-22), which stepped at the CPG frequency bound and walked on three legs
from iteration ~3000 (not in the papers, asked by the user):

* Warm start: the first 1000 iterations on the easiest lattice tile of each type; the particle filter starts after.
* ``cpg_phase_advance``: linear penalty on the positive part of the phase action, at most 0.1 (all legs at the bound).
* ``dof_pos_limits``: Isaac Lab's linear penalty on joint positions past the soft limits (0.9 of the URDF range).

Everything else (observations, CPG action, other rewards, randomization) is the A2 robust teacher's.
"""

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.core.velocity import mdp

from . import mdp as study_mdp
from .base_env_cfg import A2_SCALE
from .robust_env_cfg import A2RobustTeacherEnvCfg, TeacherCurriculumCfg, TeacherEventsCfg, TeacherRewardsCfg


def lattice_terrain_generator() -> study_mdp.LatticeTerrainGeneratorCfg:
    """The ANYmal D task's Sec. S4 lattices, heights and step sizes x :data:`A2_SCALE` (values easy to hard).

    Frequencies, box sides (U(0.4, 1.5) m inside the generator), the 8 m tiles and the 2 m stair platform are kept.
    """
    s = A2_SCALE
    lattice = study_mdp.LatticeSubTerrainCfg
    stairs = {
        # S4: h in [0.01, 0.22] m, d in [0.25, 1.0] m (x s); direction 0 climbs away from the platform, 1 descends
        "height": tuple(s * h for h in (0.01, 0.04, 0.07, 0.10, 0.13, 0.16, 0.19, 0.22)),
        "depth": tuple(s * d for d in (1.0, 0.75, 0.5, 0.25)),
        "direction": (0, 1),
    }
    return study_mdp.lattice_terrain_generator(
        {
            # Lee et al. 2020 "Hills": A * Perlin(f) + U(-r, r) on a 0.2 m grid; r and A x s
            "rough": lattice(
                function=study_mdp.rough_terrain,
                horizontal_scale=0.2,
                lattice={
                    "roughness": tuple(s * r for r in (0.0, 0.025, 0.05)),
                    "frequency": (0.2, 0.4, 0.6, 0.8, 1.0),
                    "amplitude": tuple(s * a for a in (0.2, 0.5, 0.9, 1.4, 2.0, 3.0)),
                },
            ),
            # S4: rough terrain quantized, any number of levels (ranges not stated, the ANYmal D task's x s)
            "rough_discrete": lattice(
                function=study_mdp.rough_discrete_terrain,
                lattice={
                    "amplitude": tuple(s * a for a in (0.3, 0.6, 1.0)),
                    "frequency": (0.5,),
                    "step": tuple(s * h for h in (0.02, 0.05, 0.08, 0.11, 0.14, 0.17, 0.2)),
                },
            ),
            # S4: rough terrain quantized to two levels, h in [0, 0.4] m x s
            "large_steps": lattice(
                function=study_mdp.large_steps_terrain,
                lattice={"frequency": (0.2, 0.4), "height": tuple(s * 0.05 * i for i in range(9))},
            ),
            # S4: boxes up to 0.25 m x s with random position and yaw
            "boxes": lattice(
                function=study_mdp.boxes_terrain,
                lattice={"count": (10, 20, 40), "height": tuple(s * h for h in (0.05, 0.1, 0.15, 0.2, 0.25))},
            ),
            # S4: step height h in [0.05, 0.4] m, cell width d in [0.2, 0.7] m, both x s
            "grid_steps": lattice(
                function=study_mdp.grid_steps_terrain,
                lattice={
                    "width": tuple(s * d for d in (0.7, 0.6, 0.5, 0.4, 0.3, 0.2)),
                    "height": tuple(s * 0.05 * i for i in range(1, 9)),
                },
            ),
            # S4: four kinds of stairs built from boxes; Lee et al. 2020: start on the middle platform (2 m)
            **{
                name: lattice(function=study_mdp.stairs_terrain, stair_kind=kind, lattice=stairs, spawn_half_width=0.6)
                for name, kind in (
                    ("stairs", "standard"),
                    ("open_stairs", "open"),
                    ("ledged_stairs", "ledged"),
                    ("random_stairs", "random"),
                )
            },
        },
        size=(8.0, 8.0),
        border_width=20.0,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
    )


@configclass
class LatticeEventsCfg(TeacherEventsCfg):
    """A2 teacher events plus the per-step traversability labels of the terrain curriculum."""

    terrain_traversability = EventTerm(
        func=study_mdp.terrain_traversability_step,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        params={"curriculum_term": "terrain_particle_filter"},
    )

    # videos (--video): the camera follows env 0's robot; a no-op without a visualizer
    video_camera = EventTerm(func=study_mdp.follow_camera, mode="interval", interval_range_s=(0.0, 0.0))


@configclass
class LatticeCurriculumCfg(TeacherCurriculumCfg):
    """Particle-filter terrain curriculum (replaces terrain levels) plus the A2 teacher's curriculum factor."""

    terrain_levels = None

    # Lee et al. 2020 Table S3: 10 particles per terrain type, p_transition 0.8, p_replay 0.05, update every
    # N_evaluate = 10 iterations; desirable traversability in [0.5, 0.9], measured at 0.2 m/s along the command
    terrain_particle_filter = CurrTerm(
        func=study_mdp.terrain_particle_filter,
        params={
            "num_particles": 10,
            "p_transition": 0.8,
            "p_replay": 0.05,
            "band": (0.5, 0.9),
            # episodes with fewer counted steps (1 s) are not measured (not stated)
            "min_counted_steps": 50,
            # policy steps per iteration of the runner (A2RobustTeacherLatticePPORunnerCfg.num_steps_per_env)
            "num_steps_per_env": 24,
            "update_every": 10,
            "command_name": "base_velocity",
            "speed_threshold": 0.2,
            "min_command_speed": 0.3,
            # warm start (not in the papers): the easiest tile of every type until the policy walks; a2_lattice_s1
            # had its particles at levels 0.2-0.45 by iteration 22, before the policy could walk
            "warmup_iterations": 1000,
        },
    )


@configclass
class LatticeRewardsCfg(TeacherRewardsCfg):
    """A2 teacher rewards plus a weak penalty on speeding up the CPG (weight set in the env cfg)."""

    cpg_phase_advance = RewTerm(func=study_mdp.cpg_phase_advance, weight=0.0)


@configclass
class A2RobustTeacherLatticeEnvCfg(A2RobustTeacherEnvCfg):
    """A2 teacher policy after Miki et al. 2022 on the lattice terrains with the particle-filter curriculum."""

    events: LatticeEventsCfg = LatticeEventsCfg()
    rewards: LatticeRewardsCfg = LatticeRewardsCfg()
    curriculum: LatticeCurriculumCfg = LatticeCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = lattice_terrain_generator()
        # -- rewards added here (not in the papers). Weights are per second like the teacher's (Isaac Lab multiplies
        # by the 0.02 s step); the tracking terms are 1.5 each.
        # mean_l max(0, a_phi,l) in [0, 1]: -0.1 when every leg runs at the upper bound 1.5 f_0, 0 at or below f_0.
        # a2_lattice_s1 held every phase action at +1 (2.01 Hz) from iteration ~3000 on
        self.rewards.cpg_phase_advance.weight = -0.1
        # sum over joints of |q - soft limit| past the soft limits (soft_joint_pos_limit_factor 0.9 of the URDF
        # range), linear; the teacher removes it (weight 0 in the base task). -10: 0.1 rad past a soft limit costs 1
        # per second, two thirds of one tracking term (chosen here)
        self.rewards.dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-10.0)
        # videos (--video): the recorder's visualizer draws only env 0, which the camera follows (video_camera)
        self.sim.visualizer_cfgs = VisualizerCfg(visible_env_indices=[0])

    def play_mode(self):
        super().play_mode()
        # play mode removes the external wrench event that the curriculum factor scales
        self.curriculum.curriculum_factor = None
        # the particle filter needs every lattice tile; undo the stock 5 x 5 play grid
        self.scene.terrain.terrain_generator = lattice_terrain_generator()


@configclass
class A2RobustTeacherLatticeFlatEnvCfg(A2RobustTeacherLatticeEnvCfg):
    """Diagnostic: the lattice task with every tile flat (same tile grid, spawn points, particle filter and events).

    Separates the S4 terrain shapes from the rest of the lattice task (``a2_lattice_s1`` walked on three legs even on
    the easiest tiles, 2026-11-22).
    """

    keep_types: tuple[str, ...] = ()
    """Terrain types that keep their S4 shapes; every other type's tiles are flat."""

    def __post_init__(self):
        super().__post_init__()
        for name, sub_cfg in self.scene.terrain.terrain_generator.sub_terrains.items():
            if name not in self.keep_types:
                sub_cfg.function = study_mdp.flat_terrain


@configclass
class A2RobustTeacherLatticePerlinEnvCfg(A2RobustTeacherLatticeFlatEnvCfg):
    """Diagnostic: only the Perlin types keep their shapes."""

    keep_types: tuple[str, ...] = ("rough", "rough_discrete", "large_steps")


@configclass
class A2RobustTeacherLatticeBoxesEnvCfg(A2RobustTeacherLatticeFlatEnvCfg):
    """Diagnostic: only boxes and grid steps keep their shapes."""

    keep_types: tuple[str, ...] = ("boxes", "grid_steps")


@configclass
class A2RobustTeacherLatticeStairsEnvCfg(A2RobustTeacherLatticeFlatEnvCfg):
    """Diagnostic: only the four stair types keep their shapes."""

    keep_types: tuple[str, ...] = ("stairs", "open_stairs", "ledged_stairs", "random_stairs")
