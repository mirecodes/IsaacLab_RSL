# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A2 base task (Isaac Lab's stock velocity task on A2) on the lattice terrain with the particle-filter curriculum.

The A2 counterpart of ``forge/velocity/anymal_d_robust/stock_env_cfg.py`` (``...-StockSmooth``), asked by the user on
2026-11-23 after the CPG teacher (``A2RobustTeacherLatticeEnvCfg``) learned to walk without its front legs on the S4
terrain shapes. :class:`~.base_env_cfg.A2StudyBaseEnvCfg` (stock joint-position actions, observations with the
base height scan, stock rewards, DC motors) with:

* the terrain of :func:`~.lattice_env_cfg.lattice_terrain_generator` and the particle filter instead of the stock
  terrain levels (warm start 1000 iterations);
* ``feet_air_time`` at the shared Isaac Lab weight 0.125 (the A2 base task uses Go2's 0.01), for a stepping gait;
* ``action_second_difference_l2`` (second-order half of Miki et al. 2022's r_s) against leg jitter, at the weight
  of the first difference ``action_rate_l2``.
"""

import math

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.core.velocity.velocity_env_cfg import CurriculumCfg, EventsCfg, TerminationsCfg

from . import mdp as study_mdp
from .base_env_cfg import A2_SCALE, A2StudyBaseEnvCfg, BaseRewardsCfg
from .lattice_env_cfg import LatticeCurriculumCfg, lattice_terrain_generator
from .robust_env_cfg import FEET_CFG


@configclass
class BaseLatticeEventsCfg(EventsCfg):
    """Stock events plus the per-step traversability labels of the terrain curriculum and the video camera."""

    terrain_traversability = EventTerm(
        func=study_mdp.terrain_traversability_step,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        params={"curriculum_term": "terrain_particle_filter"},
    )

    # videos (--video): the camera follows env 0's robot; a no-op without a visualizer
    video_camera = EventTerm(func=study_mdp.follow_camera, mode="interval", interval_range_s=(0.0, 0.0))


@configclass
class BaseLatticeCurriculumCfg(CurriculumCfg):
    """The lattice task's particle filter (same parameters, warm start 1000 iterations) instead of terrain levels."""

    terrain_levels = None
    terrain_particle_filter: CurrTerm = LatticeCurriculumCfg().terrain_particle_filter


@configclass
class BaseLatticeRewardsCfg(BaseRewardsCfg):
    """A2 base rewards plus the second-order action smoothness term and the leg-load balance terms (weights set in
    the env cfg)."""

    action_second_difference_l2 = RewTerm(func=study_mdp.action_second_difference_l2, weight=0.0)
    # share of the vertical foot load per leg, averaged over ~1 s; left against right, and every leg against 1/4
    leg_load_lateral = RewTerm(
        func=study_mdp.leg_load_balance,
        weight=0.0,
        params={"sensor_cfg": FEET_CFG, "mode": "lateral", "time_constant": 1.0},
    )
    leg_load_overall = RewTerm(
        func=study_mdp.leg_load_balance,
        weight=0.0,
        params={"sensor_cfg": FEET_CFG, "mode": "overall", "time_constant": 1.0},
    )


@configclass
class BaseLatticeTerminationsCfg(TerminationsCfg):
    """Stock terminations plus a simulation blow-up check."""

    # a2_base_lattice_s2 logged 110 iterations with mean rewards below -100 (base_height_l2 down to -1.9e5 per
    # episode with lin_vel_z_l2 -62): a few robots launched by the simulation. No gait or fall reaches 10 m/s or
    # 25 rad/s (a 2 m drop gives 6.3 m/s)
    physics_blowup = DoneTerm(func=study_mdp.physics_blowup, params={"max_lin_vel": 10.0, "max_ang_vel": 25.0})


@configclass
class A2StudyBaseLatticeEnvCfg(A2StudyBaseEnvCfg):
    """A2 base task on the lattice terrain, with an air-time reward, a jitter penalty and leg-load balance."""

    events: BaseLatticeEventsCfg = BaseLatticeEventsCfg()
    rewards: BaseLatticeRewardsCfg = BaseLatticeRewardsCfg()
    terminations: BaseLatticeTerminationsCfg = BaseLatticeTerminationsCfg()
    curriculum: BaseLatticeCurriculumCfg = BaseLatticeCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = lattice_terrain_generator()
        # shared Isaac Lab weight (ANYmal D stock task); sum over touchdowns of (air time - t_air)
        self.rewards.feet_air_time.weight = 0.125
        # t_air: the shared 0.5 s (legged_gym, ANYmal) scaled by Froude similarity, times ~ sqrt(length)
        self.rewards.feet_air_time.params["threshold"] = 0.5 * math.sqrt(A2_SCALE)
        # leg-load balance (asked by the user after a2_base_lattice_s2 lifted RR for good): left and right must match;
        # the even split is weighted 10x lower so front and back legs may take different loads. A leg carrying
        # nothing against a partner at 0.3 costs 5 x 0.09 = 0.45 per second, 30% of the 1.5 tracking term
        self.rewards.leg_load_lateral.weight = -5.0
        self.rewards.leg_load_overall.weight = -0.5
        # sum (a_t - 2 a_{t-1} + a_{t-2})^2; r_s weighs both differences equally, so the weight of action_rate_l2
        self.rewards.action_second_difference_l2.weight = self.rewards.action_rate_l2.weight
        # videos (--video): the recorder's visualizer draws only env 0, which the camera follows (video_camera)
        self.sim.visualizer_cfgs = VisualizerCfg(visible_env_indices=[0])

    def play_mode(self):
        super().play_mode()
        # the particle filter needs every lattice tile; undo the stock 5 x 5 play grid
        self.scene.terrain.terrain_generator = lattice_terrain_generator()
