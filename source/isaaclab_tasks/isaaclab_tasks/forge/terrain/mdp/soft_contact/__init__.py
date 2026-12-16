# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Resistive Force Theory (RFT) soft-contact articulation for granular/regolith terrain.

Ports the 3D-RFT (Agarwal et al. 2023) granular reaction-force model onto the current
Newton-backed :class:`~isaaclab.assets.Articulation`. See
:class:`~lunarleaper_isaaclab.assets.soft_contact.soft_contact_articulation.SoftContactArticulation`.
"""

from .models import (
    GranularConeModel,
    GranularConeModelCfg,
    MixedModel,
    MixedModelCfg,
    RFT2DModel,
    RFT2DModelCfg,
    RFT3DModel,
    RFT3DModelCfg,
    RFTPowderModel,
    RFTPowderModelCfg,
    SoftContactModel,
    SoftContactModelCfg,
    SpringDamperModel,
    SpringDamperModelCfg,
)
from .soft_contact_articulation import SoftContactArticulation
from .soft_contact_articulation_cfg import SoftContactArticulationCfg, as_soft_contact_cfg
from .spawn import UsdFileWithDisabledCollisionsCfg, spawn_usd_with_disabled_collisions

__all__ = [
    "GranularConeModel",
    "GranularConeModelCfg",
    "MixedModel",
    "MixedModelCfg",
    "RFT2DModel",
    "RFT2DModelCfg",
    "RFT3DModel",
    "RFT3DModelCfg",
    "RFTPowderModel",
    "RFTPowderModelCfg",
    "SoftContactArticulation",
    "SoftContactArticulationCfg",
    "SoftContactModel",
    "SoftContactModelCfg",
    "SpringDamperModel",
    "SpringDamperModelCfg",
    "UsdFileWithDisabledCollisionsCfg",
    "as_soft_contact_cfg",
    "spawn_usd_with_disabled_collisions",
]
