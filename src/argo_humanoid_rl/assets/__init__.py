# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Paths and configurations for project-owned assets."""

from pathlib import Path

ARGO_HUMANOID_RL_ASSETS_DIR = Path(__file__).resolve().parent / "data"
"""Path to project-owned asset data."""

from .argo_humanoid_cfg import (
    ARGO_HUMANOID_CFG,
    ARGO_HUMANOID_DAMAGED_CFG,
    ARGO_HUMANOID_DCMOTOR_CFG,
    ARGO_HUMANOID_SIM2REAL_CFG,
    ARGO_HUMANOID_USD_PATH,
)

__all__ = [
    "ARGO_HUMANOID_RL_ASSETS_DIR",
    "ARGO_HUMANOID_CFG",
    "ARGO_HUMANOID_DAMAGED_CFG",
    "ARGO_HUMANOID_DCMOTOR_CFG",
    "ARGO_HUMANOID_SIM2REAL_CFG",
    "ARGO_HUMANOID_USD_PATH",
]
