# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv


def apply_horizontal_wind(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    force_x_range: tuple[float, float],
    force_y_range: tuple[float, float],
    torque_range: tuple[float, float] = (0.0, 0.0),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Apply a persistent horizontal (XY) wind force and small rotational gust to target bodies."""
    asset: Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = slice(None)
    num_bodies = asset.num_bodies if isinstance(asset_cfg.body_ids, slice) else len(asset_cfg.body_ids)
    num_envs = len(range(env.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)

    forces = torch.zeros((num_envs, num_bodies, 3), device=asset.device)
    forces[:, :, 0] = math_utils.sample_uniform(*force_x_range, (num_envs, num_bodies), asset.device)
    forces[:, :, 1] = math_utils.sample_uniform(*force_y_range, (num_envs, num_bodies), asset.device)
    torques = math_utils.sample_uniform(*torque_range, (num_envs, num_bodies, 3), asset.device)

    asset.permanent_wrench_composer.set_forces_and_torques_index(
        forces=forces,
        torques=torques,
        body_ids=asset_cfg.body_ids,
        env_ids=env_ids,
    )


def apply_torso_com_bias(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    torque_xy_range: tuple[float, float] = (-0.15, 0.15),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=["torso"]),
) -> None:
    """Apply a constant roll/pitch bias torque on the torso to emulate a small CoM offset.

    On a ~1.0 kg torso, ±0.15 N*m matches a ±1.5 cm horizontal CoM shift while avoiding
    MJWarp's known instability with runtime ``body_ipos`` mutations.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = slice(None)
    num_bodies = asset.num_bodies if isinstance(asset_cfg.body_ids, slice) else len(asset_cfg.body_ids)
    num_envs = len(range(env.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)

    forces = torch.zeros((num_envs, num_bodies, 3), device=asset.device)
    torques = torch.zeros((num_envs, num_bodies, 3), device=asset.device)
    torques[:, :, 0] = math_utils.sample_uniform(*torque_xy_range, (num_envs, num_bodies), asset.device)
    torques[:, :, 1] = math_utils.sample_uniform(*torque_xy_range, (num_envs, num_bodies), asset.device)

    asset.permanent_wrench_composer.set_forces_and_torques_index(
        forces=forces,
        torques=torques,
        body_ids=asset_cfg.body_ids,
        env_ids=env_ids,
    )
