# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor


def feet_air_time_positive_biped(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Reward alternating single-stance strides for a biped.

    Encourages exactly one foot on the ground and one foot in the air while a non-zero
    velocity command is active, rewarding the shorter of the current stance/swing times
    clamped at ``threshold``.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time.torch[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    # Disable air-time reward when commanded to stand still
    cmd = env.command_manager.get_command(command_name)
    is_moving_cmd = (torch.norm(cmd[:, :2], dim=1) > 0.05) | (torch.abs(cmd[:, 2]) > 0.05)
    reward *= is_moving_cmd
    return reward


def feet_slide(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize horizontal foot velocity while the foot is in ground contact."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_forces = contact_sensor.data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids]
    contacts = net_forces.norm(dim=-1).max(dim=1)[0] > 1.0
    asset: Articulation = env.scene[asset_cfg.name]
    body_vel = asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2]
    return torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)


def feet_clearance(
    env: ManagerBasedRLEnv,
    command_name: str,
    target_height: float,
    ground_offset: float,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward lifting the swing foot toward ``target_height`` above ground while moving."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    in_contact = contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0
    swing = (~in_contact).float()
    asset: Articulation = env.scene[asset_cfg.name]
    foot_z = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, 2]
    clearance = torch.clamp(foot_z - ground_offset, min=0.0, max=target_height)
    reward = torch.sum(clearance * swing, dim=1)
    cmd = env.command_manager.get_command(command_name)
    is_moving_cmd = (torch.norm(cmd[:, :2], dim=1) > 0.05) | (torch.abs(cmd[:, 2]) > 0.05)
    return reward * is_moving_cmd


def base_height_above(
    env: ManagerBasedRLEnv,
    min_height: float,
    max_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward raising the robot base above ``min_height`` (clamped at ``max_height``)."""
    asset: Articulation = env.scene[asset_cfg.name]
    z = asset.data.root_pos_w.torch[:, 2]
    upright = (asset.data.projected_gravity_b.torch[:, 2] < -0.7).float()
    return torch.clamp(z - min_height, min=0.0, max=max_height - min_height) * upright


def both_feet_airborne(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward simultaneous double-flight phase (both feet off the ground while upright)."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    in_contact = contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0
    both_off = (torch.sum(in_contact.int(), dim=1) == 0).float()
    asset: Articulation = env.scene[asset_cfg.name]
    upright = (asset.data.projected_gravity_b.torch[:, 2] < -0.7).float()
    return both_off * upright


def both_feet_height(
    env: ManagerBasedRLEnv,
    target_height: float,
    ground_offset: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward lifting BOTH feet off the ground simultaneously (min height across feet)."""
    asset: Articulation = env.scene[asset_cfg.name]
    foot_z = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, 2]
    min_clearance = torch.min(foot_z - ground_offset, dim=1)[0]
    upright = (asset.data.projected_gravity_b.torch[:, 2] < -0.7).float()
    return torch.clamp(min_clearance, min=0.0, max=target_height) * upright


def lin_vel_xy_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize horizontal base linear velocity (keeps in-place jumping centered)."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_lin_vel_b.torch[:, :2]), dim=1)


def ang_vel_z_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize base yaw angular velocity."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_ang_vel_b.torch[:, 2])


def joint_vel_limit_excess(
    env: ManagerBasedRLEnv,
    max_vel: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize joint angular velocity exceeding an explicit ``max_vel`` threshold (rad/s)."""
    asset: Articulation = env.scene[asset_cfg.name]
    excess = torch.abs(asset.data.joint_vel.torch[:, asset_cfg.joint_ids]) - max_vel
    return torch.sum(torch.clamp(excess, min=0.0, max=2.0), dim=1)


def mechanical_power_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize total absolute mechanical power sum(|tau_i * qdot_i|) across joints (Watts)."""
    asset: Articulation = env.scene[asset_cfg.name]
    torque = asset.data.applied_torque.torch[:, asset_cfg.joint_ids]
    vel = asset.data.joint_vel.torch[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(torque * vel), dim=1)


def feet_impact_force(
    env: ManagerBasedRLEnv,
    threshold: float,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Penalize peak foot ground reaction force exceeding ``threshold`` (Newtons)."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_forces = contact_sensor.data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids]
    peak_force = net_forces.norm(dim=-1).max(dim=1)[0]
    excess = torch.clamp(peak_force - threshold, min=0.0)
    return torch.sum(excess, dim=1)


def stand_still_joint_deviation(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize deviating from default crouch pose when commanded to stand still."""
    asset: Articulation = env.scene[asset_cfg.name]
    angle_err = asset.data.joint_pos.torch[:, asset_cfg.joint_ids] - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    cmd = env.command_manager.get_command(command_name)
    is_standing = (torch.norm(cmd[:, :2], dim=1) < 0.03) & (torch.abs(cmd[:, 2]) < 0.03)
    return torch.sum(torch.abs(angle_err), dim=1) * is_standing.float()

