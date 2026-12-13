# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Alternative locomotion gait, jumping goal, and wind disturbance environment configs for Argo."""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from argo_humanoid_rl.assets import ARGO_HUMANOID_DAMAGED_CFG, ARGO_HUMANOID_DCMOTOR_CFG

from ... import mdp
from .env_cfg import (
    CommandsCfg,
    EventCfg,
    LocomotionEnvCfg,
    RewardsCfg,
)


##
# Variant 1: High-Stride / Brisk Marching Walk (different walking pattern)
##


@configclass
class HighStrideRewardsCfg(RewardsCfg):
    """Rewards emphasizing higher swing-foot clearance, longer strides, and brisk forward speed."""

    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": 0.30},
    )
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=1.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["left_feet", "right_feet"], preserve_order=True),
            "threshold": 0.40,
        },
    )
    feet_clearance = RewTerm(
        func=mdp.feet_clearance,
        weight=4.0,
        params={
            "command_name": "base_velocity",
            "target_height": 0.08,
            "ground_offset": 0.032,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["left_feet", "right_feet"], preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_feet", "right_feet"], preserve_order=True),
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.35,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["left_feet", "right_feet"], preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_feet", "right_feet"], preserve_order=True),
        },
    )
    dof_vel_l2 = RewTerm(func=mdp.joint_vel_l2, weight=-1.0e-3)


@configclass
class HighStrideLocomotionEnvCfg(LocomotionEnvCfg):
    """Brisk high-stride walking gait with higher foot clearance and wider action range."""

    rewards: HighStrideRewardsCfg = HighStrideRewardsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.actions.joint_pos.scale = 0.35
        self.commands.base_velocity.rel_standing_envs = 0.05
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.85)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.15, 0.15)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.4, 0.4)


##
# Variant 2: Vertical Jumping Goal (different task objective)
##


@configclass
class JumpCommandsCfg(CommandsCfg):
    """Zero velocity command (keeps observation layout identical to locomotion tasks)."""

    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(100.0, 100.0),
        rel_standing_envs=1.0,
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.0),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(0.0, 0.0),
        ),
    )


@configclass
class JumpRewardsCfg:
    """Rewards for rhythmic vertical jumping in place with upright landing."""

    # -- Primary jump objectives
    base_height = RewTerm(
        func=mdp.base_height_above,
        weight=18.0,
        params={"min_height": 0.43, "max_height": 0.65},
    )
    double_flight = RewTerm(
        func=mdp.both_feet_airborne,
        weight=3.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["left_feet", "right_feet"], preserve_order=True),
        },
    )
    feet_lift = RewTerm(
        func=mdp.both_feet_height,
        weight=15.0,
        params={
            "target_height": 0.14,
            "ground_offset": 0.032,
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_feet", "right_feet"], preserve_order=True),
        },
    )

    # -- Stay centered and upright
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    lin_vel_xy_l2 = RewTerm(func=mdp.lin_vel_xy_l2, weight=-1.5)
    ang_vel_z_l2 = RewTerm(func=mdp.ang_vel_z_l2, weight=-0.3)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-2.0)
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.3,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll"])},
    )
    joint_deviation_ankles = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.15,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_roll"])},
    )

    # -- Servo regularization
    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-5.0e-5)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-1.0)


@configclass
class JumpEnvCfg(LocomotionEnvCfg):
    """In-place vertical jumping environment for Argo."""

    commands: JumpCommandsCfg = JumpCommandsCfg()
    rewards: JumpRewardsCfg = JumpRewardsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.actions.joint_pos.scale = 0.50
        self.events.push_robot = None


##
# Variant 3: Wind Disturbance Environment (different environment)
##


@configclass
class WindEventCfg(EventCfg):
    """Adds persistent horizontal crosswind / headwind gusts on the torso."""

    wind_reset = EventTerm(
        func=mdp.apply_horizontal_wind,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["torso"]),
            "force_x_range": (-3.5, 3.5),
            "force_y_range": (-3.5, 3.5),
            "torque_range": (-0.15, 0.15),
        },
    )

    wind_gust = EventTerm(
        func=mdp.apply_horizontal_wind,
        mode="interval",
        interval_range_s=(2.0, 4.0),
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["torso"]),
            "force_x_range": (-4.0, 4.0),
            "force_y_range": (-4.0, 4.0),
            "torque_range": (-0.2, 0.2),
        },
    )


@configclass
class WindLocomotionEnvCfg(LocomotionEnvCfg):
    """Flat-terrain bipedal walking under sustained shifting horizontal wind gusts (±4 N)."""

    events: WindEventCfg = WindEventCfg()


##
# Variant 4: Physically Restrained HTD-35H DC Motor Locomotion
##


@configclass
class DCMotorRewardsCfg(RewardsCfg):
    """Locomotion rewards with soft joint velocity limit penalty for HTD-35H servos."""

    dof_vel_limits = RewTerm(
        func=mdp.joint_vel_limit_excess,
        weight=-1.5,
        params={"max_vel": 4.4},
    )
    dof_vel_l2 = RewTerm(func=mdp.joint_vel_l2, weight=-5.0e-4)


@configclass
class DCMotorLocomotionEnvCfg(LocomotionEnvCfg):
    """Flat-terrain walking with HTD-35H DC motor torque-speed curve (3.43 N*m stall, 5.2 rad/s no-load)."""

    rewards: DCMotorRewardsCfg = DCMotorRewardsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.robot = ARGO_HUMANOID_DCMOTOR_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.joint_pos.scale = 0.25
        self.commands.base_velocity.ranges.lin_vel_x = (-0.25, 0.40)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.15, 0.15)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.4, 0.4)


##
# Variant 5: Lateral Side-Walking with HTD-35H DC Motor Model
##


@configclass
class SideWalkDCMotorRewardsCfg(DCMotorRewardsCfg):
    """Rewards for fast lateral side-walking under HTD-35H DC motor limits.

    Removes hip_roll and ankle_roll deviation penalties so the frontal-plane abduction joints
    can swing freely up to their 50 deg outward mechanical stops.
    """

    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": 0.30},
    )
    joint_deviation_hip = None
    joint_deviation_ankles = None


@configclass
class SideWalkDCMotorLocomotionEnvCfg(DCMotorLocomotionEnvCfg):
    """Lateral side-walking gait with HTD-35H DC motor curve (3.43 N*m stall, 5.2 rad/s no-load)."""

    rewards: SideWalkDCMotorRewardsCfg = SideWalkDCMotorRewardsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.actions.joint_pos.scale = 0.35
        self.commands.base_velocity.rel_standing_envs = 0.05
        self.commands.base_velocity.ranges.lin_vel_x = (-0.10, 0.10)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.70, 0.70)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.30, 0.30)


##
# Variant 6: Damage Scenario — Dead / Unpowered Left Knee Servo
##


@configclass
class DamagedLocomotionEnvCfg(DCMotorLocomotionEnvCfg):
    """HTD-35H locomotion with left_knee_pitch motor completely disabled (0 N*m effort)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.robot = ARGO_HUMANOID_DAMAGED_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # Slightly gentler velocity range for compensatory gait learning
        self.commands.base_velocity.ranges.lin_vel_x = (-0.20, 0.35)


##
# Variant 7: Multi-Objective Optimization (Maximize Energy Efficiency + Minimize Impact)
##


@configclass
class EcoBalancedRewardsCfg(DCMotorRewardsCfg):
    """Multi-objective reward: moderate mechanical-power and foot-impact penalties."""

    mechanical_power = RewTerm(func=mdp.mechanical_power_l1, weight=-0.04)
    feet_impact = RewTerm(
        func=mdp.feet_impact_force,
        weight=-0.025,
        params={
            "threshold": 20.0,  # ~1.05x Argo body weight (19.1 N)
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["left_feet", "right_feet"], preserve_order=True),
        },
    )
    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-3.0e-4)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.02)


@configclass
class EcoBalancedLocomotionEnvCfg(DCMotorLocomotionEnvCfg):
    """Balanced multi-objective HTD-35H walking (speed vs. energy efficiency & soft landings)."""

    rewards: EcoBalancedRewardsCfg = EcoBalancedRewardsCfg()


@configclass
class EcoMaxRewardsCfg(DCMotorRewardsCfg):
    """Multi-objective reward: strong mechanical-power and foot-impact penalties."""

    mechanical_power = RewTerm(func=mdp.mechanical_power_l1, weight=-0.12)
    feet_impact = RewTerm(
        func=mdp.feet_impact_force,
        weight=-0.08,
        params={
            "threshold": 18.0,  # Penalize impacts exceeding ~0.95x body weight
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["left_feet", "right_feet"], preserve_order=True),
        },
    )
    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-8.0e-4)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.04)


@configclass
class EcoMaxLocomotionEnvCfg(DCMotorLocomotionEnvCfg):
    """High-efficiency, low-impact multi-objective HTD-35H walking."""

    rewards: EcoMaxRewardsCfg = EcoMaxRewardsCfg()


