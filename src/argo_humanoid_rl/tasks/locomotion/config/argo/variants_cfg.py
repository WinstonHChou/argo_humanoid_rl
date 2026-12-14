# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Alternative locomotion gait, jumping goal, and wind disturbance environment configs for Argo."""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from argo_humanoid_rl.assets import (
    ARGO_HUMANOID_DAMAGED_CFG,
    ARGO_HUMANOID_DCMOTOR_CFG,
    ARGO_HUMANOID_SIM2REAL_CFG,
)

from ... import mdp
from .env_cfg import (
    CommandsCfg,
    EventCfg,
    LocomotionEnvCfg,
    ObservationsCfg,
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


##
# Variant 8: Bench-Calibrated 30 Hz Sim-to-Real Deployment Policy
##


@configclass
class Sim2RealObservationsCfg(ObservationsCfg):
    """Observations calibrated to bench-measured BNO085 @ 50 Hz + raw 30 Hz dq/dt noise."""

    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        # Active hold BNO085 std: gyro <= 0.005 rad/s, proj_grav <= 0.004 (margins cover impact vibration & mount tilt)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.05, n_max=0.05))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.025, n_max=0.025))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        # Servo encoder tick (0.24 deg) + deadband (0.47 deg avg, 0.85 deg worst = 0.015 rad)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.015, n_max=0.015))
        # Raw 30 Hz dq/dt stationary std: 0.03-0.12 rad/s (0.20 rad/s covers moving quantization)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.20, n_max=0.20))
        actions = ObsTerm(func=mdp.last_action)

    policy: PolicyCfg = PolicyCfg()


@configclass
class Sim2RealEventCfg(EventCfg):
    """Domain randomization grounded in bench measurements (mass matched, CoM unmeasured, 12.1 V bus)."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[".*_feet"]),
            "static_friction_range": (0.5, 1.1),
            "dynamic_friction_range": (0.45, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["torso"]),
            "mass_distribution_params": (-0.10, 0.20),
            "operation": "add",
            "recompute_inertia": True,
        },
    )

    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "stiffness_distribution_params": (0.85, 1.15),
            "damping_distribution_params": (0.85, 1.15),
            "operation": "scale",
        },
    )

    com_bias_torque = EventTerm(
        func=mdp.apply_torso_com_bias,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["torso"]),
            "torque_xy_range": (-0.15, 0.15),  # Emulates ~±1.5 cm unmeasured torso CoM offset safely on MJWarp
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "position_range": (-0.08, 0.08),
            "velocity_range": (0.0, 0.0),
        },
    )

    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(8.0, 12.0),
        params={
            "velocity_range": {"x": (-0.20, 0.20), "y": (-0.20, 0.20)},
        },
    )


@configclass
class Sim2RealRewardsCfg(EcoBalancedRewardsCfg):
    """Hardware-friendly 30 Hz walking rewards respecting measured 2.66 / 1.89 rad/s servo limits."""

    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=1.5,
        params={"command_name": "base_velocity", "std": 0.20},
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=0.75,
        params={"command_name": "base_velocity", "std": 0.25},
    )
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=0.6,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["left_feet", "right_feet"], preserve_order=True),
            "threshold": 0.35,
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.3,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["left_feet", "right_feet"], preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_feet", "right_feet"], preserve_order=True),
        },
    )
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-2.0)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.03)
    stand_still = RewTerm(
        func=mdp.stand_still_joint_deviation,
        weight=-0.5,
        params={"command_name": "base_velocity"},
    )
    # Replace generic 4.4 rad/s cap with per-group measured slew margins (2.66 / 1.89 rad/s peak)
    dof_vel_limits = None
    dof_vel_limits_legs = RewTerm(
        func=mdp.joint_vel_limit_excess,
        weight=-2.0,
        params={
            "max_vel": 2.1,
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll", ".*_hip_pitch", ".*_knee_pitch"]),
        },
    )
    dof_vel_limits_ankles = RewTerm(
        func=mdp.joint_vel_limit_excess,
        weight=-2.0,
        params={
            "max_vel": 1.5,
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_pitch", ".*_ankle_roll"]),
        },
    )


@configclass
class Sim2RealActionsCfg:
    """30 Hz joint position actions with randomized 1..2 control-step delay (33.3..66.7 ms)."""

    joint_pos = mdp.DelayedJointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=0.25,
        use_default_offset=True,
        min_delay=1,
        max_delay=2,
    )


@configclass
class Sim2RealLocomotionEnvCfg(LocomotionEnvCfg):
    """30 Hz bench-calibrated sim-to-real bipedal locomotion environment for physical Argo."""

    actions: Sim2RealActionsCfg = Sim2RealActionsCfg()
    observations: Sim2RealObservationsCfg = Sim2RealObservationsCfg()
    events: Sim2RealEventCfg = Sim2RealEventCfg()
    rewards: Sim2RealRewardsCfg = Sim2RealRewardsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        # Exact 30.0 Hz control rate with 240 Hz physics (explicit PD stability on light ankle links)
        self.sim.dt = 1 / 240
        self.decimation = 8
        self.sim.render_interval = self.decimation
        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = self.sim.dt
            self.scene.contact_forces.history_length = self.decimation
        self.scene.robot = ARGO_HUMANOID_SIM2REAL_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.joint_pos.scale = 0.25
        self.commands.base_velocity.rel_standing_envs = 0.15
        self.commands.base_velocity.ranges.lin_vel_x = (-0.20, 0.30)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.15, 0.15)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.35, 0.35)


