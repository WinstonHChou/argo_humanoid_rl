# argo_humanoid_cfg.py
"""Configuration for the 10-DOF Argo bipedal robot."""

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg, ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

_DEFAULT_USD = Path(__file__).resolve().parents[5] / "assets" / "usd" / "robot.usda"
ARGO_HUMANOID_USD_PATH = os.environ.get("ARGO_USD_PATH", str(_DEFAULT_USD))

ARGO_HUMANOID_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=ARGO_HUMANOID_USD_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=1,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # Straight-leg sole is at z = -0.424 m (spawn z = 0.429 m).
        # With the slight crouch below (~0.20 rad), leg length drops ~8 mm -> z = 0.421 m.
        pos=(0.0, 0.0, 0.421),
        joint_pos={
            ".*_hip_roll": 0.0,
            ".*_hip_pitch": -0.20,
            ".*_knee_pitch": 0.40,   # Positive = flexion (limits: -15 deg to +65 deg)
            ".*_ankle_pitch": -0.20,
            ".*_ankle_roll": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_roll", ".*_hip_pitch", ".*_knee_pitch"],
            effort_limit_sim=3.43,   # HTD-35H stall torque (~35 kg*cm)
            velocity_limit_sim=5.2,  # ~0.20 s / 60 deg no-load
            stiffness=20.0,          # N*m / rad
            damping=1.0,             # N*m*s / rad
            armature=0.005,
        ),
        "ankles": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_pitch", ".*_ankle_roll"],
            effort_limit_sim=3.43,
            velocity_limit_sim=5.2,
            stiffness=10.0,          # Softer for 1.72 g ankle_u_joint stability
            damping=0.5,
            armature=0.005,
        ),
    },
)

ARGO_HUMANOID_DCMOTOR_CFG = ARGO_HUMANOID_CFG.replace(
    actuators={
        "legs": DCMotorCfg(
            joint_names_expr=[".*_hip_roll", ".*_hip_pitch", ".*_knee_pitch"],
            actuator_effort_limit=3.43,   # HTD-35H stall torque (~35 kg*cm)
            joint_effort_limit=3.43,
            saturation_effort=3.43,       # Zero-speed stall torque
            actuator_velocity_limit=5.2,  # HTD-35H no-load speed (~0.20 s / 60 deg)
            joint_velocity_limit=5.2,
            stiffness=20.0,               # N*m / rad
            damping=1.0,                  # N*m*s / rad
            armature=0.005,
        ),
        "ankles": DCMotorCfg(
            joint_names_expr=[".*_ankle_pitch", ".*_ankle_roll"],
            actuator_effort_limit=3.43,
            joint_effort_limit=3.43,
            saturation_effort=3.43,
            actuator_velocity_limit=5.2,
            joint_velocity_limit=5.2,
            stiffness=10.0,               # Softer for 1.72 g ankle_u_joint stability
            damping=0.5,
            armature=0.005,
        ),
    },
)

ARGO_HUMANOID_DAMAGED_CFG = ARGO_HUMANOID_DCMOTOR_CFG.replace(
    actuators={
        "legs_healthy": DCMotorCfg(
            joint_names_expr=[".*_hip_roll", ".*_hip_pitch", "right_knee_pitch"],
            actuator_effort_limit=3.43,
            joint_effort_limit=3.43,
            saturation_effort=3.43,
            actuator_velocity_limit=5.2,
            joint_velocity_limit=5.2,
            stiffness=20.0,
            damping=1.0,
            armature=0.005,
        ),
        "dead_left_knee": DCMotorCfg(
            joint_names_expr=["left_knee_pitch"],
            actuator_effort_limit=1.0e-4,  # Effectively 0 N*m (MJWarp requires actfrcrange[0] < [1])
            joint_effort_limit=1.0e-4,
            saturation_effort=1.0e-4,
            actuator_velocity_limit=5.2,
            joint_velocity_limit=5.2,
            stiffness=0.0,
            damping=0.05,                  # Tiny passive gearbox friction only
            armature=0.005,
        ),
        "ankles": DCMotorCfg(
            joint_names_expr=[".*_ankle_pitch", ".*_ankle_roll"],
            actuator_effort_limit=3.43,
            joint_effort_limit=3.43,
            saturation_effort=3.43,
            actuator_velocity_limit=5.2,
            joint_velocity_limit=5.2,
            stiffness=10.0,
            damping=0.5,
            armature=0.005,
        ),
    },
)

# Bench-calibrated sim-to-real config for 30 Hz control (sim.dt = 1/240 s, decimation = 8):
# - Direct-drive (hip/knee): peak 2.66 rad/s, tau = 63.8 ms, <3% overshoot, <1 deg crouch sag @ 12.1 V
# - Parallel ankles: peak 1.89 rad/s (1.41x CAD Jacobian), tau = 58.9 ms, <1% overshoot, <0.3 deg sag
# - Command delay (1..2 control steps = 33.3..66.7 ms) is applied by DelayedJointPositionActionCfg
#   so DCMotorCfg stays 100% Newton-native inside the CUDA graph.
ARGO_HUMANOID_SIM2REAL_CFG = ARGO_HUMANOID_CFG.replace(
    actuators={
        "legs": DCMotorCfg(
            joint_names_expr=[".*_hip_roll", ".*_hip_pitch", ".*_knee_pitch"],
            actuator_effort_limit=3.43,
            joint_effort_limit=3.43,
            saturation_effort=3.43,
            actuator_velocity_limit=2.66,
            joint_velocity_limit=2.66,
            stiffness=35.0,
            damping=2.0,
            armature=0.01,
        ),
        "ankles": DCMotorCfg(
            joint_names_expr=[".*_ankle_pitch", ".*_ankle_roll"],
            actuator_effort_limit=3.43,
            joint_effort_limit=3.43,
            saturation_effort=3.43,
            actuator_velocity_limit=1.89,
            joint_velocity_limit=1.89,
            stiffness=22.0,
            damping=1.3,
            armature=0.01,
        ),
    },
)