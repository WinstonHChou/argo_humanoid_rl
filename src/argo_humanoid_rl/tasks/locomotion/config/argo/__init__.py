# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##


gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:LocomotionEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-HighStride",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.variants_cfg:HighStrideLocomotionEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HighStridePPORunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Jump-Argo",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.variants_cfg:JumpEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:JumpPPORunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Wind",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.variants_cfg:WindLocomotionEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:WindPPORunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-DCMotor",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.variants_cfg:DCMotorLocomotionEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DCMotorPPORunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-SideWalk",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.variants_cfg:SideWalkDCMotorLocomotionEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:SideWalkDCMotorPPORunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Damaged",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.variants_cfg:DamagedLocomotionEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DamagedPPORunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-EcoBalanced",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.variants_cfg:EcoBalancedLocomotionEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:EcoBalancedPPORunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-EcoMax",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.variants_cfg:EcoMaxLocomotionEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:EcoMaxPPORunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2Real",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.variants_cfg:Sim2RealLocomotionEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Sim2RealPPORunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV4.2C-Neutral",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v42c_cfg:NeutralCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v42c_cfg:NeutralRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV4.2B-Reversal",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v42b_cfg:ReversalCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v42b_cfg:ReversalRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV4.2A-Aligned",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v42a_cfg:AlignedCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v42a_cfg:AlignedRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV4.1D-Stationary",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v41d_cfg:StationaryCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v41d_cfg:StationaryRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV4.1B-Planted",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v41b_cfg:PlantedCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v41b_cfg:PlantedRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV4.1-Transfer",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v41_cfg:TransferCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v41_cfg:TransferRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV4.0B-Settle",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v40b_cfg:SettleCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v40b_cfg:SettleRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV4.0A-Lead",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v40a_cfg:LeadCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v40a_cfg:LeadRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV4.0A-Side",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v40a_cfg:SideCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v40a_cfg:SideRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.7E-Compliance",
    entry_point=f"{__name__}.v37e_cfg:ComplianceEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v37e_cfg:ComplianceCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v37e_cfg:ComplianceRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.7D-Anchored",
    entry_point=f"{__name__}.v37c_cfg:RecoveryEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v37d_cfg:AnchoredCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v37d_cfg:AnchoredRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.7C-Recovery",
    entry_point=f"{__name__}.v37c_cfg:RecoveryEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v37c_cfg:RecoveryCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v37c_cfg:RecoveryRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.7B-Support",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v37b_cfg:SupportCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v37b_cfg:SupportRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.6E-Pitch",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v36e_cfg:PitchCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v36e_cfg:PitchRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.6D-Adaptive",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v36d_cfg:AdaptiveCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v36d_cfg:AdaptiveRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.6C-Recovery",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v36c_cfg:RecoveryCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v36c_cfg:RecoveryRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.4G-Cushion",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v34g_cfg:CushionCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v34g_cfg:CushionRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.4F-Reserve",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v34f_cfg:ReserveCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v34f_cfg:ReserveRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.4E-Compact",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v34e_compact_cfg:CompactLaunchCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v34e_compact_cfg:CompactLaunchRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.4E-Margin",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v34e_cfg:MarginCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v34e_cfg:MarginRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.4D-Dynamic",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v34d_dynamic_cfg:DynamicCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v34d_dynamic_cfg:DynamicRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.4D-Shift",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v34d_cfg:ShiftCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v34d_cfg:ShiftRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.4C",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v34c_cfg:LaunchCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v34c_cfg:LaunchRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.4B-Walk",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v34b_walk_cfg:WalkCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v34b_walk_cfg:WalkRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.4B-Transfer",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v34b_transfer_cfg:TransferCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v34b_transfer_cfg:TransferRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.4B-Physics",
    entry_point=f"{__name__}.v34b_cfg:PhysicsEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v34b_cfg:PhysicsCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v34b_cfg:PhysicsRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.3C-R",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v33cr_cfg:BalancedEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v33cr_cfg:BalancedRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.3C-Comms",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v33c_comms_cfg:CommsEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v33c_comms_cfg:CommsRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.3C-Load",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v33c_load_cfg:LoadEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v33c_load_cfg:LoadRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.3C",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v33c_cfg:V33CEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v33c_cfg:V33CRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.3B",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v33b_cfg:V33BEnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v33b_cfg:V33BRunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.3A",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v33_cfg:V33EnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v33_cfg:V33RunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v32_cfg:V32EnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v32_cfg:V32RunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v31_cfg:V31EnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v31_cfg:V31RunnerCfg",
    },
)

gym.register(
    id="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.v3_cfg:V3EnvCfg",
        "default_agent": "rsl_rl",
        "rsl_rl_cfg_entry_point": f"{__name__}.v3_cfg:V3RunnerCfg",
    },
)

for suffix, prefix in (("", "V2"), ("-Stand", "Stand")):
    gym.register(
        id=f"ArgoHumanoidRl-Locomotion-Argo-Sim2RealV2{suffix}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.v2_cfg:{prefix}EnvCfg",
            "default_agent": "rsl_rl",
            "rsl_rl_cfg_entry_point": f"{__name__}.v2_cfg:{prefix}RunnerCfg",
        },
    )


