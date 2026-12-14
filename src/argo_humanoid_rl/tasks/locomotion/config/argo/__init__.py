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


