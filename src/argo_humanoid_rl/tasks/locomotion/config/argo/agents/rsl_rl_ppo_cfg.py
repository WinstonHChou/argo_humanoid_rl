# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 100
    experiment_name = "argo_locomotion_flat"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class HighStridePPORunnerCfg(PPORunnerCfg):
    max_iterations = 800
    experiment_name = "argo_locomotion_high_stride"


@configclass
class JumpPPORunnerCfg(PPORunnerCfg):
    max_iterations = 800
    experiment_name = "argo_jump"


@configclass
class WindPPORunnerCfg(PPORunnerCfg):
    max_iterations = 800
    experiment_name = "argo_locomotion_wind"


@configclass
class DCMotorPPORunnerCfg(PPORunnerCfg):
    max_iterations = 800
    experiment_name = "argo_locomotion_dcmotor"


@configclass
class SideWalkDCMotorPPORunnerCfg(PPORunnerCfg):
    max_iterations = 800
    experiment_name = "argo_locomotion_sidewalk_dcmotor"


@configclass
class DamagedPPORunnerCfg(PPORunnerCfg):
    max_iterations = 700
    experiment_name = "argo_locomotion_damaged"


@configclass
class EcoBalancedPPORunnerCfg(PPORunnerCfg):
    max_iterations = 700
    experiment_name = "argo_locomotion_eco_balanced"


@configclass
class EcoMaxPPORunnerCfg(PPORunnerCfg):
    max_iterations = 700
    experiment_name = "argo_locomotion_eco_max"


@configclass
class Sim2RealPPORunnerCfg(PPORunnerCfg):
    max_iterations = 1000
    save_interval = 100
    experiment_name = "argo_locomotion_sim2real"


