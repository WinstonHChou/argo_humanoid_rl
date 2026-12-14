"""V2 tasks share hardware-equivalent actor observations and an ideal critic."""

from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, RewardTermCfg
from isaaclab.utils import configclass

from ...mdp.hardware import HardwareActionCfg, action_acceleration, hardware_obs, quiet_angular
from .agents.rsl_rl_ppo_cfg import Sim2RealPPORunnerCfg
from .variants_cfg import Sim2RealLocomotionEnvCfg, Sim2RealRewardsCfg


@configclass
class HardwarePolicyCfg(ObservationGroupCfg):
    hardware = ObservationTermCfg(func=hardware_obs)
    concatenate_terms = True


@configclass
class V2RewardsCfg(Sim2RealRewardsCfg):
    acceleration = RewardTermCfg(func=action_acceleration, weight=-0.02)
    quiet = RewardTermCfg(func=quiet_angular, weight=-0.5)


@configclass
class V2EnvCfg(Sim2RealLocomotionEnvCfg):
    rewards: V2RewardsCfg = V2RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos = HardwareActionCfg(
            asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True
        )
        self.observations.policy = HardwarePolicyCfg()
        self.episode_length_s = 30.0
        self.commands.base_velocity.rel_standing_envs = 0.35
        self.rewards.action_rate_l2.weight = -0.08
        self.rewards.stand_still.weight = -0.75
        self.events.physics_material.params.update(static_friction_range=(0.4, 1.2), dynamic_friction_range=(0.4, 1.1))


@configclass
class StandEnvCfg(V2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        command = self.commands.base_velocity
        command.rel_standing_envs = 1.0
        command.ranges.lin_vel_x = command.ranges.lin_vel_y = command.ranges.ang_vel_z = (0.0, 0.0)
        self.rewards.action_rate_l2.weight = -0.12


@configclass
class V2RunnerCfg(Sim2RealPPORunnerCfg):
    experiment_name = "argo_sim2real_v2"
    clip_actions = 4.0

    # Reduce exploratory command changes for the locomotion run.
    def __post_init__(self):
        self.actor.distribution_cfg.init_std = 0.22


@configclass
class StandRunnerCfg(V2RunnerCfg):
    experiment_name = "argo_sim2real_v2_stand"

    def __post_init__(self):
        # Standing needs smaller exploratory moves than walking.
        self.actor.distribution_cfg.init_std = 0.15
        self.algorithm.entropy_coef = 0.002
