"""V3.2 narrow stride fine-tuning. Defaults to stage B speeds for playback."""

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from ...mdp.gait_v32 import CompactCommand, compact_clock, compact_steps, sway
from .v31_cfg import V31EnvCfg, V31RewardsCfg, V31RunnerCfg


@configclass
class V32RewardsCfg(V31RewardsCfg):
    stepping = None
    paired_steps = RewardTermCfg(func=compact_steps, weight=1.0, params={"width_weight": 2.0})
    sway = RewardTermCfg(func=sway, weight=-1.0)


@configclass
class V32EnvCfg(V31EnvCfg):
    rewards: V32RewardsCfg = V32RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = CompactCommand
        self.commands.base_velocity.ranges.lin_vel_x = (0.20, 0.30)
        self.observations.policy.phase.func = compact_clock
        self.observations.critic.phase.func = compact_clock
        self.rewards.track_lin_vel_xy_exp.weight = 6.0


@configclass
class V32RunnerCfg(V31RunnerCfg):
    experiment_name = "argo_sim2real_v32_pla"
    max_iterations = 600

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 0.0003
        self.algorithm.entropy_coef = 0.002
