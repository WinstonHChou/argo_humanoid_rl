"""V3.1 retains the V3 observation, clock, mass, and action contracts."""

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from ...mdp.gait_v31 import PairedCommand, paired_steps, target_correction, yaw_cost
from .v3_cfg import V3EnvCfg, V3RewardsCfg, V3RunnerCfg


@configclass
class V31RewardsCfg(V3RewardsCfg):
    paired_steps = RewardTermCfg(func=paired_steps, weight=1.0)
    correction = RewardTermCfg(func=target_correction, weight=-1.2)
    yaw_cost = RewardTermCfg(func=yaw_cost, weight=-0.55)


@configclass
class V31EnvCfg(V3EnvCfg):
    rewards: V31RewardsCfg = V31RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = PairedCommand
        self.commands.base_velocity.ranges.lin_vel_x = (0.15, 0.20)
        self.rewards.flat_orientation_l2.weight = -24.0
        self.rewards.track_lin_vel_xy_exp.weight = 5.0
        self.rewards.track_ang_vel_z_exp.weight = 1.25


@configclass
class V31RunnerCfg(V3RunnerCfg):
    experiment_name = "argo_sim2real_v31_pla"
