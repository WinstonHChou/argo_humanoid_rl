"""V3.3A, straight walking initiation. No change to the 41-D policy contract."""

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from ...mdp.gait_v33 import StraightCommand, heading_error, launch_tracking, loaded_twist, momentum_cost, straight_steps
from .v32_cfg import V32EnvCfg, V32RewardsCfg, V32RunnerCfg


@configclass
class V33RewardsCfg(V32RewardsCfg):
    paired_steps = RewardTermCfg(func=straight_steps, weight=1.0)
    track_lin_vel_xy_exp = RewardTermCfg(func=launch_tracking, weight=6.0)
    launch_heading = RewardTermCfg(func=heading_error, weight=-2.5)
    yaw_momentum = RewardTermCfg(func=momentum_cost, weight=-0.55)
    loaded_twist = RewardTermCfg(func=loaded_twist, weight=-0.85)


@configclass
class V33EnvCfg(V32EnvCfg):
    rewards: V33RewardsCfg = V33RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = StraightCommand
        self.commands.base_velocity.ranges.lin_vel_x = (0.18, 0.22)


@configclass
class V33RunnerCfg(V32RunnerCfg):
    experiment_name = "argo_sim2real_v33_pla"
    max_iterations = 800
