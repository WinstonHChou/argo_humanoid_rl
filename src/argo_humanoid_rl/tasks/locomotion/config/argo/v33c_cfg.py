"""V3.3C reciprocal trajectory and clearance refinement."""

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from ...mdp.transfer import TransferCommand, progress, swing_trajectory
from .v33b_cfg import V33BEnvCfg, V33BRewardsCfg, V33BRunnerCfg


@configclass
class V33CRewardsCfg(V33BRewardsCfg):
    trajectory = RewardTermCfg(func=swing_trajectory, weight=1.0)
    progress = RewardTermCfg(func=progress, weight=9.0)


@configclass
class V33CEnvCfg(V33BEnvCfg):
    rewards: V33CRewardsCfg = V33CRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = TransferCommand
        self.commands.base_velocity.ranges.lin_vel_x = (0.19, 0.24)
        self.rewards.correction.weight = -1.8


@configclass
class V33CRunnerCfg(V33BRunnerCfg):
    experiment_name = "argo_sim2real_v33c_pla"
    max_iterations = 400

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 0.0002
