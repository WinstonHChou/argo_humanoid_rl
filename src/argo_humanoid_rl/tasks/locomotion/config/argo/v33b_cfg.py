"""Reciprocal stepping. Train with env.commands.base_velocity.random_start=true."""

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl.symmetry_cfg import RslRlSymmetryCfg

from ... import mdp
from ...mdp.reciprocal import ReciprocalCommand, mirror_batch, reciprocal_clock, touchdown
from .v33_cfg import V33EnvCfg, V33RewardsCfg, V33RunnerCfg


@configclass
class ReciprocalCfg(mdp.UniformVelocityCommandCfg):
    random_start: bool = False


@configclass
class V33BRewardsCfg(V33RewardsCfg):
    touchdown = RewardTermCfg(func=touchdown, weight=22.0)


@configclass
class V33BEnvCfg(V33EnvCfg):
    rewards: V33BRewardsCfg = V33BRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity = ReciprocalCfg(**vars(self.commands.base_velocity))
        self.commands.base_velocity.class_type = ReciprocalCommand
        self.observations.policy.phase.func = reciprocal_clock
        self.observations.critic.phase.func = reciprocal_clock


@configclass
class V33BRunnerCfg(V33RunnerCfg):
    experiment_name = "argo_sim2real_v33b_pla"
    max_iterations = 700

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_mirror_loss=True, mirror_loss_coeff=0.25, data_augmentation_func=mirror_batch
        )
