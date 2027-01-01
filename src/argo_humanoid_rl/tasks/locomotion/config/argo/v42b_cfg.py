"""V4.2B: right 60/40 only; simulation-only reversal uncertainty before transport."""

import math

import torch

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from .v37b_cfg import SupportAction
from .v42a_cfg import AlignedCfg, AlignedCommand, AlignedRunnerCfg, geometry


def advance(history, target, radius, first):
    effective = torch.where(first, target, torch.clamp(history[0], target - radius, target + radius))
    return torch.cat((effective[None], history[:2]))


class ReversalAction(SupportAction):
    def reset(self, env_ids=None):
        super().reset(env_ids)
        if not hasattr(self, "history"):
            return
        if not hasattr(self, "writes"):
            self.writes = torch.stack(self.pending)[:, :, ::5].clone()
            self.radius = torch.zeros_like(self.writes[0])
            self.first_write = torch.ones_like(self.radius[:, :1], dtype=torch.bool)
        ids = slice(None) if env_ids is None else env_ids
        self.writes[:, ids] = torch.stack(self.pending)[:, ids, ::5]
        self.first_write[ids] = True
        sample = torch.rand_like(self.radius[ids, :1])
        size = torch.where(sample < 0.4, 0.0, torch.where(sample < 0.65, 1.0, torch.rand_like(sample) * 0.7 + 0.3))
        self.radius[ids] = size * math.pi / 180

    def process_actions(self, actions):
        super().process_actions(actions)
        self.writes = advance(self.writes, self.queue[0, :, ::5], self.radius, self.first_write)
        self.first_write.zero_()
        self.queue[:, :, ::5] = self.writes


class ReversalCommand(AlignedCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.goal[env_ids] = -0.2 * (self.goal[env_ids] != 0).float()
        self.pre[env_ids] = 0
        self.transfer_ramp[env_ids] = 60
        self.hold[env_ids] = 90


def recovery(env):
    c = env.command_manager.get_term("base_velocity")
    d = c.robot.data
    forward = torch.zeros_like(d.root_pos_w.torch)
    forward[:, 0] = 1
    local = quat_apply_inverse(c.reference, quat_apply(d.root_quat_w.torch, forward))
    yaw = torch.atan2(local[:, 1], local[:, 0])
    dx, _, hip = (geometry(c) - c.neutral).unbind(1)
    rest = (1 - c.vel_command_b[:, 1].abs() / 0.12).clamp(0, 1)
    cost = (dx / 0.012).square() + 0.5 * (hip / 0.05).square() + 0.6 * (yaw / 0.065).square()
    joint = ((d.joint_pos.torch - c.neutral_q) / 0.022).square().mean(1)
    return (c.age > 25) * ((0.15 + 0.85 * rest) * torch.sqrt(1 + cost).sub(1) + rest * 0.35 * joint.clamp_max(5))


@configclass
class ReversalCfg(AlignedCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = ReversalCommand
        self.commands.base_velocity.ranges.lin_vel_y = (-0.2, 0.0)
        self.actions.joint_pos.class_type = ReversalAction
        self.rewards.alignment = RewardTermCfg(func=recovery, weight=-1.0)


@configclass
class ReversalRunnerCfg(AlignedRunnerCfg):
    experiment_name = "argo_sim2real_v42b_reversal"
    max_iterations = 120
    save_interval = 20

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 0.00002
