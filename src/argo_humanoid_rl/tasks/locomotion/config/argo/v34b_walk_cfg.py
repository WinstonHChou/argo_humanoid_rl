"""Stage 2: reward sustained bilateral clearance without trading it for drift or sharp targets."""

import torch

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from .v34b_transfer_cfg import InitiationCommand, TransferCfg, TransferRewards, TransferRunnerCfg


class WalkCommand(InitiationCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.last_height = self.goal.clone()
        self.peak = self.goal.clone()
        self.other_peak = self.goal.clone()
        self.origin = self.goal.new_zeros((self.num_envs, 3))

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        for buf in (self.last_height, self.peak, self.other_peak):
            buf[env_ids] = 0

    def _update_command(self):
        super()._update_command()
        boundary = (self.tick >= 0) & (self.tick % 15 == 0)
        self.other_peak = torch.where(boundary, self.peak, self.other_peak)
        self.peak.masked_fill_(boundary, 0.0)
        self.last_height.masked_fill_(boundary, 0.0)
        self.origin = torch.where((self.tick <= 0)[:, None], self.robot.data.root_pos_w.torch, self.origin)


def swing_credit(cmd, height, supported, lead):
    # Score the lower of two consecutive supported samples; a transient contact
    # bounce or an isolated high leg cannot substitute for a real pair of swings.
    clear = height.clamp(0, 0.022) * supported
    sustained = torch.minimum(clear, cmd.last_height)
    cmd.last_height = clear
    cmd.peak = torch.maximum(cmd.peak, sustained)
    end = (cmd.tick % 15 == 14) & (cmd.tick >= 15)
    progress = ((lead - 0.015) / 0.05).clamp(0, 1)
    paired = torch.minimum(cmd.peak, cmd.other_peak) / 0.022
    active = (cmd.tick >= 0) * torch.where(cmd.tick < 30, 1.0, (cmd.vel_command_b[:, 0] / 0.15).clamp(0, 1))
    return active * (1.4 * sustained / 0.022 + end * progress * 14.0 * paired)


def bilateral(env):
    cmd = env.command_manager.get_term("base_velocity")
    d = cmd.robot.data
    side = ((cmd.tick + cmd.phase_offset) % 30 >= 15).long()
    force = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
    supported = (force[cmd.rows, side] < 1.0) & (force[cmd.rows, 1 - side] > 8.0)
    feet = d.body_link_pos_w.torch[:, cmd.feet]
    rot = d.body_link_quat_w.torch[:, cmd.feet][cmd.rows, side]
    pos = feet[cmd.rows, side]
    height = pos[:, 2] + quat_apply(rot[:, None, :], cmd.corners[None])[..., 2].amin(-1)
    lead = quat_apply_inverse(cmd.reference, pos - feet[cmd.rows, 1 - side])[:, 0]
    return swing_credit(cmd, height, supported, lead)


def lateral_error(env):
    cmd = env.command_manager.get_term("base_velocity")
    drift = quat_apply_inverse(cmd.reference, cmd.robot.data.root_pos_w.torch - cmd.origin)[:, 1]
    return (cmd.tick >= 30) * ((drift.abs() - 0.045).clamp_min(0) / 0.12).square().clamp_max(2.0)


def target_accel(env):
    a, b, c = env.action_manager.get_term("joint_pos").pending
    return ((a - 2 * b + c) / 0.04).square().clamp_max(9.0).mean(1)


def hard_contact(env):
    cmd = env.command_manager.get_term("base_velocity")
    f = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs().amax(1)
    return (cmd.tick >= 0) * ((f - 25.0) / 12.0).clamp(0, 2).square()


@configclass
class WalkRewards(TransferRewards):
    bilateral = RewardTermCfg(func=bilateral, weight=1.0)
    lateral_error = RewardTermCfg(func=lateral_error, weight=-1.2)
    target_accel = RewardTermCfg(func=target_accel, weight=-0.35)
    hard_contact = RewardTermCfg(func=hard_contact, weight=-1.2)


@configclass
class WalkCfg(TransferCfg):
    rewards: WalkRewards = WalkRewards()

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = WalkCommand
        self.rewards.launch_heading.weight = -3.5
        self.rewards.correction.weight = -3.0


@configclass
class WalkRunnerCfg(TransferRunnerCfg):
    experiment_name = "argo_sim2real_v34b_walk"
    max_iterations = 600

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 0.00006
