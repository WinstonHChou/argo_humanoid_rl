"""V3.3C-R: direct fine-tuning from 3895 under the unchanged C-Comms stress model."""

import math

import torch

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from ...mdp.transfer import swing_trajectory
from .v33c_comms_cfg import CommsEnvCfg, CommsRewards, CommsRunnerCfg, VariableHoldCommand


class BalancedCommand(VariableHoldCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.peak = torch.zeros_like(self.goal)
        self.other_peak = torch.zeros_like(self.goal)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.peak[env_ids] = 0
        self.other_peak[env_ids] = 0

    def _update_command(self):
        super()._update_command()
        boundary = (self.tick >= 0) & (self.tick % 15 == 0)
        self.other_peak = torch.where(boundary, self.peak, self.other_peak)
        self.peak.masked_fill_(boundary, 0.0)


def matched_swing(features, previous, scale, tick, loaded, vx):
    arc = torch.sin(math.pi * ((tick % 15 - 1) / 11.0).clamp(0, 1)).square()
    height = features[:, 2].clamp(0, 0.025) * loaded
    other = previous[:, 2].clamp(0, 0.025) * previous[:, 4]
    # No launch multiplier. Score simultaneous quality at corresponding phases.
    matched = (tick >= 30) & (vx >= 0.15)
    mismatch = ((features - previous) / scale).square().clamp_max(4.0).mean(1)
    return arc * (height + 3.0 * torch.minimum(height, other) * matched) / 0.025 - 1.3 * matched * mismatch


def bilateral(env):
    cmd = env.command_manager.get_term("base_velocity")
    score = swing_trajectory(env, scorer=matched_swing)
    sample = cmd.history[cmd.rows, cmd.tick % 15]
    current = sample[:, 2].clamp(0, 0.024) * sample[:, 4]
    cmd.peak = torch.maximum(cmd.peak, current)
    # One payment per completed half-cycle, no credit for one high and one missing swing.
    end = (cmd.tick % 15 == 14) & (cmd.tick >= 15) & (cmd.vel_command_b[:, 0] >= 0.12)
    return score + end * 18.0 * torch.minimum(cmd.peak, cmd.other_peak) / 0.024


@configclass
class BalancedRewards(CommsRewards):
    trajectory = RewardTermCfg(func=bilateral, weight=1.0)


@configclass
class BalancedEnvCfg(CommsEnvCfg):
    rewards: BalancedRewards = BalancedRewards()

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = BalancedCommand
        self.commands.base_velocity.ranges.lin_vel_x = (0.20, 0.26)
        self.rewards.stride.weight = 7.0
        self.rewards.correction.weight = -2.5


@configclass
class BalancedRunnerCfg(CommsRunnerCfg):
    experiment_name = "argo_sim2real_v33cr_pla"
    max_iterations = 600
