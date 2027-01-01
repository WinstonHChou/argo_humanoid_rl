"""V3.4D-A: nine positive decisions followed by cancellation, never a swing."""

import torch

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from .v34c_cfg import PREP, LaunchCfg, LaunchCommand, LaunchRunnerCfg


def prepare_velocity(age, goal, ramp):
    k = age - 30
    return torch.where((k > 0) & (k <= PREP), goal * k / ramp, 0.0)


class ShiftCommand(LaunchCommand):
    def _update_command(self):
        self.age += 1
        self.vel_command_b[:, 0] = prepare_velocity(self.age, self.goal, self.ramp)
        self.launch_age = torch.where(self.vel_command_b[:, 0] > 0, self.launch_age + 1, -1)
        self.tick.fill_(-1)
        pos = self.robot.data.body_link_pos_w.torch[:, self.feet]
        self.start_feet = torch.where((self.age <= 31)[:, None, None], pos, self.start_feet)


def shift_score(age, offset, force, travel):
    # Force feedback is privileged reward data, never a policy observation.
    total = force.sum(1)
    load = torch.where(offset == 0, force[:, 1], force[:, 0])
    share = load / total.clamp_min(1.0)
    progress = ((age - 1) / 5.0).clamp(0, 1)
    target = 0.5 + 0.39 * progress
    error = (share - target).abs()
    # Nonvanishing gradient of the score even on the wrong side. No single-frame spike credit.
    tracking = 1.0 - 2.0 * error - 2.0 * error.square()
    support = (total > 13.0) & (total < 26.0) & (force.amin(1) > 0.6)
    hold = (age >= 6) & (age < PREP)
    score = tracking * (5.0 + 12.0 * progress) + hold * support * (share >= 0.8) * 5.0 - (~support) * 8.0
    return (age >= 0) * score - 4.0 * (travel / 0.004).square().clamp_max(4.0)


def shift(env):
    cmd = env.command_manager.get_term("base_velocity")
    f = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
    moved = cmd.robot.data.body_link_pos_w.torch[:, cmd.feet, :2] - cmd.start_feet[:, :, :2]
    return shift_score(cmd.launch_age, cmd.phase_offset, f, moved.norm(dim=2).amax(1))


@configclass
class ShiftCfg(LaunchCfg):
    def __post_init__(self):
        super().__post_init__()
        cmd = self.commands.base_velocity
        cmd.class_type = ShiftCommand
        cmd.resampling_time_range = (2.0, 2.0)
        cmd.ranges.lin_vel_x = (0.18, 0.22)
        cmd.rel_standing_envs = 0.1
        for key in ("initiation", "touchdown", "transfer", "paired_steps", "launch_heading"):
            setattr(self.rewards, key, None)
        self.rewards.initiation = RewardTermCfg(func=shift, weight=1.0)


@configclass
class ShiftRunnerCfg(LaunchRunnerCfg):
    experiment_name = "argo_sim2real_v34d_shift"
    max_iterations = 400
    save_interval = 100

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 0.00015
