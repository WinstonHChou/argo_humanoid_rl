"""Stationary support identification. Channel 7 is dimensionless, not velocity."""

import torch

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, yaw_quat

from .v40a_cfg import SideCfg, SideCommand, SideRunnerCfg


def profile(age, goal, ramp, hold):
    t = age - 30
    f = (torch.minimum(t, 2 * ramp + hold - t) / ramp).clamp(0, 1)
    return goal * f.square() * (3 - 2 * f)


class SupportCommand(SideCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.transfer_ramp = self.age.clone()
        self.hold = self.age.clone()

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        g = self.goal[env_ids]
        mag = torch.where(torch.rand_like(g) < 0.3, 1.0, torch.empty_like(g).uniform_(0.1, 1.0))
        self.goal[env_ids] = g.sign() * mag
        self.transfer_ramp[env_ids] = torch.randint(36, 67, g.shape, device=g.device)
        self.hold[env_ids] = torch.randint(30, 91, g.shape, device=g.device)
        self.tick[env_ids] = -1
        self.launch_age[env_ids] = -1
        self.vel_command_b[env_ids] = 0

    def _update_command(self):
        self.age += 1
        self.vel_command_b[:, 1] = profile(self.age, self.goal, self.transfer_ramp.clamp_min(1), self.hold)
        d = self.robot.data
        early = self.age <= 25
        self.reference = torch.where(early[:, None], yaw_quat(d.root_quat_w.torch), self.reference)
        self.start_feet = torch.where(early[:, None, None], d.body_link_pos_w.torch[:, self.feet], self.start_feet)


def track_load(force, s):
    total = force.sum(1)
    diff = (force[:, 0] - force[:, 1]) / total.clamp_min(1.0)
    err = diff - s
    return (total > 8) * (7 * torch.exp(-3 * err.square()) + 4 * torch.exp(-25 * err.square())) - 4 * err.square()


def stationary(env):
    c = env.command_manager.get_term("base_velocity")
    d = c.robot.data
    s = c.vel_command_b[:, 1]
    f = c.sensor.data.net_normal_forces_w.torch[:, c.sids, 2].abs()
    pos = d.body_link_pos_w.torch[:, c.feet]
    rot = d.body_link_quat_w.torch[:, c.feet]
    gap = pos[:, :, 2] + quat_apply(rot[:, :, None, :], c.corners[None, None])[..., 2].amin(-1)
    drift = (pos[:, :, :2] - c.start_feet[:, :, :2]).norm(dim=-1).amax(1)
    speed = d.root_lin_vel_b.torch.square().sum(1)
    omega = d.root_ang_vel_b.torch.square().sum(1)
    swing = (s > 0).long()
    lift = gap[c.rows, swing]
    unloaded = (f[c.rows, swing] < 1) & (f[c.rows, 1 - swing] > 8)
    bonus = (s.abs() > 0.97) * unloaded * (lift / 0.02).clamp(0, 1) * 2
    return (
        track_load(f, s)
        + bonus
        - 2 * (drift / 0.025).square().clamp_max(4) * (c.age > 25)
        - 15 * speed
        - 0.7 * omega
        - 2 * (s.abs() < 0.85) * (f.amin(1) < 1)
    )


@configclass
class TransferCfg(SideCfg):
    def __post_init__(self):
        super().__post_init__()
        cmd = self.commands.base_velocity
        cmd.class_type = SupportCommand
        cmd.ranges.lin_vel_y = (-1.0, 1.0)
        cmd.rel_standing_envs = 0.08
        cmd.resampling_time_range = (12.0, 12.0)
        self.episode_length_s = 10.0
        for name in ("side_steps", "balance", "support", "launch_heading", "pitch_reserve", "stand_still", "quiet"):
            setattr(self.rewards, name, None)
        self.rewards.track_lin_vel_xy_exp = RewardTermCfg(func=stationary, weight=1.0)
        self.rewards.flat_orientation_l2.weight = -9.0


@configclass
class TransferRunnerCfg(SideRunnerCfg):
    experiment_name = "argo_sim2real_v41_transfer"
    max_iterations = 320
    save_interval = 80

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 0.00025
