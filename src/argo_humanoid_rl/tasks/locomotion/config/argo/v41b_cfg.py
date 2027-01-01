"""V4.1B: partial load transfers with planted feet, including naturally preloaded starts."""

import torch

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from .v41_cfg import SupportCommand, TransferCfg, TransferRunnerCfg, track_load


def blend(t):
    f = t.clamp(0, 1)
    return f.square() * (3 - 2 * f)


def request(age, pre, goal, ramp, hold):
    t = age - 30
    start = 90 * (pre != 0).long()
    # Slow the through-center transition so large reversals don't double the slew.
    span = ramp + torch.round(75 * ((goal - pre).abs() - 0.6).clamp_min(0)).long()
    rise = blend((t - start) / span)
    fall = blend((t - start - span - hold) / ramp)
    return pre * blend(t / 60) * (1 - rise) + goal * rise * (1 - fall)


class PlantedCommand(SupportCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.pre = self.goal.clone()

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        g = self.goal[env_ids]
        mag = torch.where(torch.rand_like(g) < 0.3, 0.6, torch.empty_like(g).uniform_(0.12, 0.6))
        self.goal[env_ids] = g.sign() * mag
        self.pre[env_ids] = torch.where(
            (g != 0) & (torch.rand_like(g) < 0.4), torch.where(torch.rand_like(g) < 0.5, -0.5, 0.5), 0.0
        )
        self.transfer_ramp[env_ids] = torch.randint(45, 91, g.shape, device=g.device)
        self.hold[env_ids] = torch.randint(60, 151, g.shape, device=g.device)

    def _update_command(self):
        super()._update_command()
        self.vel_command_b[:, 1] = request(self.age, self.pre, self.goal, self.transfer_ramp.clamp_min(1), self.hold)


def planted(env):
    c = env.command_manager.get_term("base_velocity")
    d = c.robot.data
    f = c.sensor.data.net_normal_forces_w.torch[:, c.sids, 2].abs()
    s = c.vel_command_b[:, 1]
    delta = d.body_link_pos_w.torch[:, c.feet, :2] - c.start_feet[:, :, :2]
    drift = delta.norm(dim=2).amax(1)
    motion = 15 * d.root_lin_vel_b.torch.square().sum(1) + 0.8 * d.root_ang_vel_b.torch.square().sum(1)
    cost = ((drift - 0.003).clamp_min(0) / 0.009).square().clamp_max(5) * (c.age > 25)
    return (track_load(f, s) - 11) * (1 + 1.6 * s.abs()) + 11 - cost - motion - 3 * (f.amin(1) < 1)


@configclass
class PlantedCfg(TransferCfg):
    def __post_init__(self):
        super().__post_init__()
        cmd = self.commands.base_velocity
        cmd.class_type = PlantedCommand
        cmd.ranges.lin_vel_y = (-0.6, 0.6)
        cmd.resampling_time_range = (20.0, 20.0)
        self.episode_length_s = 18.0
        self.rewards.track_lin_vel_xy_exp = RewardTermCfg(func=planted, weight=1.0)


@configclass
class PlantedRunnerCfg(TransferRunnerCfg):
    experiment_name = "argo_sim2real_v41b_planted"
    max_iterations = 160
    save_interval = 40

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 0.00009
        self.algorithm.symmetry_cfg.mirror_loss_coeff = 1.0
