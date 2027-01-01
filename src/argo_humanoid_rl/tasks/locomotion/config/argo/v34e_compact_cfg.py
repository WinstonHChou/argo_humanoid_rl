"""V3.4E-Compact: keep the D launch distribution, favor physical reserve."""

import torch

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from .v34b_walk_cfg import lateral_error
from .v34d_dynamic_cfg import DynamicCfg, DynamicCommand, DynamicRunnerCfg
from .v34e_cfg import soft_landing, tracking_reserve


class CompactLaunch(DynamicCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.origin = self.robot.data.root_pos_w.torch.clone()
        self.last_gap = self.peak.clone()

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.last_gap[env_ids] = 0

    def _update_command(self):
        super()._update_command()
        self.origin = torch.where((self.launch_age <= 0)[:, None], self.robot.data.root_pos_w.torch, self.origin)


def reserve(env):
    c = env.command_manager.get_term("base_velocity")
    d = c.robot.data
    tilt = d.projected_gravity_b.torch[:, :2].norm(dim=1)
    speed = d.root_lin_vel_b.torch[:, 0]
    # Reduce tail risk without penalizing necessary modest walking lean.
    return ((tilt - 0.105).clamp_min(0) / 0.07).square().clamp_max(6.0) + (
        (speed - 0.21).clamp_min(0) / 0.10
    ).square().clamp_max(3.0)


@configclass
class CompactLaunchCfg(DynamicCfg):
    def __post_init__(self):
        super().__post_init__()
        cmd = self.commands.base_velocity
        cmd.class_type = CompactLaunch
        cmd.ranges.lin_vel_x = (0.16, 0.20)
        cmd.rel_standing_envs = 0.09
        self.rewards.reserve = RewardTermCfg(func=reserve, weight=-2.0)
        self.rewards.lateral_error = RewardTermCfg(func=lateral_error, weight=-2.0)
        self.rewards.soft_landing = RewardTermCfg(func=soft_landing, weight=-1.8)
        self.rewards.tracking_reserve = RewardTermCfg(func=tracking_reserve, weight=-0.65)
        self.rewards.hard_contact.weight = -2.0
        self.rewards.target_accel.weight = -0.55
        self.rewards.launch_heading.weight = -3.5
        self.rewards.mechanical_power.weight = -0.09


@configclass
class CompactLaunchRunnerCfg(DynamicRunnerCfg):
    experiment_name = "argo_sim2real_v34e_compact"
    max_iterations = 400
    save_interval = 80

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 0.000055
