"""V4.0B: retain the launch heading through settling and place the leading foot laterally."""

import torch

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from .v40a_cfg import LeadCfg, LeadRunnerCfg, SideCommand


class SettleCommand(SideCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.stop_ref = self.reference.clone()
        self.stopping = torch.zeros_like(self.tick, dtype=torch.bool)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.goal[env_ids] = 0.04 * (~self.is_standing_env[env_ids])
        self.stopping[env_ids] = False

    def _update_command(self):
        moving = self.launch_age >= 0
        super()._update_command()
        stopped = moving & (self.launch_age < 0)
        self.stopping |= stopped
        self.stop_ref = torch.where(stopped[:, None], yaw_quat(self.robot.data.root_quat_w.torch), self.stop_ref)


def turn_cost(q, ref):
    squared = 4 * (1 - (q * ref).sum(1).square()).clamp_min(0)
    return 1 - torch.exp(-squared / 0.12**2) + squared.clamp_max(1)


def heading(env):
    c = env.command_manager.get_term("base_velocity")
    q = yaw_quat(c.robot.data.root_quat_w.torch)
    return (c.age >= 31) * turn_cost(q, c.reference) + 0.65 * c.stopping * turn_cost(q, c.stop_ref)


def placement_cost(displacement, tick, age):
    # Do not reward advancing the pelvis while leaving one foot behind.
    x = displacement[:, :, 0]
    fore = (x / 0.035).square().clamp_max(4).mean(1)
    lead = displacement[:, 0, 1]
    first = (tick >= 9) & (tick < 15)
    return (age >= 31) * fore + first * 3 * ((lead - 0.036) / 0.022).square().clamp_max(3)


def placement(env):
    c = env.command_manager.get_term("base_velocity")
    feet = c.robot.data.body_link_pos_w.torch[:, c.feet]
    return placement_cost(quat_apply_inverse(c.reference[:, None, :], feet - c.start_feet), c.tick, c.age)


@configclass
class SettleCfg(LeadCfg):
    def __post_init__(self):
        super().__post_init__()
        cmd = self.commands.base_velocity
        cmd.class_type = SettleCommand
        cmd.ranges.lin_vel_y = (0.04, 0.04)
        self.episode_length_s = 9.0
        cmd.resampling_time_range = (9.0, 9.0)
        self.rewards.launch_heading = RewardTermCfg(func=heading, weight=-9.0)
        self.rewards.step_placement = RewardTermCfg(func=placement, weight=-4.0)


@configclass
class SettleRunnerCfg(LeadRunnerCfg):
    experiment_name = "argo_sim2real_v40b_settle"
    max_iterations = 160
    save_interval = 40

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 0.00004
