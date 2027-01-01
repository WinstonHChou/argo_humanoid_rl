"""V3.4E: retain successful initiation; train for load tails and softer landings."""

import torch

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from ...mdp.timed_bus import TimedAction
from .v34b_walk_cfg import lateral_error
from .v34c_cfg import LaunchCommand
from .v34d_dynamic_cfg import DynamicCfg, DynamicCommand, DynamicRunnerCfg


class MarginAction(TimedAction):
    def reset(self, env_ids=None):
        super().reset(env_ids)
        if not hasattr(self, "history"):
            return
        ids = slice(None) if env_ids is None else env_ids
        # Oversample forward-biased standing failures, never increase load bounds.
        delta = self.offset_xy[ids, 0]
        self.offset_xy[ids, 0] = torch.where(
            torch.rand_like(delta) < 0.35, 0.014 + 0.006 * torch.rand_like(delta), delta
        )


class MarginCommand(DynamicCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.origin = self.robot.data.root_pos_w.torch.clone()
        self.last_gap = self.peak.clone()

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.age[env_ids] = 0
        self.last_gap[env_ids] = 0

    def _update_command(self):
        self.goal.masked_fill_(self.cancel & (self.age == 60 + self.prep_ticks), 0.0)
        LaunchCommand._update_command(self)
        self.origin = torch.where((self.launch_age <= 0)[:, None], self.robot.data.root_pos_w.torch, self.origin)


def soft_landing(env):
    c = env.command_manager.get_term("base_velocity")
    d = c.robot.data
    pos = d.body_link_pos_w.torch[:, c.feet]
    rot = d.body_link_quat_w.torch[:, c.feet]
    gap = pos[:, :, 2] + quat_apply(rot[:, :, None, :], c.corners[None, None])[..., 2].amin(-1)
    # Penalize fast approach before contact, not just a sampled force after impact.
    rate = (c.last_gap - gap) / env.step_dt
    c.last_gap = gap
    return (c.tick >= 0) * (((rate - 0.105) / 0.12).clamp(0, 2).square() * (gap < 0.010)).sum(1)


def tracking_reserve(env):
    term = env.action_manager.get_term("joint_pos")
    c = env.command_manager.get_term("base_velocity")
    load = c.sensor.data.net_normal_forces_w.torch[:, c.sids, 2].abs() > 10
    err = (term.pending[0] - term.encoder)[:, [1, 6]].abs()
    return (load * ((err - 0.09) / 0.06).clamp(0, 2).square()).sum(1)


@configclass
class MarginCfg(DynamicCfg):
    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.class_type = MarginAction
        cmd = self.commands.base_velocity
        cmd.class_type = MarginCommand
        cmd.resampling_time_range = (11.0, 11.0)
        cmd.rel_standing_envs = 0.10
        self.rewards.lateral_error = RewardTermCfg(func=lateral_error, weight=-2.0)
        self.rewards.soft_landing = RewardTermCfg(func=soft_landing, weight=-2.5)
        self.rewards.tracking_reserve = RewardTermCfg(func=tracking_reserve, weight=-1.0)
        self.rewards.hard_contact.weight = -3.0
        self.rewards.target_accel.weight = -0.55
        self.rewards.launch_heading.weight = -4.0
        self.rewards.flat_orientation_l2.weight = -38.0
        self.rewards.initiation.weight = 0.7


@configclass
class MarginRunnerCfg(DynamicRunnerCfg):
    experiment_name = "argo_sim2real_v34e_margin"
    max_iterations = 500

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 0.000055
