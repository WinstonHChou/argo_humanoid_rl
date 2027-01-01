"""V3.4D-A3: learn lateral momentum and actual first landing together."""

import torch
import warp as wp

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from .v34c_cfg import LaunchCfg, LaunchCommand, LaunchRunnerCfg


class DynamicCommand(LaunchCommand):
    prep_ticks = 6

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.cancel = torch.zeros_like(self.goal, dtype=torch.bool)
        self.peak = torch.zeros_like(self.prev_clear)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.age[env_ids] = 30
        self.cancel[env_ids] = torch.rand_like(self.goal[env_ids]) < 0.10
        self.peak[env_ids] = 0

    def _update_command(self):
        self.goal.masked_fill_(self.cancel & (self.age == 60 + self.prep_ticks), 0.0)
        self.age += 240 * (self.age == 119)
        super()._update_command()


def first_pair(c, force, gap, advance):
    first = c.phase_offset == 0
    j = (c.tick >= 15).long()
    which = first.long() ^ j
    eligible = torch.stack((which == 1, which == 0), 1) & ((c.tick >= 0) & (c.tick < 30))[:, None]
    prior = torch.where(first, c.landed[:, 0], c.landed[:, 1])
    support = (force.flip(1) > 5) & (force < 1) & eligible
    clear = gap.clamp(0, 0.024) * support
    sustained = torch.minimum(clear, c.prev_clear)
    c.prev_clear = clear
    inc = (sustained - c.peak).clamp_min(0)
    c.peak = torch.maximum(c.peak, sustained)
    c.raised |= sustained >= 0.015
    contact = force > 1.0
    landed = c.raised & contact & eligible & ~c.landed & (advance > 0.025)
    c.raised &= ~contact
    c.landed |= landed
    # Give a gradient for low early lifts; later recovery cannot pay for skipping the first.
    quality = (sustained / 0.020).clamp_max(1.0)
    forward = (advance / 0.04).clamp(0, 1)
    lift = quality * (9.0 + 5.0 * forward) + inc / 0.020 * 52.0 + landed * 75.0
    return lift.sum(1) * torch.where(j == 0, 1.0, 0.60 * prior.float())


def dynamic_launch(env):
    c = env.command_manager.get_term("base_velocity")
    d = c.robot.data
    pos = d.body_link_pos_w.torch[:, c.feet]
    rot = d.body_link_quat_w.torch[:, c.feet]
    gap = pos[:, :, 2] + quat_apply(rot[:, :, None, :], c.corners[None, None])[..., 2].amin(-1)
    move = quat_apply_inverse(c.reference[:, None, :], pos - c.start_feet)
    force = c.sensor.data.net_normal_forces_w.torch[:, c.sids, 2].abs()
    sol = env.sim.physics_manager._solver
    data = sol.mjw_data
    mass = wp.to_torch(sol.mjw_model.body_mass)[:, 1:]
    cv = wp.to_torch(data.cvel)[:, 1:]
    r = wp.to_torch(data.xipos)[:, 1:] - wp.to_torch(data.subtree_com)[:, 1:2]
    v = ((cv[:, :, 3:] + torch.linalg.cross(cv[:, :, :3], r)) * mass[:, :, None]).sum(1) / mass.sum(1, keepdim=True)
    toward = quat_apply_inverse(c.reference, v)[:, 1] * torch.where(c.phase_offset == 0, -1.0, 1.0)
    prep = (c.launch_age >= 0) & (c.launch_age < c.prep_ticks)
    momentum = (
        (toward / 0.105).clamp(-1.0, 1.0) * 8.0
        - (move[:, :, :2].norm(dim=2).amax(1) / 0.004).square().clamp_max(5.0) * 2.0
        - (gap.amax(1) > 0.002) * 6.0
    )
    width = quat_apply_inverse(c.reference, pos[:, 0] - pos[:, 1])[:, 1]
    wide = (((width - 0.147).abs() - 0.007).clamp_min(0) / 0.018).square().clamp_max(4.0)
    return first_pair(c, force, gap, move[:, :, 0]) + prep * momentum - wide * torch.where(c.tick < 0, 2.0, 0.45)


@configclass
class DynamicCfg(LaunchCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = DynamicCommand
        self.commands.base_velocity.resampling_time_range = (5.0, 5.0)
        self.rewards.initiation = RewardTermCfg(func=dynamic_launch, weight=1.0)
        self.rewards.transfer = None
        self.rewards.correction.weight = -4.0


@configclass
class DynamicRunnerCfg(LaunchRunnerCfg):
    experiment_name = "argo_sim2real_v34d_dynamic"
    max_iterations = 600

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 0.00014
