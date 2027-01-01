"""V4.0A: signed lateral step-together, with V3.7B hardware physics and no forward objectives."""

import torch

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from .v34e_compact_cfg import CompactLaunch
from .v37b_cfg import SupportCfg, SupportRunnerCfg


def schedule(age, goal, cycles):
    # Zero after an integral number of pairs, never in the middle of a trailing swing.
    wall = age - 31
    duration = 6 + 30 * cycles
    fraction = torch.minimum(wall + 1, duration - wall).clamp(0, 30) / 30
    vy = goal * fraction
    launch = torch.where(vy != 0, wall, -1)
    return vy, launch, (launch - 6).clamp_min(-1)


class SideCommand(CompactLaunch):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.cycles = torch.zeros_like(self.tick)
        self.liftoff = self.start_feet.clone()
        self.path = self.goal.clone()
        self.last_clear = self.goal.clone()
        self.airborne = torch.zeros_like(self.tick, dtype=torch.bool)
        self.scored = self.airborne.clone()

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        draw = self.goal[env_ids]
        side = torch.rand_like(draw) < 0.5
        speed = torch.empty_like(draw).uniform_(0.04, 0.075)
        if self.cfg.ranges.lin_vel_y[0] >= 0:
            side.zero_()
        self.goal[env_ids] = torch.where(side, -speed, speed) * (~self.is_standing_env[env_ids])
        self.phase_offset[env_ids] = 15 * side.long()
        self.age[env_ids] = 0
        self.cycles[env_ids] = torch.randint(2, 5, draw.shape, device=self.device)
        self.path[env_ids] = 0
        for buf in (self.last_clear, self.airborne, self.scored):
            buf[env_ids] = 0

    def _update_command(self):
        self.age += 1
        vy, self.launch_age, self.tick = schedule(self.age, self.goal, self.cycles)
        self.vel_command_b[:, 1] = vy
        self.path += vy / 30
        d = self.robot.data
        feet = d.body_link_pos_w.torch[:, self.feet]
        hold = self.age <= 31
        self.reference = torch.where(hold[:, None], yaw_quat(d.root_quat_w.torch), self.reference)
        self.start_feet = torch.where(hold[:, None, None], feet, self.start_feet)
        boundary = (self.tick < 0) | (self.tick % 15 == 0)
        self.liftoff = torch.where(boundary[:, None, None], feet, self.liftoff)
        for buf in (self.last_clear, self.airborne, self.scored):
            buf.masked_fill_(boundary, 0)


def side_score(c, force, gap, pos, move, progress):
    t = c.tick % 15
    active = c.tick >= 0
    swing = ((c.tick + c.phase_offset) % 30 >= 15).long()
    i = c.rows
    h = gap[i, swing]
    f = force[i, swing]
    support = force[i, 1 - swing]
    clear = h.clamp(0, 0.022) * (f < 1) * (support > 5)
    sustained = torch.minimum(c.last_clear, clear)
    c.last_clear = clear
    c.airborne |= sustained >= 0.012
    land = active & c.airborne & (f > 1) & ~c.scored
    c.airborne &= f <= 1
    c.scored |= land
    direction = c.goal.sign()
    travel = move[i, swing, 1] * direction
    width = pos[:, 1]
    trailing = c.tick % 30 >= 15
    # First and last cycles include ramps; request less foot travel there.
    cycle = c.tick // 30
    stride = c.goal.abs() * torch.where(cycle == 0, 0.70, torch.where(cycle == c.cycles - 1, 0.52, 1.0))
    width_target = 0.153 + stride * (~trailing)
    placement = (
        ((travel - stride) / 0.033).square() + ((width - width_target) / 0.039).square() + (pos[:, 0] / 0.038).square()
    )
    lift = clear / 0.022
    mid = (t >= 4) & (t <= 10)
    score = mid * (9 * lift + 3 * (support > 8) * (f < 1)) + land * (16 + 62 * torch.exp(-placement))
    score += mid * lift * 5 * (travel / 0.04).clamp(-1, 1)
    score += (t >= 10) * (5 * torch.exp(-placement) - 3 * ((travel - stride) / 0.045).square().clamp_max(3))
    score -= 6 * (pos[:, 0] / 0.06).square().clamp_max(3)
    score -= 6 * ((width - width.clamp(0.12, 0.235)) / 0.026).square().clamp_max(3)
    error = (progress[:, 1] - c.path) / 0.075
    track = (
        5 * torch.exp(-error.square())
        - 2 * error.square().clamp_max(5)
        - 4 * (progress[:, 0] / 0.07).square().clamp_max(4)
    )
    prep = (c.launch_age >= 0) & ~active
    other = (c.phase_offset == 0).long()
    share = force[i, other] / force.sum(1).clamp_min(1)
    prepare = 4 * torch.exp(-((share - (0.5 + 0.32 * (c.launch_age + 1) / 6)) / 0.23).square())
    settle = (c.launch_age < 0) * (3 * (force.amin(1) > 3) - 4 * ((width - 0.153) / 0.035).square().clamp_max(3))
    return active * score + track + prep * prepare + settle


def lateral(env):
    c = env.command_manager.get_term("base_velocity")
    d = c.robot.data
    force = c.sensor.data.net_normal_forces_w.torch[:, c.sids, 2].abs()
    p = d.body_link_pos_w.torch[:, c.feet]
    q = d.body_link_quat_w.torch[:, c.feet]
    gap = p[:, :, 2] + quat_apply(q[:, :, None, :], c.corners[None, None])[..., 2].amin(-1)
    rel = quat_apply_inverse(c.reference, p[:, 0] - p[:, 1])
    move = quat_apply_inverse(c.reference[:, None, :], p - c.liftoff)
    progress = quat_apply_inverse(c.reference, (p - c.start_feet).mean(1))
    return side_score(c, force, gap, rel, move, progress)


def tracking(env):
    c = env.command_manager.get_term("base_velocity")
    d = c.robot.data
    v = quat_apply_inverse(c.reference, d.root_lin_vel_w.torch)
    return torch.exp(-(v[:, 0] / 0.115).square() - ((v[:, 1] - c.vel_command_b[:, 1]) / 0.225).square())


@configclass
class SideCfg(SupportCfg):
    def __post_init__(self):
        super().__post_init__()
        cmd = self.commands.base_velocity
        cmd.class_type = SideCommand
        cmd.ranges.lin_vel_x = (0.0, 0.0)
        cmd.ranges.lin_vel_y = (-0.075, 0.075)
        cmd.resampling_time_range = (7.0, 7.0)
        cmd.rel_standing_envs = 0.13
        self.episode_length_s = 7.0
        for name in (
            "paired_steps",
            "sway",
            "touchdown",
            "initiation",
            "reserve",
            "lateral_error",
            "clearance_reserve",
            "mid_swing",
        ):
            setattr(self.rewards, name, None)
        self.rewards.track_lin_vel_xy_exp = RewardTermCfg(func=tracking, weight=5.0)
        self.rewards.side_steps = RewardTermCfg(func=lateral, weight=1.0)
        self.rewards.launch_heading.weight = -6.0
        self.rewards.support.weight = -1.0


@configclass
class SideRunnerCfg(SupportRunnerCfg):
    experiment_name = "argo_sim2real_v40a_side"
    max_iterations = 240
    save_interval = 60

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 0.00012


def arc_reserve(env):
    c = env.command_manager.get_term("base_velocity")
    d = c.robot.data
    side = ((c.tick + c.phase_offset) % 30 >= 15).long()
    pos = d.body_link_pos_w.torch[:, c.feet][c.rows, side]
    rot = d.body_link_quat_w.torch[:, c.feet][c.rows, side]
    gap = pos[:, 2] + quat_apply(rot[:, None, :], c.corners[None])[..., 2].amin(-1)
    f = c.sensor.data.net_normal_forces_w.torch[:, c.sids, 2].abs()
    support = (f[c.rows, 1 - side] > 5) & (f[c.rows, side] < 1)
    t = c.tick % 15
    active = (c.tick >= 0) & (t >= 4) & (t <= 7)
    deficit = ((0.021 - gap.clamp_min(0) * support) / 0.014).clamp(0, 1.5)
    return active * deficit.square() * torch.where(c.tick < 30, 1.5, 1.0)


@configclass
class LeadCfg(SideCfg):
    """Train one leading direction; the other uses explicit observation/action reflection."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_y = (0.04, 0.075)
        self.rewards.arc_reserve = RewardTermCfg(func=arc_reserve, weight=-12.0)
        self.rewards.launch_heading.weight = -12.0
        self.rewards.loaded_twist.weight = -1.5
        self.rewards.yaw_cost.weight = -1.4


@configclass
class LeadRunnerCfg(SideRunnerCfg):
    experiment_name = "argo_sim2real_v40a_lead"
    max_iterations = 160
    save_interval = 40

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 0.000055
