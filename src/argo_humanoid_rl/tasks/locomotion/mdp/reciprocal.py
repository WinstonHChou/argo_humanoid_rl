"""V3.3B: matched step-through touchdowns, with sagittal reflection for PPO."""

import torch

from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from .gait import phase_vector
from .gait_v32 import PERIOD
from .gait_v33 import StraightCommand


def reflect(x):
    """Reflect canonical Argo actions or raw 41/44-channel observations about XZ."""
    y = x.clone()
    if x.shape[-1] == 10:
        y = x.roll(5, dims=-1)
        y[..., 1::5].neg_()
        y[..., 4::5].neg_()
        return y
    if x.shape[-1] not in (41, 44):
        raise ValueError("Expected 10 actions, 41 actor or 44 critic channels")
    # Axial gyro (-wx,wy,-wz); polar gravity, velocity and yaw command.
    y[..., 0].neg_()
    y[..., 2].neg_()
    y[..., 4].neg_()
    y[..., 7:9].neg_()
    for start in (9, 19, 29):
        y[..., start : start + 10] = reflect(x[..., start : start + 10])
    if x.shape[-1] == 44:
        y[..., 40].neg_()
    y[..., -2:].neg_()
    return y


def mirror_batch(env, obs, actions):
    batch = None if obs is None else torch.cat((obs, obs.apply(reflect)), dim=0)
    targets = None if actions is None else torch.cat((actions, reflect(actions)), dim=0)
    return batch, targets


class ReciprocalCommand(StraightCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.phase_offset = torch.zeros_like(self.tick)
        self.air = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.long)
        self.last_side = torch.full_like(self.tick, -1)
        self.last_lead = torch.zeros_like(self.goal)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        if self.cfg.random_start:
            self.phase_offset[env_ids] = torch.randint(2, self.tick[env_ids].shape, device=self.device) * (PERIOD // 2)
        self.air[env_ids] = 0
        self.last_side[env_ids] = -1
        self.last_lead[env_ids] = 0.0


def reciprocal_clock(env):
    cmd = env.command_manager.get_term("base_velocity")
    tick = torch.where(cmd.tick >= 0, cmd.tick + cmd.phase_offset, -1)
    return phase_vector(tick, PERIOD)


def score_pair(lead, previous, target):
    asymmetry = (lead - previous).abs() / (lead.abs() + previous.abs()).clamp_min(0.01)
    # Both feet must pass the other. Equal zero-length steps cannot earn a bonus.
    accuracy = torch.exp(-((lead - target) / 0.042).square())
    return accuracy + 1.5 * (1.0 - asymmetry) * torch.minimum(lead, previous).div(target.clamp_min(0.01)).clamp(0, 1)


def touchdown(env):
    cmd = env.command_manager.get_term("base_velocity")
    d = cmd.robot.data
    force = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
    contact = force > 1
    # Consecutive supported swing samples reject chatter and aerial landings.
    land = contact & (cmd.air >= 3)
    cmd.air = torch.where(~contact & (force.flip(1) > 5), cmd.air + 1, 0)
    pos = d.body_link_pos_w.torch[:, cmd.feet]
    dx = quat_apply_inverse(yaw_quat(d.root_quat_w.torch), pos[:, 0] - pos[:, 1])[:, 0]
    side = land[:, 1].long()
    lead = torch.where(side == 0, dx, -dx)
    vx = cmd.vel_command_b[:, 0]
    valid = land.any(1) & (cmd.tick >= 30) & (vx >= 0.15)
    pair = valid & (cmd.last_side >= 0) & (cmd.last_side != side)
    reward = score_pair(lead, cmd.last_lead, vx * 0.5) * pair
    cmd.last_side = torch.where(valid, side, cmd.last_side)
    cmd.last_lead = torch.where(valid, lead, cmd.last_lead)
    return reward
