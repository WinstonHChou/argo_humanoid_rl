"""V3.3C: compare corresponding half-cycle swing samples, not only landings."""

import math

import torch

from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from .reciprocal import ReciprocalCommand


class TransferCommand(ReciprocalCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.history = self.goal.new_zeros((self.num_envs, 15, 5))
        self.rows = torch.arange(self.num_envs, device=self.device)
        self.strides = self.goal.new_zeros((self.num_envs, 30, 4))
        self.scale = self.goal.new_tensor([0.13, 0.13, 0.012, 0.055, 1.0])

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.history[env_ids] = 0


def swing_score(features, previous, scale, tick, loaded, vx):
    # tick is elapsed walking frames; starting-leg offset affects only side selection.
    t = tick.remainder(15) + 1
    s = ((t - 2) / 11.0).clamp(0.0, 1.0)
    arc = torch.sin(math.pi * s).square()
    h = features[:, 2]
    clear = (h / 0.025).clamp(0.0, 1.0) * arc * loaded
    # During the ramp do not compare consecutive swings at different speeds.
    mismatch = ((features - previous) / scale).square().clamp_max(4.0).mean(1)
    matched = (tick >= 60) & (vx >= 0.16)
    return torch.where(tick < 30, 12.0, 6.0) * clear - 1.4 * matched * mismatch


def swing_trajectory(env, scorer=swing_score):
    cmd = env.command_manager.get_term("base_velocity")
    d = cmd.robot.data
    side = ((cmd.tick + cmd.phase_offset) % 30 >= 15).long()
    row = cmd.rows
    pos = d.body_link_pos_w.torch[:, cmd.feet]
    rot = d.body_link_quat_w.torch[:, cmd.feet][row, side]
    height = pos[row, side, 2] + quat_apply(rot[:, None, :], cmd.corners[None])[..., 2].amin(-1)
    lead = quat_apply_inverse(yaw_quat(d.root_quat_w.torch), pos[row, side] - pos[row, 1 - side])[:, 0]
    force = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
    support = (force[row, 1 - side] > 5) & (force[row, side] < 1)
    q = d.joint_pos.torch
    features = torch.stack((q[row, side * 5], q[row, side * 5 + 2], height, lead, support.float()), 1)
    slot = cmd.tick.remainder(15)
    vx = cmd.vel_command_b[:, 0]
    score = scorer(features, cmd.history[row, slot], cmd.scale, cmd.tick, support, vx)
    cmd.history[row, slot] = features
    return score * torch.where(cmd.tick < 30, (cmd.tick >= 0).float(), (vx / 0.12).clamp(0, 1))


def stride_tracking(env):
    # Compare a complete cycle to its integrated command, not the instantaneous
    # CoM oscillation. The gate allows the entire buffer to refill after resets.
    cmd = env.command_manager.get_term("base_velocity")
    slot = cmd.tick.remainder(30)
    pos = cmd.robot.data.root_pos_w.torch
    distance = quat_apply_inverse(cmd.reference, pos - cmd.strides[cmd.rows, slot, :3])
    cmd.strides[cmd.rows, slot, :3] = pos
    cmd.strides[cmd.rows, slot, 3] = cmd.vel_command_b[:, 0]
    goal = cmd.strides[:, :, 3].mean(1)
    cost = ((distance[:, 0] - goal) / 0.065).square() + (distance[:, 1] / 0.095).square()
    return (cmd.tick >= 30) * torch.exp(-cost)


def progress(env):
    cmd = env.command_manager.get_term("base_velocity")
    speed = quat_apply_inverse(cmd.reference, cmd.robot.data.root_lin_vel_w.torch)[:, 0]
    # Linear up to command + small allowance; retain existing Gaussian tracking.
    vx = cmd.vel_command_b[:, 0]
    return torch.minimum(speed, vx + 0.06).clamp_min(-0.2) * (vx > 0.12)
