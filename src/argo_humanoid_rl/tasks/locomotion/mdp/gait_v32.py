"""V3.2: 30 control ticks per stride, heading-relative foot placement."""

import math

import torch

from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from .gait import RampCommand, phase_vector
from .gait_v31 import PairedCommand

PERIOD = 30
# Twice the lateral hip pitch offset plus the hip roll offset in robot.usda.
WIDTH = 2 * (0.05633 + 0.02007)


class CompactCommand(PairedCommand):
    def _update_command(self):
        RampCommand._update_command(self)
        boundary = (self.tick >= 0) & (self.tick.remainder(PERIOD // 2) == 0)
        self.previous = torch.where(boundary, self.current, self.previous)
        self.current.masked_fill_(boundary, 0.0)


def compact_clock(env):
    return phase_vector(env.command_manager.get_term("base_velocity").tick, PERIOD)


def compact_steps(env, width_weight=1.0):
    cmd = env.command_manager.get_term("base_velocity")
    d = cmd.robot.data
    tick = cmd.tick.remainder(PERIOD)
    t = tick % 15 + 1
    side = (tick >= 15).long()[:, None]
    vx = cmd.vel_command_b[:, 0]
    active = (vx / 0.12).clamp(0, 1)
    s = ((t - 2) / 11.0).clamp(0, 1)
    arc = torch.sin(math.pi * s).square()
    force = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
    support = force.gather(1, 1 - side).flatten() > 5
    free = force.gather(1, side).flatten() < 1
    pos = d.body_link_pos_w.torch[:, cmd.feet]
    rot = d.body_link_quat_w.torch[:, cmd.feet]
    gap = pos[:, :, 2] + quat_apply(rot[:, :, None, :], cmd.corners[None, None])[..., 2].amin(-1)
    height = gap.gather(1, side).flatten().clamp_min(0.0)
    delta = quat_apply_inverse(yaw_quat(d.root_quat_w.torch), pos[:, 0] - pos[:, 1])
    lead = torch.where(tick < 15, delta[:, 0], -delta[:, 0])
    target = -vx * 0.5 * torch.cos(math.pi * s)
    placement = torch.exp(-((lead - target) / 0.065).square()) * support
    knees = d.joint_pos.torch[:, [2, 7]]
    bend = knees.gather(1, side).flatten()
    stance = knees.gather(1, 1 - side).flatten()
    profile = torch.sin(math.pi * t / 15.0).square()
    knee = torch.exp(-((bend - 0.4 - 0.25 * profile) / 0.17).square() - ((stance - 0.36) / 0.20).square())
    contact = torch.where(arc > 0.04, support & free, (force > 1).all(1))
    lift = torch.exp(-((height - 0.022 * arc) / 0.012).square()) * arc * support * free
    quality = (support & free).float() * arc * active
    cmd.current.copy_(torch.maximum(cmd.current, quality))
    paired = quality * cmd.previous
    # Smooth even when the old policy starts far outside nominal stance.
    width = delta[:, 1]
    cost = ((width - WIDTH) / 0.055).abs().clamp_max(4.0) + 3.0 * (width < 0.075)
    return active * (2.0 * knee + 2.0 * placement + 2.0 * paired + 1.5 * contact + 5.0 * lift - width_weight * cost)


def sway(env):
    d = env.scene["robot"].data
    return (
        4.0 * d.root_lin_vel_b.torch[:, 1].square()
        + 0.15 * d.root_ang_vel_b.torch[:, 0].square()
        + 6.0 * d.joint_pos.torch[:, [1, 6]].square().sum(1)
    )
