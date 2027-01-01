"""Forward-only gait shaping for V3.1. All extra state is training-only."""

import math

import torch

from isaaclab.utils.math import quat_apply_inverse

from .gait import PERIOD, RampCommand


class PairedCommand(RampCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.previous = torch.zeros_like(self.goal)
        self.current = torch.zeros_like(self.goal)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.previous[env_ids] = self.current[env_ids] = 0

    def _update_command(self):
        super()._update_command()
        boundary = (self.tick >= 0) & (self.tick.remainder(PERIOD // 2) == 0)
        self.previous = torch.where(boundary, self.current, self.previous)
        self.current.masked_fill_(boundary, 0.0)


def target_correction(env):
    term = env.action_manager.get_term("joint_pos")
    error = (term.pending[0] - term.processed_actions).abs().amax(1)
    return term.saturated.float() + (error / 0.1).clamp_max(3.0)


def paired_steps(env):
    cmd = env.command_manager.get_term("base_velocity")
    d = cmd.robot.data
    tick = cmd.tick.remainder(PERIOD)
    # Score the end of the current control interval, before advancing the clock.
    t = tick % 20 + 1
    side = (tick >= 20).long()[:, None]
    vx = cmd.vel_command_b[:, 0]
    active = (vx / 0.12).clamp(0, 1)
    s = ((t - 3) / 14.0).clamp(0, 1)
    arc = torch.sin(math.pi * s).square()
    force = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
    support = force.gather(1, 1 - side).flatten() > 5
    free = force.gather(1, side).flatten() < 1
    pos = d.body_link_pos_w.torch[:, cmd.feet]
    # Compare ankle centres along body forward, not world X.
    dx = quat_apply_inverse(d.root_quat_w.torch, pos[:, 0] - pos[:, 1])[:, 0]
    lead = torch.where(tick < 20, dx, -dx)
    target = -(vx / 1.5) * torch.cos(math.pi * s)
    placement = torch.exp(-((lead - target) / 0.075).square()) * support
    knees = d.joint_pos.torch[:, [2, 7]]
    bend = knees.gather(1, side).flatten()
    stance = knees.gather(1, 1 - side).flatten()
    # Broad knee trajectory starts before liftoff; do not reward bilateral crouching.
    profile = torch.sin(math.pi * t / 20.0).square()
    knee = torch.exp(-((bend - 0.4 - 0.36 * profile) / 0.19).square() - ((stance - 0.36) / 0.22).square())
    quality = (support & free).float() * arc * active
    cmd.current.copy_(torch.maximum(cmd.current, quality))
    paired = quality * cmd.previous
    return active * (2.5 * knee + 2.0 * placement + 2.0 * paired)


def yaw_cost(env):
    return env.scene["robot"].data.root_ang_vel_b.torch[:, 2].square().clamp_max(4.0)
