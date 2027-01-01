"""V3 forward gait: a command-triggered 40-tick clock and privileged stepping rewards."""

import math

import torch

from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.utils.math import quat_apply

PERIOD = 40


def phase_vector(tick, period=PERIOD):
    """First positive vx frame = tick zero. At rest both channels are zero."""
    angle = (2 * math.pi / period) * tick.remainder(period).float()
    return torch.stack((angle.sin(), angle.cos()), 1) * (tick >= 0)[:, None]


class RampCommand(UniformVelocityCommand):
    """Stand, ramp up, hold, ramp down, then wait for the next sample."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.goal = torch.zeros_like(self.vel_command_b[:, 0])
        self.age = torch.zeros_like(self.goal, dtype=torch.long)
        self.ramp = torch.ones_like(self.goal)
        self.tick = torch.full_like(self.age, -1)
        self.feet = [list(self.robot.data.body_names).index(n) for n in ("left_feet", "right_feet")]
        self.sensor = env.scene.sensors["contact_forces"]
        self.sids, _ = self.sensor.find_bodies(["left_feet", "right_feet"], preserve_order=True)
        # Lower four corners of the CAD bounding box. Conservative at rounded edges.
        self.corners = self.goal.new_tensor([[x, y, -0.0312] for x in (-0.0324, 0.0996) for y in (-0.026, 0.026)])

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.goal[env_ids] = self.vel_command_b[env_ids, 0] * (~self.is_standing_env[env_ids])
        self.ramp[env_ids] = torch.randint(30, 46, self.goal[env_ids].shape, device=self.device).float()
        self.age[env_ids] = 0
        self.tick[env_ids] = -1
        self.vel_command_b[env_ids] = 0

    def _update_command(self):
        self.age += 1
        fraction = (torch.minimum(self.age - 60, 390 - self.age) / self.ramp).clamp(0, 1)
        self.vel_command_b[:, 0] = self.goal * fraction
        self.tick = torch.where(self.vel_command_b[:, 0] > 0, self.tick + 1, -1)


def clock(env):
    return phase_vector(env.command_manager.get_term("base_velocity").tick)


def forward_speed(env):
    command = env.command_manager.get_command("base_velocity")[:, 0]
    v = env.scene["robot"].data.root_lin_vel_b.torch
    # Do not suppress lateral loading oscillations with a narrow XY tracking kernel.
    return torch.exp(-((v[:, 0] - command) / 0.12).square() - 0.8 * v[:, 1].square())


def stepping(env):
    cmd = env.command_manager.get_term("base_velocity")
    data = cmd.robot.data
    # Left swing on ticks 3..17, right on 23..37. Delay compensation is learned.
    tick = (cmd.tick + 1).remainder(PERIOD)
    side = (tick >= 20).long()
    s = ((tick % 20 - 3) / 14.0).clamp(0, 1)
    arc = torch.sin(math.pi * s).square()
    active = (cmd.vel_command_b[:, 0] / 0.08).clamp(0, 1)
    swing = arc > 0.04
    force = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
    swing_f = force.gather(1, side[:, None]).squeeze(1)
    stance_f = force.sum(1) - swing_f
    loaded = stance_f > 5
    contact = torch.where(swing, (swing_f < 1) & loaded, (force > 1).all(1))
    target_share = (0.5 + 0.6 * torch.sin(math.pi * (tick % 20) / 20)).clamp_max(1.0)
    load = (1.0 - (stance_f / (force.sum(1) + 0.01) - target_share).abs()) * loaded
    z = data.body_link_pos_w.torch[:, cmd.feet, 2]
    rotation = data.body_link_quat_w.torch[:, cmd.feet]
    gap = z + quat_apply(rotation[:, :, None, :], cmd.corners[None, None])[..., 2].amin(-1)
    height = gap.gather(1, side[:, None]).squeeze(1)
    # Linear shaping gives a gradient even for shuffling; no bonus for jumping.
    lift = (height.clamp_min(0) / 0.022).clamp_max(1.0) * loaded * arc
    knee = data.joint_pos.torch[:, [2, 7]].gather(1, side[:, None]).squeeze(1)
    bend = torch.exp(-((knee - (0.4 + 0.36 * arc)) / 0.22).square()) * arc
    return active * (1.5 * contact + load + 6.0 * lift + 2.0 * bend)
