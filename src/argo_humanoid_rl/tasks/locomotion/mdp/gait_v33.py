"""V3.3A: preserve launch heading and unload before advancing. Privileged rewards only."""

import math

import torch
import warp as wp

from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from .gait_v32 import PERIOD, WIDTH, CompactCommand


class StraightCommand(CompactCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.reference = torch.zeros(self.num_envs, 4, device=self.device)
        self.reference[:, 3] = 1.0

    def _update_command(self):
        super()._update_command()
        # Freeze the heading just before the first nonzero decision, not after a pivot.
        self.reference = torch.where(
            (self.tick <= 0)[:, None], yaw_quat(self.robot.data.root_quat_w.torch), self.reference
        )


def launch_tracking(env):
    cmd = env.command_manager.get_term("base_velocity")
    d = cmd.robot.data
    v = quat_apply_inverse(cmd.reference, d.root_lin_vel_w.torch)
    err = v[:, 0] - cmd.vel_command_b[:, 0]
    return torch.exp(-(err / 0.12).square() - 2.0 * v[:, 1].square())


def heading_error(env):
    cmd = env.command_manager.get_term("base_velocity")
    # Quaternion dot squared is invariant under sign flips.
    q = yaw_quat(cmd.robot.data.root_quat_w.torch)
    angle2 = 4 * (1 - (cmd.reference * q).sum(1).square()).clamp_min(0)
    return (cmd.tick >= 0) * (1.0 - torch.exp(-angle2 / 0.15**2) + angle2.clamp_max(1.0))


def relative_yaw_rate(mass, inertia, rot, r, cv):
    """H_z/I_zz - torso omega_z. MJWarp spatial velocities are at the root CoM."""
    omega = cv[..., :3]
    v = cv[..., 3:] + torch.linalg.cross(omega, r)
    vcm = (mass[..., None] * v).sum(1) / mass.sum(1, keepdim=True)
    principal = (rot.transpose(-1, -2) @ omega.unsqueeze(-1)).squeeze(-1)
    spin = (rot[:, :, 2, :] * inertia * principal).sum(-1)
    dv = v - vcm[:, None]
    orbit = mass * (r[:, :, 0] * dv[:, :, 1] - r[:, :, 1] * dv[:, :, 0])
    izz = (inertia * rot[:, :, 2, :].square()).sum(-1) + mass * r[:, :, :2].square().sum(-1)
    return (spin + orbit).sum(1) / izz.sum(1).clamp_min(1e-6) - omega[:, 0, 2]


def momentum_cost(env):
    # Last physics substep's forward pass, one robot per MJWarp world, body 1 = torso.
    solver = env.sim.physics_manager._solver
    m, d = solver.mjw_model, solver.mjw_data
    view = wp.to_torch
    rel = relative_yaw_rate(
        view(m.body_mass)[:, 1:],
        view(m.body_inertia)[:, 1:],
        view(d.ximat)[:, 1:],
        view(d.xipos)[:, 1:] - view(d.subtree_com)[:, 1:2],
        view(d.cvel)[:, 1:],
    )
    cmd = env.command_manager.get_term("base_velocity")
    force = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
    double = (force > 1).all(1)
    return rel.square().clamp_max(4.0) * (0.1 + 0.9 * double)


def loaded_twist(env):
    cmd = env.command_manager.get_term("base_velocity")
    force = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
    rate = cmd.robot.data.body_link_ang_vel_w.torch[:, cmd.feet, 2]
    return ((force / 19.1).clamp_max(1.0) * rate.square().clamp_max(6.0)).sum(1)


def straight_steps(env):
    cmd = env.command_manager.get_term("base_velocity")
    d = cmd.robot.data
    tick = (cmd.tick + getattr(cmd, 'phase_offset', 0)).remainder(PERIOD)
    t = tick % 15 + 1
    side = (tick >= 15).long()[:, None]
    first = cmd.tick < 15
    second = (cmd.tick >= 15) & (cmd.tick < 30)
    vx = cmd.vel_command_b[:, 0]
    active = torch.where(cmd.tick < 30, (cmd.tick >= 0).float(), (vx / 0.10).clamp(0, 1))
    s = ((t - 2) / 11.0).clamp(0, 1)
    arc = torch.sin(math.pi * s).square()
    force = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
    support = force.gather(1, 1 - side).flatten() > 5
    free = force.gather(1, side).flatten() < 1
    pos = d.body_link_pos_w.torch[:, cmd.feet]
    rot = d.body_link_quat_w.torch[:, cmd.feet]
    gap = pos[:, :, 2] + quat_apply(rot[:, :, None, :], cmd.corners[None, None])[..., 2].amin(-1)
    height = gap.gather(1, side).flatten().clamp_min(0.0)
    delta = quat_apply_inverse(cmd.reference, pos[:, 0] - pos[:, 1])
    lead = torch.where(tick < 15, delta[:, 0], -delta[:, 0])
    # First step starts level. The second starts behind the previous touchdown.
    start = torch.where(first, 0.0, torch.where(second, -0.05, -vx * 0.5))
    finish = torch.where(first, 0.05, torch.where(second, 0.08, vx * 0.5))
    target = start + (finish - start) * (0.5 - 0.5 * torch.cos(math.pi * s))
    placement = torch.exp(-((lead - target) / 0.055).square()) * support
    knees = d.joint_pos.torch[:, [2, 7]]
    bend = knees.gather(1, side).flatten()
    stance = knees.gather(1, 1 - side).flatten()
    profile = torch.sin(math.pi * t / 15.0).square()
    knee = torch.exp(-((bend - 0.4 - 0.29 * profile) / 0.19).square() - ((stance - 0.36) / 0.2).square())
    contact = torch.where(arc > 0.04, support & free, (force > 1).all(1))
    lift = torch.exp(-((height - 0.025 * arc) / 0.014).square()) * arc * support * free
    quality = (support & free).float() * arc * active * (height / 0.015).clamp_max(1.0)
    cmd.current.copy_(torch.maximum(cmd.current, quality))
    paired = quality * cmd.previous
    width = delta[:, 1]
    cost = ((width - WIDTH) / 0.055).abs().clamp_max(4.0) + 3.0 * (width < 0.075)
    # A pivot on loaded soles cannot earn a clearance or paired-step bonus.
    bonus = torch.where(cmd.tick < 30, 2.0, 1.0)
    return active * (2 * knee + 2 * placement + 2 * paired + bonus * (1.5 * contact + 5 * lift) - 1.5 * cost)
