"""Privileged support mechanics for G's fixed six-decision clock."""

import mujoco_warp as mjw
import torch
import warp as wp

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse

from .v34g_cfg import ContactAction, CushionCfg, CushionRunnerCfg
from .v36e_cfg import pitch_reserve


class SupportAction(ContactAction):
    def reset(self, env_ids=None):
        super().reset(env_ids)
        if not hasattr(self, "history"):
            return
        ids = slice(None) if env_ids is None else env_ids
        y = self.offset_xy[ids, 1]
        tail = y.sign() * (0.0125 + y.abs() / 6)
        self.offset_xy[ids, 1] = torch.where(torch.rand_like(y) < 0.4, tail, y)


def support_cost(force, xy, slip, omega, tilt, err, effort, knee):
    # Relief for heel/toe rollover; cost increases for loaded corners and lateral edge dwell.
    load = ((force - 3) / 13).clamp(0, 1)
    edge = ((xy[:, :, 1].abs() - 0.018) / 0.008).clamp(0, 1)
    end = ((xy[:, :, 0] - 0.016).abs() - 0.034).div(0.016).clamp(0, 1)
    angle = ((tilt - 0.10) / 0.13).clamp(0, 2).square()
    twist = ((omega.abs() - 0.28) / 1.25).clamp(0, 2).square()
    skid = ((slip - 0.018) / 0.065).clamp(0, 2).square()
    reserve = ((err - 0.06) / 0.07).clamp(0, 2).square() + ((effort - 1.35) / 0.8).clamp(0, 2).square()
    crouch = ((knee - 0.46) / 0.23).clamp(0, 2).square()
    return (
        load
        * (
            edge.square() * (0.18 + 0.82 * end)
            + 0.55 * angle
            + 1.4 * twist
            + 0.7 * skid
            + 0.25 * reserve
            + 0.35 * crouch
        )
    ).sum(1)


def transfer_deficit(tick, side, vy):
    # During the first five decisions of left swing the body needs rightward velocity.
    phase = (tick + side) % 30
    toward = torch.where(phase < 15, -vy, vy)
    return ((tick >= 0) & (phase % 15 < 5)) * ((0.085 - toward) / 0.115).clamp(0, 2).square()


def support(env):
    c = env.command_manager.get_term("base_velocity")
    term = env.action_manager.get_term("joint_pos")
    s = env.sim.physics_manager._solver
    d = s.mjw_data
    T = wp.to_torch
    if not hasattr(term, "support_ids"):
        assert list(s.mj_model.geom_bodyid) == list(range(12))
        term.support_ids = torch.arange(d.contact.geom.shape[0], device=env.device, dtype=torch.int32)
        term.wrenches = wp.zeros(len(term.support_ids), dtype=wp.spatial_vector, device=str(term.support_ids.device))
    ids = term.support_ids
    mjw.contact_force(s.mjw_model, d, wp.from_torch(ids), True, term.wrenches)
    contact = d.contact
    pair = T(contact.geom)
    geom = pair.sum(1)
    active = (ids < T(d.nacon)[0]) & (pair == 0).any(1) & ((geom == 6) | (geom == 11))
    # Bound inactive storage indices; no CPU synchronization for variable contact counts.
    world = torch.where(active, T(contact.worldid), 0).long()
    foot = torch.where(geom == 11, 11, 6).long()
    index = 2 * world + (foot == 11).long()
    pos = T(contact.pos)
    com = T(d.subtree_com)[:, 1]
    cv = T(d.cvel)
    r = T(d.xmat)[world, foot]
    local = (r.transpose(1, 2) @ (pos - T(d.xpos)[world, foot])[:, :, None]).squeeze(-1)
    v = cv[world, foot, 3:] + torch.linalg.cross(cv[world, foot, :3], pos - com[world])
    ft = T(term.wrenches)[:, :3] * torch.where(pair[:, :1] == 0, 1.0, -1.0)
    fz = ft[:, 2:3].clamp_min(0)
    moment = torch.linalg.cross(pos - com[world], ft)[:, 2:3]
    values = torch.cat((fz, local[:, :2] * fz, v[:, :2].norm(dim=1, keepdim=True) * fz, moment), 1)
    stats = (
        com.new_zeros(len(com) * 2, 5).index_add_(0, index, torch.where(active[:, None], values, 0.0)).reshape(-1, 2, 5)
    )
    force = stats[:, :, 0]
    mean = stats[:, :, 1:4] / force.clamp_min(0.001)[:, :, None]
    tilt = T(d.xmat)[:, [6, 11], 2, :2].norm(dim=2)
    data = c.robot.data
    ankles = [3, 4, 8, 9]
    err = (term.target[:, ankles] - data.joint_pos.torch[:, ankles]).abs().reshape(-1, 2, 2).amax(2)
    effort = data.applied_torque.torch[:, ankles].abs().reshape(-1, 2, 2).amax(2)
    cost = support_cost(
        force, mean[:, :, :2], mean[:, :, 2], cv[:, [6, 11], 2], tilt, err, effort, data.joint_pos.torch[:, [2, 7]]
    )
    mjw.subtree_vel(s.mjw_model, d)
    vy = quat_apply_inverse(c.reference, T(d.subtree_linvel)[:, 1])[:, 1]
    hz = T(d.subtree_angmom)[:, 1, 2]
    torque = stats[:, :, 4].sum(1)
    # Penalize moments that amplify large H_z, not the counter-moment arresting a turn.
    spin = ((hz.abs() - 0.010) / 0.015).clamp(0, 2) * ((hz.sign() * torque) / 0.12).clamp(0, 2)
    return (c.tick >= 0) * (cost + 0.6 * transfer_deficit(c.tick, c.phase_offset, vy) + 0.65 * spin)


@configclass
class SupportCfg(CushionCfg):
    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.class_type = SupportAction
        self.rewards.mid_swing.weight = -9.0
        self.rewards.impact.weight = -5.0
        self.rewards.lateral_error.weight = -4.0
        self.rewards.support = RewardTermCfg(func=support, weight=-2.0)
        self.rewards.pitch_reserve = RewardTermCfg(func=pitch_reserve, weight=-1.5)


@configclass
class SupportRunnerCfg(CushionRunnerCfg):
    experiment_name = "argo_sim2real_v37b_support"
    max_iterations = 160
    save_interval = 40

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 0.000025
