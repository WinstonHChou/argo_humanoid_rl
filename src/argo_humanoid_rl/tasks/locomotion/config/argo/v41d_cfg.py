"""V4.1D: canonical right support only. Resist loaded foot yaw and surface motion."""

import mujoco_warp as mjw
import torch
import warp as wp

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from .v41b_cfg import PlantedCfg, PlantedCommand, PlantedRunnerCfg


def yaw_delta(current, reference):
    delta = current - reference
    return torch.atan2(delta.sin(), delta.cos())


class StationaryCommand(PlantedCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.initial_yaw = self.goal.new_zeros(env.num_envs, 2)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        g = self.goal[env_ids]
        r = torch.rand_like(g)
        mag = torch.where(r < 0.35, 0.2, torch.where(r < 0.7, 0.4, torch.empty_like(g).uniform_(0.1, 0.4)))
        self.goal[env_ids] = -mag * (g != 0)
        self.pre[env_ids] = torch.where(self.pre[env_ids] != 0, -0.3, 0.0)
        self.transfer_ramp[env_ids] = torch.randint(60, 91, g.shape, device=g.device)

    def _update_command(self):
        super()._update_command()
        r = wp.to_torch(self._env.sim.physics_manager._solver.mjw_data.xmat)[:, [6, 11]]
        yaw = torch.atan2(r[:, :, 1, 0], r[:, :, 0, 0])
        self.initial_yaw.copy_(torch.where((self.age <= 25)[:, None], yaw, self.initial_yaw))


def scrub_cost(force, slip, edge, angle, rate):
    load = (force / 5).clamp(0, 1)
    yaw = (angle / 0.1).square().clamp_max(6)
    skid = (slip / 0.012).clamp_max(3).square()
    pivot = (rate / 0.25).square().clamp_max(4)
    margin = ((edge.abs() - 0.019) / 0.007).clamp(0, 1).square()
    return (load * (0.48 * yaw + 0.18 * skid + 0.15 * pivot + 0.14 * margin)).sum(1)


def scrub(env):
    c = env.command_manager.get_term("base_velocity")
    s = env.sim.physics_manager._solver
    d = s.mjw_data
    T = wp.to_torch
    if not hasattr(c, "ids_contact"):
        assert list(s.mj_model.geom_bodyid) == list(range(12))
        c.ids_contact = torch.arange(d.contact.geom.shape[0], device=env.device, dtype=torch.int32)
        c.wrenches = wp.zeros(len(c.ids_contact), dtype=wp.spatial_vector, device=str(c.ids_contact.device))
    ids = c.ids_contact
    mjw.contact_force(s.mjw_model, d, wp.from_torch(ids), True, c.wrenches)
    pair = T(d.contact.geom)
    geom = pair.sum(1)
    active = (ids < T(d.nacon)[0]) & (pair == 0).any(1) & ((geom == 6) | (geom == 11))
    w = torch.where(active, T(d.contact.worldid), 0).long()
    foot = torch.where(geom == 11, 11, 6).long()
    pos = T(d.contact.pos)
    cv = T(d.cvel)
    rot = T(d.xmat)
    speed = cv[w, foot, 3:] + torch.linalg.cross(cv[w, foot, :3], pos - T(d.subtree_com)[w, 1])
    local_y = ((pos - T(d.xpos)[w, foot]) * rot[w, foot, :, 1]).sum(1)
    normal = (T(c.wrenches)[:, 2] * torch.where(pair[:, 0] == 0, 1.0, -1.0)).clamp_min(0)
    values = torch.stack((normal, normal * speed[:, :2].norm(dim=1), normal * local_y), 1)
    stats = (
        pos.new_zeros(len(cv) * 2, 3)
        .index_add_(0, 2 * w + (foot == 11).long(), torch.where(active[:, None], values, 0.0))
        .reshape(-1, 2, 3)
    )
    f = stats[:, :, 0]
    mean = stats[:, :, 1:] / f[:, :, None].clamp_min(0.001)
    r = rot[:, [6, 11]]
    yaw = torch.atan2(r[:, :, 1, 0], r[:, :, 0, 0])
    return (c.age > 25) * scrub_cost(f, mean[:, :, 0], mean[:, :, 1], yaw_delta(yaw, c.initial_yaw), cv[:, [6, 11], 2])


@configclass
class StationaryCfg(PlantedCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = StationaryCommand
        self.commands.base_velocity.ranges.lin_vel_y = (-0.4, 0.0)
        self.rewards.scrub = RewardTermCfg(func=scrub, weight=-1.0)


@configclass
class StationaryRunnerCfg(PlantedRunnerCfg):
    experiment_name = "argo_sim2real_v41d_stationary"
    max_iterations = 160
    save_interval = 40

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 0.00007
        self.algorithm.symmetry_cfg = None
