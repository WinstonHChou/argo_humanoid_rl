"""Capture 240 Hz momentum and ground wrench for the fixed-mass V3.5C replay."""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from identify_v35b import TASK, add_launcher_args, launch_simulation, resolve_task_config, run
from identify_v35c import usd, verify

T = wp.to_torch


class Capture:
    def __init__(self, u):
        s = u.sim.physics_manager._solver
        self.m = s.mjw_model
        self.d = s.mjw_data
        assert list(s.mj_model.geom_bodyid) == list(range(12))
        self.ids = torch.arange(self.d.contact.geom.shape[0], device=u.device, dtype=torch.int32)
        self.w = wp.zeros(len(self.ids), dtype=wp.spatial_vector, device=str(self.ids.device))
        self.frames = []

    def __call__(self):
        d = self.d
        mjw.subtree_vel(self.m, d)
        com = T(d.subtree_com)[:, 1]
        h = T(d.subtree_angmom)[:, 1]
        mjw.contact_force(self.m, d, wp.from_torch(self.ids), True, self.w)
        c = d.contact
        pair = T(c.geom)
        mask = (self.ids < T(d.nacon)[0]) & (pair == 0).any(1)
        world = T(c.worldid)[mask].long()
        g = pair[mask]
        ft = T(self.w)[mask] * torch.where(g[:, :1] == 0, 1.0, -1.0)
        torque = torch.linalg.cross(T(c.pos)[mask] - com[world], ft[:, :3]) + ft[:, 3:]
        wrench = com.new_zeros(len(com), 6).index_add_(0, world, torch.cat((ft[:, :3], torque), 1))
        # Use kinematic-stage body transforms and spatial velocities, not post-integration qvel.
        rot = T(d.xmat)[:, 1]
        omega = (rot.transpose(1, 2) @ T(d.cvel)[:, 1, :3, None]).squeeze(-1)
        ids = torch.arange(2, 12, device=com.device)
        parent = ids.new_tensor([1, 2, 3, 4, 5, 1, 7, 8, 9, 10])
        axes = T(d.xaxis)[:, 1:]
        dq = ((T(d.cvel)[:, ids, :3] - T(d.cvel)[:, parent, :3]) * axes).sum(2)
        rel = T(d.xmat)[:, parent].transpose(-1, -2) @ T(d.xmat)[:, ids]
        skew = rel - rel.transpose(-1, -2)
        v = torch.stack((skew[:, :, 2, 1], skew[:, :, 0, 2], skew[:, :, 1, 0]), 2)
        q = torch.atan2((v * T(self.m.jnt_axis)[:, 1:]).sum(-1), rel.diagonal(dim1=-2, dim2=-1).sum(2) - 1)
        self.frames.append(torch.cat((q, dq, rot.flatten(1), omega, h, wrench), 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = 320
    cfg.seed = 151
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    cfg.actions.joint_pos.drop_prob = 0.0
    cfg.actions.joint_pos.burst_prob = 0.0
    cfg.events.pla_mass = None
    cfg.events.add_base_mass = None
    args.log = Path("../../logs/walk_v34g_018_pla.jsonl")
    args.split = False
    args.restart = None
    args.cases = ["fixed"]
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            for args.seed in (151, 284):
                args.out = Path("outputs/v35d") / str(args.seed)
                args.out.mkdir(exist_ok=True, parents=True)
                args.capture = Capture(env.unwrapped)
                run(env, args)
                verify(env.unwrapped, usd(), [0.01] * 10)
                data = torch.stack(args.capture.frames).cpu().numpy()
                print("capture", data.shape)
                np.save(args.out / "physics.npy", data)
        finally:
            env.close()
