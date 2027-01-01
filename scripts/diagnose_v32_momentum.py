"""Measure centroidal yaw momentum and contact moments during the V3.2 hardware ramp.

Run from the RL root. MJWarp cvel and contact data refer to the forward pass
at the start of each solver interval. Compare H[k+1]-H[k] to dt*tau[k].
"""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from diagnose_v2_gait import add_launcher_args, launch_simulation, resolve_task_config

from argo_humanoid_rl.tasks.locomotion.mdp.gait import phase_vector

OUT = Path("outputs/v32/momentum")
N = 320
T = wp.to_torch


def cross_z(r, f):
    return r[..., 0] * f[..., 1] - r[..., 1] * f[..., 0]


class Recorder:
    def __init__(self, solver, device):
        self.m = solver.mjw_model
        self.d = solver.mjw_data
        assert list(solver.mj_model.geom_bodyid) == list(range(12))
        assert list(solver.mj_model.body_rootid[1:]) == [1] * 11
        self.mass = T(self.m.body_mass)[:, 1:]
        self.inertia = T(self.m.body_inertia)[:, 1:]
        self.ids = torch.arange(self.d.contact.geom.shape[0], device=device, dtype=torch.int32)
        self.forces = wp.zeros(len(self.ids), dtype=wp.spatial_vector, device=device)
        self.records = []
        self.checks = []

    def __call__(self):
        d = self.d
        com = T(d.subtree_com)[:, 1]
        r = T(d.xipos)[:, 1:] - com[:, None]
        rot = T(d.ximat)[:, 1:]
        cv = T(d.cvel)[:, 1:]
        omega = cv[..., :3]
        v = cv[..., 3:] + torch.linalg.cross(omega, r)
        vcm = (self.mass[..., None] * v).sum(1) / self.mass.sum(1, keepdim=True)
        principal = (rot.transpose(-1, -2) @ omega.unsqueeze(-1)).squeeze(-1)
        spin = (rot[:, :, 2, :] * self.inertia * principal).sum(-1)
        orbit = self.mass * cross_z(r, v - vcm[:, None])
        h = spin + orbit
        izz = (self.inertia * rot[:, :, 2, :].square()).sum(-1) + self.mass * r[:, :, :2].square().sum(-1)
        if len(self.records) % 60 == 0:
            mjw.subtree_vel(self.m, d)
            self.checks.append((h.sum(1) - T(d.subtree_angmom)[:, 1, 2]).abs().max())
        # Contact force on geom 2; reverse if ground is geom 2. Include every
        # external ground contact, excluding any internal robot contact.
        c = d.contact
        mjw.contact_force(self.m, d, wp.from_torch(self.ids), True, self.forces)
        mask = (self.ids < T(d.nacon)[0]) & (T(c.geom) == 0).any(1)
        world = T(c.worldid)[mask].long()
        pair = T(c.geom)[mask]
        body = pair.sum(1).long()
        force = T(self.forces)[mask] * torch.where(pair[:, 0:1] == 0, 1.0, -1.0)
        pos = T(c.pos)[mask]
        tau = cross_z(pos - com[world], force) + force[:, 5]
        # Split resultant moment into force at the ankle origin and local twisting moment.
        local = cross_z(pos - T(d.xpos)[world, body], force) + force[:, 5]
        left = body == 6
        right = body == 11
        parts = torch.stack(
            (tau, tau * left, tau * right, local * (left | right), force[:, 2] * left, force[:, 2] * right), 1
        )
        wrench = h.new_zeros(N, 6).index_add_(0, world, parts)
        axes = T(d.xmat)[:, [1, 6, 11]]
        heading = torch.atan2(axes[:, :, 1, 0], axes[:, :, 0, 0])
        forward = axes[:, 0, :2, 0]
        forward = forward / forward.norm(dim=1, keepdim=True)
        # Body-frame ankle lead and width, and the two lever-arm moment terms.
        delta = T(d.xpos)[:, 6, :2] - T(d.xpos)[:, 11, :2]
        lead = (forward * delta).sum(1)
        width = cross_z(forward, delta)
        lever = T(d.xpos)[world, body, :2] - com[world, :2]
        longitudinal = -cross_z(forward[world], lever) * (forward[world] * force[:, :2]).sum(1)
        fore = h.new_zeros(N).index_add_(0, world, longitudinal * (left | right))
        extra = torch.stack([lead, width, fore], 1)
        self.records.append(torch.cat((h, spin, izz, wrench, heading, omega[:, [0, 5, 10], 2], extra), 1))


@torch.inference_mode()
def run(env):
    u = env.unwrapped
    manager = u.sim.physics_manager
    solver = manager._solver
    assert abs(u.physics_dt - 1 / 240) < 1e-8 and u.cfg.decimation == 8
    assert [u.scene["robot"].data.body_names[i] for i in [5, 10]] == ["left_feet", "right_feet"]
    actor = torch.jit.load("outputs/exported/argo_sim2real_v32_30hz.jit.pt", map_location=u.device).eval()
    mu = torch.tensor([0.4, 0.7, 1.0, 1.4, 1.8], device=u.device).repeat_interleave(64)
    friction = T(solver.mjw_model.geom_friction)[:, :, 0]
    env.reset(seed=151)
    env.step(torch.zeros(N, 10, device=u.device))
    obs, _ = env.reset(seed=151)
    recorder = Recorder(solver, u.device)
    failed = []
    for k in range(271):
        if k == 174:
            # Expose all eight physics steps to the recorder, not just the last.
            manager.set_decimation(1)
            u._physics_handles_decimation = False
        if k == 175:
            u.recorder_manager.record_post_physics_decimation_step = recorder
        friction[:, [0, 6, 11]] = mu[:, None]
        vx = 0.2 * max(0, min(k - 179, 270 - k, 30)) / 30
        x = obs["policy"]
        x[:, 6] = vx
        x[:, 39:] = phase_vector(torch.full((N,), k - 180 if vx > 0 else -1, device=u.device), 30)
        obs, _, done, trunc, _ = env.step(actor(x))
        failed.append(done | trunc)
        if k in [181, 195, 209]:
            d = solver.mjw_data
            c = d.contact
            n = int(T(d.nacon).item())
            pairs = T(c.geom)[:n]
            mask = (pairs == 0).any(1) & ((pairs == 6) | (pairs == 11)).any(1)
            assert mask.any() and torch.allclose(T(c.friction)[:n, 0][mask], mu[T(c.worldid)[:n][mask].long()])
    assert len(recorder.records) == 96 * 8
    err = torch.stack(recorder.checks).max().item()
    print("Max H_z difference vs MJWarp subtree_vel:", err)
    assert err < 1e-5
    a = torch.stack(recorder.records).cpu().numpy()
    assert np.isfinite(a).all()
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        OUT / "replay.npz",
        mu=mu.cpu().numpy(),
        failed=torch.stack(failed).cpu().numpy(),
        h=a[:, :, :11],
        spin=a[:, :, 11:22],
        izz=a[:, :, 22:33],
        wrench=a[:, :, 33:39],
        heading=a[:, :, 39:42],
        omega=a[:, :, 42:45],
        lead=a[:, :, 45],
        width=a[:, :, 46],
        fore_moment=a[:, :, 47],
        body_names=list(u.scene["robot"].data.body_names),
        time=(np.arange(len(a)) - 40) / 240,
        check=err,
    )


def main():
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    task = "ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.2"
    cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = N
    cfg.seed = 151
    cfg.events.push_robot = None
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    with launch_simulation(cfg, args):
        env = gym.make(task, cfg=cfg)
        try:
            run(env)
        finally:
            env.close()


if __name__ == "__main__":
    main()
