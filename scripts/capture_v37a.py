"""Frozen G second-cycle screen and substep contact reconstruction. No state implants."""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from eval_v33_launch import add_launcher_args, launch_simulation, quat_apply, resolve_task_config, sole_vertices
from eval_v34b import TASK

from argo_humanoid_rl.tasks.locomotion.config.argo.v34c_cfg import startup_channels
from argo_humanoid_rl.tasks.locomotion.mdp.timed_bus import cord_force

T = wp.to_torch
ROOT = Path("outputs/v37a")


class Contact:
    def __init__(self, u, term):
        s = u.sim.physics_manager._solver
        self.m, self.d = s.mjw_model, s.mjw_data
        assert list(s.mj_model.geom_bodyid) == list(range(12))
        self.ids = torch.arange(self.d.contact.geom.shape[0], device=u.device, dtype=torch.int32)
        self.w = wp.zeros(len(self.ids), dtype=wp.spatial_vector, device=str(self.ids.device))
        self.frames = []
        self.term = term

    def __call__(self):
        d = self.d
        mjw.subtree_vel(self.m, d)
        com = T(d.subtree_com)[:, 1]
        h = T(d.subtree_angmom)[:, 1]
        vel = T(d.subtree_linvel)[:, 1]
        mjw.contact_force(self.m, d, wp.from_torch(self.ids), True, self.w)
        c = d.contact
        pair = T(c.geom)
        geom = pair.sum(1)
        mask = (self.ids < T(d.nacon)[0]) & (pair == 0).any(1) & ((geom == 6) | (geom == 11))
        world = T(c.worldid)[mask].long()
        foot = geom[mask].long()
        idx = 2 * world + (foot == 11).long()
        ft = T(self.w)[mask] * torch.where(pair[mask, :1] == 0, 1.0, -1.0)
        pos = T(c.pos)[mask]
        arm = pos - com[world]
        r = T(d.xmat)[world, foot]
        tau = torch.linalg.cross(arm, ft[:, :3]) + ft[:, 3:]
        cv = T(d.cvel)[world, foot]
        speed = cv[:, 3:] + torch.linalg.cross(cv[:, :3], arm)
        loc = (r.transpose(1, 2) @ (pos - T(d.xpos)[world, foot])[:, :, None]).squeeze(2)
        fz = ft[:, 2:3].clamp_min(0)
        stats = torch.cat(
            (
                ft[:, :3],
                tau,
                loc[:, :2] * fz,
                speed[:, :2].norm(dim=1, keepdim=True) * fz,
                ft[:, 5:6],
                (fz > 0.05).float(),
            ),
            1,
        )
        footdata = com.new_zeros(2 * len(com), 11).index_add_(0, idx, stats).reshape(len(com), 2, 11)
        footdata[:, :, 6:9] /= footdata[:, :, 2:3].clamp_min(0.001)
        rot = T(d.xmat)[:, [1, 6, 11]]
        yaw = torch.atan2(rot[:, :, 1, 0], rot[:, :, 0, 0])
        data = self.term._asset.data
        ankle = [3, 4, 8, 9]
        effort = data.applied_torque.torch[:, ankle]
        err = self.term.target[:, ankle] - data.joint_pos.torch[:, ankle]
        self.frames.append(torch.cat((com, vel, h, yaw, footdata.flatten(1), effort, err), 1))


@torch.inference_mode()
def run(env, model, seed, case, detail, *, root=ROOT):
    u = env.unwrapped
    dev = u.device
    cmd = u.command_manager.get_term("base_velocity")
    term = u.action_manager.get_term("joint_pos")
    d = cmd.robot.data
    m = u.sim.physics_manager._solver.mjw_model
    obs, _ = env.reset(seed=seed)
    z = torch.zeros(u.num_envs, device=dev, dtype=torch.long)
    failed = z.bool()
    hull = torch.tensor(sole_vertices(), device=dev, dtype=torch.float32)
    rows = []
    loads = []
    original = term.weight.clone()
    draw = torch.cat(
        (term.bias, term.mount, term.delay, term.offset_xy, term.rest, original, term.imu_phase), 1
    ).clone()
    if case == "center":
        term.offset_xy[:, 1] = 0
    if case == "tail":
        # Stratify the original unmeasured Y offset into its most negative sixth.
        term.offset_xy[:, 1] = (term.offset_xy[:, 1] + 0.015) / 6 - 0.015
    if case == "aft":
        attach = d.root_pos_w.torch + quat_apply(d.root_quat_w.torch, term.attachment)
        term.anchor = 2 * attach[:, :2] - term.anchor
    if case == "off":
        term.weight.zero_()
    if case == "rear":
        term.anchor = 2 * d.root_pos_w.torch[:, :2] - term.anchor
    capture = Contact(u, term) if detail else None
    for k in range(259):
        if k == 210 and detail:
            u.recorder_manager.record_post_physics_decimation_step = capture
        if k == 248 and detail:
            u.recorder_manager.record_post_physics_decimation_step = lambda: None
        age = z + max(-1, k - 180)
        x = torch.cat((obs["policy"][:, :39], startup_channels(age, z, 6)), 1)
        x[:, 6] = 0.18 * max(0, min(k - 179, 270 - k, 30)) / 30
        if k == 160:
            static = torch.cat(
                (
                    term.bias,
                    term.mount,
                    term.delay,
                    term.offset_xy,
                    term.rest,
                    original,
                    term.imu_phase,
                    T(m.geom_friction)[:, [6, 11], :2].flatten(1),
                    T(m.body_mass)[:, 1:].sum(1, keepdim=True),
                ),
                1,
            ).clone()
        if k >= 160:
            p = d.body_link_pos_w.torch[:, [5, 10]]
            rot = d.body_link_quat_w.torch[:, [5, 10]]
            h = (p[:, :, None, :] + quat_apply(rot[:, :, None, :], hull[None]))[..., 2].amin(-1)
            forces = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
            v = d.root_quat_w.torch
            axis = torch.zeros_like(v[:, :3])
            axis[:, 0] = 1
            ax = quat_apply(v, axis)
            yaw = torch.atan2(ax[:, 1], ax[:, 0])
            state = torch.cat((x, yaw[:, None], h, forces, failed[:, None]), 1)
            attach = d.root_pos_w.torch + quat_apply(v, term.attachment)
            pull = cord_force(term.anchor - attach[:, :2], term.rest, term.weight) * (term.weight > 0)
            loads.append(pull)
        obs, _, done, trunc, _ = env.step(model(x))
        failed |= done | trunc | (d.projected_gravity_b.torch[:, 2] > -0.81915)
        if k >= 160:
            rows.append(torch.cat((state, term.pending[0]), 1))
    a = torch.stack(rows).cpu().numpy()
    s = static.cpu().numpy()
    yaw = np.rad2deg(np.unwrap(a[:, :, 43], axis=0))
    delta = yaw[85] - yaw[64]
    ok = a[85, :, 48] == 0
    out = root / f"{u.num_envs}_{seed}_{case}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "screen", frames=a, static=s, draw=draw.cpu().numpy(), pull=torch.stack(loads).cpu().numpy())
    print(
        out,
        "valid",
        ok.sum(),
        "negative >20",
        sum(ok & (delta < -20)),
        "min",
        delta[ok].min(),
        "419",
        delta[419],
        s[419],
        flush=True,
    )
    if detail:
        b = torch.stack(capture.frames).cpu().numpy()
        assert b.shape == (304, u.num_envs, 42) and np.isfinite(b).all()
        np.save(out / "physics.npy", b)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[151])
    p.add_argument("--worlds", type=int, default=1024)
    p.add_argument(
        "--cases", nargs="+", default=["base"], choices=["base", "repeat", "off", "rear", "aft", "center", "tail"]
    )
    p.add_argument("--detail", action="store_true")
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.seed = args.seeds[0]
    cfg.scene.num_envs = args.worlds
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            model = torch.jit.load(
                "outputs/exported/argo_sim2real_v34g_30hz.jit.pt", map_location=env.unwrapped.device
            ).eval()
            for seed in args.seeds:
                for case in args.cases:
                    run(env, model, seed, case, args.detail)
        finally:
            env.close()
