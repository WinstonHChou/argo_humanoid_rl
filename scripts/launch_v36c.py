"""Continuous frozen-policy launch stress. No pose reset, no external perturbation."""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from capture_v36a import (
    MUS,
    TASK,
    add_launcher_args,
    launch_simulation,
    quat_apply,
    quat_apply_inverse,
    resolve_task_config,
    sole_vertices,
    startup_channels,
    yaw_quat,
)
from report_v36a import labels, signals

ROOT = Path("outputs/v36c")


@torch.inference_mode()
def capture(env, actor, seed, mode, path):
    u = env.unwrapped
    dev = u.device
    n = u.num_envs
    term = u.action_manager.get_term("joint_pos")
    cmd = u.command_manager.get_term("base_velocity")
    d = cmd.robot.data
    hull = torch.tensor(sole_vertices(), dtype=torch.float32, device=dev)
    mu = torch.tensor(MUS, device=dev).repeat_interleave(n // 5)
    solver = u.sim.physics_manager._solver
    fr = wp.to_torch(solver.mjw_model.geom_friction)
    obs, _ = env.reset(seed=seed)
    z = torch.zeros(n, dtype=torch.long, device=dev)
    bad = z.bool()
    inputs = []
    out = []
    kin = []
    gain = torch.arange(n, device=dev) % 8 / 7.0
    axes = term.bias.new_tensor([0, 1, 0, 0, 1] * 2)
    if mode == "whole":
        axes.fill_(1)
    if mode == "hip":
        axes[4::5] = 0
    if mode == "ankle":
        axes[1::5] = 0
    if mode == "reverse":
        gain = gain - 1
    if mode == "normal":
        gain.fill_(1)
    for k in range(217):
        fr[:, [0, 6, 11], 0] = mu[:, None]
        x = torch.cat((obs["policy"][:, :39], startup_channels(z + max(-1, k - 180), z, 6)), 1)
        x[:, 6] = 0.006 * max(0, min(k - 179, 30))
        if mode in ("switch", "partial") and 180 <= k < 186:
            x[:, 42] = torch.where((k - 180 < torch.round(gain * 6)) | (mode == "switch"), -1.0, 1.0)
        if k == 180:
            ref = yaw_quat(d.root_quat_w.torch)
            start = d.body_link_pos_w.torch[:, [5, 10]].clone()
            base = term.pending[0].clone()
        if k >= 160:
            inputs.append(x)
        if k >= 180:
            fwd = torch.zeros_like(d.root_pos_w.torch)
            fwd[:, 0] = 1
            direction = quat_apply_inverse(ref, quat_apply(d.root_quat_w.torch, fwd))
            yaw = torch.atan2(direction[:, 1], direction[:, 0])
            vel = quat_apply_inverse(ref, d.root_lin_vel_w.torch)
            kin.append(torch.cat((yaw[:, None], vel), 1))
        a = actor(x)
        if 180 <= k < 186:
            if mode == "short":
                blank = x.clone()
                blank[:, 6] = 0.0
                blank[:, 39:] = 0.0
                a = torch.where((k - 180 < torch.round((1 - gain) * 6))[:, None], actor(blank), a)
            elif mode not in ("normal", "switch", "partial"):
                neutral = (base - d.default_joint_pos.torch) / 0.25
                a = a + (neutral - a) * (1 - gain[:, None]) * axes
        obs, _, done, trunc, _ = env.step(a)
        bad |= done | trunc | (d.projected_gravity_b.torch[:, 2] >= -0.819152)
        if k in (185, 192):
            data = solver.mjw_data
            count = int(wp.to_torch(data.nacon).item())
            c = data.contact
            pair = wp.to_torch(c.geom)[:count]
            mask = (pair == 0).any(1) & ((pair == 6) | (pair == 11)).any(1)
            idx = wp.to_torch(c.worldid)[:count][mask].long()
            assert len(idx) and torch.allclose(wp.to_torch(c.friction)[:count][mask, 0], mu[idx])
        if k >= 180:
            pos = d.body_link_pos_w.torch[:, [5, 10]]
            rot = d.body_link_quat_w.torch[:, [5, 10]]
            gap = (pos[:, :, None, :] + quat_apply(rot[:, :, None, :], hull[None]))[..., 2].amin(-1)
            force = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
            adv = quat_apply_inverse(ref[:, None, :], pos - start)[:, :, 0]
            out.append(torch.cat((gap, force, adv, bad[:, None]), 1))
    a, b, c = [torch.stack(seq).cpu().numpy() for seq in (inputs, out, kin)]
    assert all(np.isfinite(v).all() for v in (a, b, c))
    np.savez_compressed(path / f"{mode}_{seed}", obs=a, labels=b, kin=c, mu=mu.cpu().numpy(), gain=gain.cpu().numpy())
    report(mode, a, b, c)


def report(mode, a, b, c):
    valid, left, pair, h = labels(b)
    yaw = np.rad2deg(c[:, :, 0])
    flag = signals(a)[1].any(0)
    r = np.rad2deg(np.arctan2(-a[32, :, 4], -a[32, :, 5]))
    ok = b[20, :, 6] == 0
    low = (b[6:20, :, 0].max(0) < 0.008) & ok
    like = low & (abs(yaw[20] - 25.71) < 8) & (abs(r + 2.19) < 3) & (abs(yaw[12] - 12.03) < 5)
    print(
        mode,
        "valid,first,pair,low,low+yaw,like,flag,fail",
        valid.sum(),
        left.sum(),
        pair.sum(),
        low.sum(),
        sum(low & (yaw[20] > 15)),
        like.sum(),
        flag.sum(),
        int(b[-1, :, 6].sum()),
        "vy186,roll192,yaw200",
        np.round(np.median([c[6, ok, 2], r[ok], yaw[20, ok]], 1), 3),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=3651)
    p.add_argument("--modes", nargs="+", default=["normal", "lateral", "whole", "hip", "ankle", "short", "reverse"])
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = 1600
    cfg.seed = args.seed
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    ROOT.mkdir(parents=True, exist_ok=True)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            actor = torch.jit.load(
                "outputs/exported/argo_sim2real_v34g_30hz.jit.pt", map_location=env.unwrapped.device
            ).eval()
            for mode in args.modes:
                capture(env, actor, args.seed, mode, ROOT)
        finally:
            env.close()
