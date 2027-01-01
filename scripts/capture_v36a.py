"""Frozen G rollout. Record pre-action observations separately from post-action landing labels."""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from eval_v34b_transfer import (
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


@torch.inference_mode()
def record(env, actor, seed, profile):
    u = env.unwrapped
    dev = u.device
    n = u.num_envs
    cmd = u.command_manager.get_term("base_velocity")
    d = cmd.robot.data
    hull = torch.tensor(sole_vertices(), dtype=torch.float32, device=dev)
    mu = torch.tensor(MUS, device=dev).repeat_interleave(n // len(MUS))
    solver = u.sim.physics_manager._solver
    fr = wp.to_torch(solver.mjw_model.geom_friction)
    obs, _ = env.reset(seed=seed)
    z = torch.zeros(n, dtype=torch.long, device=dev)
    bad = z.bool()
    inputs = []
    labels = []
    for k in range(217):
        fr[:, [0, 6, 11], 0] = mu[:, None]
        x = torch.cat((obs["policy"][:, :39], startup_channels(z + max(-1, k - 180), z, 6)), 1)
        x[:, 6] = 0.18 * max(0, min(k - 179, 30)) / 30
        if k >= 160:
            inputs.append(x)
        if k == 180:
            ref = yaw_quat(d.root_quat_w.torch)
            start = d.body_link_pos_w.torch[:, [5, 10]].clone()
        obs, _, done, trunc, _ = env.step(actor(x))
        bad |= done | trunc | (d.projected_gravity_b.torch[:, 2] >= -np.cos(np.deg2rad(35)))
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
            advance = quat_apply_inverse(ref[:, None, :], pos - start)[:, :, 0]
            labels.append(torch.cat((gap, force, advance, bad[:, None]), 1))
    a = torch.stack(inputs).cpu().numpy()
    b = torch.stack(labels).cpu().numpy()
    assert np.isfinite(a).all() and np.isfinite(b).all()
    np.savez_compressed(
        Path("outputs/v36a") / f"{profile}_{seed}", obs=a, labels=b, mu=mu.cpu().numpy(), seed=seed, profile=profile
    )
    print(profile, seed, "failed", bad.sum().item(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=["nominal", "combined"])
    p.add_argument("--holdout", action="store_true")
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = 1600
    cfg.seed = (3601 if args.profile == "nominal" else 3611) + (30 if args.holdout else 0)
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    if args.profile == "combined":
        from argo_humanoid_rl.tasks.locomotion.config.argo.v33c_load_cfg import LoadEvents

        cfg.events.hip_response = LoadEvents().hip_response
        roll = cfg.scene.robot.actuators["hip_roll"]
        roll.saturation_effort = roll.actuator_effort_limit = 2.8
        cfg.actions.joint_pos.burst_prob = 0.002
    Path("outputs/v36a").mkdir(parents=True, exist_ok=True)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            actor = torch.jit.load(
                "outputs/exported/argo_sim2real_v34g_30hz.jit.pt", map_location=env.unwrapped.device
            ).eval()
            for seed in [cfg.seed, cfg.seed + 1]:
                record(env, actor, seed, args.profile)
        finally:
            env.close()
