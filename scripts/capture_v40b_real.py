"""Compare autonomous left 498 to open-loop applied-target replay. No hardware I/O."""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from eval_v40a import (
    MUS,
    TASK,
    add_launcher_args,
    launch_simulation,
    quat_apply,
    resolve_task_config,
    sole_vertices,
    startup_channels,
)
from identify_v35 import Recorded
from report_v36a import physical

OUT = Path("outputs/v40b/physical")
N = 3200


@torch.inference_mode()
def capture(env, args):
    u = env.unwrapped
    dev = u.device
    c = u.command_manager.get_term("base_velocity")
    d = c.robot.data
    bus = u.action_manager.get_term("joint_pos")
    m = u.sim.physics_manager._solver.mjw_model
    fr = wp.to_torch(m.geom_friction)
    hull = torch.tensor(sole_vertices(), device=dev, dtype=torch.float32)
    model = torch.jit.load(
        "outputs/exported/argo_v40b_498_experimental/argo_v40b_498_left_30hz.jit.pt", map_location=dev
    ).eval()
    rows = physical("walk_v40b_498_left_001")
    assert len(rows) == 221 and all(all(r["servo_fresh"]) for r in rows)
    q = torch.tensor([r["q_applied_rad"] for r in rows], device=dev)
    rec = Recorded(bus, q)
    original = bus.process_actions
    mu = torch.tensor(MUS, device=dev).repeat_interleave(N // 5)
    zero = torch.zeros(N, 10, device=dev)
    ref = None
    env.reset(seed=4041)
    env.step(zero)
    for delay in (0, 6, 9, 12):
        obs, _ = env.reset(seed=4041)
        bus.process_actions = rec if delay else original
        static = torch.cat(
            (bus.bias, bus.mount, bus.offset_xy, bus.weight, bus.rest, bus.imu_phase, mu[:, None]), 1
        ).clone()
        if ref is None:
            ref = static
        torch.testing.assert_close(static, ref, atol=0, rtol=0)
        if delay:
            bus.delay.fill_(delay)
        bad = torch.zeros(N, dtype=torch.bool, device=dev)
        frames = []
        for k in range(100 if delay else 0, 221):
            rec.k = k
            fr[:, [0, 6, 11], 0] = mu[:, None]
            if k >= 160:
                p = d.body_link_pos_w.torch[:, c.feet]
                rot = d.body_link_quat_w.torch[:, c.feet]
                gap = (p[:, :, None, :] + quat_apply(rot[:, :, None, :], hull[None]))[..., 2].amin(-1)
                f = c.sensor.data.net_normal_forces_w.torch[:, c.sids, 2].abs()
                before = torch.cat(
                    (obs["policy"][:, :29], gap, f, bad[:, None], (p[:, 0] - p[:, 1]).norm(dim=1, keepdim=True)), 1
                )
            if delay:
                action = zero
            else:
                age = torch.full((N,), max(-1, k - 180), device=dev, dtype=torch.long)
                x = torch.cat((obs["policy"][:, :39], startup_channels(age, torch.zeros_like(age), 6)), 1)
                x[:, 6:9] = 0
                x[:, 7] = 0.04 * min(30, max(0, k - 179)) / 30
                action = model(x)
            obs, _, done, trunc, _ = env.step(action)
            bad |= done | trunc | (d.projected_gravity_b.torch[:, 2] > -0.819152)
            if k >= 160:
                frames.append(torch.cat((before, q[k].expand(N, -1) if delay else bus.pending[0]), 1))
        path = OUT / f"{'weak' if args.weak else 'nominal'}_{delay}.npz"
        np.savez(path, frames=torch.stack(frames).cpu().numpy(), static=static.cpu().numpy())
        print(path, "alive", (~bad).sum().item(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weak", action="store_true")
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.seed = 4041
    cfg.scene.num_envs = N
    cfg.episode_length_s = 10.0
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    if args.weak:
        from argo_humanoid_rl.tasks.locomotion.config.argo.v33c_load_cfg import LoadEvents

        cfg.events.hip_response = LoadEvents().hip_response
        roll = cfg.scene.robot.actuators["hip_roll"]
        roll.saturation_effort = roll.actuator_effort_limit = 2.8
    OUT.mkdir(exist_ok=True, parents=True)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            capture(env, args)
        finally:
            env.close()
