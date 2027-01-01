"""Evaluate side policies in timed-bus physics, outside their training command and reward code."""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from eval_v36b import MUS, quat_apply, quat_apply_inverse, sole_vertices, yaw_quat
from eval_v36d import (
    TASK,
    ExportableArgoActor,
    add_launcher_args,
    launch_simulation,
    resolve_task_config,
    startup_channels,
)

from argo_humanoid_rl.tasks.locomotion.config.argo.v34c_cfg import mirror

SPEEDS = (0.0, 0.04, -0.04, 0.06, -0.06, 0.075, -0.075)
N = 160


@torch.inference_mode()
def run(env, args):
    u = env.unwrapped
    dev = u.device
    c = u.command_manager.get_term("base_velocity")
    d = c.robot.data
    bus = u.action_manager.get_term("joint_pos")
    m = u.sim.physics_manager._solver.mjw_model
    fr = wp.to_torch(m.geom_friction)
    speeds = (0.0, 0.04, -0.04) if args.v40b else SPEEDS
    n = 320 if args.v40b else N
    mu = torch.tensor(MUS, device=dev).repeat_interleave(n // 5).repeat(len(speeds))
    hull = torch.tensor(sole_vertices(), device=dev, dtype=torch.float32)
    target = torch.tensor(speeds, device=dev).repeat_interleave(n)
    offset = (target < 0).long() * 15
    axis = torch.zeros_like(d.root_pos_w.torch)
    axis[:, 0] = 1
    out = Path("outputs/v40a") / ("reflect" if args.reflect else "eval") / args.run.name / str(args.seed)
    if args.v40b:
        out = Path("outputs/v40b") / args.run.name / args.v40b / str(args.seed)
    out.mkdir(exist_ok=True, parents=True)
    env.reset(seed=args.seed)
    env.step(torch.zeros(len(mu), 10, device=dev))
    reference = None
    for k in args.models:
        path = args.run / f"model_{k}.pt"
        if args.v40b and k == 339:
            path = Path("logs/rsl_rl/argo_sim2real_v40a_lead/2026-12-16_23-41-52_reflected/model_339.pt")
        actor = (
            ExportableArgoActor(torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"])
            .to(dev)
            .eval()
        )
        obs, _ = env.reset(seed=args.seed)
        static = torch.cat(
            (
                bus.bias,
                bus.mount,
                bus.delay,
                bus.rest,
                bus.weight,
                bus.offset_xy,
                bus.imu_phase,
                wp.to_torch(m.body_mass)[:, 1:],
                mu[:, None],
            ),
            1,
        ).clone()
        if reference is None:
            reference = static
        torch.testing.assert_close(reference, static, rtol=0, atol=0)
        failed = torch.zeros_like(target, dtype=torch.bool)
        frames = []
        samples = []

        def capture(samples=samples):
            load = c.sensor.data.net_normal_forces_w.torch[:, c.sids, 2].abs().amax(1)
            power = (d.applied_torque.torch * d.joint_vel.torch).abs().sum(1)
            samples.append(torch.stack((load, power), 1))

        age = torch.full_like(offset, -1)
        for i in range(420):
            fr[:, [0, 6, 11], 0] = mu[:, None]
            if i == 180:
                if args.v40b:
                    u.recorder_manager.record_post_physics_decimation_step = capture
                ref = yaw_quat(d.root_quat_w.torch).clone()
                origin = d.body_link_pos_w.torch[:, c.feet].clone()
            vy = target * (max(0, min(i - 179, 306 - i, 30)) / 30)
            age = torch.where(vy != 0, age + 1, -1)
            x = torch.cat((obs["policy"][:, :39], startup_channels(age, offset, 6)), 1)
            x[:, 6:9] = 0
            x[:, 7] = vy
            if args.reflect:
                # Fix direction for the whole trial, including hold and stop. Real bus stays unmirrored.
                right = (target < 0)[:, None]
                action = actor(torch.where(right, mirror(x), x))
                action = torch.where(right, mirror(action), action)
            else:
                action = actor(x)
            obs, _, done, trunc, _ = env.step(action)
            tilt = torch.rad2deg(torch.acos((-d.projected_gravity_b.torch[:, 2]).clamp(-1, 1)))
            failed |= done | trunc | (tilt >= 35) | ~torch.isfinite(tilt)
            if i < 180:
                continue
            pos = d.body_link_pos_w.torch[:, c.feet]
            rot = d.body_link_quat_w.torch[:, c.feet]
            gap = (pos[:, :, None, :] + quat_apply(rot[:, :, None, :], hull[None]))[..., 2].amin(-1)
            force = c.sensor.data.net_normal_forces_w.torch[:, c.sids, 2].abs()
            delta = quat_apply_inverse(ref[:, None, :], pos - origin)
            width = quat_apply_inverse(ref, pos[:, 0] - pos[:, 1])[:, 1]
            axis_w = quat_apply_inverse(ref, quat_apply(d.root_quat_w.torch, axis))
            yaw = torch.rad2deg(torch.atan2(axis_w[:, 1], axis_w[:, 0]))
            scalars = torch.stack(
                (
                    width,
                    yaw,
                    tilt,
                    failed,
                    bus.saturated,
                    d.root_lin_vel_b.torch[:, :2].norm(dim=1),
                    d.root_ang_vel_b.torch.norm(dim=1),
                ),
                1,
            )
            frames.append(torch.cat((gap, force, delta[:, :, 0], delta[:, :, 1], scalars), 1))
        a = torch.stack(frames).cpu().numpy()
        assert np.isfinite(a).all()
        extra = {}
        if args.v40b:
            u.recorder_manager.record_post_physics_decimation_step = lambda: None
            assert len(samples) == 240 * 8
            extra["samples"] = torch.stack(samples).cpu().numpy()
            assert np.isfinite(extra["samples"]).all()
        np.savez(out / f"{k}.npz", frames=a, static=static.cpu().numpy(), speeds=speeds, **extra)
        print(
            "model",
            k,
            "survived",
            (~failed).reshape(-1, n).sum(1).tolist(),
            "signed midpoint displacement mm",
            np.round(np.median(a[125, :, 6:8].mean(1).reshape(-1, n), axis=1) * 1000, 1),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--seed", type=int, default=4001)
    p.add_argument("--models", nargs="+", type=int, default=[60, 120, 180, 239])
    p.add_argument("--reflect", action="store_true")
    p.add_argument("--v40b", choices=["nominal", "weak", "burst", "combined"])
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.seed = args.seed
    cfg.scene.num_envs = 960 if args.v40b else N * len(SPEEDS)
    if args.v40b:
        args.reflect = True
        if args.v40b in ("weak", "combined"):
            from argo_humanoid_rl.tasks.locomotion.config.argo.v33c_load_cfg import LoadEvents

            cfg.events.hip_response = LoadEvents().hip_response
            roll = cfg.scene.robot.actuators["hip_roll"]
            roll.saturation_effort = roll.actuator_effort_limit = 2.8
        if args.v40b in ("burst", "combined"):
            cfg.actions.joint_pos.burst_prob = 0.002
    cfg.episode_length_s = 16.0
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            run(env, args)
        finally:
            env.close()
