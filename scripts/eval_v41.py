"""Independent signed stationary probes, measured load impulses at 240 Hz."""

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
    ExportableArgoActor,
    add_launcher_args,
    launch_simulation,
    quat_apply,
    resolve_task_config,
    sole_vertices,
)

N = 160
PARENT = Path("logs/rsl_rl/argo_sim2real_v41_transfer/2026-12-18_23-04-05_bilateral/model_160.pt")


def probe(i, goal, pre, span):
    def smooth(t):
        t = max(0.0, min(1.0, t))
        return t * t * (3 - 2 * t)

    if i < 90:
        return pre * smooth((i + 1) / 60)
    if i < 89 + span:
        return pre + (goal - pre) * smooth((i - 89) / span)
    return goal * smooth((239 + span - i) / 60)


@torch.inference_mode()
def evaluate(env, args):
    u = env.unwrapped
    dev = u.device
    c = u.command_manager.get_term("base_velocity")
    d = c.robot.data
    b = u.action_manager.get_term("joint_pos")
    geom = wp.to_torch(u.sim.physics_manager._solver.mjw_model.geom_friction)
    # Same trial ordering for all actors; static draws compared within each evaluation.
    extent, n = (3, 320) if args.planted else (5, N)
    goal = torch.arange(-extent, extent + 1, device=dev).repeat_interleave(n) / 5
    mu = torch.tensor(MUS, device=dev).repeat_interleave(n // 5).repeat(2 * extent + 1)
    pre = torch.zeros_like(goal)
    if args.preload:
        pre[::2] = 0.5
        pre[1::2] = -0.5
    span = 105 if args.preload else 60
    hull = torch.tensor(sole_vertices(), device=dev, dtype=torch.float32)
    out = Path("outputs/v41") / args.run.name / str(args.seed) / ("weak" if args.weak else "nominal")
    if args.planted:
        out = Path("outputs/v41b") / args.run.name / str(args.seed) / (("pre_" if args.preload else "") + out.name)
    out.mkdir(exist_ok=True, parents=True)
    env.reset(seed=args.seed)
    env.step(torch.zeros(len(goal), 10, device=dev))
    ref = None
    fsum = torch.zeros(len(goal), 2, device=dev)

    def add():
        fsum.add_(c.sensor.data.net_normal_forces_w.torch[:, c.sids, 2].abs())

    u.recorder_manager.record_post_physics_decimation_step = add
    for k in args.models:
        source = PARENT if args.planted and k == 160 else args.run / f"model_{k}.pt"
        state = torch.load(source, map_location="cpu", weights_only=False)
        actor = ExportableArgoActor(state["actor_state_dict"]).to(dev).eval()
        obs, _ = env.reset(seed=args.seed)
        bad = torch.zeros_like(goal, dtype=torch.bool)
        frames = []
        static = torch.cat(
            (b.bias, b.mount, b.offset_xy, b.weight, b.rest, b.imu_phase, b.delay.reshape(-1, 1), mu[:, None]), 1
        ).clone()
        if ref is None:
            ref = static
        torch.testing.assert_close(static, ref, atol=0, rtol=0)
        for i in range(270 + span + 90 * args.preload):
            geom[:, [0, 6, 11], 0] = mu[:, None]
            s = probe(i - 90 * args.preload, goal, pre, span)
            x = torch.nn.functional.pad(obs["policy"][:, :39], (0, 4))
            x[:, 6:9] = 0
            x[:, 7] = s
            x[:, 39:] = 0
            if i == 90:
                origin = d.body_link_pos_w.torch[:, c.feet, :2].clone()
            fsum.zero_()
            obs, _, done, trunc, _ = env.step(actor(x))
            g = d.projected_gravity_b.torch
            bad |= done | trunc | (g[:, 2] > -0.819152) | ~torch.isfinite(g).all(1)
            if i < 90:
                continue
            p = d.body_link_pos_w.torch[:, c.feet]
            rot = d.body_link_quat_w.torch[:, c.feet]
            gap = (p[:, :, None, :] + quat_apply(rot[:, :, None, :], hull[None]))[..., 2].amin(-1)
            drift = (p[:, :, :2] - origin).norm(dim=2)
            frames.append(
                torch.cat(
                    (
                        s[:, None],
                        fsum / 8,
                        gap,
                        drift,
                        g,
                        d.root_ang_vel_b.torch,
                        b.saturated.reshape(-1, 1),
                        bad[:, None],
                        x[:, :6],
                        x[:, 9:19],
                        b.pending[0],
                    ),
                    1,
                )
            )
        np.savez(
            out / f"{k}.npz",
            frames=torch.stack(frames).cpu().numpy(),
            static=static.cpu().numpy(),
            goal=goal.cpu().numpy(),
            pre=pre.cpu().numpy(),
        )
        print(out, k, "survived", (~bad).sum().item(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--models", type=int, nargs="+", required=True)
    p.add_argument("--seed", type=int, default=4101)
    p.add_argument("--weak", action="store_true")
    p.add_argument("--planted", action="store_true")
    p.add_argument("--preload", action="store_true")
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.seed = args.seed
    if args.preload and not args.planted:
        p.error("--preload requires --planted")
    cfg.scene.num_envs = 320 * 7 if args.planted else N * 11
    cfg.episode_length_s = 17.0 if args.preload else 13.0
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    if args.weak:
        from argo_humanoid_rl.tasks.locomotion.config.argo.v33c_load_cfg import LoadEvents

        cfg.events.hip_response = LoadEvents().hip_response
        roll = cfg.scene.robot.actuators["hip_roll"]
        roll.saturation_effort = roll.actuator_effort_limit = 2.8
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            evaluate(env, args)
        finally:
            env.close()
