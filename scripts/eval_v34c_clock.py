"""Counterfactual 41-D clock screening on frozen policies; simulation only."""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from eval_v33_launch import (
    MUS,
    ExportableArgoActor,
    N,
    add_launcher_args,
    launch_simulation,
    phase_vector,
    quat_apply,
    quat_apply_inverse,
    resolve_task_config,
    sole_vertices,
    yaw_quat,
)
from eval_v34b import TASK

BASE = Path("logs/rsl_rl")
SOURCES = [
    BASE / "argo_sim2real_v34b_transfer/2026-12-15_01-59-09_support/model_4000.pt",
    BASE / "argo_sim2real_v34b_walk/2026-12-15_02-24-37_smooth_pair/model_4200.pt",
]
MODES = ("normal", "hold", "slow", "lead")


def clock(k, mode, right=False):
    # k counts positive decisions; each alternative returns to one tick per frame.
    if k < 0:
        return -1.0
    if mode == "normal":
        phase = k
    elif mode == "hold":
        phase = max(0, k - 4)
    elif mode == "slow":
        phase = min(k, 21) * 15 / 21 + max(0, k - 21)
    elif mode == "lead":
        phase = k - 4
    else:
        raise ValueError(mode)
    return (phase + 15 * right) % 30


@torch.inference_mode()
def screen(env, args):
    u = env.unwrapped
    dev = u.device
    term = u.action_manager.get_term("joint_pos")
    d = u.scene["robot"].data
    cmd = u.command_manager.get_term("base_velocity")
    actors = [
        ExportableArgoActor(torch.load(p, weights_only=False, map_location="cpu")["actor_state_dict"]).to(dev).eval()
        for p in SOURCES
    ]
    solver = u.sim.physics_manager._solver
    hull = torch.tensor(sole_vertices(), device=dev, dtype=torch.float32)
    mu = torch.tensor(MUS, device=dev).repeat_interleave(64).repeat(2)
    friction = wp.to_torch(solver.mjw_model.geom_friction)[:, :, 0]
    stop = 240 + args.plateau
    out = Path("outputs/v34c/clock") / f"{args.seed}_{args.plateau}"
    out.mkdir(exist_ok=True, parents=True)
    forward = torch.zeros(2 * N, 3, device=dev)
    forward[:, 0] = 1
    baseline = None
    for mode in args.modes:
        for right in (False, True):
            label = mode + ("_R" if right else "_L")
            obs, _ = env.reset(seed=args.seed)
            static = torch.cat((term.bias, term.delay, term.mount, term.offset_xy, term.weight, term.rest), 1).clone()
            if baseline is not None:
                torch.testing.assert_close(static, baseline, rtol=0, atol=0)
            baseline = static
            failed = torch.zeros(2 * N, dtype=torch.bool, device=dev)
            frames = []
            ticks = torch.tensor(
                [clock(k - 180, mode, right) if k < stop else -1 for k in range(stop + 120)], device=dev
            )
            phases = phase_vector(ticks, 30)
            for k in range(stop + 120):
                friction[:, [0, 6, 11]] = mu[:, None]
                if k == 180:
                    origin = d.root_pos_w.torch.clone()
                    ref = yaw_quat(d.root_quat_w.torch)
                    start = d.body_link_pos_w.torch[:, [5, 10]].clone()
                    initial = obs["policy"].clone()
                    hold = failed.clone()
                x = obs["policy"]
                x[:, 6] = 0.20 * max(0, min(k - 179, stop - k, 30)) / 30
                x[:, 39:] = phases[k]
                action = torch.cat([actor(batch) for actor, batch in zip(actors, x.chunk(2), strict=True)])
                obs, _, done, trunc, _ = env.step(action)
                tilt = torch.rad2deg(torch.acos((-d.projected_gravity_b.torch[:, 2]).clamp(-1, 1)))
                failed |= done | trunc | (tilt >= 35)
                if k in (185, 205):
                    data = solver.mjw_data
                    size = int(wp.to_torch(data.nacon).item())
                    c = data.contact
                    pair = wp.to_torch(c.geom)[:size]
                    foot = (pair == 0).any(1) & ((pair == 6) | (pair == 11)).any(1)
                    ids = wp.to_torch(c.worldid)[:size][foot].long()
                    assert ids.numel() and torch.allclose(wp.to_torch(c.friction)[:size, 0][foot], mu[ids])
                if k < 180:
                    continue
                pos = d.body_link_pos_w.torch[:, [5, 10]]
                rot = d.body_link_quat_w.torch[:, [5, 10]]
                gap = (pos[:, :, None, :] + quat_apply(rot[:, :, None, :], hull[None]))[..., 2].amin(-1)
                force = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
                q = yaw_quat(d.root_quat_w.torch)
                direction = quat_apply_inverse(ref, quat_apply(q, forward))
                yaw = torch.atan2(direction[:, 1], direction[:, 0])
                delta = quat_apply_inverse(ref, d.root_pos_w.torch - origin)
                advance = quat_apply_inverse(ref[:, None, :], pos - start)[:, :, 0]
                frames.append(
                    torch.cat(
                        (
                            yaw[:, None],
                            delta[:, :2],
                            gap,
                            force,
                            advance,
                            term.saturated[:, None],
                            failed[:, None],
                            tilt[:, None],
                        ),
                        1,
                    )
                )
            a = torch.stack(frames).cpu().numpy().reshape(-1, 2, N, 12)
            assert np.isfinite(a).all()
            np.savez(
                out / (label + ".npz"),
                a=a,
                hold=hold.cpu().numpy().reshape(2, N),
                static=static.cpu().numpy(),
                initial=initial.cpu().numpy(),
                ticks=ticks.cpu().numpy(),
                sources=[str(p) for p in SOURCES],
            )
            print(
                label, "survive", N - a[-1, :, :, 10].sum(1), "onset limiting", a[:30, :, :, 9].mean((0, 2)), flush=True
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=716)
    p.add_argument("--plateau", type=int, choices=(30, 90), default=90)
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = 2 * N
    cfg.seed = args.seed
    cfg.episode_length_s = 20.0
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            screen(env, args)
        finally:
            env.close()


if __name__ == "__main__":
    main()
