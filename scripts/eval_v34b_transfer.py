"""Stage 1: matched 24 s stand, historical stop, and long walk in PhysicsEnv."""

import argparse
import json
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
    profile,
    quat_apply,
    quat_apply_inverse,
    resolve_task_config,
    sole_vertices,
    summarize,
    yaw_quat,
)
from eval_v34b import TASK
from report_v33b_steps import analyze

from argo_humanoid_rl.tasks.locomotion.config.argo.v34c_cfg import startup_channels


def prep_length(path, actor):
    if actor.obs_dim == 41:
        return 0
    config = (path.parent / "params/env.yaml").read_text()
    if any(name in config for name in (":DynamicCommand", ":MarginCommand", ":CompactLaunch")):
        return 6
    if ":LaunchCommand" in config:
        return 9
    raise ValueError("Unknown 43-D clock: refusing to evaluate")


@torch.inference_mode()
def evaluate(env, path, seed, output=Path("outputs/v34b/transfer"), right_first=False, speed=0.20):
    u = env.unwrapped
    dev = u.device
    term = u.action_manager.get_term("joint_pos")
    d = u.scene["robot"].data
    cmd = u.command_manager.get_term("base_velocity")
    actor = (
        ExportableArgoActor(torch.load(path, weights_only=False, map_location="cpu")["actor_state_dict"]).to(dev).eval()
    )
    if actor.obs_dim not in (41, 43):
        raise ValueError("Expected V3.4B or V3.4C actor")
    prep = prep_length(path, actor)
    solver = u.sim.physics_manager._solver
    hull = torch.tensor(sole_vertices(), dtype=torch.float32, device=dev)
    mu = torch.tensor(MUS, device=dev).repeat_interleave(64).repeat(3)
    friction = wp.to_torch(solver.mjw_model.geom_friction)[:, :, 0]
    obs, _ = env.reset(seed=seed)
    static = torch.cat((term.bias, term.delay, term.mount, term.offset_xy, term.weight, term.rest), 1).clone()
    failed = torch.zeros(3 * N, dtype=torch.bool, device=dev)
    records = []
    tilts = []
    flags = []
    forward = torch.zeros(3 * N, 3, device=dev)
    forward[:, 0] = 1
    tick = torch.full((3 * N,), -1, device=dev, dtype=torch.long)
    for k in range(720):
        friction[:, [0, 6, 11]] = mu[:, None]
        if k == 180:
            origin = d.root_pos_w.torch.clone()
            ref = yaw_quat(d.root_quat_w.torch)
            start = d.body_link_pos_w.torch[:, [5, 10]].clone()
        x = obs["policy"]
        x[:, 6] = 0
        x[N : 2 * N, 6] = profile(k, False) * (speed / 0.2)
        x[2 * N :, 6] = profile(k, True) * (speed / 0.2)
        tick = torch.where(x[:, 6] > 0, tick + 1, -1)
        if actor.obs_dim == 43:
            x = torch.cat((x[:, :39], startup_channels(tick, torch.full_like(tick, 15 * right_first), prep)), 1)
        else:
            x[:, 39:] = phase_vector(torch.where(tick >= 0, tick + 15 * right_first, tick), 30)
        obs, _, done, trunc, _ = env.step(actor(x))
        tilt = torch.rad2deg(torch.acos((-d.projected_gravity_b.torch[:, 2]).clamp(-1, 1)))
        failed |= done | trunc | (tilt >= 35)
        flags.append(failed.clone())
        tilts.append(tilt)
        if k in [185, 205]:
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
        sep = quat_apply_inverse(q, pos[:, 0] - pos[:, 1])
        advance = quat_apply_inverse(ref[:, None, :], pos - start)[:, :, 0]
        records.append(
            torch.cat(
                (
                    yaw[:, None],
                    delta[:, :2],
                    gap,
                    force,
                    advance,
                    sep[:, 1:2],
                    term.saturated[:, None],
                    failed[:, None],
                    sep[:, :1],
                ),
                1,
            )[N:]
        )
    a = torch.stack(records).cpu().numpy().reshape(540, 2, N, -1)
    tilts = torch.stack(tilts).cpu().numpy().reshape(720, 3, N)
    flags = torch.stack(flags).cpu().numpy().reshape(720, 3, N)
    assert np.isfinite(a).all() and np.isfinite(tilts).all()
    out = (output / "right" if right_first else output) / str(seed) / path.parent.name
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out / (path.stem + "_screen.npz"), static=static.cpu().numpy(), tilt=tilts, fail=flags)
    results = dict(
        checkpoint=path.stem,
        obs_dim=actor.obs_dim,
        prep_ticks=prep,
        command=speed,
        right_first=int(right_first),
        seed=seed,
        stand=int((~flags[-1, 0]).sum()),
        short=int((~flags[-1, 1]).sum()),
        long_stop=int((~flags[-1, 2]).sum()),
        stand_tilt95=float(np.percentile(tilts[60:, 0, ~flags[-1, 0]], 95)),
    )
    for j, label in enumerate(["launch", "long"]):
        b = a[: 270 if j else 540, j]
        dest = out / (path.stem + "_" + label)
        data = dict(
            yaw=b[:, :, 0],
            pos=b[:, :, 1:3],
            height=b[:, :, 3:5],
            force=b[:, :, 5:7],
            advance=b[:, :, 7:9],
            width=b[:, :, 9],
            limited=b[:, :, 10],
            fail=b[:, :, 11],
            torso_lead=b[:, :, 12],
        )
        np.savez_compressed(dest.with_suffix(".npz"), **data)
        summarize(data, dest)
        if j:
            _, rows = analyze(dest.with_suffix(".npz"))
            ok = ~b[-1, :, 11].astype(bool)
            results["walk"] = int(ok.sum())
            results["vx"] = float(np.median((b[-1, ok, 1] - b[29, ok, 1]) / 8))
            results["asym"] = float(np.median([r["asym"] for r in rows])) if rows else None
        else:
            valid = ~b[29, :, 11].astype(bool)
            lift = np.where((b[:, :, 5:7] < 1) & (b[:, :, 5:7][:, :, ::-1] > 5), b[:, :, 3:5] * 1000, 0)
            valid = ~b[prep + 29, :, 11].astype(bool)
            l0 = prep + 15 * right_first
            r0 = prep + 15 * (not right_first)
            left = lift[l0 : l0 + 15, :, 0].max(0)
            right = lift[r0 : r0 + 15, :, 1].max(0)
            results.update(
                left=float(np.median(left[valid])),
                right=float(np.median(right[valid])),
                both=int((valid & (left >= 15) & (right >= 15)).sum()),
                yaw=float(np.median(np.rad2deg(abs(b[:30, valid, 0]).max(0)))),
                limited=float(100 * b[:30, valid, 10].mean()),
            )
    (out / (path.stem + ".json")).write_text(json.dumps(results, indent=2) + "\n")
    print(results, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--right-first", action="store_true")
    p.add_argument("--speed", type=float, choices=[0.16, 0.18, 0.20], default=0.20)
    p.add_argument("--stress", choices=["weak", "burst", "combined"])
    p.add_argument("--output", type=Path, default=Path("outputs/v34b/transfer"))
    p.add_argument("--seed", type=int, default=151)
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = 3 * N
    cfg.seed = args.seed
    cfg.episode_length_s = 26.0
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    if args.stress:
        args.output = args.output / args.stress
        if args.stress in ("weak", "combined"):
            from argo_humanoid_rl.tasks.locomotion.config.argo.v33c_load_cfg import LoadEvents

            cfg.events.hip_response = LoadEvents().hip_response
            roll = cfg.scene.robot.actuators["hip_roll"]
            roll.saturation_effort = roll.actuator_effort_limit = 2.8
        if args.stress in ("burst", "combined"):
            cfg.actions.joint_pos.burst_prob = 0.002
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            out = args.output if args.speed == 0.20 else args.output / f"vx{args.speed:.2f}"
            evaluate(env, args.checkpoint, args.seed, out, args.right_first, args.speed)
        finally:
            env.close()


if __name__ == "__main__":
    main()
