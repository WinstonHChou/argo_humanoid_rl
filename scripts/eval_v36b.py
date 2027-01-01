"""Offline frozen G cancellation probes on ordinary launches and reconstructed physical states."""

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
from identify_v35b import load_log, restart

ROOT = Path("outputs/v36b")


def schedule(k, stop):
    active = 180 <= k < min(stop, 270)
    return (max(-1, k - 180), 0.006 * min(k - 179, 270 - k, 30)) if active else (-1, 0.0)


def implant(cmd, term, raw, start, hull, seed, grounded):
    # Keep the actual command queue. Sample unknown translation velocity, without using future observations.
    d = cmd.robot.data
    n = len(term.bias)
    tensor = term.bias.new_tensor
    initial = restart(cmd.robot, term, raw, start, hull, seed)
    rng = np.random.default_rng(seed)
    if grounded:
        # Choose translation that minimizes mean square velocity of near-floor sole vertices.
        feet = [5, 10]
        offset = quat_apply(d.body_link_quat_w.torch[:, feet, None, :], hull[None])
        z = d.body_link_pos_w.torch[:, feet, None, 2] + offset[..., 2]
        weight = (z < 0.002).float()
        assert (weight.sum((1, 2)) > 0).all()
        speed = d.body_link_lin_vel_w.torch[:, feet, None, :] + torch.linalg.cross(
            d.body_link_ang_vel_w.torch[:, feet, None, :], offset
        )
        vel = initial - (speed * weight[..., None]).sum((1, 2)) / weight.sum((1, 2))[:, None]
        vel += tensor(rng.uniform(-0.025, 0.025, size=(n, 3)))
    else:
        vel = tensor(rng.uniform([-0.1, -0.22, -0.12], [0.22, 0.22, 0.12], size=(n, 3)))
    root = torch.cat((vel, quat_apply(d.root_quat_w.torch, tensor(raw["base_ang_vel"][start]).expand(n, -1))), 1)
    cmd.robot.write_root_com_velocity_to_sim_index(root_velocity=root)
    term.history = [term._state().clone() for _ in term.history]
    term.pending = [tensor(raw["q_applied_rad"][start - i]).expand(n, -1).clone() for i in (1, 2, 3)]
    term._raw_actions[:] = tensor(raw["obs"][start, 29:39])
    term.velocity[:] = tensor(raw["obs"][start, 19:29])
    term.age.zero_()
    term.stale.zero_()
    term.fault_next.zero_()
    term.just_reset.zero_()
    return vel


@torch.inference_mode()
def trial(env, actor, seed, raw, start, stop, output, grounded, *, reference_actor=True, save=np.savez_compressed):
    u = env.unwrapped
    n = u.num_envs
    dev = u.device
    term = u.action_manager.get_term("joint_pos")
    cmd = u.command_manager.get_term("base_velocity")
    d = cmd.robot.data
    hull = torch.tensor(sole_vertices(), device=dev, dtype=torch.float32)
    mu = torch.tensor(MUS, device=dev).repeat_interleave(n // 5)
    solver = u.sim.physics_manager._solver
    fr = wp.to_torch(solver.mjw_model.geom_friction)
    obs, _ = env.reset(seed=seed)
    z = torch.zeros(n, device=dev, dtype=torch.long)
    bad = z.bool()
    frames = []
    vel = implant(cmd, term, raw, start, hull, seed, grounded) if start else term.bias.new_zeros((n, 3))
    static = torch.cat(
        (term.bias, term.mount, term.delay, term.offset_xy, term.rest, term.weight, term.imu_phase, vel, mu[:, None]), 1
    ).clone()
    axis = term.bias.new_zeros((n, 3))
    axis[:, 0] = 1
    flagged = torch.zeros_like(bad)
    hits = z.clone()
    yaw_history = (
        list(term.bias.new_tensor(raw["obs"][181:186, 2]).view(-1, 1).expand(-1, n).unbind(0)) if start else []
    )
    hold = (
        list(term.bias.new_tensor(raw["obs"][170:180, 3:6]).view(10, 1, 3).expand(-1, n, -1).unbind(0)) if start else []
    )
    for k in range(start, 360):
        fr[:, [0, 6, 11], 0] = mu[:, None]
        if k == max(180, start):
            initial = d.body_link_pos_w.torch[:, [5, 10]].clone()
            ref = yaw_quat(d.root_quat_w.torch)
            if start:
                ref.zero_()
                ref[:, 3] = 1
        age, v = schedule(k, 270 if stop == -1 else stop)
        x = torch.cat((obs["policy"][:, :39], startup_channels(z + age, z, 6)), 1)
        if k == start and start:
            x[:, :39] = term.bias.new_tensor(raw["obs"][start, :39])
        x[:, 6] = v
        if stop == -1:
            if 170 <= k < 180:
                hold.append(x[:, 3:6].clone())
            if 181 <= k <= 191:
                yaw_history.append(x[:, 2].clone())
            if 189 <= k <= 191:
                rate = torch.stack(yaw_history[-6:]).mean(0)
                g = torch.stack(hold)
                baseline = torch.atan2(-g[:, :, 1], -g[:, :, 2]).mean(0)
                roll = torch.rad2deg(torch.atan2(-x[:, 4], -x[:, 5]) - baseline)
                event = (rate.abs() > 0.2) & (roll < 1.5) & ~bad & ~flagged
                hits[event] = k
                flagged |= event
            x[flagged, 6] = 0.0
            x[flagged, 39:] = 0.0
        if k >= 180:
            prev = term.pending[0].clone()
            pre = quat_apply_inverse(ref, quat_apply(d.root_quat_w.torch, axis))
            yaw = torch.atan2(pre[:, 1], pre[:, 0])
        act = actor(x)
        if reference_actor and k == start and start and (stop > k or stop == -1):
            assert (act - term.bias.new_tensor(raw["raw_action"][start])).abs().max() < 5e-6
        obs, _, done, trunc, _ = env.step(act)
        tilt = torch.rad2deg(torch.acos((-d.projected_gravity_b.torch[:, 2]).clamp(-1, 1)))
        bad |= done | trunc | (tilt >= 35.0)
        if k == max(185, start) + 2:
            data = solver.mjw_data
            count = int(wp.to_torch(data.nacon).item())
            c = data.contact
            pair = wp.to_torch(c.geom)[:count]
            mask = (pair == 0).any(1) & ((pair == 6) | (pair == 11)).any(1)
            idx = wp.to_torch(c.worldid)[:count][mask].long()
            assert len(idx) and torch.allclose(wp.to_torch(c.friction)[:count][mask, 0], mu[idx])
        if k < 180:
            continue
        pos = d.body_link_pos_w.torch[:, [5, 10]]
        rot = d.body_link_quat_w.torch[:, [5, 10]]
        gap = (pos[:, :, None, :] + quat_apply(rot[:, :, None, :], hull[None]))[..., 2].amin(-1)
        f = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
        adv = quat_apply_inverse(ref[:, None, :], pos - initial)[:, :, 0]
        delta = (term.pending[0] - prev).abs().amax(1)
        speed = d.root_lin_vel_b.torch[:, :2].norm(dim=1)
        omega = d.root_ang_vel_b.torch.norm(dim=1)
        frames.append(
            torch.cat(
                (
                    gap,
                    f,
                    adv,
                    bad[:, None],
                    yaw[:, None],
                    tilt[:, None],
                    speed[:, None],
                    omega[:, None],
                    delta[:, None],
                    term.saturated[:, None],
                    x[:, :6],
                ),
                1,
            )
        )
    a = torch.stack(frames).cpu().numpy()
    assert np.isfinite(a).all()
    s = static.cpu().numpy()
    save(output / f"{start}_{stop}", frames=a, static=s, start=start, stop=stop, seed=seed, hits=hits.cpu().numpy())
    print(
        seed,
        start,
        stop,
        "failed",
        bad.sum().item(),
        "median yaw200",
        np.rad2deg(np.median(a[200 - max(180, start), :, 7])),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=3621)
    p.add_argument("--starts", type=int, nargs="+", default=[0, 186, 189, 192])
    p.add_argument("--grounded", action="store_true")
    p.add_argument("--detector", action="store_true")
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    raw = load_log(Path("../../logs/walk_v34g_018_pla.jsonl"))
    out = (ROOT / "grounded" if args.grounded else ROOT) / str(args.seed)
    out.mkdir(exist_ok=True, parents=True)
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = 640
    cfg.seed = args.seed
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            actor = torch.jit.load(
                "outputs/exported/argo_sim2real_v34g_30hz.jit.pt", map_location=env.unwrapped.device
            ).eval()
            env.reset(seed=args.seed)
            env.step(torch.zeros(640, 10, device=env.unwrapped.device))
            for start in args.starts:
                if args.detector:
                    assert start in (0, 186)
                for stop in [-1] if args.detector else ([270, 186, 189] if not start else [270, start]):
                    trial(env, actor, args.seed, raw, start, stop, out, args.grounded)
        finally:
            env.close()
