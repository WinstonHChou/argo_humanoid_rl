"""Match the six-second V3.2 hardware launch and score initial-heading progress.

--long extends the 0.20 m/s plateau to 8 seconds rather than testing the stop.
All checkpoint comparisons use the same environment, seed and command samples.
"""

import argparse
import csv
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from diagnose_v2_gait import add_launcher_args, launch_simulation, resolve_task_config, sole_vertices
from export_onnx import ExportableArgoActor

from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from argo_humanoid_rl.tasks.locomotion.mdp.gait import phase_vector

N = 320
MUS = (0.4, 0.7, 1.0, 1.4, 1.8)
OUT = Path("outputs/v33")


def profile(k, long):
    return 0.20 * max(0, min(k - 179, 480 - k if long else 270 - k, 30)) / 30


def summarize(batch, out):
    # Records start at frame 180, after the first positive command is applied.
    y = batch["yaw"]
    n = len(y)
    valid = ~batch["fail"].astype(bool)
    peak = np.abs(np.unwrap(y[:30], axis=0)).max(0) * 180 / np.pi
    h = batch["height"] * 1000
    f = batch["force"]
    supported = (f[:, :, ::-1] > 5) & (f < 1)
    lift = np.where(supported, h, 0)
    first = lift[:30].max((0, 2))
    paired = lift[:30].max(0).min(1)
    # A swing must clear 15 mm for two frames and land ahead of the old foothold.
    high = lift[:45] >= 15
    raised = np.zeros_like(high[0])
    landed = np.zeros(N, dtype=bool)
    for k in range(1, 45):
        raised |= high[k] & high[k - 1]
        contact = f[k] > 1
        landed |= (contact & (batch["advance"][k] > 0.025) & raised).any(1)
        raised &= ~contact
        if k == 29:
            first_landing = landed.copy()
    x = batch["pos"][:, :, 0]
    lat = batch["pos"][:, :, 1]
    finish = peak < 5
    steady = lift[30:270].reshape(8, 30, N, 2).max(1) if n == 270 else None
    rows = []
    for i, mu in enumerate(MUS):
        group = np.arange(N) // 64 == i
        ok = group & valid[:30].all(0)
        survive = group & valid.all(0)

        def med(a, mask=ok):
            return float(np.median(a[mask])) if mask.any() else np.nan

        row = dict(
            mu=mu,
            first_survive=int(ok.sum()),
            survive=int(survive.sum()),
            yaw_peak=med(peak),
            yaw_p95=float(np.percentile(peak[ok], 95)) if ok.any() else np.nan,
            lift_mm=med(first),
            lift15=int((ok & (first >= 15)).sum()),
            both15=int((ok & (paired >= 15)).sum()),
            step=int((ok & first_landing).sum()),
            straight_step=int((ok & first_landing & finish).sum()),
            step_by_1p5s=int((group & valid[44] & landed).sum()),
            first_left_mm=med(lift[:30, :, 0].max(0)),
            first_right_mm=med(lift[:30, :, 1].max(0)),
            onset_limited_pct=float(100 * batch["limited"][:30, group].mean()),
            forward1_mm=1000 * med(x[29]),
            forward2_mm=1000 * med(x[59], survive),
            lateral2_mm=1000 * med(abs(lat[59]), survive),
            double_pct=100 * med((f[:30] > 1).all(2).mean(0)),
            width_mm=1000 * med(batch["width"][:30].mean(0)),
            limited_pct=100 * med(batch["limited"].mean(0), survive),
        )
        if steady is not None:
            row.update(
                vx=med((x[-1] - x[29]) / 8, survive),
                side=med(abs(lat[-1]), survive),
                steady_clearance=med(np.median(steady, axis=(0, 2)), survive),
                final_heading=med(abs(np.rad2deg(y[-1])), survive),
            )
        rows.append(row)
    with out.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(*rows[0])
    for row in rows:
        print(*(round(v, 2) for v in row.values()))


@torch.inference_mode()
def evaluate(env, checkpoint, long, output_root=OUT, paired_seed=None):
    u = env.unwrapped
    d = u.scene["robot"].data
    solver = u.sim.physics_manager._solver
    feet = [list(d.body_names).index(n) for n in ["left_feet", "right_feet"]]
    assert feet == [5, 10] and list(solver.mj_model.geom_bodyid) == list(range(12))
    command = u.command_manager.get_term("base_velocity")
    term = u.action_manager.get_term("joint_pos")
    actor = (
        ExportableArgoActor(torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"])
        .to(u.device)
        .eval()
    )
    assert actor.obs_dim == 41
    mu = torch.tensor(MUS, device=u.device).repeat_interleave(64)
    friction = wp.to_torch(solver.mjw_model.geom_friction)[:, :, 0]
    hull = torch.as_tensor(sole_vertices(), device=u.device, dtype=torch.float32)
    seed = 151 if paired_seed is None else paired_seed
    env.reset(seed=seed)
    env.step(torch.zeros(N, 10, device=u.device))
    obs, _ = env.reset(seed=seed)
    initial = torch.cat((d.joint_pos.torch, term.bias, term.mount, term.delay), 1).clone()
    torsion = wp.to_torch(solver.mjw_model.geom_friction)[:, :, 1]
    loaded = solver.mj_model.geom_condim[6] == 4
    if loaded:
        print("Foot torsion range (m):", torsion[:, [6, 11]].amin(0), torsion[:, [6, 11]].amax(0))
        assert torsion[:, [6, 11]].std() > 0.001
        from isaaclab.actuators.newton import read_group_parameter

        collection = u.scene["robot"].actuators
        for name in collection:
            gains = read_group_parameter(collection, name, "controller", "kp")
            print("Stiffness:", name, collection._group_joint_indices[name], gains.amin(0), gains.amax(0))
    failure = torch.zeros(N, device=u.device, dtype=torch.bool)
    records = []
    bursts = []
    stale = []
    for k in range(450 if long else 420):
        if paired_seed is not None:
            # Per-frame streams isolate trials from RNG consumed by earlier resets.
            # Check the actual masks in the saved records before calling them paired.
            torch.manual_seed(paired_seed * 1000 + k)
            stale.append(term.age > 0)
        if hasattr(term, "burst"):
            bursts.append(term.burst.clone())
        friction[:, [0, 6, 11]] = mu[:, None]
        if k == 180:
            ref = yaw_quat(d.root_quat_w.torch)
            origin = d.root_pos_w.torch.clone()
            start = d.body_link_pos_w.torch[:, feet]
        vx = profile(k, long)
        x = obs["policy"]
        x[:, 6] = vx
        x[:, 39:] = phase_vector(torch.full((N,), k - 180 if vx > 0 else -1, device=u.device), 30)
        previous_target = term.pending[0].clone()
        obs, _, done, trunc, _ = env.step(actor(x))
        failure |= done | trunc | (d.projected_gravity_b.torch[:, 2] > -np.cos(np.deg2rad(35)))
        if k < 180:
            continue
        pos = d.body_link_pos_w.torch[:, feet]
        rot = d.body_link_quat_w.torch[:, feet]
        gap = (pos[:, :, None, :] + quat_apply(rot[:, :, None, :], hull[None]))[..., 2].amin(-1)
        forces = command.sensor.data.net_normal_forces_w.torch[:, command.sids, 2].abs()
        q = yaw_quat(d.root_quat_w.torch)
        delta = quat_apply_inverse(ref, d.root_pos_w.torch - origin)
        direction = quat_apply_inverse(ref, quat_apply(q, torch.tensor([1.0, 0.0, 0.0], device=u.device).expand(N, -1)))
        yaw = torch.atan2(direction[:, 1], direction[:, 0])
        separation = quat_apply_inverse(q, pos[:, 0] - pos[:, 1])
        width = separation[:, 1]
        launch_lead = quat_apply_inverse(ref, pos[:, 0] - pos[:, 1])[:, 0]
        advance = quat_apply_inverse(ref[:, None, :], pos - start)[:, :, 0]
        records.append(
            torch.cat(
                (
                    yaw[:, None],
                    delta[:, :2],
                    gap,
                    forces,
                    advance,
                    width[:, None],
                    term.saturated[:, None],
                    failure[:, None],
                    separation[:, :1],
                    launch_lead[:, None],
                    term.pending[0] - term.processed_actions,
                    term.pending[0]
                    - (previous_target + (term.processed_actions - previous_target).clamp(-0.35, 0.35)).clamp(
                        term.lower, term.upper
                    ),
                ),
                1,
            )
        )
        if k in [181, 195, 209, 229]:
            c = solver.mjw_data.contact
            n = int(wp.to_torch(solver.mjw_data.nacon).item())
            pairs = wp.to_torch(c.geom)[:n]
            mask = (pairs == 0).any(1) & ((pairs == 6) | (pairs == 11)).any(1)
            if loaded:
                dims = wp.to_torch(c.dim)[:n][mask]
                twist = wp.to_torch(c.friction)[:n, 2][mask]
                print("Foot contact check:", k, dims.unique(), twist.min(), twist.max())
                assert (dims == 4).all() and twist.std() > 0.001
            assert mask.any() and torch.allclose(
                wp.to_torch(c.friction)[:n, 0][mask], mu[wp.to_torch(c.worldid)[:n][mask].long()]
            )
    a = torch.stack(records).cpu().numpy()
    assert np.isfinite(a).all()
    data = dict(
        yaw=a[:, :, 0],
        pos=a[:, :, 1:3],
        height=a[:, :, 3:5],
        force=a[:, :, 5:7],
        advance=a[:, :, 7:9],
        width=a[:, :, 9],
        limited=a[:, :, 10],
        fail=a[:, :, 11],
        torso_lead=a[:, :, 12],
        launch_lead=a[:, :, 13],
        correction=a[:, :, 14:24],
        projection=a[:, :, 24:34],
        initial=initial.cpu().numpy(),
    )
    if stale:
        data["stale"] = torch.stack(stale).cpu().numpy()
    if bursts:
        data["bursts"] = torch.stack(bursts).squeeze(-1).cpu().numpy()
        print(
            "Correlated events total / on ramp / trials affected:",
            data["bursts"].sum(),
            data["bursts"][180:210].sum(),
            data["bursts"].any(0).sum(),
        )
    out = output_root / checkpoint.parent.name / (checkpoint.stem + ("_long" if long else "_launch"))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), **data)
    summarize(data, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--long", action="store_true")
    p.add_argument("--v33b", action="store_true", help="Evaluate reciprocal task with deployment phase zero")
    p.add_argument("--paired-seed", type=int, help="Use common frame RNG streams and a separate output directory")
    p.add_argument("--stage", choices=["C", "C-Load", "C-Comms"], help="Evaluate V3.3C with selected stress model")
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    task = "ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.3" + ("B" if args.v33b else "A")
    if args.stage:
        task = "ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.3" + args.stage
    cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point")
    cfg.seed = 151 if args.paired_seed is None else args.paired_seed
    cfg.scene.num_envs = N
    cfg.events.push_robot = None
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    with launch_simulation(cfg, args):
        env = gym.make(task, cfg=cfg)
        try:
            root = Path("outputs/v33c") / args.stage if args.stage else Path("outputs/v33b") if args.v33b else OUT
            if args.paired_seed is not None:
                root = Path("outputs/v33cr") / str(args.paired_seed) / task.rsplit("V3.3", 1)[-1]
            evaluate(env, args.checkpoint, args.long, root, args.paired_seed)
        finally:
            env.close()


if __name__ == "__main__":
    main()
