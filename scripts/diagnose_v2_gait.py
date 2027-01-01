"""V2 ramp diagnostics. Runs from RL project root, reading the two hardware JSONLs."""

import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from newton import ModelFlags
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from isaaclab_tasks.utils import resolve_task_config

import argo_humanoid_rl.tasks  # noqa: F401
from argo_humanoid_rl.assets.argo_humanoid_cfg import ARGO_HUMANOID_USD_PATH

OUT = Path("outputs/v2/gait")
SPEEDS = (0.10, 0.20, 0.25)
MUS = (0.4, 0.7, 1.0, 1.4, 1.8)
N = 64
HZ = 30
STEPS = 12 * HZ


def sole_vertices():
    stage = Usd.Stage.Open(str(ARGO_HUMANOID_USD_PATH))
    cache = UsdGeom.XformCache(0)
    hulls = []
    for side in ["left", "right"]:
        foot = stage.GetPrimAtPath(f"/Robot/{side}_feet")
        (mesh,) = [
            p
            for p in Usd.PrimRange(foot)
            if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
        ]
        tf = cache.ComputeRelativeTransform(mesh, foot)[0]
        pts = np.array([tf.Transform(Gf.Vec3d(*v)) for v in UsdGeom.Mesh(mesh).GetPointsAttr().Get()])
        hulls.append(pts[ConvexHull(pts).vertices])
    return np.stack(hulls)


def commands(speed):
    if speed in (0.15, 0.25, 0.30):
        return speed * np.clip((np.arange(STEPS) - 60) / 30, 0, 1)
    path = Path("../../logs") / f"walk_v2_{round(100 * speed):03}.jsonl"
    frames = [json.loads(row) for row in path.read_text().splitlines()]
    assert all(row["step"] == k and row["cmd"][1:] == [0.0, 0.0] for k, row in enumerate(frames))
    vx = np.array([row["cmd"][0] for row in frames])
    assert vx[-1] == speed
    return np.pad(vx, (0, STEPS - len(vx)), mode="edge")


def sweep(env, checkpoint=None, out=OUT, mus=MUS, speeds=SPEEDS, period=40):
    u = env.unwrapped
    robot = u.scene["robot"]
    d = robot.data
    sensor = u.scene.sensors["contact_forces"]
    feet = ["left_feet", "right_feet"]
    ids = [list(d.body_names).index(f) for f in feet]
    sensor_ids, _ = sensor.find_bodies(feet, preserve_order=True)
    term = u.action_manager.get_term("joint_pos")
    if checkpoint is None:
        actor = torch.jit.load("outputs/exported/argo_sim2real_v2_general_30hz.jit.pt", map_location=u.device).eval()
    else:
        from export_onnx import ExportableArgoActor

        from argo_humanoid_rl.tasks.locomotion.mdp.gait import phase_vector

        weights = torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
        actor = ExportableArgoActor(weights).to(u.device).eval()
        assert actor.obs_dim == 41
    hull = torch.as_tensor(sole_vertices(), dtype=torch.float32, device=u.device)
    solver = u.sim.physics_manager._solver
    mu_view = wp.to_torch(solver.mjw_model.geom_friction)[:, :, 0]
    # This model has one ground plane and one collider per link. Set both sides
    # of each foot/ground pair; equal-priority MJWarp contacts take the max.
    geom = solver.mj_model
    assert list(geom.geom_bodyid) == list(range(12)) and geom.geom_type[0] == 0 and ids == [5, 10]
    assert np.all(geom.geom_type[[6, 11]] == 7) and mu_view.shape == (N, 12)
    contact = solver.mjw_data.contact
    seed_state = None
    for speed in speeds:
        profile = commands(speed)
        phases = None
        if checkpoint is not None:
            ticks = np.where(profile > 0, (profile > 0).cumsum() - 1, -1)
            phases = phase_vector(torch.as_tensor(ticks, device=u.device), period)
        for mu in mus:
            obs, _ = env.reset(seed=151)
            if seed_state is None and checkpoint is not None:
                # Newton commits startup changes to MJWarp on the first physics step.
                env.step(torch.zeros((N, 10), device=u.device))
                obs, _ = env.reset(seed=151)
                print(
                    "Unmodified ground / foot friction bounds:",
                    mu_view[:, [0, 6, 11]].amin(0),
                    mu_view[:, [0, 6, 11]].amax(0),
                )
                masses = wp.to_torch(solver.mjw_model.body_mass)[:, [6, 11]]
                print("Foot mass bounds:", masses.amin(0), masses.amax(0))
                assert masses.min() >= 0.04438 and masses.max() <= 0.05425
            state = torch.cat([d.joint_pos.torch, term.bias, term.mount, term.delay], 1).clone()
            if seed_state is None:
                seed_state = state
            torch.testing.assert_close(state, seed_state)
            # Reset can resync MJWarp from Newton on the next substep. Set the
            # source for every shape too (only foot contacts enter gait metrics).
            manager = u.sim.physics_manager
            wp.to_torch(manager.get_model().shape_material_mu).fill_(mu)
            manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
            mu_view[:, [0, 6, 11]] = mu
            records = []
            checks = []
            previous = None
            for k, vx in enumerate(profile):
                # Override the actor input directly at each decision; base_velocity
                # otherwise only enters rewards/metrics, not physics or terminations.
                obs["policy"][:, 6] = float(vx)
                if phases is not None:
                    obs["policy"][:, 39:41] = phases[k]
                action = actor(obs["policy"])
                obs, _, done, trunc, _ = env.step(action)
                pos = d.body_link_pos_w.torch[:, ids]
                quat = d.body_link_quat_w.torch[:, ids]
                vertices = pos[:, :, None, :] + quat_apply(quat[:, :, None, :], hull[None])
                z = vertices[..., 2]
                height = z.amin(-1)
                force = sensor.data.net_normal_forces_w.torch[:, sensor_ids, 2].abs()
                slip = torch.zeros_like(height)
                if previous is not None:
                    # Motion of the SAME material vertex closest to the plane
                    # across two loaded frames. Avoids measuring ankle arc as sliding.
                    old, old_force = previous
                    lowest = (old[..., 2] + z).argmin(-1)
                    displacement = (vertices - old)[..., :2].norm(dim=-1)
                    slip = displacement.gather(-1, lowest[..., None]).squeeze(-1) * ((force > 1) & (old_force > 1))
                previous = vertices, force
                tilt = torch.rad2deg(torch.acos((-d.projected_gravity_b.torch[:, 2]).clamp(-1, 1)))
                fail = done | trunc | (tilt >= 35)
                heading = yaw_quat(d.root_quat_w.torch)
                width = quat_apply_inverse(heading, pos[:, 0] - pos[:, 1])[:, 1:2]
                records.append(
                    torch.cat(
                        [
                            d.root_lin_vel_b.torch[:, :1],
                            d.root_ang_vel_b.torch[:, 2:3],
                            tilt[:, None],
                            fail[:, None],
                            height,
                            force,
                            slip,
                            d.joint_pos.torch,
                            term.pending[0],
                            d.root_pos_w.torch,
                            term.saturated[:, None],
                            action.abs().amax(1, keepdim=True),
                            width,
                            pos[:, :, :2].flatten(1),
                            d.joint_vel.torch,
                            quat_apply_inverse(heading, d.root_lin_vel_w.torch)[:, 1:2],
                        ],
                        dim=1,
                    )
                )
                if k in [50, 165, 300]:
                    # nacon excludes stale entries from previous physics steps.
                    n = int(wp.to_torch(solver.mjw_data.nacon).item())
                    pairs = wp.to_torch(contact.geom)[:n]
                    mask = (pairs == 0).any(1) & ((pairs == 6) | (pairs == 11)).any(1)
                    effective = wp.to_torch(contact.friction)[:n, 0][mask]
                    assert effective.numel() and torch.allclose(effective, torch.full_like(effective, mu)), (
                        mu,
                        effective,
                    )
                    checks.append(effective.numel())
            data = torch.stack(records).cpu().numpy()
            assert np.isfinite(data).all()
            np.savez_compressed(
                out / f"vx{speed:.2f}_mu{mu:.1f}.npz",
                checkpoint=str(checkpoint),
                period=period,
                data=data,
                command=profile,
                initial=state.cpu().numpy(),
                contact_checks=checks,
            )
            print("FINISHED", speed, mu, checks, "survivors", (~data[:, :, 3].astype(bool).any(0)).sum(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-checkpoint", type=Path)
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument("--v31", action="store_true", help="Test V3.1 with the additional 0.15 m/s ramp")
    versions.add_argument("--v32", action="store_true", help="Test V3.2 with its 30-frame clock")
    parser.add_argument("--compact-baseline", action="store_true", help="V3.1 comparison on V3.2 speeds")
    parser.add_argument("--quick", action="store_true", help="Test only friction 1.0")
    add_launcher_args(parser)
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    out = OUT
    task = "ArgoHumanoidRl-Locomotion-Argo-Sim2RealV2"
    if args.v3_checkpoint:
        task = "ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3"
        out = Path("outputs/v3") / args.v3_checkpoint.parent.name / args.v3_checkpoint.stem
    speeds = SPEEDS
    if args.v31:
        if not args.v3_checkpoint:
            parser.error("--v31 requires --v3-checkpoint")
        task += ".1"
        speeds = (0.10, 0.15, 0.20, 0.25)
        out = Path("outputs/v31") / args.v3_checkpoint.parent.name / args.v3_checkpoint.stem
    if args.compact_baseline and not args.v31:
        parser.error("--compact-baseline requires --v31")
    if args.v32 or args.compact_baseline:
        if not args.v3_checkpoint:
            parser.error("Provide --v3-checkpoint")
        if args.v32:
            task += ".2"
        speeds = (0.20, 0.25, 0.30)
        out = Path("outputs/v32") / args.v3_checkpoint.parent.name / args.v3_checkpoint.stem
    out.mkdir(parents=True, exist_ok=True)
    cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point")
    cfg.seed = 151
    cfg.scene.num_envs = N
    cfg.events.push_robot = None
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    c = cfg.commands.base_velocity
    c.debug_vis = False
    c.rel_standing_envs = 0.0
    c.resampling_time_range = (100.0, 100.0)
    c.ranges.lin_vel_x = c.ranges.lin_vel_y = c.ranges.ang_vel_z = (0.0, 0.0)
    with launch_simulation(cfg, args):
        env = gym.make(task, cfg=cfg)
        try:
            with torch.inference_mode():
                sweep(env, args.v3_checkpoint, out, (1.0,) if args.quick else MUS, speeds, 30 if args.v32 else 40)
        finally:
            env.close()


if __name__ == "__main__":
    main()
