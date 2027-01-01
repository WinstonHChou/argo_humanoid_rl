"""V3.5B isolated contact sensitivities, no change to canonical USD, no controller feedback."""

import argparse
import sys
import tempfile
from pathlib import Path

import gymnasium as gym
import newton
import numpy as np
import torch
import warp as wp
from eval_v33_launch import add_launcher_args, launch_simulation, quat_apply, resolve_task_config, sole_vertices
from identify_v35 import TASK, Recorded, load_log
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager

T = wp.to_torch
# x center, half length; diagnostic regions, not measured EVA cut lines.
PADS = ((-0.0194, 0.013), (0.0296, 0.030), (0.0826, 0.017))
SPLIT = ["pads", "mixed", "narrow", "short", "rock", "combine"]
COMMON = ["base", "soft", "roll", "pitch", "coupled", "play", "all"]


def overlay(source, path):
    stage = Usd.Stage.CreateNew(str(path))
    stage.GetRootLayer().subLayerPaths = [str(Path(source).resolve())]
    for side in ("left", "right"):
        foot = stage.GetPrimAtPath(f"/Robot/{side}_feet")
        (old,) = [
            p
            for p in Usd.PrimRange(foot)
            if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
        ]
        stage.OverridePrim(old.GetPath()).SetActive(False)
        for j, (x, h) in enumerate(PADS):
            box = UsdGeom.Cube.Define(stage, f"{foot.GetPath()}/contact_{j}")
            box.CreateSizeAttr(2.0)
            box.AddTranslateOp().Set(Gf.Vec3d(x, 0, -0.0282))
            box.AddScaleOp().Set(Gf.Vec3f(h, 0.026, 0.003))
            UsdPhysics.CollisionAPI.Apply(box.GetPrim()).CreateCollisionEnabledAttr(True)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/Robot"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.GetRootLayer().Save()


class NewtonPadsManager(NewtonMJWarpManager):
    @classmethod
    def _create_solver(cls, model, solver_cfg):
        body = T(model.shape_body)
        collide = (T(model.shape_flags).int() & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0
        feet = collide & (body >= 0) & ((body % 11 == 5) | (body % 11 == 10))
        assert int(feet.sum()) == 6 * model.world_count
        T(model.mujoco.condim)[feet] = 4
        drag = T(model.shape_material_mu_torsional)
        drag[body < 0] = 0.0005
        vals = torch.empty(model.world_count * 2, device=body.device).uniform_(0.001, 0.014)
        # Original mesh shape order within each world is right, then left.
        drag[feet] = vals[(body[feet].long() // 11) * 2 + (body[feet] % 11 == 5).long()]
        return super()._create_solver(model, solver_cfg)


def patches(solver):
    mj = solver.mj_model
    ids = np.concatenate([np.where(mj.geom_bodyid == body)[0] for body in (6, 11)])
    assert len(ids) in (2, 6) and (mj.geom_condim[ids] == 4).all()
    return ids.reshape(2, -1)


def adjust_ankle(term, mode):
    # Diagnostic effective joint gains, not a claim of measured spring properties.
    if mode in ("roll", "pitch", "play", "coupled", "all", "combine"):
        scale = {"roll": [1.0, 0.6], "pitch": [0.6, 1.0], "play": [1.0, 1.0]}.get(mode, [0.72, 0.62])
        gain = term.bias.new_tensor(scale * 2)
        original = term.apply_actions

        def apply():
            original()
            q = term._asset.data.joint_pos.torch[:, [3, 4, 8, 9]]
            e = term.target[:, [3, 4, 8, 9]] - q
            # Equivalent dead zone in joint space, with bounded pitch/roll cross-coupling.
            correction = e * (1 - gain)
            if mode not in ("roll", "pitch"):
                correction += gain * e.clamp(-0.012, 0.012)
            if mode in ("coupled", "all", "combine"):
                correction = correction + 0.12 * e.reshape(-1, 2, 2).flip(2).reshape(-1, 4) * e.new_tensor(
                    [1.0, 1.0, -1.0, -1.0]
                )
            term.target[:, [3, 4, 8, 9]] -= correction
            term._asset.set_joint_position_target_index(target=term.target, joint_ids=term._joint_ids)

        term.apply_actions = apply


def restart(robot, term, raw, k, hull, seed):
    """Measured pose, approximate measured velocities, uncertain unmeasured root translation."""
    from scipy.spatial.transform import Rotation

    d = robot.data
    n = len(term.bias)
    tensor = term.bias.new_tensor
    assert raw["joint_fresh"][k].all()
    pose = d.default_root_pose.torch.clone()
    pose[:, :2] = d.root_pos_w.torch[:, :2]
    pose[:, 2] = 0.45
    rot = Rotation.from_quat(np.roll(raw["base_quat_wxyz"][k], -1))
    # Align horizontal frame with pre-walk heading (and modeled tether).
    yaw0 = Rotation.from_quat(np.roll(raw["base_quat_wxyz"][179], -1)).as_euler("xyz")[2]
    rot = Rotation.from_euler("z", -yaw0) * rot
    pose[:, 3:] = tensor(rot.as_quat())
    vel = tensor(np.random.default_rng(seed).uniform([-0.05, -0.3, -0.2], [0.4, 0.3, 0.2], size=(n, 3)))
    root = torch.cat((vel, tensor(rot.apply(raw["base_ang_vel"][k])).expand(n, -1)), 1)
    robot.write_joint_state_to_sim_index(
        position=tensor(raw["joint_pos_rad"][k]) - term.bias,
        velocity=tensor(raw["obs"][k, 19:29]).expand(n, -1).contiguous(),
    )
    robot.write_root_link_pose_to_sim_index(root_pose=pose)
    robot.write_root_com_velocity_to_sim_index(root_velocity=root)
    feet = robot.find_bodies(".*_feet")[0]
    assert len(feet) == 2

    def bottom():
        points = d.body_link_pos_w.torch[:, feet, None, :] + quat_apply(
            d.body_link_quat_w.torch[:, feet, None, :], hull[None]
        )
        return points[..., 2].amin((1, 2))

    pose[:, 2] -= bottom()
    robot.write_root_link_pose_to_sim_index(root_pose=pose)
    assert bottom().abs().max() < 0.0001
    term.history = [term._state().clone() for _ in term.history]
    term.encoder[:] = tensor(raw["joint_pos_rad"][k])
    term.extra.zero_()
    term.previous_extra.zero_()
    return vel


@torch.inference_mode()
def run(env, args):
    u = env.unwrapped
    dev = u.device
    n = u.num_envs
    term = u.action_manager.get_term("joint_pos")
    cmd = u.command_manager.get_term("base_velocity")
    d = cmd.robot.data
    solver = u.sim.physics_manager._solver
    m = solver.mjw_model
    ids = patches(solver)
    feet = ids.flatten().tolist()
    print("foot geoms", ids, flush=True)
    fields = {k: T(getattr(m, k)) for k in ("geom_friction", "geom_solref", "geom_solimp", "geom_size", "geom_pos")}
    for k, v in fields.items():
        print(k, v.shape, v[0, [0, *feet]].cpu().numpy(), flush=True)
    # Flush startup mass/material synchronization before comparing matched resets.
    env.reset(seed=args.seed)
    env.step(torch.zeros(n, 10, device=dev))
    orig = {k: v.clone() for k, v in fields.items()}
    fr = fields["geom_friction"]
    mu = torch.tensor([0.4, 0.7, 1.0, 1.4, 1.8], device=dev).repeat_interleave(n // 5)
    raw = load_log(args.log)
    recorded = Recorded(term, torch.tensor(raw["q_applied_rad"], device=dev, dtype=torch.float32))
    term.process_actions = recorded
    stale = torch.tensor(~raw["servo_fresh"], device=dev)
    zeros = torch.zeros(n, 10, device=dev)
    orig_apply = term.apply_actions
    ref = None
    hull = torch.tensor(sole_vertices(), device=dev, dtype=torch.float32)
    if args.split:
        assert np.allclose(fields["geom_pos"][0, ids[0], 0].cpu().numpy(), np.array(PADS)[:, 0], atol=1e-5)
    for mode in args.cases:
        term.apply_actions = orig_apply
        for k, v in fields.items():
            v.copy_(orig[k])
        obs, _ = env.reset(seed=args.seed)
        term.delay.fill_(6)
        adjust_ankle(term, mode)
        static = torch.cat(
            (
                term.bias,
                term.mount,
                term.offset_xy,
                term.weight,
                term.rest,
                term.imu_phase,
                fr[:, ids[:, 0], 1],
                T(m.body_mass)[:, 1:],
            ),
            1,
        ).clone()
        if ref is None:
            ref = static
        torch.testing.assert_close(static, ref, atol=0, rtol=0)
        factors = mu[:, None].repeat(1, len(feet))
        if mode in ("mixed", "combine"):
            factors[:, 2::3] = 0.4
        size = fields["geom_size"]
        pos = fields["geom_pos"]
        if mode in ("narrow", "combine"):
            size[:, feet, 1] = 0.017
        if mode == "short":
            size[:, feet, 0] *= 0.55
        if mode in ("rock", "combine"):
            pos[:, ids[:, [0, 2]].flatten().tolist(), 2] += 0.001
        if mode in ("soft", "all", "combine"):
            selected = [0, *feet] if not args.split else ids[:, :2].flatten().tolist()
            fields["geom_solref"][:, selected, 0] = 0.025
            fields["geom_solref"][:, selected, 1] = 1.0
            fields["geom_solimp"][:, selected, :3] = fr.new_tensor([0.65, 0.93, 0.002])
        expected = {k: v[:, feet].clone() for k, v in fields.items() if k != "geom_friction"}
        failed = torch.zeros(n, dtype=torch.bool, device=dev)
        log = []
        samples = []

        def record(samples=samples):
            if getattr(args, "capture", None) is not None:
                args.capture()
            force = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
            p = d.body_link_pos_w.torch[:, cmd.feet]
            rot = d.body_link_quat_w.torch[:, cmd.feet]
            gap = (p[:, :, None, :] + quat_apply(rot[:, :, None, :], hull[None]))[..., 2].amin(-1)
            samples.append(torch.cat((force, gap, d.root_ang_vel_b.torch), 1))

        start, first, end = (100, 160, 217) if not args.restart else (args.restart, args.restart, 246)
        velocity = restart(cmd.robot, term, raw, start, hull, args.seed) if args.restart else zeros[:, :3]
        for k in range(start, end):
            recorded.k = k
            fr[:, 0, 0] = 0.4
            fr[:, feet, 0] = factors
            if k == first:
                u.recorder_manager.record_post_physics_decimation_step = record
            if k >= first:
                q = d.root_quat_w.torch
                axis = torch.zeros_like(q[:, :3])
                axis[:, 0] = 1
                v = quat_apply(q, axis)
                log.append(
                    torch.cat(
                        (term.encoder, obs["policy"][:, :6], torch.atan2(v[:, 1], v[:, 0])[:, None], failed[:, None]), 1
                    )
                )
            term.stale.copy_(stale[k + 1].expand(n, -1))
            obs, _, done, trunc, _ = env.step(zeros)
            failed |= done | trunc | (d.projected_gravity_b.torch[:, 2] > -0.819152)
            if k in ((238, 240) if args.restart else (180, 192)):
                for key, val in expected.items():
                    torch.testing.assert_close(fields[key][:, feet], val)
                data = solver.mjw_data
                c = data.contact
                count = int(T(data.nacon).item())
                pair = T(c.geom)[:count]
                g = pair.sum(1).long()
                mask = (pair == 0).any(1) & torch.isin(g, g.new_tensor(feet))
                world = T(c.worldid)[:count][mask].long()
                assert len(world) and torch.allclose(T(c.friction)[:count][mask, 0], fr[world, g[mask], 0])
        u.recorder_manager.record_post_physics_decimation_step = lambda: None
        a = torch.stack(log).cpu().numpy()
        b = torch.stack(samples).cpu().numpy()
        assert np.isfinite(a).all() and np.isfinite(b).all() and len(b) == 8 * len(a)
        np.savez_compressed(
            args.out / mode,
            frames=a,
            samples=b,
            static=static.cpu().numpy(),
            mu=mu.cpu().numpy(),
            seed=args.seed,
            first=first,
            velocity=velocity.cpu().numpy(),
        )
        print(mode, "valid", n - a[[-1] if args.restart else [20, 40, 55], :, 17].sum(1), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=151)
    p.add_argument("--split", action="store_true")
    p.add_argument("--restart", type=int, choices=[231, 235])
    p.add_argument("--log", type=Path, default=Path("../../logs/walk_v34g_018_pla.jsonl"))
    p.add_argument("--cases", nargs="+")
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    modes = SPLIT if args.split else COMMON
    args.cases = args.cases or modes
    assert set(args.cases) <= set(modes)
    args.out = Path("outputs/v35b") / str(args.seed)
    if args.restart:
        args.out = args.out / f"restart{args.restart}"
    args.out.mkdir(parents=True, exist_ok=True)
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = 320
    cfg.seed = args.seed
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    cfg.actions.joint_pos.drop_prob = 0.0
    cfg.actions.joint_pos.burst_prob = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        if args.split:
            path = Path(tmp) / "pads.usda"
            overlay(cfg.scene.robot.spawn.usd_path, path)
            cfg.scene.robot.spawn.usd_path = str(path)
            for setting in (cfg.sim.physics,):
                setting.class_type = setting.solver_cfg.class_type = NewtonPadsManager
                setting.solver_cfg.njmax = 384
                setting.solver_cfg.nconmax = 96
        with launch_simulation(cfg, args):
            env = gym.make(TASK, cfg=cfg)
            try:
                run(env, args)
            finally:
                env.close()


if __name__ == "__main__":
    main()
