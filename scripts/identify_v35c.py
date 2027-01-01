"""Isolate inertial changes using temporary USD layers; never change source assets."""

import argparse
import sys
import tempfile
from pathlib import Path

import gymnasium as gym
import numpy as np
import warp as wp
from audit_v35c import ROOT, cad, solver, usd, whole
from identify_v35b import TASK, add_launcher_args, launch_simulation, resolve_task_config, run
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

CASES = {
    "fixed": ("usd", 0.01),
    "native": ("native", 0.01),
    "dense": ("dense", 0.01),
    "equal": ("equal", 0.01),
    "half": ("usd", 0.005),
    "quarter": ("usd", 0.0025),
    "ankles": ("usd", 0.0025),
    "combined": ("equal", 0.005),
}


ISOLATED = ("cross", "shin_z", "intermediate", "together")
CASES.update({name: (name, 0.01) for name in ISOLATED})


def model(kind):
    if kind in ISOLATED:
        bodies = usd()
        for name, (mass, _, tensor, _) in cad().items():
            w, c, h, o = bodies[name]
            scaled = tensor * (w / mass)
            if kind in ("cross", "together"):
                h = h + scaled - np.diag(np.diag(scaled))
            if name.endswith("_shank") and kind in ("shin_z", "together"):
                h[2, 2] = scaled[2, 2]
            if name.endswith("_ankle") and kind in ("intermediate", "together"):
                h = scaled
            eig = np.linalg.eigvalsh(h)
            assert eig[0] > 0 and eig[2] <= eig[:2].sum()
            bodies[name] = (w, c, h, o)
        return bodies
    if kind == "usd":
        return usd()
    bodies = cad(steel=kind != "native", pla=True)
    if kind == "equal":
        # Same total as fixed USD. Residual placed proportionally throughout torso, not a wiring estimate.
        m, c, i, o = bodies["torso"]
        target = m + whole(usd())[0] - whole(bodies)[0]
        bodies["torso"] = (target, c, i * target / m, o)
    return bodies


def overlay(source, path, bodies):
    s = Usd.Stage.CreateNew(str(path))
    s.GetRootLayer().subLayerPaths = [str(Path(source).resolve())]
    s.SetDefaultPrim(s.GetPrimAtPath("/Robot"))
    UsdGeom.SetStageMetersPerUnit(s, 1.0)
    UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z)
    for name, (mass, com, inertia, _) in bodies.items():
        api = UsdPhysics.MassAPI(s.GetPrimAtPath("/Robot/" + name))
        d, r = np.linalg.eigh(inertia)
        r[:, 2] *= np.linalg.det(r)
        q = Rotation.from_matrix(r).as_quat()
        api.GetMassAttr().Set(mass)
        api.GetCenterOfMassAttr().Set(Gf.Vec3f(*com.tolist()))
        api.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*d.tolist()))
        api.GetPrincipalAxesAttr().Set(Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3].tolist())))
    s.GetRootLayer().Save()


def verify(u, bodies, armature):
    sim = u.sim.physics_manager._solver
    m = sim.mjw_model
    z = {
        k: wp.to_torch(getattr(m, k)).cpu().numpy()
        for k in ("body_mass", "body_ipos", "body_inertia", "body_iquat", "body_pos", "dof_armature")
    }
    z.update(names=u.scene["robot"].body_names, parents=sim.mj_model.body_parentid)
    np.testing.assert_allclose(z["dof_armature"][:, 6:], np.broadcast_to(armature, (u.num_envs, 10)), atol=1e-8)
    for key in ("body_mass", "body_ipos", "body_inertia", "body_iquat"):
        np.testing.assert_allclose(z[key], np.broadcast_to(z[key][0], z[key].shape), atol=1e-9)
    for key, (m, c, i, _) in solver(z, 0).items():
        w, p, h, _ = bodies[key]
        print(key, m, np.linalg.norm(h - i) / np.linalg.norm(h))
        np.testing.assert_allclose(m, w, rtol=1e-5)
        np.testing.assert_allclose(c, p, atol=1e-7)
        assert np.linalg.norm(h - i) / np.linalg.norm(h) < 1e-3, key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=CASES)
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    args.split = False
    args.restart = None
    args.log = Path("../../logs/walk_v34g_018_pla.jsonl")
    args.cases = [args.case]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = 320
    cfg.seed = 151
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    cfg.actions.joint_pos.drop_prob = 0.0
    cfg.actions.joint_pos.burst_prob = 0.0
    kind, arm = CASES[args.case]
    bodies = model(kind)
    cfg.events.add_base_mass = None
    cfg.events.pla_mass = None
    for k, v in cfg.scene.robot.actuators.items():
        v.armature = 0.01 if args.case == "ankles" and k != "ankles" else arm
    expected = ([0.01] * 3 + [arm] * 2) * 2 if args.case == "ankles" else [arm] * 10
    with tempfile.TemporaryDirectory() as tmp:
        if kind != "usd":
            path = Path(tmp) / "inertial.usda"
            overlay(cfg.scene.robot.spawn.usd_path, path, bodies)
            cfg.scene.robot.spawn.usd_path = str(path)
        with launch_simulation(cfg, args):
            env = gym.make(TASK, cfg=cfg)
            try:
                for args.seed in (151, 284):
                    args.out = ROOT / str(args.seed)
                    args.out.mkdir(exist_ok=True, parents=True)
                    run(env, args)
                    verify(env.unwrapped, bodies, expected)
            finally:
                env.close()
    print("verified", args.case)


if __name__ == "__main__":
    main()
