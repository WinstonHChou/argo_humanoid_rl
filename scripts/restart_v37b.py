"""Local sensitivity from the two physical second cycles. Not a continuous qualification."""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from eval_v36b import TASK, add_launcher_args, launch_simulation, resolve_task_config, trial
from eval_v36c import save
from export_onnx import ExportableArgoActor
from report_v36a import physical
from report_v36b import outcomes


def recorded(label):
    rows = physical(f"walk_{label}_018_pla")
    return {
        k: np.array([r[k] for r in rows])
        for k in (
            "joint_fresh",
            "joint_pos_rad",
            "obs",
            "q_applied_rad",
            "base_ang_vel",
            "base_quat_wxyz",
            "raw_action",
        )
    }


def run(env, args):
    device = env.unwrapped.device
    env.reset(seed=args.seed)
    env.step(torch.zeros(640, 10, device=device))
    base = {}
    for name in args.models:
        actor = (
            torch.jit.load("outputs/exported/argo_sim2real_v34g_30hz.jit.pt", map_location=device).eval()
            if name == "source"
            else ExportableArgoActor(
                torch.load(
                    args.parent if name == "parent" else args.run / f"model_{name}.pt",
                    map_location="cpu",
                    weights_only=False,
                )["actor_state_dict"]
            )
            .to(device)
            .eval()
        )
        for label in ("v34g", "adaptive5920"):
            raw = recorded(label)
            for start in args.starts:
                out = (
                    args.output
                    / ("broad" if args.broad else "restarts")
                    / args.run.name
                    / str(args.seed)
                    / label
                    / name
                )
                out.mkdir(parents=True, exist_ok=True)
                trial(
                    env,
                    actor,
                    args.seed,
                    raw,
                    start,
                    270,
                    out,
                    not args.broad,
                    reference_actor=name == "source",
                    save=save,
                )
                with np.load(out / f"{start}_270.npz") as f:
                    a = f["frames"]
                    s = f["static"]
                    key = (label, start)
                    if name == args.models[0]:
                        base[key] = s
                    np.testing.assert_allclose(s, base[key], rtol=0, atol=1e-6)
                alive, quiet, yaw = outcomes(a)
                delta = yaw - yaw[0]
                valid = a[245 - start, :, 6] == 0
                print(
                    "result",
                    label,
                    start,
                    name,
                    "alive quiet valid245 neg20 p95 abs yaw shift through245",
                    alive.sum(),
                    quiet.sum(),
                    valid.sum(),
                    sum(valid & (delta[245 - start] < -20)),
                    np.percentile(np.abs(delta[: 246 - start, valid]).max(0), 95).round(2),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--models", nargs="+", default=["source", "6000", "6040", "6079"])
    p.add_argument("--seed", type=int, default=3761)
    p.add_argument("--starts", nargs="+", type=int, choices=(186, 224, 231), default=[224, 231])
    p.add_argument("--broad", action="store_true")
    p.add_argument("--output", type=Path, default=Path("outputs/v37b"))
    p.add_argument("--parent", type=Path)
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    assert "parent" not in args.models or args.parent is not None
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = 640
    cfg.seed = args.seed
    cfg.actions.joint_pos.tether = False
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            run(env, args)
        finally:
            env.close()
