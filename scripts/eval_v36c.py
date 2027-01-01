"""Frozen candidate vs source: normal, redirected, source-prepared, abbreviated, and recorded starts."""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from eval_v36b import TASK, add_launcher_args, launch_simulation, load_log, resolve_task_config, trial
from export_onnx import ExportableArgoActor

GROUPS = ("normal", "switch", "handoff", "early", "short")
OUT = Path("outputs/v36c/pilot")


class Branch:
    def __init__(self, policy, source, n):
        self.policy = policy
        self.source = source
        self.n = n
        self.k = -1

    def __call__(self, x):
        self.k += 1
        k = self.k
        n = self.n
        if k < 186:
            x = x.clone()
            if k >= 180:
                x[1::5, 42] = -1.0
                x[2::5, 42] = -1.0
                if k < 184:
                    x[3::5, 42] = -1.0
                if k < 185:
                    x[4::5, 39:] = 0.0
                    x[4::5, 6] = 0.0
            a = self.policy(x)
            assert len(a) == 5 * n
            a[2::5] = self.source(x[2::5].contiguous())
            return a
        return self.policy(x)


def save(path, **kwargs):
    # Keep full dynamic channels but omit unneeded observation samples after launch.
    a = kwargs.pop("frames")
    np.savez(path, frames=a[:, :, :13], imu=a[:40, :, 13:], **kwargs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--models", nargs="+", default=["source", "6079"])
    p.add_argument("--seed", type=int, default=3671)
    p.add_argument("--starts", type=int, nargs="+", default=[0, 186])
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    raw = load_log(Path("../../logs/walk_v34g_018_pla.jsonl"))
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = 1600
    cfg.seed = args.seed
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            dev = env.unwrapped.device
            source = torch.jit.load("outputs/exported/argo_sim2real_v34g_30hz.jit.pt", map_location=dev).eval()
            env.reset(seed=args.seed)
            env.step(torch.zeros(1600, 10, device=dev))
            for name in args.models:
                out = OUT / args.run.name / str(args.seed) / name
                out.mkdir(parents=True, exist_ok=True)
                actor = (
                    source
                    if name == "source"
                    else ExportableArgoActor(
                        torch.load(args.run / f"model_{name}.pt", weights_only=False, map_location="cpu")[
                            "actor_state_dict"
                        ]
                    )
                    .to(dev)
                    .eval()
                )
                print("evaluating", name, flush=True)
                for start in args.starts:
                    trial(
                        env,
                        actor if start else Branch(actor, source, 320),
                        args.seed,
                        raw,
                        start,
                        270,
                        out,
                        False,
                        reference_actor=name == "source",
                        save=save,
                    )
        finally:
            env.close()
