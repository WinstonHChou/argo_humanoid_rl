"""Frozen G vs support PPO; same world batch and weight draws, no adaptive extension."""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import torch
from capture_v37a import TASK, add_launcher_args, launch_simulation, resolve_task_config, run
from export_onnx import ExportableArgoActor

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--parent", type=Path)
    p.add_argument("--models", nargs="+", default=["source", "6079"])
    p.add_argument(
        "--seeds",
        type=int,
        nargs=1,
        default=[3741],
        help="One seed per process: material and mass are initialized at startup",
    )
    p.add_argument("--output", type=Path, default=Path("outputs/v37b"))
    p.add_argument("--cases", nargs="+", choices=["base", "tail"], default=["base", "tail"])
    p.add_argument("--worlds", type=int, default=4096)
    p.add_argument("--detail", action="store_true")
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = args.worlds
    cfg.seed = args.seeds[0]
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            dev = env.unwrapped.device
            for name in args.models:
                actor = (
                    torch.jit.load("outputs/exported/argo_sim2real_v34g_30hz.jit.pt", map_location=dev).eval()
                    if name == "source"
                    else ExportableArgoActor(
                        torch.load(
                            args.parent if name == "parent" else args.run / f"model_{name}.pt",
                            map_location="cpu",
                            weights_only=False,
                        )["actor_state_dict"]
                    )
                    .to(dev)
                    .eval()
                )
                print("model", name, flush=True)
                for seed in args.seeds:
                    for case in args.cases:
                        run(env, actor, seed, case, args.detail, root=args.output / args.run.name / name)
        finally:
            env.close()
