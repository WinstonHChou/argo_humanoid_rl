"""Adaptive onset ablation, no hardware or deployment changes."""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import torch
from eval_v36b import TASK, add_launcher_args, launch_simulation, load_log, resolve_task_config, startup_channels, trial
from eval_v36c import Branch, save
from export_onnx import ExportableArgoActor

from argo_humanoid_rl.tasks.locomotion.config.argo.v36d_cfg import Timing

OUT = Path("outputs/v36d/screen")


class AdaptiveBranch(Branch):
    def __init__(self, actor, source, mode, start, raw, device):
        super().__init__(actor, source, 320)
        self.mode = mode
        self.k = start - 1
        self.z = torch.zeros(1600, dtype=torch.long, device=device)
        self.timer = Timing(self.z.float())
        self.extra = self.z.clone()
        for j in range(180, start):
            self.timer.update(
                self.z + j - 180,
                self.z,
                torch.as_tensor(raw["obs"][j, :3], device=device, dtype=torch.float32).expand(1600, -1),
            )

    def __call__(self, x):
        k = self.k + 1
        if 180 <= k < 270:
            age = self.z + (k - 180)
            t = self.timer.update(age, self.z, x[:, :3])
            if self.mode == "nine":
                self.extra.fill_(9)
                t = torch.where(age < 6, age, (age - 9).clamp_min(5))
                x[:, 39:] = startup_channels(t, self.z, 6)
            if self.mode == "adaptive":
                x[:, 39:] = startup_channels(t, self.z, 6)
                self.extra.copy_(self.timer.delay)
        return super().__call__(x)

    def store(self, path, **kwargs):
        save(path, delay=self.extra.cpu().numpy(), **kwargs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--models", nargs="+", default=["source", "timer", "6039", "fixed6039"])
    p.add_argument("--seed", type=int, default=3681)
    p.add_argument("--starts", type=int, nargs="+", default=[0, 186])
    p.add_argument("--grounded", action="store_true")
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
                out = OUT / (args.run.name + ("_grounded" if args.grounded else "")) / str(args.seed) / name
                out.mkdir(parents=True, exist_ok=True)
                mode = "fixed" if name == "source" or name.startswith("fixed") else "adaptive"
                if name == "nine":
                    mode = "nine"
                ck = name.removeprefix("fixed")
                actor = (
                    source
                    if name in ("source", "timer", "nine")
                    else ExportableArgoActor(
                        torch.load(args.run / f"model_{ck}.pt", weights_only=False, map_location="cpu")[
                            "actor_state_dict"
                        ]
                    )
                    .to(dev)
                    .eval()
                )
                print("evaluating", name, flush=True)
                for start in args.starts:
                    policy = AdaptiveBranch(actor, source, mode, start, raw, dev)
                    trial(
                        env,
                        policy,
                        args.seed,
                        raw,
                        start,
                        270,
                        out,
                        args.grounded,
                        reference_actor=name == "source",
                        save=policy.store,
                    )
        finally:
            env.close()
