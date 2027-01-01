"""Paired preparation interventions from the same recorded onset, G 5920 only."""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from eval_v36b import TASK, add_launcher_args, launch_simulation, load_log, resolve_task_config, startup_channels, trial
from eval_v36d import AdaptiveBranch

OUT = Path("outputs/v36e")


class Probe(AdaptiveBranch):
    def __init__(self, actor, mode, start, raw, device):
        super().__init__(actor, actor, mode, start, raw, device)
        self.history = []

    def __call__(self, x):
        k = self.k + 1
        if 186 <= k <= 210:
            self.history.append(x[:, :29].clone())
        if 186 <= k < 270:
            if self.mode.startswith("tree"):
                from fit_v36e import decide

                decide(self, k, x)
            else:
                self.extra.fill_(int(self.mode[1:]))
            t = (self.z + k - 180 - self.extra).clamp_min(5)
            x[:, 39:] = startup_channels(t, self.z, 6)
            if self.mode.startswith("s"):
                x[:, 6] = torch.minimum(x[:, 6], 0.006 * (t + 1))
        self.k = k
        return self.policy(x)

    def store(self, path, **kwargs):
        np.savez(path, delay=self.extra.cpu().numpy(), obs=torch.stack(self.history).cpu().numpy(), **kwargs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", default=["d9", "d12", "d15", "d18", "d21", "d6", "s9", "s15"])
    p.add_argument("--seed", type=int, default=3691)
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
                out = OUT / ("grounded" if args.grounded else "broad") / str(args.seed) / name
                out.mkdir(parents=True, exist_ok=True)
                policy = Probe(source, name, 186, raw, dev)
                print(name, flush=True)
                trial(
                    env,
                    policy,
                    args.seed,
                    raw,
                    186,
                    270,
                    out,
                    args.grounded,
                    reference_actor=name == "d0",
                    save=policy.store,
                )
        finally:
            env.close()
