"""Offline contract check: reconstruct new actor inputs from command and reset alone."""

import argparse
import sys

import gymnasium as gym
import numpy as np
import torch
from eval_v33_launch import ExportableArgoActor, add_launcher_args, launch_simulation, resolve_task_config

TASK = "ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.4C"


@torch.inference_mode()
def check(env, actor, prep=9):
    obs, _ = env.reset(seed=917)
    n = env.unwrapped.num_envs
    age = np.full(n, -1)
    worst = 0.0
    starts = 0
    stops = 0
    reset = np.ones(n, dtype=bool)
    for _ in range(460):
        x = obs["policy"]
        assert x.shape == (n, 43) and obs["critic"].shape == (n, 46)
        walking = x[:, 6].cpu().numpy() > 0
        stops += int(((age >= 0) & ~walking & ~reset).sum())
        age[reset] = -1
        age = np.where(walking, age + 1, -1)
        starts += int((age == 0).sum())
        phase = np.maximum(age - prep, 0) % 30 * 2 * np.pi / 30
        channels = np.stack(
            (
                np.sin(phase) * (age >= prep),
                np.cos(phase) * (age >= prep),
                np.clip((age + 1) / (prep + 30), 0.0, 1.0),
                (age >= 0) & (age < prep),
            ),
            axis=1,
        )
        delta = abs(x[:, 39:].cpu().numpy() - channels).max()
        worst = max(worst, float(delta))
        assert delta < 1e-6, (age, x[:, 39:], channels)
        torch.testing.assert_close(x[:, 39:], obs["critic"][:, 42:])
        obs, _, done, trunc, _ = env.step(actor(x))
        reset = (done | trunc).cpu().numpy()
    print("decisions", n * 460, "starts", starts, "ordinary stops", stops, "max_abs", worst)
    assert starts >= n and stops > 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument(
        "--stage", choices=["C", "D-Dynamic", "E-Margin", "E-Compact", "F-Reserve", "G-Cushion"], default="C"
    )
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    task = TASK[:-1] + args.stage
    cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = 64
    cfg.seed = 917
    cfg.commands.base_velocity.rel_standing_envs = 0.0
    assert not cfg.commands.base_velocity.random_start
    with launch_simulation(cfg, args):
        env = gym.make(task, cfg=cfg)
        try:
            actor = (
                ExportableArgoActor(
                    torch.load(args.checkpoint, weights_only=False, map_location="cpu")["actor_state_dict"]
                )
                .to(env.unwrapped.device)
                .eval()
            )
            check(env, actor, 9 if args.stage == "C" else 6)
        finally:
            env.close()


if __name__ == "__main__":
    main()
