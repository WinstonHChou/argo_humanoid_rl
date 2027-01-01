"""Offline 60 s standing and six-tick cancellation, reconstructed clock, no robot I/O."""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from eval_v33_launch import MUS, ExportableArgoActor, N, add_launcher_args, launch_simulation, resolve_task_config
from eval_v34b import TASK
from eval_v34b_transfer import prep_length


@torch.inference_mode()
def check(env, path, out, seed):
    u = env.unwrapped
    d = u.scene["robot"].data
    dev = u.device
    actor = (
        ExportableArgoActor(torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]).to(dev).eval()
    )
    assert prep_length(path, actor) == 6
    term = u.action_manager.get_term("joint_pos")
    fr = wp.to_torch(u.sim.physics_manager._solver.mjw_model.geom_friction)
    mu = torch.tensor(MUS, device=dev).repeat_interleave(64).repeat(2)
    obs, _ = env.reset(seed=seed)
    failed = torch.zeros(2 * N, device=dev, dtype=torch.bool)
    log = []
    for i in range(1800):
        fr[:, [0, 6, 11], 0] = mu[:, None]
        x = torch.nn.functional.pad(obs["policy"][:, :39], (0, 4))
        x[:, 6:9] = 0
        if 180 <= i < 186:
            x[N:, 6] = 0.18 * (i - 179) / 30
            x[N:, 41] = (i - 179) / 36
            x[N:, 42] = 1.0
        obs, _, done, trunc, _ = env.step(actor(x))
        tilt = torch.rad2deg(torch.acos((-d.projected_gravity_b.torch[:, 2]).clamp(-1, 1)))
        failed |= done | trunc | (tilt >= 35)
        log.append(torch.stack((tilt, failed, term.saturated, term.stale.sum(1)), 1))
    a = torch.stack(log).cpu().numpy().reshape(1800, 2, N, 4)
    assert np.isfinite(a).all()
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out / f"{path.stem}_stand60_{seed}.npz", frames=a, source=str(path))
    for i, label in enumerate(("stand", "cancel")):
        live = a[-1, i, :, 1] == 0
        print(
            label,
            "survived 24/60s",
            int((a[719, i, :, 1] == 0).sum()),
            int(live.sum()),
            "peak tilt p95",
            np.percentile(a[:, i, live, 0].max(0), 95),
            "limiting",
            a[:, i, live, 2].mean(),
            "burst frames",
            int((a[:, i, :, 3] > 0).sum()),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=327)
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = 2 * N
    cfg.seed = args.seed
    cfg.episode_length_s = 62.0
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.actions.joint_pos.burst_prob = 0.002
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            check(env, args.checkpoint, args.output, args.seed)
        finally:
            env.close()
