"""Evaluate V1 or V2 in the same randomized V2 environment, without counting resets as recoveries."""

import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from export_onnx import ExportableArgoActor

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_tasks.utils import resolve_task_config

import argo_humanoid_rl.tasks  # noqa: F401


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--seconds", type=int, default=60)
    p.add_argument("--vx", type=float, default=0.0)
    p.add_argument("--push", action="store_true")
    versions = p.add_mutually_exclusive_group()
    versions.add_argument("--v3", action="store_true", help="Evaluate V3 standing, including its zero phase channels")
    versions.add_argument("--v31", action="store_true", help="Evaluate V3.1 standing")
    versions.add_argument('--v33c',action='store_true',help='Standing under V3.3C load and communication stress')
    p.add_argument("--count", type=int, default=256)
    add_launcher_args(p)
    a = p.parse_args()
    sys.argv = sys.argv[:1]
    if (a.v3 or a.v31 or a.v33c) and a.vx != 0:
        p.error('Use diagnose_v2_gait.py --v3-checkpoint for ramped V3 walking')
    version = '3.3C-Comms' if a.v33c else '3.1' if a.v31 else '3' if a.v3 else '2'
    task = f'ArgoHumanoidRl-Locomotion-Argo-Sim2RealV{version}'
    cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point")
    cfg.seed = 151
    cfg.scene.num_envs = a.count
    cfg.episode_length_s = a.seconds + 2
    if not a.push:
        cfg.events.push_robot = None
    c = cfg.commands.base_velocity
    c.rel_standing_envs = 0.0
    c.ranges.lin_vel_x = (a.vx, a.vx)
    c.ranges.lin_vel_y = c.ranges.ang_vel_z = (0.0, 0.0)
    c.resampling_time_range = (1000.0, 1000.0)
    c.debug_vis = False
    out = Path('outputs/v33c') if a.v33c else Path('outputs') / ('v' + version.replace('.', ''))
    out.mkdir(exist_ok=True, parents=True)
    with launch_simulation(cfg, a):
        env = gym.make(task, cfg=cfg)
        try:
            device = env.unwrapped.device
            model = (
                (
                    torch.jit.load(str(a.model), map_location="cpu")
                    if a.model.name.endswith(".jit.pt")
                    else ExportableArgoActor(
                        torch.load(a.model, weights_only=False, map_location="cpu")["actor_state_dict"]
                    )
                )
                .eval()
                .to(device)
            )
            with torch.inference_mode():
                obs, _ = env.reset(seed=151)
                term = env.unwrapped.action_manager.get_term("joint_pos")
                delay = term.delay.cpu().numpy().copy()
                data = env.unwrapped.scene["robot"].data
                rows = []
                for _ in range(30 * a.seconds):
                    action = model(obs["policy"])
                    obs, _, failed, timeout, _ = env.step(action)
                    tilt = torch.rad2deg(torch.acos((-data.projected_gravity_b.torch[:, 2]).clamp(-1, 1)))
                    rows.append(
                        torch.cat(
                            [
                                data.root_ang_vel_b.torch,
                                data.root_lin_vel_b.torch[:, :1],
                                tilt[:, None],
                                (failed | timeout | (tilt >= 35))[:, None],
                                term.saturated[:, None],
                                action.abs().amax(1, keepdim=True),
                            ],
                            1,
                        )
                    )
                samples = torch.stack(rows).cpu().numpy()
        finally:
            env.close()
    assert np.isfinite(samples).all()
    np.savez_compressed(out / f"{a.name}.npz", samples=samples, delay=delay)
    survived = ~samples[:, :, 5].astype(bool).any(0)
    stats = {
        "model": str(a.model),
        "seconds": a.seconds,
        "vx_cmd": a.vx,
        "push": a.push,
        "n": a.count,
        "survivors": int(survived.sum()),
        "survival": float(survived.mean()),
    }
    for d in (2, 3):
        stats[f"survival_delay_{d}"] = float(survived[delay[:, 0] == d].mean()) if (delay == d).any() else None
    if survived.any():
        s = samples[60:, survived, :]
        z = s[:, :, 2]
        rms = np.sqrt(np.mean(z**2, 0))
        freq = np.fft.rfftfreq(len(z), 1 / 30)
        spec = np.abs(np.fft.rfft(z, axis=0) / len(z)) ** 2
        band = np.sqrt(2 * spec[(freq >= 3) & (freq <= 6)].sum(0))
        stats.update(
            vx=float(s[:, :, 3].mean()),
            yaw_rms=float(np.mean(z**2) ** 0.5),
            yaw_rms_p95=float(np.percentile(rms, 95)),
            tilt_mean=float(s[:, :, 4].mean()),
            tilt_p95=float(np.percentile(s[:, :, 4], 95)),
            yaw_band_rms_p95=float(np.percentile(band, 95)),
            limited_fraction=float(s[:, :, 6].mean()),
            max_action=float(s[:, :, 7].max()),
        )
    print(json.dumps(stats, indent=2))
    (out / f"{a.name}.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
