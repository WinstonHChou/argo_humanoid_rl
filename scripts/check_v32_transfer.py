"""Exercise V3.2 short hardware profiles and save Jetson parity fixtures. No robot IO."""

import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import onnx
import torch
from diagnose_v2_gait import add_launcher_args
from onnx.reference import ReferenceEvaluator

from isaaclab.app import launch_simulation

from isaaclab_tasks.utils import resolve_task_config

import argo_humanoid_rl.tasks  # noqa: F401
from argo_humanoid_rl.tasks.locomotion.mdp.gait import phase_vector

BASE = Path("outputs/exported/argo_sim2real_v32_30hz")
N = 256


@torch.inference_mode()
def check(env, meta):
    u = env.unwrapped
    device = u.device
    model = torch.jit.load(str(BASE.with_suffix(".jit.pt")), map_location=device).eval()
    term = u.action_manager.get_term("joint_pos")
    d = u.scene["robot"].data
    obs, _ = env.reset(seed=151)
    speeds = torch.tensor([0.0, 0.20, 0.25], device=device).repeat_interleave(N)
    records = []
    inputs = []
    outputs = []
    for i in range(600):
        # 60 standing, 30 ramp, 60 plateau, 30 ramp down, rest.
        vx = speeds * (max(0, min(i - 59, 150 - i, 30)) / 30.0)
        tick = torch.where(vx > 0, i - 60, -1)
        x = obs["policy"]
        x[:, 6] = vx
        x[:, 39:] = phase_vector(tick, meta["gait_clock"]["period_steps"])
        action = model(x)
        if i < 210:
            inputs.append(x[::N].clone())
            outputs.append(action[::N].clone())
        obs, _, done, trunc, _ = env.step(action)
        tilt = torch.rad2deg(torch.acos((-d.projected_gravity_b.torch[:, 2]).clamp(-1, 1)))
        records.append(
            torch.stack(
                (
                    done | trunc | (tilt >= 35),
                    tilt,
                    term.saturated,
                    d.root_lin_vel_b.torch[:, 0],
                    d.root_ang_vel_b.torch[:, 2],
                ),
                1,
            )
        )
    a = torch.stack(records).cpu().numpy().reshape(600, 3, N, 5)
    assert np.isfinite(a).all()
    results = {}
    for j, name in enumerate(["stand", "walk020", "walk025"]):
        data = a[:, j]
        failed = data[:, :, 0].astype(bool)
        good = data[:, ~failed.any(0)]
        results[name] = dict(
            survivors_at_2_5_6_20s=[int((~failed[:t].any(0)).sum()) for t in [60, 150, 180, 600]],
            n=N,
            peak_tilt_deg_p95=float(np.percentile(good[:, :, 1].max(0), 95)),
            limited_pct=float(100 * good[:, :, 2].mean()),
            plateau_vx=float(good[90:150, :, 3].mean()),
            final_abs_vx=float(np.abs(good[-90:, :, 3].mean(0)).mean()),
            final_yaw_rms=float(np.sqrt(np.mean(good[-90:, :, 4] ** 2))),
        )
    x = torch.stack(inputs).cpu().numpy().reshape(-1, 41)
    y = torch.stack(outputs).cpu().numpy().reshape(-1, 10)
    ref = ReferenceEvaluator(onnx.load(str(BASE.with_suffix(".onnx")))).run(None, {"obs": x})[0]
    np.testing.assert_allclose(ref, y, atol=1e-4, rtol=1e-5)
    results["onnx_reference_vs_jit_max_abs"] = float(np.abs(ref - y).max())
    np.savez_compressed(BASE.with_suffix(".parity.npz"), obs=x, actions=ref)
    Path("outputs/v32/transfer.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    meta = json.loads(BASE.with_suffix(".json").read_text())
    assert meta["gait_clock"]["period_steps"] == 30 and meta["obs_dim"] == 41
    cfg, _ = resolve_task_config(meta["task"], "rsl_rl_cfg_entry_point")
    cfg.seed = 151
    cfg.scene.num_envs = 3 * N
    cfg.events.push_robot = None
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    with launch_simulation(cfg, args):
        env = gym.make(meta["task"], cfg=cfg)
        try:
            check(env, meta)
        finally:
            env.close()


if __name__ == "__main__":
    main()
