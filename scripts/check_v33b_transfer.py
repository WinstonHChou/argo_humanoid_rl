"""Verify exported 3895 on stand, historical stop and two-second plateau. No robot IO."""

import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import onnx
import torch
from diagnose_v2_gait import add_launcher_args
from export_onnx import ExportableArgoActor
from onnx.reference import ReferenceEvaluator

from isaaclab.app import launch_simulation

from isaaclab_tasks.utils import resolve_task_config

import argo_humanoid_rl.tasks  # noqa: F401
from argo_humanoid_rl.tasks.locomotion.mdp.gait import phase_vector

BASE = Path("outputs/exported/argo_sim2real_v33b_30hz")
N = 256


@torch.inference_mode()
def check(env, meta):
    u = env.unwrapped
    model = torch.jit.load(str(BASE.with_suffix(".jit.pt")), map_location=u.device).eval()
    data = u.scene["robot"].data
    obs, _ = env.reset(seed=151)
    inputs, outputs, failures = [], [], []
    for i in range(720):
        vx = torch.tensor(
            [0.0, *[0.2 * max(0, min(i - 179, stop - i, 30)) / 30 for stop in (270, 300)]], device=u.device
        ).repeat_interleave(N)
        x = obs["policy"]
        x[:, 6] = vx
        x[:, 39:] = phase_vector(torch.where(vx > 0, i - 180, -1), 30)
        action = model(x)
        inputs.append(x[::N].clone())
        outputs.append(action[::N].clone())
        obs, _, done, timeout, _ = env.step(action)
        gravity = data.projected_gravity_b.torch[:, 2]
        failures.append(done | timeout | ~torch.isfinite(gravity) | (gravity > -np.cos(np.deg2rad(35))))
    failed = torch.stack(failures).reshape(720, 3, N).any(0)
    x = torch.stack(inputs).reshape(-1, 41).cpu().numpy()
    y = torch.stack(outputs).reshape(-1, 10).cpu().numpy()
    ckpt = torch.load(meta["source_checkpoint"], map_location="cpu", weights_only=False)
    source = ExportableArgoActor(ckpt["actor_state_dict"]).eval()(torch.from_numpy(x)).numpy()
    ref = ReferenceEvaluator(onnx.load(str(BASE.with_suffix(".onnx")))).run(None, {"obs": x})[0]
    for v in (x, y, source, ref):
        assert np.isfinite(v).all()
    for v in (source, y):
        np.testing.assert_allclose(ref, v, atol=1e-4, rtol=1e-5)
    results = dict(
        samples=len(x),
        profiles=["stand", "historical_020", "extended_020"],
        trials_per_profile=N,
        survivors=(~failed).sum(1).tolist(),
        onnx_vs_source=float(abs(ref - source).max()),
        onnx_vs_jit=float(abs(ref - y).max()),
    )
    np.savez_compressed(BASE.with_suffix(".parity.npz"), obs=x, actions=ref)
    Path("outputs/v33b/transfer.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_launcher_args(parser)
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    meta = json.loads(BASE.with_suffix(".json").read_text())
    assert meta["gait_clock"]["period_steps"] == 30 and meta["obs_dim"] == 41 and meta["iteration"] == 3895
    cfg, _ = resolve_task_config(meta["task"], "rsl_rl_cfg_entry_point")
    cfg.seed = 151
    cfg.episode_length_s = 26.0
    cfg.scene.num_envs = 3 * N
    cfg.events.push_robot = None
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.commands.base_velocity.random_start = False
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    with launch_simulation(cfg, args):
        env = gym.make(meta["task"], cfg=cfg)
        try:
            check(env, meta)
        finally:
            env.close()


if __name__ == "__main__":
    main()
