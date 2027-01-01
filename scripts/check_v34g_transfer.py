"""Generate V3.4G 5920 parity fixtures from the exported JIT in nominal V3.4B physics."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import onnx
import torch
from eval_v33_launch import ExportableArgoActor, add_launcher_args, launch_simulation, resolve_task_config
from eval_v34b import TASK
from onnx.reference import ReferenceEvaluator

from argo_humanoid_rl.tasks.locomotion.config.argo.v34c_cfg import startup_channels

BASE = Path("outputs/exported/argo_sim2real_v34g_30hz")
SHA = "0a1307856dc0459b18b812a08a438e614e067d4a9d5efb4cf26a40cf928bb6d8"
N = 256


@torch.inference_mode()
def check(env, *, compliance=False):
    base = Path("outputs/exported/argo_sim2real_v37e_6199_30hz") if compliance else BASE
    expected = "d4d92e47100dbdc9678c398e1f513c8457c879bf1f165cfd6edbb936cdbce83b" if compliance else SHA
    meta = json.loads(base.with_suffix(".json").read_text())
    path = Path(meta["source_checkpoint"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["source_sha256"] == expected
    assert meta["iteration"] == (6199 if compliance else 5920)
    assert meta["obs_dim"] == 43 and meta["gait_clock"]["preparation_steps"] == 6
    u = env.unwrapped
    dev = u.device
    data = u.scene["robot"].data
    model = torch.jit.load(str(base.with_suffix(".jit.pt")), map_location=dev).eval()
    obs, _ = env.reset(seed=1063)
    age = torch.full((4 * N,), -1, dtype=torch.long, device=dev)
    failed = torch.zeros_like(age, dtype=torch.bool)
    inputs = []
    actions = []
    for i in range(720):

        def ramp(end, i=i):
            return 0.18 * max(0, min(i - 179, end - i, 30)) / 30

        vx = torch.tensor([0.0, ramp(270), ramp(480), ramp(270) if i < 186 else 0.0], device=dev).repeat_interleave(N)
        age = torch.where(vx > 0, age + 1, -1)
        x = torch.cat((obs["policy"][:, :39], startup_channels(age, torch.zeros_like(age), 6)), 1)
        x[:, 6] = vx
        y = model(x)
        inputs.append(x.clone())
        actions.append(y.clone())
        obs, _, done, trunc, _ = env.step(y)
        g = data.projected_gravity_b.torch[:, 2]
        failed |= done | trunc | ~torch.isfinite(g) | (g >= -np.cos(np.deg2rad(35)))
    ok = (~failed).reshape(4, N)
    assert ok.any(1).all()
    ids = ok.int().argmax(1) + torch.arange(4, device=dev) * N
    x = torch.stack(inputs)[:, ids].reshape(-1, 43).cpu().numpy()
    y = torch.stack(actions)[:, ids].reshape(-1, 10).cpu().numpy()
    source = (
        ExportableArgoActor(torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"])
        .eval()(torch.from_numpy(x))
        .numpy()
    )
    ref = ReferenceEvaluator(onnx.load(str(base.with_suffix(".onnx")))).run(None, {"obs": x})[0]
    for v in (x, y, source, ref):
        assert np.isfinite(v).all()
    for v in (ref, y):
        np.testing.assert_allclose(v, source, rtol=0, atol=1e-5)
    np.testing.assert_allclose(x[4:, 29:39], y[:-4].clip(-4, 4), atol=1e-6, rtol=0)
    np.savez_compressed(base.with_suffix(".parity.npz"), obs=x, actions=source)
    results = dict(
        samples=len(x),
        profiles=["stand", "short_018", "extended_018", "cancel_after_six"],
        seed=1063,
        trials_per_profile=N,
        survivors=ok.sum(1).tolist(),
        fixture_world_ids=ids.tolist(),
        onnx_vs_source=float(abs(ref - source).max()),
        jit_vs_source=float(abs(y - source).max()),
    )
    out = Path("outputs/v37e/transfer" if compliance else "outputs/v34g/transfer")
    out.mkdir(exist_ok=True, parents=True)
    (out / "transfer.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v37e", action="store_true", help="Check the experimental fixed-clock V3.7E 6199 export")
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.seed = 1063
    cfg.scene.num_envs = 4 * N
    cfg.episode_length_s = 26.0
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            check(env, compliance=args.v37e)
        finally:
            env.close()
