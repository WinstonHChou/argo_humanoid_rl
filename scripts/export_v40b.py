"""Pinned experimental V4.0B export. Both direction graphs use physical observations and actions."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import onnx
import torch
import yaml
from eval_v40a import TASK, add_launcher_args, launch_simulation, mirror, resolve_task_config, startup_channels
from export_onnx import CANONICAL_JOINT_NAMES, DEFAULT_JOINT_POS, ExportableArgoActor
from onnx.reference import ReferenceEvaluator

CK = Path("logs/rsl_rl/argo_sim2real_v40b_settle/2026-12-16_23-47-31_square/model_498.pt")
SHA = "b41e1b3e4da9428d9a772b1dad2982b8b4ce9d055435467261ae3e90f7fdd0a0"
OUT = Path("outputs/exported/argo_v40b_498_experimental")
N = 128


class Right(torch.nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor
        idx = list(range(43))
        sign = [1.0] * 43
        for j in (0, 2, 4, 7, 8, 39, 40, 42):
            sign[j] = -1.0
        swap = [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]
        flip = [1.0, -1.0, 1.0, 1.0, -1.0] * 2
        for j in (9, 19, 29):
            idx[j : j + 10] = [j + i for i in swap]
            sign[j : j + 10] = flip
        for name, val in [("idx", idx), ("sign", sign), ("swap", swap), ("flip", flip)]:
            self.register_buffer(name, torch.tensor(val))

    def forward(self, obs):
        canonical = obs.index_select(1, self.idx) * self.sign
        return self.actor(canonical).index_select(1, self.swap) * self.flip


def export():
    if hashlib.sha256(CK.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected source")
    ck = torch.load(CK, map_location="cpu", weights_only=False)
    actor = ExportableArgoActor(ck["actor_state_dict"]).eval()
    cfg = yaml.load((CK.parent / "params/env.yaml").read_text(), Loader=yaml.BaseLoader)
    command = cfg["commands"]["base_velocity"]
    assert ck["iter"] == 498 and actor.obs_dim == 43 and actor.action_dim == 10 and actor.has_normalizer
    assert command["class_type"].endswith("v40b_cfg:SettleCommand") and list(
        map(float, command["ranges"]["lin_vel_y"])
    ) == [0.04, 0.04]
    assert cfg["observations"]["policy"]["phase"]["func"].endswith("v34c_cfg:startup_obs")
    assert float(cfg["actions"]["joint_pos"]["scale"]) == 0.25 and int(cfg["decimation"]) == 8
    OUT.mkdir(exist_ok=False, parents=True)
    torch.manual_seed(4040)
    x = torch.randn(512, 43)
    dummy = torch.zeros(1, 43)
    models = {}
    for name, model in [("left", actor), ("right", Right(actor).eval())]:
        base = OUT / f"argo_v40b_498_{name}_30hz"
        path = base.with_suffix(".onnx")
        jit = base.with_suffix(".jit.pt")
        torch.onnx.export(
            model,
            dummy,
            str(path),
            opset_version=17,
            input_names=["obs"],
            output_names=["actions"],
            dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
            dynamo=False,
        )
        onnx.checker.check_model(onnx.load(str(path)))
        torch.jit.trace(model, dummy).save(str(jit))
        with torch.no_grad():
            expected = actor(x) if name == "left" else mirror(actor(mirror(x)))
            torch.testing.assert_close(model(x), expected, rtol=0, atol=1e-6)
            models[name] = dict(
                onnx_file=path.name,
                torchscript_file=jit.name,
                reflection_embedded=name == "right",
                vy_m_s=0.04 if name == "left" else -0.04,
                zero_obs_action=model(dummy)[0].tolist(),
            )
    meta = dict(
        contract="argo.v40b.498.fixed.side.v1",
        task="ArgoHumanoidRl-Locomotion-Argo-Sim2RealV4.0B-Settle",
        status="experimental; offline only; no physical qualification",
        iteration=498,
        source_checkpoint=str(CK),
        source_sha256=SHA,
        models=models,
        control_hz=30,
        dt=1 / 30,
        obs_dim=43,
        action_dim=10,
        obs_normalized_in_graph=True,
        opset=17,
        obs_layout={
            "0:3": "body gyro FLU rad/s",
            "3:6": "projected gravity, upright [0,0,-1]",
            "6:9": "[0, signed vy m/s, 0]",
            "9:19": "q measured minus default (rad)",
            "19:29": "joint velocity rad/s",
            "29:39": "previous clipped physical actions, zero at initialization only",
            "39:43": "physical [sin,cos,progress,preparation] from side_clock.py",
        },
        joint_names=CANONICAL_JOINT_NAMES,
        default_joint_pos_list=[DEFAULT_JOINT_POS[j] for j in CANONICAL_JOINT_NAMES],
        action_clip=4.0,
        action_scale=0.25,
        hardware_limits=dict(
            max_step_rad=0.35, command_time_ms=0, ankle_projection="CAD + EEPROM radial, 14 iterations"
        ),
        gait_clock=dict(
            period_steps=30,
            preparation_steps=6,
            progress_steps=36,
            active_when="vy != 0",
            reset_when="vy == 0",
            initial_hold_steps=180,
            ramp_steps=30,
            cycles=4,
            phase_offset={"left": 0, "right": 15},
            preparation_sign={"left": 1, "right": -1},
            reset_action_history_on_stop=False,
            adaptive=False,
        ),
        parity_file="parity.npz",
    )
    (OUT / "policy.json").write_text(json.dumps(meta, indent=2) + "\n")
    return actor, models


@torch.inference_mode()
def fixtures(env, actor, models):
    u = env.unwrapped
    dev = u.device
    obs, _ = env.reset(seed=4040)
    data = u.scene["robot"].data
    left, right = [torch.jit.load(str(OUT / m["torchscript_file"]), map_location=dev).eval() for m in models.values()]
    direction = torch.tensor([1, 1, -1, -1], device=dev).repeat_interleave(N)
    offset = (direction < 0).long() * 15
    goal = torch.tensor([0.0, 0.04, 0.0, -0.04], device=dev).repeat_interleave(N)
    age = torch.full_like(direction, -1)
    bad = age > 0
    xs = []
    ys = []
    for i in range(420):
        vy = goal * (max(0, min(i - 179, 306 - i, 30)) / 30)
        age = torch.where(vy != 0, age + 1, -1)
        x = torch.cat((obs["policy"][:, :39], startup_channels(age, offset, 6)), 1)
        x[:, 6:9] = 0
        x[:, 7] = vy
        y = torch.cat((left(x[: 2 * N]), right(x[2 * N :])), 0)
        xs.append(x)
        ys.append(y)
        obs, _, done, trunc, _ = env.step(y)
        z = data.projected_gravity_b.torch[:, 2]
        bad |= done | trunc | ~torch.isfinite(z) | (z >= -np.cos(np.deg2rad(35)))
    ok = (~bad).reshape(4, N)
    assert ok.any(1).all()
    ids = ok.int().argmax(1) + torch.arange(4, device=dev) * N
    x = torch.stack(xs)[:, ids].cpu()
    y = torch.stack(ys)[:, ids].cpu()
    expected = torch.empty_like(y)
    results = dict(
        seed=4040,
        trials_per_profile=N,
        profiles=["left_stand", "left_walk", "right_stand", "right_walk"],
        survivors=ok.sum(1).tolist(),
        world_ids=ids.tolist(),
        samples=1680,
    )
    for j, (name, m) in enumerate(models.items()):
        sl = slice(2 * j, 2 * j + 2)
        v = x[:, sl].reshape(-1, 43)
        source = mirror(actor(mirror(v))) if j else actor(v)
        expected[:, sl] = source.reshape(420, 2, 10)
        ref = ReferenceEvaluator(onnx.load(str(OUT / m["onnx_file"]))).run(None, {"obs": v.numpy()})[0]
        np.testing.assert_allclose(ref, source.numpy(), rtol=0, atol=1e-5)
        results[name + "_onnx_error"] = float(abs(ref - source.numpy()).max())
    torch.testing.assert_close(y, expected, atol=1e-5, rtol=0)
    torch.testing.assert_close(x[1:, :, 29:39], expected[:-1].clamp(-4, 4), atol=1e-5, rtol=0)
    results["jit_error"] = float(abs(y - expected).max())
    np.savez_compressed(OUT / "parity.npz", obs=x.numpy(), actions=expected.numpy())
    (OUT / "transfer.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    torch.set_num_threads(1)
    actor, models = export()
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.seed = 4040
    cfg.scene.num_envs = N * 4
    cfg.episode_length_s = 16.0
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            fixtures(env, actor, models)
        finally:
            env.close()
