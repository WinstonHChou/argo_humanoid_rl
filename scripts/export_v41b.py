"""Pinned native B200 right-support export. No hardware access or generic walking export."""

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
from eval_v41 import TASK, ExportableArgoActor, add_launcher_args, launch_simulation, probe, resolve_task_config
from export_onnx import CANONICAL_JOINT_NAMES, DEFAULT_JOINT_POS
from onnx.reference import ReferenceEvaluator

CK = Path("logs/rsl_rl/argo_sim2real_v41b_planted/2026-12-18_23-12-18_planted/model_200.pt")
SHA = "4078316b51c34f1617deb9b60568244490aa179b0683c22ffc0e5c09918bba64"
OUT = Path("outputs/exported/argo_v41b_200_experimental")
BASE = "argo_v41b_200_right_support_30hz"
CONTRACT = "argo.v41b.200.support.right.v1"
SEED = 4141
N = 128


def export(*, checkpoint=CK, digest=SHA, output=OUT, base=BASE, contract=CONTRACT, iteration=200, reversal=False):
    if not reversal and (checkpoint, digest, contract, iteration) != (CK, SHA, CONTRACT, 200):
        raise ValueError("Expected pinned B200")
    return _native_export(checkpoint, digest, output, base, contract, iteration, reversal)


def _native_export(CK, SHA, OUT, BASE, CONTRACT, iteration, reversal):
    if hashlib.sha256(CK.read_bytes()).hexdigest() != SHA:
        raise ValueError("Wrong checkpoint")
    ck = torch.load(CK, map_location="cpu", weights_only=False)
    state = ck["actor_state_dict"]
    actor = ExportableArgoActor(state).eval()
    cfg = yaml.load((CK.parent / "params/env.yaml").read_text(), Loader=yaml.BaseLoader)
    cmd = cfg["commands"]["base_velocity"]
    assert ck["iter"] == iteration and actor.obs_dim == 43 and actor.action_dim == 10 and actor.has_normalizer
    if reversal:
        assert cmd["class_type"].endswith("v42b_cfg:ReversalCommand")
        assert cfg["actions"]["joint_pos"]["class_type"].endswith("v42b_cfg:ReversalAction")
        assert f"argo.v42b.{iteration}.support.right.v1" == CONTRACT
    else:
        assert cmd["class_type"].endswith("v41b_cfg:PlantedCommand")
    assert list(map(float, cmd["ranges"]["lin_vel_y"])) == ([-0.2, 0.0] if reversal else [-0.6, 0.6])
    assert (
        float(cfg["actions"]["joint_pos"]["scale"]) == 0.25
        and int(cfg["decimation"]) == 8
        and float(cfg["sim"]["dt"]) == 1 / 240
    )
    OUT.mkdir(parents=True, exist_ok=False)
    dummy = torch.zeros(1, 43)
    path = OUT / (BASE + ".onnx")
    jit = OUT / (BASE + ".jit.pt")
    torch.onnx.export(
        actor,
        dummy,
        str(path),
        opset_version=17,
        input_names=["obs"],
        output_names=["actions"],
        dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
        dynamo=False,
    )
    graph = onnx.load(str(path))
    onnx.helper.set_model_props(graph, {"contract": CONTRACT, "source_sha256": SHA})
    onnx.checker.check_model(graph)
    onnx.save(graph, str(path))
    torch.jit.trace(actor, dummy).save(str(jit))
    meta = dict(
        contract=CONTRACT,
        iteration=iteration,
        task="ArgoHumanoidRl-Locomotion-Argo-Sim2Real" + ("V4.2B-Reversal" if reversal else "V4.1B-Planted"),
        status="experimental identification only; no physical qualification",
        source_checkpoint=str(CK),
        source_sha256=SHA,
        onnx_file=path.name,
        torchscript_file=jit.name,
        onnx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        opset=17,
        obs_normalized_in_graph=True,
        control_hz=30,
        dt=1 / 30,
        obs_dim=43,
        action_dim=10,
        direction="right_support",
        reflection_embedded=False,
        external_reflection=False,
        gait_clock=False,
        obs_layout={
            "0:3": "FLU body gyro rad/s",
            "3:6": "projected gravity upright [0,0,-1]",
            "6:9": "[0,s,0], dimensionless support request, NOT velocity",
            "9:19": "q measured minus default rad",
            "19:29": "measured joint velocity rad/s",
            "29:39": "previous physical action clipped to +/-4, initialized to zero once",
            "39:43": "four exact zeros throughout",
        },
        joint_names=CANONICAL_JOINT_NAMES,
        default_joint_pos_list=[DEFAULT_JOINT_POS[j] for j in CANONICAL_JOINT_NAMES],
        action_clip=4.0,
        action_scale=0.25,
        hardware_limits=dict(
            max_step_rad=0.35, command_time_ms=0, ankle_projection="CAD + EEPROM radial, 14 iterations"
        ),
        profiles=["stand", "right60"],
        right60=dict(
            target_s=-0.2,
            intended_right_share=0.6,
            initial_steps=180,
            ramp_steps=60,
            hold_steps=90,
            return_steps=60,
            settle_steps=150,
            shape="smoothstep",
            total_steps=540,
            reset_history_on_zero=False,
        ),
        zero_obs_action=actor(dummy)[0].tolist(),
        parity_file="parity.npz",
        streams=["stand", "right60", "stand", "right60"],
    )
    (OUT / "policy.json").write_text(json.dumps(meta, indent=2) + "\n")
    return state


@torch.inference_mode()
def fixtures(env, state, *, output=OUT, base=BASE, seed=SEED):
    OUT, BASE, SEED = output, base, seed
    dev = env.unwrapped.device
    obs, _ = env.reset(seed=SEED)
    d = env.unwrapped.scene["robot"].data
    jit = torch.jit.load(str(OUT / (BASE + ".jit.pt")), map_location=dev).eval()
    goal = torch.tensor([0.0, -0.2, 0.0, -0.2], device=dev).repeat_interleave(N)
    bad = torch.zeros_like(goal, dtype=torch.bool)
    xs = []
    ys = []
    for i in range(540):
        x = torch.nn.functional.pad(obs["policy"][:, :39], (0, 4))
        x[:, 6:9] = 0
        x[:, 7] = probe(i - 90, goal, 0.0, 60)
        y = jit(x)
        xs.append(x)
        ys.append(y)
        obs, _, done, trunc, _ = env.step(y)
        z = d.projected_gravity_b.torch[:, 2]
        bad |= done | trunc | ~torch.isfinite(z) | (z >= -np.cos(np.deg2rad(35)))
    ok = (~bad).reshape(4, N)
    assert ok.any(1).all()
    ids = ok.int().argmax(1) + torch.arange(4, device=dev) * N
    x = torch.stack(xs)[:, ids].cpu()
    y = torch.stack(ys)[:, ids].cpu()
    assert not x[0, :, 29:39].any() and not x[:, :, 39:].any()
    # Independent checkpoint calculation, without invoking the export wrapper.
    a = (x.reshape(-1, 43) - state["obs_normalizer._mean"]) / (state["obs_normalizer._std"] + 0.01)
    for layer in (0, 2, 4, 6):
        a = torch.nn.functional.linear(a, state[f"mlp.{layer}.weight"], state[f"mlp.{layer}.bias"])
        if layer != 6:
            a = torch.nn.functional.elu(a)
    ref = ReferenceEvaluator(onnx.load(str(OUT / (BASE + ".onnx")))).run(None, {"obs": x.reshape(-1, 43).numpy()})[0]
    np.testing.assert_allclose(ref, a.numpy(), atol=1e-5, rtol=0)
    expected = a.reshape_as(y)
    torch.testing.assert_close(y, expected, atol=1e-5, rtol=0)
    torch.testing.assert_close(x[1:, :, 29:39], expected[:-1].clamp(-4, 4), atol=1e-5, rtol=0)
    np.savez_compressed(OUT / "parity.npz", obs=x.numpy(), actions=expected.numpy())
    results = dict(
        seed=SEED,
        samples=len(a),
        world_ids=ids.tolist(),
        jit_error=float(abs(y - expected).max()),
        onnx_reference_error=float(abs(ref - a.numpy()).max()),
    )
    (OUT / "transfer.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    torch.set_num_threads(1)
    state = export()
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.seed = SEED
    cfg.scene.num_envs = N * 4
    cfg.episode_length_s = 20.0
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            fixtures(env, state)
        finally:
            env.close()
