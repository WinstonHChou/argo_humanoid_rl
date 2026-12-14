#!/usr/bin/env python3
"""Export an Argo RSL-RL actor checkpoint (.pt) to standalone ONNX + deployment metadata JSON.

Bakes ``rsl_rl``'s ``EmpiricalNormalization`` (``(obs - mean) / (std + 1e-2)``) directly into
the ONNX graph so the physical robot controller can feed raw 39-dim proprioceptive observations
and receive 10-dim policy actions directly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import onnx
import torch
import torch.nn as nn

from rsl_rl.modules import EmpiricalNormalization

CANONICAL_JOINT_NAMES = [
    "left_hip_pitch",
    "left_hip_roll",
    "left_knee_pitch",
    "left_ankle_pitch",
    "left_ankle_roll",
    "right_hip_pitch",
    "right_hip_roll",
    "right_knee_pitch",
    "right_ankle_pitch",
    "right_ankle_roll",
]

DEFAULT_JOINT_POS = {
    "left_hip_pitch": -0.20,
    "left_hip_roll": 0.0,
    "left_knee_pitch": 0.40,
    "left_ankle_pitch": -0.20,
    "left_ankle_roll": 0.0,
    "right_hip_pitch": -0.20,
    "right_hip_roll": 0.0,
    "right_knee_pitch": 0.40,
    "right_ankle_pitch": -0.20,
    "right_ankle_roll": 0.0,
}


class ExportableArgoActor(nn.Module):
    """Deterministic Argo actor: EmpiricalNormalization -> MLP(ELU) -> raw 10-dim actions."""

    def __init__(self, actor_state_dict: dict[str, torch.Tensor]) -> None:
        super().__init__()
        # Infer layer sizes directly from saved mlp weights
        weight_keys = sorted(
            [k for k in actor_state_dict if k.startswith("mlp.") and k.endswith(".weight")],
            key=lambda k: int(k.split(".")[1]),
        )
        if not weight_keys:
            raise ValueError("Could not find 'mlp.*.weight' tensors in actor_state_dict.")

        obs_dim = int(actor_state_dict[weight_keys[0]].shape[1])
        self.obs_dim = obs_dim
        self.action_dim = int(actor_state_dict[weight_keys[-1]].shape[0])

        self.has_normalizer = "obs_normalizer._mean" in actor_state_dict
        if self.has_normalizer:
            self.obs_normalizer = EmpiricalNormalization(shape=obs_dim, eps=1e-2)
            norm_sd = {
                k.removeprefix("obs_normalizer."): v
                for k, v in actor_state_dict.items()
                if k.startswith("obs_normalizer.")
            }
            self.obs_normalizer.load_state_dict(norm_sd)
            self.obs_normalizer.eval()
        else:
            self.obs_normalizer = nn.Identity()

        layers: list[nn.Module] = []
        for idx, wkey in enumerate(weight_keys):
            w = actor_state_dict[wkey]
            layers.append(nn.Linear(w.shape[1], w.shape[0]))
            if idx < len(weight_keys) - 1:
                layers.append(nn.ELU())
        self.mlp = nn.Sequential(*layers)
        mlp_sd = {k.removeprefix("mlp."): v for k, v in actor_state_dict.items() if k.startswith("mlp.")}
        self.mlp.load_state_dict(mlp_sd)
        self.eval()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.obs_normalizer(obs))


def export_checkpoint(
    checkpoint_path: Path,
    output_onnx: Path,
    control_hz: float = 30.0,
    action_scale: float = 0.25,
    task_name: str = "ArgoHumanoidRl-Locomotion-Argo-Sim2Real",
    opset: int = 17,
) -> Path:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    actor_sd = ckpt["actor_state_dict"]
    model = ExportableArgoActor(actor_sd)
    model.eval()

    output_onnx.parent.mkdir(parents=True, exist_ok=True)
    dummy_obs = torch.zeros(1, model.obs_dim, dtype=torch.float32)

    # Use legacy TorchScript ONNX exporter for maximum Jetson / onnxruntime compatibility (single-file graph)
    torch.onnx.export(
        model,
        dummy_obs,
        str(output_onnx),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["obs"],
        output_names=["actions"],
        dynamic_axes={"obs": {0: "batch_size"}, "actions": {0: "batch_size"}},
        dynamo=False,
    )

    onnx_model = onnx.load(str(output_onnx))
    onnx.checker.check_model(onnx_model)

    # Also write TorchScript .pt for zero-dependency PyTorch inference fallback
    ts_path = output_onnx.with_suffix(".jit.pt")
    traced = torch.jit.trace(model, dummy_obs)
    traced.save(str(ts_path))

    # Numerical sanity check on random test batch
    torch.manual_seed(0)
    test_obs = torch.randn(8, model.obs_dim, dtype=torch.float32)
    with torch.no_grad():
        ref = model(test_obs)
        ts_out = traced(test_obs)
        max_ts_err = float((ref - ts_out).abs().max().item())

    # Execute the ONNX graph as well as checking its structure. This does not
    # replace verification on the Jetson's ONNX Runtime build.
    from onnx.reference import ReferenceEvaluator

    onnx_out = ReferenceEvaluator(onnx_model).run(None, {"obs": test_obs.numpy()})[0]
    max_onnx_err = float((ref - torch.from_numpy(onnx_out)).abs().max())
    torch.testing.assert_close(torch.from_numpy(onnx_out), ref, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(ts_out, ref)

    # Write deployment contract metadata JSON
    meta = {
        "task": task_name,
        "source_checkpoint": str(checkpoint_path.resolve()),
        "iteration": int(ckpt.get("iter", -1)),
        "onnx_file": output_onnx.name,
        "torchscript_file": ts_path.name,
        "control_hz": control_hz,
        "dt": 1.0 / control_hz,
        "obs_dim": model.obs_dim,
        "action_dim": model.action_dim,
        "obs_normalized_in_graph": model.has_normalizer,
        "action_scale": action_scale,
        "action_formula": "q_target[i] = default_joint_pos[i] + action_scale * actions[i]",
        "joint_names": CANONICAL_JOINT_NAMES,
        "default_joint_pos": DEFAULT_JOINT_POS,
        "default_joint_pos_list": [DEFAULT_JOINT_POS[j] for j in CANONICAL_JOINT_NAMES],
        "obs_layout": [
            {"name": "base_ang_vel", "slice": [0, 3], "units": "rad/s", "frame": "torso body frame (+X fwd, +Y left, +Z up)"},
            {"name": "projected_gravity", "slice": [3, 6], "units": "unit vector", "frame": "torso body frame (upright = [0, 0, -1])"},
            {"name": "velocity_commands", "slice": [6, 9], "units": "[vx(m/s), vy(m/s), wz(rad/s)]", "frame": "base frame"},
            {"name": "joint_pos_rel", "slice": [9, 19], "units": "rad", "formula": "q_meas - default_joint_pos (canonical joint_names order)"},
            {"name": "joint_vel", "slice": [19, 29], "units": "rad/s", "formula": "raw dq/dt at control_hz (vel_filter_alpha=1.0)"},
            {"name": "last_action", "slice": [29, 39], "units": "raw policy output from previous control step (zeros on step 0)"},
        ],
        "hardware_limits": {
            "direct_drive_vel_rad_s": 2.66,
            "ankle_vel_rad_s": 1.89,
            "stall_torque_nm": 3.43,
            "command_ranges": {"lin_vel_x": [-0.20, 0.30], "lin_vel_y": [-0.15, 0.15], "ang_vel_z": [-0.35, 0.35]},
        },
        "verification": {
            "onnx_checker_passed": True,
            "onnx_reference_max_abs_err": max_onnx_err,
            "torchscript_max_abs_err": max_ts_err,
            "test_zero_obs_action": [round(float(x), 6) for x in model(dummy_obs)[0].tolist()],
        },
    }
    if "Sim2RealV2" in task_name:
        meta["action_clip"] = 4.0
        meta["action_formula"] = "q_requested = default_joint_pos + 0.25 * clip(actions,-4,4)"
        meta["obs_layout"][-1]["units"] = "previous action clipped to +/-4 before slew and workspace projection; zero at reset"
        meta["hardware_limits"].update(max_step_rad=0.35, command_time_ms=0, ankle_projection="Argo CAD + EEPROM radial, 14 iterations")
        if task_name.endswith("-Stand"):
            meta["hardware_limits"]["command_ranges"] = dict.fromkeys(("lin_vel_x", "lin_vel_y", "ang_vel_z"), [0., 0.])
    meta_path = output_onnx.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    print(f"Exported ONNX:        {output_onnx} ({output_onnx.stat().st_size / 1024:.1f} KB)")
    print(f"Exported TorchScript: {ts_path} (max_err={max_ts_err:.2e})")
    print(f"Exported Metadata:    {meta_path}")
    print(f"Graph: obs({model.obs_dim}) -> EmpiricalNormalization({model.has_normalizer}) -> MLP -> actions({model.action_dim})")
    return output_onnx


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Argo RSL-RL checkpoint to standalone ONNX + metadata JSON.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to RSL-RL model_*.pt checkpoint.")
    parser.add_argument("--output", type=Path, required=True, help="Destination .onnx path.")
    parser.add_argument("--control_hz", type=float, default=30.0)
    parser.add_argument("--action_scale", type=float, default=0.25)
    parser.add_argument("--task", type=str, default="ArgoHumanoidRl-Locomotion-Argo-Sim2Real")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    export_checkpoint(
        checkpoint_path=args.checkpoint,
        output_onnx=args.output,
        control_hz=args.control_hz,
        action_scale=args.action_scale,
        task_name=args.task,
        opset=args.opset,
    )


if __name__ == "__main__":
    main()
