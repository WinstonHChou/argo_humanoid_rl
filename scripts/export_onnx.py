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

    compliance = task_name == 'ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.7E-Compliance'
    cushion = compliance or task_name == 'ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.4G-Cushion'
    if (model.obs_dim == 43) != cushion or (model.obs_dim in (41, 43)) != ('Sim2RealV3' in task_name):
        raise ValueError('Actor width does not match the requested deployment contract')
    period = 40
    plateau = [0.15, 0.20] if task_name.endswith('V3.1') else [0.10, 0.25]
    config_path = checkpoint_path.parent / 'params/env.yaml'
    short_clock = task_name.endswith(('V3.2', 'V3.3A', 'V3.3B', 'V3.3C', 'V3.3C-Load', 'V3.3C-Comms', 'V3.3C-R'))
    if cushion:
        import yaml

        cfg = yaml.load(config_path.read_text(), Loader=yaml.BaseLoader)
        command = cfg['commands']['base_velocity']
        plateau = list(map(float, command['ranges']['lin_vel_x']))
        action_class = 'v37b_cfg:SupportAction' if compliance else 'v34g_cfg:ContactAction'
        if compliance:
            import hashlib

            expected = 'd4d92e47100dbdc9678c398e1f513c8457c879bf1f165cfd6edbb936cdbce83b'
            if (hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() != expected
                    or ckpt['iter'] != 6199 or 'initial_reserve' not in cfg['rewards']
                    or not cfg['observations']['policy']['phase']['func'].endswith('v34c_cfg:startup_obs')
                    or float(cfg['actions']['joint_pos']['scale']) != 0.25 or opset != 17):
                raise ValueError('Expected the reviewed V3.7E 6199 checkpoint and fixed clock')
        if not (command['class_type'].endswith('v34e_compact_cfg:CompactLaunch')
                and cfg['actions']['joint_pos']['class_type'].endswith(action_class)
                and plateau == [0.16, 0.20] and control_hz == 30 and action_scale == 0.25
                and model.has_normalizer and model.action_dim == 10):
            raise ValueError('Checkpoint or settings incompatible with fixed six-frame contract')
        period = 30
    if model.obs_dim == 41 and (config_path.exists() or short_clock):
        import yaml

        command = yaml.load(config_path.read_text(), Loader=yaml.BaseLoader)['commands']['base_velocity']
        compact = command['class_type'].endswith((
            ':CompactCommand', ':StraightCommand', ':ReciprocalCommand',
            ':TransferCommand', ':VariableHoldCommand', ':BalancedCommand',
        ))
        if compact != short_clock:
            raise ValueError('Task and checkpoint disagree about gait clock period')
        period = 30 if compact else 40
        plateau = list(map(float, command['ranges']['lin_vel_x']))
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
    if "Sim2RealV2" in task_name or "Sim2RealV3" in task_name:
        meta["action_clip"] = 4.0
        meta["action_formula"] = "q_requested = default_joint_pos + 0.25 * clip(actions,-4,4)"
        meta["obs_layout"][-1]["units"] = "previous action clipped to +/-4 before slew and workspace projection; zero at reset"
        meta["hardware_limits"].update(max_step_rad=0.35, command_time_ms=0, ankle_projection="Argo CAD + EEPROM radial, 14 iterations")
        if task_name.endswith("-Stand"):
            meta["hardware_limits"]["command_ranges"] = dict.fromkeys(("lin_vel_x", "lin_vel_y", "ang_vel_z"), [0., 0.])
    if "Sim2RealV3" in task_name:
        meta["hardware_limits"]["command_ranges"] = {
            "lin_vel_x": [0., plateau[1]], "lin_vel_y": [0., 0.], "ang_vel_z": [0., 0.]
        }
        meta["obs_layout"].append({
            "name": "gait_phase", "slice": [39, 41],
            "units": f"[sin(2*pi*k/{period}), cos(2*pi*k/{period})] while vx>0, else [0,0]",
        })
        meta["gait_clock"] = {
            "period_steps": period, "start_tick": 0, "reset_when": "vx <= 0",
            "advance": "one tick per positive-command decision; first positive frame uses k=0",
            "trained_plateau_m_s": plateau, "ramp_steps": [30, 45], "initial_hold_steps": 60,
        }
    if cushion:
        import hashlib

        meta['source_sha256'] = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        meta['obs_layout'][-1]['units'] = '[sin, cos] from age 6 onward; both zero at rest and during preparation'
        meta['obs_layout'].extend([
            {'name': 'initiation_progress', 'slice': [41, 42], 'formula': 'clip((age+1)/36,0,1)'},
            {'name': 'preparation', 'slice': [42, 43], 'formula': '1 if 0 <= age < 6 else 0'},
        ])
        meta['hardware_limits']['command_ranges']['lin_vel_x'] = [0.0, 0.18]
        meta['gait_clock'].update(
            preparation_steps=6, first_swing='left', progress_steps=36, initial_hold_steps=180,
            advance='age starts at -1; increment once per positive vx decision, reset to -1 at vx <= 0',
            phase_tick='(age - 6) % 30 if age >= 6, otherwise inactive',
            qualified_plateau_m_s=0.18, qualified_ramp_steps=30,
            reset_action_history_on_stop=False,
        )
        meta['parity_file'] = output_onnx.with_suffix('.parity.npz').name
    if compliance:
        meta['contract'] = 'argo.v37e.6199.fixed.left.v1'
        meta['status'] = 'experimental; failed walking qualification; offline verification only'
        meta['gait_clock']['adaptive'] = False
        for field in ('plateau_m_s', 'ramp_steps'):
            meta['gait_clock']['tested_' + field] = meta['gait_clock'].pop('qualified_' + field)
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
