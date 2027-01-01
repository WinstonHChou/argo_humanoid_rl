from pathlib import Path
from types import SimpleNamespace

import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v37d_cfg import AnchoredPPO
from argo_humanoid_rl.tasks.locomotion.config.argo.v37e_cfg import (
    ComplianceCfg,
    ComplianceRunnerCfg,
    ProtectedPPO,
    interpolate_contact,
    launch_deficit,
)


def test_contact_endpoints_and_damping():
    base = torch.tensor([0.02, 1, 0.9, 0.95, 0.001]).expand(4, 3, 5).clone()
    base[:, 1:, 1] = 0.288675
    y = interpolate_contact(base, torch.tensor([0.0, 0.5, 1.0, 1.0]), torch.tensor([0.1, 0.0, 0.0, -0.15]))
    torch.testing.assert_close(y[0], base[0])
    torch.testing.assert_close(y[1], (y[0] + y[2]) / 2)
    torch.testing.assert_close(y[2], torch.tensor([0.025, 1, 0.65, 0.93, 0.002]).expand(3, 5))
    torch.testing.assert_close(y[3, :, 1], torch.full((3,), 0.85))
    assert (base[:, 0, 0] == 0.02).all()


def test_launch_reserve_only_scheduled_side():
    tick = torch.tensor([-1, 0, 7, 8, 14, 15, 22, 23, 29, 30, 44])
    peak = torch.tensor([[0.013, 0.023]]).expand(len(tick), 2)
    c = SimpleNamespace(tick=tick, peak=peak, phase_offset=0, rows=torch.arange(len(tick)))
    torch.testing.assert_close(launch_deficit(c), ((tick >= 8) & (tick <= 14)).float())
    c.phase_offset = 15
    torch.testing.assert_close(launch_deficit(c), ((tick >= 23) & (tick <= 29)).float())


def test_teacher_and_contract():
    assert ProtectedPPO.anchor_coefficient == 10 * AnchoredPPO.anchor_coefficient
    assert (
        ProtectedPPO.teacher_checkpoint.name == "model_6080.pt"
        and AnchoredPPO.teacher_checkpoint.name == "model_6040.pt"
    )
    assert ComplianceRunnerCfg().algorithm.class_name.endswith(":ProtectedPPO")
    cfg = ComplianceCfg()
    assert cfg.events.push_robot is None and cfg.commands.base_velocity.random_start is False
    assert cfg.rewards.initial_reserve.weight < 0


def test_gate_rejects_missing_and_unsafe_recovery(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from gate_v37e import blockers

    flags = blockers({}, {"restarts-231": dict(n=1280, alive=700, yaw95=45)})
    assert "restarts-231 survival" in flags and "restarts-231 yaw" in flags and "broad-224 missing" in flags
