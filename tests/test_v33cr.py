"""Regression checks for the direct transfer branch."""

from types import SimpleNamespace

import torch

from argo_humanoid_rl.tasks.locomotion.config.argo import v33cr_cfg as r


def test_matched_swing_requires_other_support_and_no_launch_boost():
    x = torch.tensor([[0.0, 0.6, 0.025, 0.04, 1.0]]).repeat(4, 1)
    prev = x.clone()
    prev[1, 4] = 0
    out = r.matched_swing(
        x, prev, torch.ones(5), torch.tensor([37, 37, 7, 22]), torch.ones(4, dtype=torch.bool), torch.full((4,), 0.2)
    )
    assert out[0] > out[2] > out[1]
    assert out[2] == out[3] and out[2] <= 1.0


def test_bilateral_credit_only_at_end_of_complete_pair(monkeypatch):
    cmd = SimpleNamespace(
        rows=torch.arange(4),
        tick=torch.tensor([14, 28, 29, 29]),
        history=torch.zeros(4, 15, 5),
        peak=torch.full((4,), 0.024),
        other_peak=torch.tensor([0.024, 0.024, 0.024, 0.0]),
        vel_command_b=torch.full((4, 3), 0.2),
    )
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: cmd))
    monkeypatch.setattr(r, "swing_trajectory", lambda env, scorer: torch.zeros(4))
    torch.testing.assert_close(r.bilateral(env), torch.tensor([0.0, 0.0, 18.0, 0.0]))


def test_boundary_and_reset(monkeypatch):
    cmd = object.__new__(r.BalancedCommand)
    cmd.tick = torch.tensor([0, 14, 15, 30])
    cmd.peak = torch.tensor([0.0, 0.01, 0.02, 0.03])
    cmd.other_peak = torch.zeros(4)
    monkeypatch.setattr(r.VariableHoldCommand, "_update_command", lambda self: None)
    r.BalancedCommand._update_command(cmd)
    torch.testing.assert_close(cmd.peak, torch.tensor([0.0, 0.01, 0.0, 0.0]))
    torch.testing.assert_close(cmd.other_peak, torch.tensor([0.0, 0.0, 0.02, 0.03]))
    monkeypatch.setattr(r.VariableHoldCommand, "_resample_command", lambda self, ids: None)
    r.BalancedCommand._resample_command(cmd, [1, 2])
    assert not cmd.peak.any() and cmd.other_peak[2] == 0 and cmd.other_peak[3] > 0
