from pathlib import Path

import numpy as np
import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v34c_cfg import startup_channels
from argo_humanoid_rl.tasks.locomotion.config.argo.v36c_cfg import CompactLaunchRecovery, RecoveryCfg, redirect


def test_redirect_once_and_no_hidden_playback_reversal():
    cfg = RecoveryCfg()
    assert cfg.commands.base_velocity.class_type is CompactLaunchRecovery
    assert not cfg.commands.base_velocity.random_start and cfg.events.push_robot is None
    when = torch.tensor([-1, 4, 5, 6])
    side = torch.tensor([0, 0, 15, 15])
    start = side.clone()
    for tick in range(-1, 38):
        age = torch.full_like(when, tick)
        side = redirect(side, age, when)
        expected = torch.where((when >= 0) & (tick >= when), 15 - start, start)
        torch.testing.assert_close(expected, side)
        obs = startup_channels(age, side, 6)
        assert obs.shape == (4, 4)
        if tick == 6:
            torch.testing.assert_close(obs[:, 1], torch.tensor([1.0, -1.0, 1.0, 1.0]))
    assert CompactLaunchRecovery.prep_ticks == 6


def test_handoff_and_preparation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_v36c import Branch

    def actor(x):
        return x[:, 42:43].repeat(1, 10)

    wrapper = Branch(actor, lambda x: actor(x) * 2, 1)
    wrapper.k = 179
    x = torch.zeros(5, 43)
    x[:, 42] = 1
    for k in range(180, 186):
        torch.testing.assert_close(
            wrapper(x)[:, 0], torch.tensor([1.0, -1.0, -2.0, -1.0 if k < 184 else 1.0, 0.0 if k < 185 else 1.0])
        )
    torch.testing.assert_close(wrapper(x)[:, 0], torch.ones(5))


def test_survival_does_not_imply_landing(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from report_v36c import score

    a = np.zeros((180, 2, 13))
    a[:, :, 2:4] = 10
    a[89, 1, 4:6] = 0.2
    row = score(a, 0)
    assert row["alive"] == row["quiet"] == 2 and row["pair"] == 0 and row["controlled"] == 1
