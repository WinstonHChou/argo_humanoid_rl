"""Queue timing, missing samples, and orientation conventions for V3.4A."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def test_fractional_replay_queue(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from identify_v34 import Replay

    observed = []
    term = SimpleNamespace(bias=torch.tensor([0.25]))
    term.apply_actions = lambda: observed.append(float(term.target.item()))
    replay = Replay(term, torch.arange(12.0))
    replay.step = 6
    for ticks in [0, 4, 8, 12, 16, 20, 24]:
        observed.clear()
        replay.delay = ticks
        replay.substep = 0
        for _ in range(8):
            replay()
        assert observed == [(48 + s - ticks) // 8 - 0.25 for s in range(8)]


def test_stale_measurement_excluded(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from report_v34 import angles, errors, relative

    sim = np.zeros((2, 30, 3, 2))
    sim[1, :, :, 0] = 10
    sim[:, 20:, :, 1] = 2
    hw = np.zeros((30, 2))
    hw[-1, 1] = 100
    valid = np.ones_like(hw, dtype=bool)
    valid[:20] = False
    valid[-1, 1] = False
    score = errors(relative(sim), hw, valid)
    np.testing.assert_allclose(score[:, :, 0], 0)
    np.testing.assert_allclose(score[:, :, 1], 2)
    np.testing.assert_allclose(angles(np.array([0.0, -0.5, -np.sqrt(0.75)])), [30.0, 0.0])
