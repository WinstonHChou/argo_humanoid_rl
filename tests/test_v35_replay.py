from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def test_target_queue_no_reprojection(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from identify_v35 import Recorded

    term = SimpleNamespace(_loads=lambda: None)
    targets = torch.arange(60, dtype=torch.float32).reshape(6, 10)
    replay = Recorded(term, targets)
    replay.k = 4
    replay(torch.zeros(3, 10))
    assert term.substep == 0
    torch.testing.assert_close(term.queue[:, 2], targets[[4, 3, 2]])
    term.queue[0, 0, 0] = 0
    assert targets[4, 0] == 40


def test_relative_sole_height(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from report_v35 import differential

    q = np.zeros((3, 10))
    roll = np.array([[0.0, 0.0], [0.1, 0.0], [-0.1, 0.0]])
    np.testing.assert_allclose(differential(q, roll), 152.8 * np.sin(roll[:, 0]), atol=1e-8)
    q[0, 2] = 0.5
    q[0, 3] = -0.5
    q[1, 7] = 0.5
    q[1, 8] = -0.5
    h = differential(q, roll * 0)
    assert h[0] > 0 and np.isclose(h[0], -h[1])
