"""Clock-only simulations must keep the original 30 Hz gait after startup."""

from pathlib import Path

import numpy as np


def test_clock_modes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_v34c_clock import MODES, clock

    for mode in MODES:
        assert clock(-1, mode) == clock(-1, mode, True) == -1
        for t in range(90):
            assert (clock(t, mode, True) - clock(t, mode)) % 30 == 15 or np.isclose(
                (clock(t, mode, True) - clock(t, mode)) % 30, 15
            )
            if t >= 21:
                assert clock(t + 1, mode) == (clock(t, mode) + 1) % 30
    assert clock(0, "normal") == 0 and clock(0, "lead") == 26
    assert clock(4, "hold") == 0 and clock(5, "hold") == 1
    assert clock(21, "slow") == 15


def test_touchdown_requires_clearance_then_advancement(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from report_v34c_clock import landings

    a = np.zeros((45, 4, 12))
    h = np.zeros((45, 4, 2))
    h[2:4, :, 0] = 16
    h[2, 1, 0] = 0
    a[4, :, 5] = 10
    a[4, :, 7] = 0.04
    a[4, 2, 7] = 0.01
    a[4, 3, 5] = 0
    events = landings(a, h)
    assert not events[:4].any()
    assert events[-1, :, 0].tolist() == [True, False, False, False]
    assert not events[:, :, 1].any()
