from pathlib import Path

import numpy as np


def test_stop_schedule(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_v36b import schedule

    assert schedule(179, 186) == (-1, 0)
    assert schedule(185, 186) == schedule(185, 270)
    assert schedule(186, 186) == (-1, 0)
    assert schedule(188, 189) == (8, 0.006 * 9)
    assert schedule(189, 189) == (-1, 0)
    assert schedule(240, 270) == (60, 0.18)
    assert schedule(269, 270) == (89, 0.006)
    assert schedule(270, 270) == (-1, 0)


def test_recovery_and_likeness(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from report_v36b import likeness, outcomes

    a = np.zeros((174, 4, 19))
    a[:, :, 2:4] = 8
    a[:, :, 18] = -1
    a[6, :, 7] = np.deg2rad(12)
    a[14, :, 7] = np.deg2rad(26)
    a[8, 1, 0] = 0.009
    a[-1, 1, 6] = 1
    a[-30:, 2, 9] = 0.2
    a[-30:, 3, 2] = 0
    alive, quiet, _ = outcomes(a)
    assert alive.tolist() == [True, False, True, True]
    assert quiet.tolist() == [True, False, False, False]
    assert likeness(a, 186).tolist() == [True, False, True, True]
