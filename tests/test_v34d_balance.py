"""Ensure high load and transfer velocity are scored independently."""

from pathlib import Path

import numpy as np


def test_stance_and_timing(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from report_v34d_balance import metrics

    b = np.zeros((27, 4, 5))
    a = np.zeros((216, 4, 13))
    a[:, :, 3] = 0.0764
    a[:, :, 2] = 0.37
    a[:, :, 6:8] = [2.0, 18.0]
    a[95, :, 1] = [-0.04, 0.02, 0.01, 0.0]
    a[96:, :, 1] = 1.0
    b[10:, 2, 1] = 1
    right = metrics(a, b, 9, 0)
    left = metrics(a, b, 9, 1)
    assert right["held"] == 3 and right["both"] == 1 and left["held"] == 0
    assert right["vy_mm_s"] == 0 and np.isclose(right["margin_mm"], -50.4)
    assert np.isclose(right["width_mm"], 152.8)


def test_first_step_window(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from report_v34d_balance import metrics

    b = np.zeros((39, 2, 9))
    a = np.zeros((312, 2, 13))
    a[:, :, 6:8] = [10.0, 10.0]
    a[11 * 8 : 13 * 8, :, 6] = 0
    b[11:13, :, 5] = 0.016
    b[13, 0, 7] = 0.04
    r = metrics(a, b, 6, 0)
    assert r["step1"] == 1 and r["pair"] == 0
