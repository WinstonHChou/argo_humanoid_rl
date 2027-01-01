from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def detect(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import report_v36a

    return report_v36a


def test_timing_independent_flags_and_no_lookahead(detect):
    x = np.zeros((36, 2, 43))
    x[:, :, 5] = -1
    x[23:26, 0, 2] = 0.15
    x[26:30, 1, 2] = 0.4
    early, flag, w, _ = detect.signals(x)
    assert early.tolist() == [True, False] and flag[0].tolist() == [False, True]
    np.testing.assert_allclose(w[29], x[24:30, :, 2].mean(0))
    x[30:] = 99
    np.testing.assert_array_equal(detect.signals(x)[1][0], flag[0])
    x[26:] = 0
    np.testing.assert_array_equal(detect.signals(x)[0], early)


def test_relative_roll_and_signed_yaw(detect):
    x = np.zeros((32, 2, 43))
    x[:, :, 2] = -0.25
    angle = np.deg2rad(np.full((32, 2), -3.0))
    angle[29:, 1] += np.deg2rad(2.0)
    x[:, :, 4] = -np.sin(angle)
    x[:, :, 5] = -np.cos(angle)
    _, flag, _, r = detect.signals(x)
    np.testing.assert_allclose(r[29], [0.0, 2.0], atol=1e-12)
    assert flag[:, 0].all() and not flag[:, 1].any()


def test_first_landing_is_not_a_later_step(detect):
    b = np.zeros((37, 2, 7))
    b[18:20, :, 0] = 0.02
    b[18:20, :, 3] = 10
    b[20, 0, 2] = 10
    b[21, 1, 2] = 10
    b[20:, :, 4] = 0.05
    valid, left, pair, _ = detect.labels(b)
    assert valid.all() and left.tolist() == [True, False] and not pair.any()
