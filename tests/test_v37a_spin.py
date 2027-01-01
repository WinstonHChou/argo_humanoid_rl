from pathlib import Path

import numpy as np


def test_crossing_pi_and_validity(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from report_v37a import windows

    a = np.zeros((99, 2, 59))
    a[:, :, 43] = np.deg2rad(-175)
    a[70:, :, 43] = np.deg2rad(170)
    a[85:, :, 43] = np.deg2rad(145)
    a[85:, 1, 48] = 1
    valid, total, first, second = windows(a)
    assert valid.tolist() == [True, False]
    np.testing.assert_allclose([total, first, second], [[-40] * 2, [-15] * 2, [-25] * 2])


def test_loaded_motion_and_impulse(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from report_v37a import mechanics

    b = np.zeros((304, 2, 42))
    b[176:216, 0, 14] = 17
    b[176:216, :, 17] = -0.12
    b[:, :, 18] = 0.066
    b[:, :, 19] = -0.026
    b[:, :, 20] = 0.05
    b[:, :, 10] = np.deg2rad((170 + np.arange(304)[:, None]) % 360)
    b[176, :, 3] = 0.12
    r = mechanics(b, np.array([0, np.pi / 2]))
    np.testing.assert_allclose(r["corner_ms"], [1000 / 6, 0])
    np.testing.assert_allclose(r["loaded_yaw"], [40, 0])
    np.testing.assert_allclose(r["slip"], [50, 0])
    np.testing.assert_allclose(r["left_impulse"], [-20, -20])
    np.testing.assert_allclose(r["vy232"], [0, -120])
