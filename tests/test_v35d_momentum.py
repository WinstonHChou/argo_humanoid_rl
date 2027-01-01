from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_v35c as audit
    import report_v35d as report

    return audit, report


def test_rigid_yaw(modules):
    audit, report = modules
    if not audit.USD.exists():
        pytest.skip("canonical external model unavailable")
    bodies = audit.usd()
    i = audit.whole(bodies)[2]
    q = np.zeros((4, 10))
    r = np.broadcast_to(np.eye(3), (4, 3, 3))
    gyro = np.tile([0.0, 0.0, 1.0], (4, 1))
    x = report.momentum(bodies, q, q, r, gyro)
    np.testing.assert_allclose(x[:, :3], np.tile(i[:, 2], (4, 1)), atol=1e-12)
    np.testing.assert_allclose(x[:, 3:6], 0.0, atol=1e-12)
    np.testing.assert_allclose(x[:, 6:], np.tile([1.0, 0.0, 0.0, 1.0], (4, 1)), atol=1e-12)


def test_linkage_and_isolated_models(modules):
    audit, report = modules
    if not (audit.ZIP.exists() and audit.USD.exists()):
        pytest.skip("external CAD data unavailable")
    from identify_v35c import ISOLATED, model
    from linkage_v35d import solve

    b = audit.usd()
    mechanism = audit.read("ankle_mechanism")
    for row in mechanism["jacobians"]:
        for branch in "AB":
            data = mechanism["mechanisms"][row["side"]]["branches"][branch]
            _, jac, _, _ = solve(data, np.array([row["pitch_rad"]]), np.array([row["roll_rad"]]))
            np.testing.assert_allclose(jac[0], [row[branch + "_pitch"], row[branch + "_roll"]], atol=1e-7)
    for mode in ISOLATED:
        for key, (m, c, i, o) in model(mode).items():
            assert m == b[key][0]
            np.testing.assert_array_equal(c, b[key][1])
            np.testing.assert_array_equal(o, b[key][3])
            assert np.linalg.eigvalsh(i).min() > 0
    q = np.zeros((4, 10))
    r = np.broadcast_to(np.eye(3), (4, 3, 3))
    gyro = np.tile([0.3, 0.2, 0.1], (4, 1))
    np.testing.assert_allclose(report.momentum(b, q, q, r, gyro, True), report.momentum(b, q, q, r, gyro), atol=1e-10)
