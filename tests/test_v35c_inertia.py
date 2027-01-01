from pathlib import Path

import numpy as np
import pytest


def test_recover_mass_tensor_from_offset_pair(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from audit_v35c import aggregate

    v = np.array([0.03, -0.04, 0])
    origin = np.array([0.1, 0.2, -0.3])
    i = np.diag([1.0, 2.0, 2.0]) * 1e-5
    m, c, h = aggregate([(1.0, origin + v, i), (1.0, origin - v, i)])
    assert m == 2
    np.testing.assert_allclose(c, origin)
    np.testing.assert_allclose(
        h, 2 * i + 2 * np.array([[0.0016, 0.0012, 0], [0.0012, 0.0009, 0], [0, 0, 0.0025]]), atol=1e-15
    )


def test_archive_reconstruction(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from audit_v35c import ZIP, cad, read, sole, verify, whole

    if not ZIP.exists():
        pytest.skip("external SolidWorks package not available")
    verify()
    ref = read("straight_reference")["total"]
    m, p, i = whole(cad())
    assert m == pytest.approx(ref["mass_kg"])
    np.testing.assert_allclose(p, ref["com_robot_m"], atol=1e-10)
    np.testing.assert_allclose(i, ref["inertia_com_robot_kg_m2"], atol=1e-10)
    assert whole(cad(True, True))[0] == pytest.approx(1.9076842183)
    pose = read("posture_mass_properties")["poses"]["C"]
    q = pose["q_rad"]
    assert sole(q["left"] + q["right"], np.eye(3)) == pytest.approx(0.587329, abs=1e-5)
