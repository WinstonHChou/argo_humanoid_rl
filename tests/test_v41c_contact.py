import runpy
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    root = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(root))
    return runpy.run_path(str(root / "report_v41c.py"))


def test_first_support_locks_reflection(audit):
    goal = np.array([0.4, -0.4, 0.0, 0.4, -0.4])
    pre = np.array([0.0, 0.0, 0.0, -0.5, 0.5])
    assert audit["branch"](goal, pre, "right").tolist() == [True, False, False, False, True]
    assert audit["branch"](goal, pre, "left").tolist() == [False, True, False, True, False]
    with pytest.raises(ValueError):
        audit["branch"](goal, pre, "auto")


def test_motion_closure_and_weighted_cop(audit):
    a = np.zeros((1920, 3, 2, 17))
    a[:, :, :, 0] = 10
    a[:, :, 0, 8] = np.arange(len(a))[:, None] * 0.001 / 240
    a[:, 0, 0, 4] = 0.001
    a[:, 1, 0, 6] = 0.001
    a[:, 2, 0, 4] = 0.001
    a[:, 2, 0, 0] = 0
    a[:, :, 1, 2] = -0.023
    m = audit["mechanics"](a)
    distance = 1919 / 240
    np.testing.assert_allclose(m["point"], [distance, 0, 0])
    np.testing.assert_allclose(m["rock"], [0, distance, 0])
    np.testing.assert_allclose(m["other"], [0, 0, distance])
    np.testing.assert_allclose(m["edge"], [50, 50, 100])
    assert m["closure"].max() < 1e-10
