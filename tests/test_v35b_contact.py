from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics


def test_pads_are_overlay_only(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from identify_v35b import overlay

    source = tmp_path / "source.usda"
    stage = Usd.Stage.CreateNew(str(source))
    for side in ("left", "right"):
        box = UsdGeom.Cube.Define(stage, f"/Robot/{side}_feet/original")
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    stage.GetRootLayer().Save()
    original = source.read_bytes()
    path = tmp_path / "probe.usda"
    overlay(source, path)
    assert source.read_bytes() == original
    probe = Usd.Stage.Open(str(path))
    assert probe.GetDefaultPrim().GetName() == "Robot"
    assert len([p for p in probe.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]) == 6


def test_first_swing_predecision_window(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from report_v35b import metrics

    frames = np.zeros((57, 1, 18))
    frames[:, :, 15] = -1
    samples = np.zeros((456, 1, 7))
    samples[255, 0, 1] = 12
    samples[319, 0, 2] = 0.005
    samples[327, 0, 2] = 0.03
    x = metrics(frames, samples, {"joint_pos_rad": np.zeros((259, 10))})
    assert x[0, 6] == 5 and x[0, 7] == 1 and x[0, 8] == 0
