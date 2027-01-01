from pathlib import Path

import numpy as np
import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v36e_cfg import PitchCfg, ReserveCommand, pitch_risk


def test_pitch_direction_and_limits():
    cfg = PitchCfg()
    assert cfg.commands.base_velocity.class_type is ReserveCommand
    assert cfg.events.push_robot is None and not cfg.commands.base_velocity.random_start
    angle = torch.tensor([0.04, 0.08, 0.08, -0.08, 1.0])
    rate = torch.tensor([0.0, -0.5, 0.5, -0.5, 3.0])
    risk = pitch_risk(angle, rate)
    assert risk[0] == risk[1] == 0 and 0 < risk[2] == risk[3] < risk[4] == 6


def test_response_features_are_causal(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from fit_v36e import OPTIONS, features, fit, predict

    x = torch.randn(25, 320, 29)
    before = features(x[:7])
    x[7:] = float("nan")
    torch.testing.assert_close(before, features(x))
    x = torch.zeros(320, 11)
    x[160:, 0] = 1
    scores = np.zeros((320, len(OPTIONS)))
    scores[:160, 0] = 1
    scores[160:, 1] = 1
    tree = fit(x.numpy(), scores)
    assert predict(tree, x).tolist() == [6] * 160 + [9] * 160


def test_launch_and_stop_are_independent(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from report_v36e import measure

    a = np.zeros((174, 3, 19))
    a[:, :, 2:4] = 10.0
    d = np.array([9, 9, 9])
    for foot, k in enumerate([13, 28]):
        a[k : k + 4, :, foot] = 0.024
        a[k : k + 4, :, foot + 2] = 0
        a[k + 4 :, :, 4 + foot] = 0.2
    a[120:, 1, 6] = 1
    a[40, 2, 7] = 0.3
    alive, quiet, _, pair, control, *_ = measure(a, d)
    assert (
        pair.all()
        and alive.tolist() == quiet.tolist() == [True, False, True]
        and control.tolist() == [True, False, False]
    )
