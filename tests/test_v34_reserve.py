from pathlib import Path
from types import SimpleNamespace

import pytest

from argo_humanoid_rl.tasks.locomotion.config.argo.v34e_cfg import MarginAction, MarginCfg
from argo_humanoid_rl.tasks.locomotion.config.argo.v34e_compact_cfg import CompactLaunchCfg
from argo_humanoid_rl.tasks.locomotion.config.argo.v34f_cfg import ReserveCfg


def test_stress_is_separate():
    for cfg in (MarginCfg(), CompactLaunchCfg(), ReserveCfg()):
        assert cfg.events.push_robot is None
        assert cfg.commands.base_velocity.class_type.prep_ticks == 6
        assert cfg.actions.joint_pos.burst_prob == (0.002 if isinstance(cfg, ReserveCfg) else 0.0)
    assert ReserveCfg().actions.joint_pos.class_type is MarginAction
    assert CompactLaunchCfg().actions.joint_pos.class_type is not MarginAction


def test_evaluation_does_not_infer_clock_from_width(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_v34b_transfer import prep_length

    p = tmp_path / "model_5099.pt"
    config = tmp_path / "params/env.yaml"
    config.parent.mkdir()
    for cmd, ticks in [("LaunchCommand", 9), ("CompactLaunch", 6), ("DynamicCommand", 6), ("MarginCommand", 6)]:
        config.write_text("class_type: example:" + cmd + "\n")
        assert prep_length(p, SimpleNamespace(obs_dim=43)) == ticks
    config.write_text("class_type: example:ShiftCommand\n")
    with pytest.raises(ValueError):
        prep_length(p, SimpleNamespace(obs_dim=43))
