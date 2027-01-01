import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v41b_cfg import PlantedCfg, PlantedRunnerCfg, request


def test_preload_reversal_and_return():
    t = torch.arange(541)
    for initial in (0.0, 0.5, -0.5):
        pre = torch.full_like(t, initial, dtype=torch.float)
        goal = torch.full_like(pre, 0.6)
        y = request(t, pre, goal, 90, 150)
        torch.testing.assert_close(y, -request(t, -pre, -goal, 90, 150))
        assert y[:31].abs().max() == 0 and y[490:].abs().max() == 0
        assert (y == 0.6).sum() >= 150 and y.abs().max() <= 0.6
        assert y.diff().abs().max() < 0.014
        if initial:
            assert (y[90:121] == initial).all()


def test_signed_bounded_support_task():
    cfg = PlantedCfg()
    runner = PlantedRunnerCfg()
    assert cfg.commands.base_velocity.ranges.lin_vel_y == (-0.6, 0.6)
    assert cfg.episode_length_s == 18 and cfg.commands.base_velocity.resampling_time_range[0] > 18
    assert cfg.actions.joint_pos.scale == 0.25 and cfg.decimation == 8
    assert runner.algorithm.symmetry_cfg.mirror_loss_coeff == 1.0
    assert cfg.rewards.track_lin_vel_xy_exp.func.__name__ == "planted"
