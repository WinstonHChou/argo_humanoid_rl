"""CPU checks for the 240 Hz bus model and external loading."""

from types import SimpleNamespace as NS

import torch
from test_hardware_action import action_term

from argo_humanoid_rl.tasks.locomotion.mdp.timed_bus import (
    SLOTS,
    TimedAction,
    TimedCfg,
    cord_force,
    poll_pose,
    queue_index,
)


def test_delay_and_late_write():
    delays = torch.arange(6, 13)
    for i in range(8):
        torch.testing.assert_close(queue_index(delays, i, delays), (delays - i + 7) // 8)
    assert queue_index(torch.tensor(14), 0, torch.tensor(6)) == 1
    assert queue_index(torch.tensor(6), 0, torch.tensor(14)) == 2
    assert queue_index(torch.tensor(6), 6, torch.tensor(14)) == 0


def test_sequential_read_and_parallel_ankle():
    age = (9.5 - torch.tensor(SLOTS)[None]) * 1.76 * 0.24
    history = torch.arange(14.0)[:, None, None].expand(14, 1, 10)
    pose = poll_pose(history, age)
    torch.testing.assert_close((pose[0, 6] - pose[0, 1]) / 0.24, torch.tensor(8.8))
    constant = torch.rand(2, 10)
    torch.testing.assert_close(poll_pose(constant[None].expand(14, -1, -1), age.expand(2, -1)), constant)
    pitch = history.clone()
    pitch[:, :, 4] = 0
    pair = poll_pose(pitch, age)
    torch.testing.assert_close(pair[0, 3], age[0, 3:5].mean())
    assert pair[0, 4] < 0


def test_slack_and_tension():
    delta = torch.tensor([[0.0, 0.0], [0.5, 0.0], [0.0, 2.0]])
    f = cord_force(delta, torch.ones(3, 1), torch.full((3, 1), 0.5))
    torch.testing.assert_close(f, torch.tensor([[0.0, 0.0, -0.5], [0.0, 0.0, -0.5], [0.0, 1.0, -0.5]]))


def test_timed_partial_reset_and_burst():
    robot = action_term()._asset
    robot.find_bodies = lambda _: ([0], ["torso"])
    robot.set_joint_position_target_index = lambda **kwargs: None
    robot.data.root_ang_vel_b = NS(torch=torch.zeros(2, 3))
    robot.data.projected_gravity_b = NS(torch=torch.tensor([[0.0, 0.0, -1.0]] * 2))
    cfg = TimedCfg(
        asset_name="robot", joint_names=[".*"], scale=0.25, zero_deg=0.0, drop_prob=0.0, tether=False, mass_bias=False
    )
    env = NS(scene={"robot": robot}, num_envs=2, device="cpu", cfg=NS(decimation=8), physics_dt=1 / 240)
    term = TimedAction(cfg, env)
    term.sample(0, 1 / 30)
    term.delay[:] = 8
    term.process_actions(torch.zeros(2, 10))
    for _ in range(8):
        term.apply_actions()
    term.cfg.burst_prob = 1.0e-10
    term.fault_next[0] = 2
    term.sample(1, 1 / 30)
    assert term.stale[0].sum() == 4 and term.extra[0] == 8
    assert set(torch.where(term.age[0] > 0)[0].tolist()) == {0, 1, 3, 4, 7}
    assert not term.age[1].any()
    term.reset(torch.tensor([0]))
    assert not term.stale.any() and not term.extra.any() and not term.age.any()
    assert not term.history[0][0].any() and term.history[0][1].any()
