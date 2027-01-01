"""Check centroidal decomposition and launch-heading behavior without a simulator."""

from types import SimpleNamespace

import torch

from argo_humanoid_rl.tasks.locomotion.config.argo.v33_cfg import V33EnvCfg
from argo_humanoid_rl.tasks.locomotion.mdp.gait_v32 import compact_clock
from argo_humanoid_rl.tasks.locomotion.mdp.gait_v33 import StraightCommand, heading_error, relative_yaw_rate


def test_rigid_yaw_and_counter_motion():
    # Two equal bodies, each 1 m from the centre, each with Izz=1.
    mass = torch.ones(1, 2)
    inertia = torch.ones(1, 2, 3)
    rot = torch.eye(3).expand(1, 2, 3, 3)
    r = torch.tensor([[[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]])
    cv = torch.zeros(1, 2, 6)
    cv[:, :, 2] = 2.0
    cv[:, :, 3] = 3.0
    torch.testing.assert_close(relative_yaw_rate(mass, inertia, rot, r, cv), torch.zeros(1))
    # Relative speeds +1 and -1 along X contribute -2 units of angular momentum, total I=4.
    cv[0, 0, 3] += 1.0
    cv[0, 1, 3] -= 1.0
    torch.testing.assert_close(relative_yaw_rate(mass, inertia, rot, r, cv), torch.tensor([-0.5]))


def test_launch_heading_is_frozen_and_reset():
    cmd = StraightCommand.__new__(StraightCommand)
    q = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
    cmd.robot = SimpleNamespace(data=SimpleNamespace(root_quat_w=SimpleNamespace(torch=q)))
    cmd.age = torch.tensor([60])
    cmd.ramp = torch.tensor([30.0])
    cmd.goal = torch.tensor([0.2])
    cmd.tick = torch.tensor([-1])
    cmd.reference = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    cmd.vel_command_b = torch.zeros(1, 3)
    cmd.previous = torch.zeros(1)
    cmd.current = torch.zeros(1)
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: cmd))
    cmd._update_command()
    assert cmd.tick.item() == 0
    torch.testing.assert_close(cmd.reference, q)
    q.neg_()
    cmd._update_command()
    assert heading_error(env).item() == 0
    q[:] = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    cmd._update_command()
    assert heading_error(env).item() > 1
    cmd.goal.zero_()
    cmd._update_command()
    assert heading_error(env).item() == 0
    torch.testing.assert_close(cmd.reference, q)
    cfg = V33EnvCfg()
    assert cfg.observations.policy.phase.func is compact_clock
    assert cfg.commands.base_velocity.ranges.lin_vel_x == (0.18, 0.22)
