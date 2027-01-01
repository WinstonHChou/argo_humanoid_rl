"""V3.4F: bounded communication stress and standing load margin after successful paired launches."""

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from .v34e_cfg import MarginAction
from .v34e_compact_cfg import CompactLaunchCfg, CompactLaunchRunnerCfg


def clearance_reserve(env):
    c = env.command_manager.get_term("base_velocity")
    force = c.sensor.data.net_normal_forces_w.torch[:, c.sids, 2].abs()
    side = ((c.tick + c.phase_offset) % 30 >= 15).long()
    d = c.robot.data
    pos = d.body_link_pos_w.torch[:, c.feet][c.rows, side]
    rot = d.body_link_quat_w.torch[:, c.feet][c.rows, side]
    h = pos[:, 2] + quat_apply(rot[:, None, :], c.corners[None])[..., 2].amin(-1)
    supported = (force[c.rows, side] < 1) & (force[c.rows, 1 - side] > 5)
    return (c.tick >= 30) * (c.vel_command_b[:, 0] > 0.14) * supported * ((h - 0.013) / 0.010).clamp(0, 1)


@configclass
class ReserveCfg(CompactLaunchCfg):
    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.class_type = MarginAction
        self.actions.joint_pos.burst_prob = 0.002
        self.commands.base_velocity.rel_standing_envs = 0.16
        self.rewards.clearance_reserve = RewardTermCfg(func=clearance_reserve, weight=2.0)
        self.rewards.balance.weight = -1.7
        self.rewards.quiet.weight = -0.9
        self.rewards.lateral_error.weight = -3.0
        self.rewards.launch_heading.weight = -4.0


@configclass
class ReserveRunnerCfg(CompactLaunchRunnerCfg):
    experiment_name = "argo_sim2real_v34f_reserve"
    max_iterations = 400

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 0.00004
