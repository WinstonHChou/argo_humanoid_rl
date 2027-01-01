"""V3.4G: measure impact across the control interval and target bilateral mid-swing clearance."""

import torch

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from .v34e_cfg import MarginAction
from .v34f_cfg import ReserveCfg, ReserveRunnerCfg


class ContactAction(MarginAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.contact = env.scene.sensors["contact_forces"]
        self.foot_ids, _ = self.contact.find_bodies(["left_feet", "right_feet"], preserve_order=True)
        self.peak = self.weight.new_zeros((env.num_envs, 2))

    def apply_actions(self):
        if self.substep == 0:
            self.peak.zero_()
        else:
            self.capture()
        super().apply_actions()

    def capture(self):
        f = self.contact.data.net_normal_forces_w.torch[:, self.foot_ids, 2].abs()
        self.peak.copy_(torch.maximum(self.peak, f))


def impact(env):
    term = env.action_manager.get_term("joint_pos")
    term.capture()
    return ((term.peak - 29.0) / 12.0).clamp(0, 2).square().sum(1)


def mid_swing(env):
    c = env.command_manager.get_term("base_velocity")
    d = c.robot.data
    side = ((c.tick + c.phase_offset) % 30 >= 15).long()
    pos = d.body_link_pos_w.torch[:, c.feet][c.rows, side]
    rot = d.body_link_quat_w.torch[:, c.feet][c.rows, side]
    h = pos[:, 2] + quat_apply(rot[:, None, :], c.corners[None])[..., 2].amin(-1)
    t = c.tick % 15
    active = (c.tick >= 30) & (c.vel_command_b[:, 0] > 0.14) & (t >= 5) & (t <= 7)
    return active * ((0.023 - h) / 0.009).clamp(0, 2).square()


@configclass
class CushionCfg(ReserveCfg):
    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.class_type = ContactAction
        self.rewards.impact = RewardTermCfg(func=impact, weight=-4.0)
        self.rewards.mid_swing = RewardTermCfg(func=mid_swing, weight=-5.0)
        self.rewards.soft_landing.weight = -3.0


@configclass
class CushionRunnerCfg(ReserveRunnerCfg):
    experiment_name = "argo_sim2real_v34g_cushion"
    max_iterations = 320

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 0.000035
