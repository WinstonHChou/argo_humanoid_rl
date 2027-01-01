"""Stage one: support before swing, followed by a controlled support reversal."""

import torch

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from ...mdp.reciprocal import ReciprocalCommand
from .v33b_cfg import V33BRewardsCfg
from .v34b_cfg import PhysicsCfg, PhysicsRunnerCfg


class InitiationCommand(ReciprocalCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.rows = torch.arange(self.num_envs, device=self.device)
        self.ready = torch.zeros_like(self.goal, dtype=torch.bool)
        self.lift = self.goal.clone()
        self.prior = self.goal.clone()
        self.last_force = self.goal.new_zeros((self.num_envs, 2))

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        for buf in (self.ready, self.lift, self.prior, self.last_force):
            buf[env_ids] = 0

    def _update_command(self):
        # Increase launch frequency without changing the first 60 standing ticks
        # or the ramp/clock contract. Skip four plateau cycles during training.
        self.age += 120 * (self.age == 180)
        super()._update_command()
        boundary = (self.tick >= 0) & (self.tick % 15 == 0)
        self.prior = torch.where(boundary, self.lift, self.prior)
        self.lift.masked_fill_(boundary, 0.0)
        self.ready.masked_fill_(boundary, False)


def transfer_score(cmd, force, height, lead):
    t = cmd.tick % 15
    side = ((cmd.tick + cmd.phase_offset) % 30 >= 15).long()
    swing = force[cmd.rows, side]
    stance = force[cmd.rows, 1 - side]
    share = stance / (swing + stance).clamp_min(1.0)
    # Four preparatory decisions within the existing half-cycle. Aerial motion
    # cannot count as unloading; require support before awarding swing credit.
    prep = (t < 4) & (stance > 8.0)
    loaded = (stance > 10.0) & (share > 0.82)
    cmd.ready |= (t < 8) & loaded
    clear = (height / 0.018).clamp(0, 1) * cmd.ready * (stance > 8.0) * (swing < 1.0)
    cmd.lift = torch.maximum(cmd.lift, clear)
    pair = (t == 14) & (cmd.tick >= 15)
    landing = (force > 1.0) & (cmd.last_force <= 1.0)
    shock = (landing * ((force - 28.0) / 20.0).clamp(0, 2).square()).sum(1)
    cmd.last_force.copy_(force)
    score = 3.0 * prep * share + 4.0 * clear * ((t >= 4) & (t <= 11))
    score += pair * 12.0 * torch.minimum(cmd.lift, cmd.prior)
    score -= 2.0 * shock + 2.0 * (t < 5) * (swing > 4.0) * (lead > 0.025)
    return score * ((cmd.tick >= 0) & (cmd.tick < 45))


def transfer(env):
    cmd = env.command_manager.get_term("base_velocity")
    d = cmd.robot.data
    force = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
    side = ((cmd.tick + cmd.phase_offset) % 30 >= 15).long()
    feet = d.body_link_pos_w.torch[:, cmd.feet]
    rot = d.body_link_quat_w.torch[:, cmd.feet][cmd.rows, side]
    pos = feet[cmd.rows, side]
    height = pos[:, 2] + quat_apply(rot[:, None, :], cmd.corners[None])[..., 2].amin(-1)
    lead = quat_apply_inverse(cmd.reference, pos - feet[cmd.rows, 1 - side])[:, 0]
    return transfer_score(cmd, force, height, lead)


def balance(env):
    cmd = env.command_manager.get_term("base_velocity")
    d = cmd.robot.data
    force = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
    weak = force.amin(1) / force.sum(1).clamp_min(1.0)
    # Avoid near-single support at rest without imposing exact 50/50 loading.
    tilt = d.projected_gravity_b.torch[:, :2].square().sum(1)
    return (cmd.tick < 0) * (((0.34 - weak) / 0.24).clamp_min(0).square() + 0.5 * (tilt / 0.0036).clamp_max(4.0))


def demand(env):
    term = env.action_manager.get_term("joint_pos")
    change = (term.pending[0] - term.pending[1]).abs()
    return ((change - 0.08).clamp_min(0) / 0.07).square().sum(1).clamp_max(6.0)


@configclass
class TransferRewards(V33BRewardsCfg):
    transfer = RewardTermCfg(func=transfer, weight=1.0)
    balance = RewardTermCfg(func=balance, weight=-1.0)
    demand = RewardTermCfg(func=demand, weight=-0.35)


@configclass
class TransferCfg(PhysicsCfg):
    rewards: TransferRewards = TransferRewards()

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = InitiationCommand
        self.commands.base_velocity.resampling_time_range = (11.0, 11.0)
        self.rewards.correction.weight = -2.5


@configclass
class TransferRunnerCfg(PhysicsRunnerCfg):
    experiment_name = "argo_sim2real_v34b_transfer"
    max_iterations = 600
    save_interval = 100

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 0.00012
        self.algorithm.schedule = "fixed"
