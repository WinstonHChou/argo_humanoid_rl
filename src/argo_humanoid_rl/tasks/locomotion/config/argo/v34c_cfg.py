"""V3.4C: explicit preparation and two scheduled launch swings. Simulation only."""

import torch

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from ...mdp.gait import phase_vector
from ...mdp.reciprocal import reflect
from .v34b_transfer_cfg import InitiationCommand, TransferCfg, TransferRewards, TransferRunnerCfg, balance
from .v34b_walk_cfg import hard_contact, target_accel

PREP = 9


def startup_channels(age, offset, prep_ticks=PREP):
    """age = -1 at rest, zero on first positive decision. +1 prepares left swing."""
    prep = (age >= 0) & (age < prep_ticks)
    phase = phase_vector(torch.where(age >= prep_ticks, age - prep_ticks + offset, -1), 30)
    progress = ((age + 1) / (prep_ticks + 30.0)).clamp(0, 1)
    sign = prep.float() * torch.where(offset == 0, 1.0, -1.0)
    return torch.cat((phase, progress[:, None], sign[:, None]), 1)


def startup_obs(env):
    cmd = env.command_manager.get_term("base_velocity")
    return startup_channels(cmd.launch_age, cmd.phase_offset, cmd.prep_ticks)


def mirror(x):
    if x.shape[-1] == 10:
        return reflect(x)
    if x.shape[-1] not in (43, 46):
        raise ValueError("Expected 43/46 channels")
    return torch.cat((reflect(x[..., :-2]), x[..., -2:-1], -x[..., -1:]), -1)


def mirror_batch(env, obs, actions):
    return (
        None if obs is None else torch.cat((obs, obs.apply(mirror)), 0),
        None if actions is None else torch.cat((actions, mirror(actions)), 0),
    )


class LaunchCommand(InitiationCommand):
    prep_ticks = PREP

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.launch_age = self.tick.clone()
        self.start_feet = self.goal.new_zeros((self.num_envs, 2, 3))
        self.prev_clear = self.goal.new_zeros((self.num_envs, 2))
        self.raised = torch.zeros_like(self.prev_clear, dtype=torch.bool)
        self.landed = self.raised.clone()

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        self.launch_age[env_ids] = -1
        for buf in (self.prev_clear, self.raised, self.landed):
            buf[env_ids] = 0

    def _update_command(self):
        ref = self.reference
        super()._update_command()
        self.launch_age = torch.where(self.vel_command_b[:, 0] > 0, self.launch_age + 1, -1)
        self.tick.masked_fill_(self.launch_age < self.prep_ticks, -1)
        self.reference = torch.where((self.launch_age > 0)[:, None], ref, self.reference)
        self.start_feet = torch.where(
            (self.launch_age <= 0)[:, None, None], self.robot.data.body_link_pos_w.torch[:, self.feet], self.start_feet
        )


def landing_credit(cmd, force, gap, advance):
    # Only the intended foot is eligible, in its first 15-frame window.
    side = ((cmd.tick + cmd.phase_offset) % 30 >= 15).long()
    scheduled = (cmd.tick >= 0) & (cmd.tick < 30)
    eligible = torch.stack((side == 0, side == 1), 1) & scheduled[:, None]
    clear = gap.clamp(0, 0.020) * eligible * (force < 1.0) * (force.flip(1) > 5.0)
    sustained = torch.minimum(clear, cmd.prev_clear)
    cmd.prev_clear = clear
    cmd.raised |= sustained >= 0.015
    contact = force > 1.0
    step = cmd.raised & contact & eligible & (advance > 0.025) & ~cmd.landed
    cmd.raised &= ~contact
    cmd.landed |= step
    return 5.0 * sustained.sum(1) / 0.020 + step.any(1) * (20.0 + 15.0 * cmd.landed.all(1))


def initiation(env):
    cmd = env.command_manager.get_term("base_velocity")
    d = cmd.robot.data
    pos = d.body_link_pos_w.torch[:, cmd.feet]
    rot = d.body_link_quat_w.torch[:, cmd.feet]
    gap = pos[:, :, 2] + quat_apply(rot[:, :, None, :], cmd.corners[None, None])[..., 2].amin(-1)
    delta = quat_apply_inverse(cmd.reference[:, None, :], pos - cmd.start_feet)
    force = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
    stance = force[cmd.rows, (cmd.phase_offset == 0).long()]
    share = stance / force.sum(1).clamp_min(1.0)
    goal = 0.55 + 0.34 * ((cmd.launch_age + 1) / PREP).clamp(0, 1)
    shift = torch.exp(-((share - goal) / 0.18).square()) * (stance > 7.0)
    slip = (delta[:, :, :2].norm(dim=2).amax(1) / 0.015).square().clamp_max(3.0)
    prep = (cmd.launch_age >= 0) & (cmd.launch_age < PREP)
    return prep * (3.0 * shift - 2.0 * slip) + landing_credit(cmd, force, gap, delta[:, :, 0])


def quiet_balance(env):
    return balance(env) * (env.command_manager.get_term("base_velocity").launch_age < 0)


@configclass
class LaunchRewards(TransferRewards):
    initiation = RewardTermCfg(func=initiation, weight=1.0)
    balance = RewardTermCfg(func=quiet_balance, weight=-1.0)
    hard_contact = RewardTermCfg(func=hard_contact, weight=-1.0)
    target_accel = RewardTermCfg(func=target_accel, weight=-0.25)


@configclass
class LaunchCfg(TransferCfg):
    rewards: LaunchRewards = LaunchRewards()

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = LaunchCommand
        self.observations.policy.phase.func = startup_obs
        self.observations.critic.phase.func = startup_obs
        self.rewards.launch_heading.weight = -3.0


@configclass
class LaunchRunnerCfg(TransferRunnerCfg):
    experiment_name = "argo_sim2real_v34c_launch"

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.symmetry_cfg.data_augmentation_func = mirror_batch
        self.algorithm.learning_rate = 0.00010
