"""V3.3C-3: upright launch variation and correlated feedback/command holds."""

import math

import torch

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from ...mdp.hardware import HardwareAction, HardwareActionCfg
from ...mdp.transfer import TransferCommand
from .v33c_load_cfg import LoadEnvCfg, LoadRewards, LoadRunnerCfg


class BurstAction(HardwareAction):
    """One delayed control interval is approximated by an extra held target, not a second filter."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.burst = torch.zeros_like(self.delay, dtype=torch.bool)
        self.bus_index = torch.arange(10, device=self.delay.device)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if hasattr(self, "burst"):
            self.burst[slice(None) if env_ids is None else env_ids] = False

    def _fresh_mask(self, value, step):
        fresh = super()._fresh_mask(value, step)
        draw = torch.rand(self.delay.shape, device=value.device) < self.cfg.burst_prob
        self.burst = torch.where(self.sampled != step, draw & (self.sampled >= 0), self.burst)
        # A random contiguous block in logical read order. Paired ankle reads
        # are subsequently marked stale together in the inherited sample().
        size = torch.randint(3, 8, self.delay.shape, device=value.device)
        start = (torch.rand(self.delay.shape, device=value.device) * (11 - size)).long()
        stale = (self.bus_index >= start) & (self.bus_index < start + size)
        return fresh & ~(self.burst & stale)

    def process_actions(self, actions):
        previous = self.target
        super().process_actions(actions)
        self.target = torch.where(self.burst, previous, self.target)


@configclass
class BurstCfg(HardwareActionCfg):
    class_type: type = BurstAction
    burst_prob: float = 0.002


class VariableHoldCommand(TransferCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        # Existing age-based ramp starts at 61. Shift it to 2–6 s after reset.
        extra = torch.randint(0, 121, self.age[env_ids].shape, device=self.device)
        self.age[env_ids] = -extra
        self.time_left[env_ids] += extra / 30.0


def stance_margin(env):
    # C2 sometimes narrowed the standing pose before the clock even started.
    cmd = env.command_manager.get_term("base_velocity")
    d = cmd.robot.data
    pos = d.body_link_pos_w.torch[:, cmd.feet]
    sep = quat_apply_inverse(yaw_quat(d.root_quat_w.torch), pos[:, 0] - pos[:, 1])
    narrow = ((0.135 - sep[:, 1]) / 0.035).clamp(0, 3)
    stagger = (sep[:, 0] / 0.05).abs().clamp_max(2.0)
    return narrow.square() + 0.5 * stagger * (cmd.tick < 0)


@configclass
class CommsRewards(LoadRewards):
    stance_margin = RewardTermCfg(func=stance_margin, weight=-1.25)


@configclass
class CommsEnvCfg(LoadEnvCfg):
    rewards: CommsRewards = CommsRewards()

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = VariableHoldCommand
        self.actions.joint_pos = BurstCfg(asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True)
        limit = math.radians(1.4)
        self.events.reset_base.params["pose_range"].update(roll=(-limit, limit), pitch=(-limit, limit))


@configclass
class CommsRunnerCfg(LoadRunnerCfg):
    max_iterations = 400
