"""V3.4B substep actuator queue, sequential sensor sampling and torso loads."""

import torch

from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from .hardware import HardwareAction, HardwareActionCfg

# Canonical L then R joints -> physical read slots in ID order 11..15,21..25.
SLOTS = (9, 8, 7, 5, 6, 4, 3, 2, 0, 1)


def interpolate(history, age):
    """Newest state first, age in physics ticks, per-channel interpolation."""
    age = age.clamp(0, history.shape[0] - 1)
    low = age.long()
    a = history.gather(0, low[None])[0]
    b = history.gather(0, (low + 1).clamp_max(history.shape[0] - 1)[None])[0]
    return torch.lerp(a, b, age - low)


def poll_pose(history, ages):
    q = interpolate(history, ages)
    # Linearized CAD actuator pair at neutral: low ~ p-r, high ~ p+r
    # (after sign and scale conversion). Not nonlinear linkage dynamics.
    for j in (3, 8):
        other = interpolate(history[:, :, j : j + 2], ages[:, j : j + 2].flip(1))
        low = 1.41 * q[:, j] - 1.26 * other[:, 1]
        high = 1.41 * other[:, 0] + 1.26 * q[:, j + 1]
        q[:, j] = (high + low) / 2.82
        q[:, j + 1] = (high - low) / 2.52
    return q


def queue_index(delay, substep, previous_delay):
    # Availability is per write: a late current write must not resurrect an
    # older command if the previous write has already arrived.
    return torch.where(delay <= substep, 0, torch.where(previous_delay <= 8 + substep, 1, 2))


def cord_force(delta, rest, weight):
    # Unilateral spring to a fixed slack take-up point; capped horizontal pull.
    length = delta.norm(dim=1, keepdim=True).clamp_min(1.0e-6)
    pull = delta / length * ((length - rest) * 6.0).clamp(0.0, 1.0)
    return torch.cat((pull, -weight), 1)


class TimedAction(HardwareAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if env.cfg.decimation != 8 or abs(env.physics_dt - 1 / 240) > 1e-7:
            raise ValueError("V3.4B requires 240/30 Hz")
        q = self.bias
        if not 0 <= cfg.min_delay <= cfg.max_delay <= 16:
            raise ValueError("Command queue supports delays of 0..16 physics ticks")
        self.history = [q.new_zeros((len(q), 16)) for _ in range(13)]
        self.slots = torch.tensor(SLOTS, device=q.device)
        self.offset_xy = q.new_zeros((len(q), 2))
        self.anchor = q.new_zeros((len(q), 2))
        self.weight = q.new_zeros((len(q), 1))
        self.rest = self.weight.clone()
        self.attachment = q.new_tensor([0.075, 0.045, 0.075]).expand(len(q), 3)
        self.torso = self._asset.find_bodies("torso")[0]
        self.stale = torch.zeros_like(q, dtype=torch.bool)
        self.imu_phase = self.weight.clone()
        self.extra = torch.zeros_like(self.delay)
        self.previous_extra = torch.zeros_like(self.delay)
        self.just_reset = torch.ones_like(self.delay, dtype=torch.bool)
        self.fault_next = torch.zeros_like(self.delay)
        # Patterns from the standing log. Slots, not canonical joint indices.
        self.patterns = torch.tensor(
            [[j in ids for j in range(10)] for ids in [(), (5, 6), (2, 6, 8, 9), (3,), (0, 7, 9), (0,), (2, 3)]],
            device=q.device,
        )
        self.substep = 0
        self.reset()

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if not hasattr(self, "history"):
            return
        ids = slice(None) if env_ids is None else env_ids
        for buf in (self.stale, self.extra, self.previous_extra, self.fault_next, *self.history):
            buf[ids] = 0
        q = self.weight[ids]
        self.imu_phase[ids] = torch.rand_like(q) * 0.020
        self.offset_xy[ids] = torch.rand_like(self.offset_xy[ids]) * 0.030 + self.bias.new_tensor([-0.010, -0.015])
        self.weight[ids] = torch.rand_like(q) * 1.5
        self.rest[ids] = 0.72 + torch.rand_like(q) * 0.33
        if not self.cfg.mass_bias:
            self.offset_xy[ids] = 0
        if not self.cfg.tether:
            self.weight[ids] = 0
        else:
            self.weight[ids] *= torch.rand_like(q) > 0.33

    def _state(self):
        d = self._asset.data
        return torch.cat((d.joint_pos.torch, d.root_ang_vel_b.torch, d.projected_gravity_b.torch), 1)

    def _loads(self):
        d = self._asset.data
        q = d.root_quat_w.torch
        attach = d.root_pos_w.torch + quat_apply(q, self.attachment)
        force = cord_force(self.anchor - attach[:, :2], self.rest, self.weight) * (self.weight > 0)
        local = quat_apply_inverse(q, force)
        offset = torch.cat((self.offset_xy, torch.zeros_like(self.weight)), 1)
        torque = torch.linalg.cross(offset, 19.13 * d.projected_gravity_b.torch) + torch.linalg.cross(
            self.attachment, local
        )
        self._asset.permanent_wrench_composer.set_forces_and_torques_index(
            forces=local[:, None], torques=torque[:, None], body_ids=self.torso
        )

    def process_actions(self, actions):
        super().process_actions(actions)
        self.substep = 0
        self.queue = torch.stack(self.pending)
        if self.cfg.mass_bias or self.cfg.tether:
            self._loads()

    def apply_actions(self):
        self.history = [self._state(), *self.history[:-1]]
        # Previous delayed write must not be overwritten by a newer pending command.
        i = queue_index(self.delay + self.extra, self.substep, self.delay + self.previous_extra)
        self.target = self.queue.gather(0, i[None].expand(1, -1, 10))[0] - self.bias
        super().apply_actions()
        self.substep += 1

    def sample(self, step, dt):
        if getattr(self, "last_sample", None) != step:
            self.last_sample = step
            old = self.extra.clone()
            if self.cfg.burst_prob:
                event = torch.rand_like(self.weight) < self.cfg.burst_prob
                pattern = torch.randint(1, 5, self.delay.shape, device=self.delay.device)
                pattern = torch.where(pattern == 4, 5, pattern)
                code = torch.where(self.fault_next > 0, self.fault_next, torch.where(event, pattern, 0))
                self.fault_next = torch.where((code == 3) | (code == 5), code + 1, 0)
                self.stale = self.patterns[code[:, 0]]
            drops = self.stale.sum(1, keepdim=True)
            self.previous_extra = old
            # Fixed 30 Hz decisions: approximate late writes, not variable integration dt.
            self.extra = (drops * 8.4 * 0.24).round().long().clamp_max(16 - self.delay)
            self.imu_phase = (self.imu_phase + dt) % 0.020
        first = self.sampled < 0
        state = self._state()
        history = torch.stack([state, *self.history])
        ages = (9.5 - self.slots) * 1.76
        later = self.stale.long().flip(1).cumsum(1).flip(1)[:, self.slots]
        age = (ages + 8.4 * later) * 0.24 if self.cfg.polling else torch.zeros_like(self.bias)
        if self.cfg.burst_prob:
            # First interval after reset has at most eight valid history samples.
            age = torch.where(self.just_reset, age.clamp_max(8), age)
            self.just_reset = first
        self.reading = torch.where(first, state[:, :10], poll_pose(history[:, :, :10], age))
        imu_age = self.imu_phase * 240 if self.cfg.imu_timing else torch.zeros_like(self.weight)
        self.imu = torch.where(first, state[:, 10:], interpolate(history[:, :, 10:], imu_age.expand(-1, 6)))
        if self.cfg.tether:
            d = self._asset.data
            forward = torch.zeros_like(self.attachment)
            forward[:, 0] = 0.8
            anchor = (
                d.root_pos_w.torch
                + quat_apply(d.root_quat_w.torch, self.attachment)
                + quat_apply(yaw_quat(d.root_quat_w.torch), forward)
            )
            self.anchor = torch.where(first, anchor[:, :2], self.anchor)
        super().sample(step, dt)

    def _encoder_value(self):
        return self.reading + self.bias

    def _fresh_mask(self, value, step):
        return super()._fresh_mask(value, step) & ~self.stale[:, self.slots]

    def imu_values(self):
        return self.imu[:, :3], torch.nn.functional.normalize(self.imu[:, 3:], dim=1)


@configclass
class TimedCfg(HardwareActionCfg):
    class_type: type = TimedAction
    min_delay: int = 6
    max_delay: int = 12
    mount_deg: float = 1.0
    polling: bool = True
    imu_timing: bool = True
    mass_bias: bool = True
    tether: bool = True
    burst_prob: float = 0.0
