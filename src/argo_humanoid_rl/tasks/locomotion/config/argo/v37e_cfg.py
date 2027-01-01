"""Contact uncertainty and protected first swing. Solver settings are not material labels."""

from pathlib import Path

import torch
import warp as wp

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from .v37c_cfg import RecoveryEnv
from .v37d_cfg import AnchoredCfg, AnchoredPPO, AnchoredRunnerCfg


class ProtectedPPO(AnchoredPPO):
    teacher_checkpoint = Path("logs/rsl_rl/argo_sim2real_v37d_anchored/2026-12-16_22-11-45_teacher/model_6080.pt")
    anchor_coefficient = 120.0


def interpolate_contact(base, amount, damping):
    target = base.new_tensor([0.025, 1.0, 0.65, 0.93, 0.002])
    values = torch.lerp(base, target, amount[:, None, None])
    values[:, :, 1] += amount[:, None] * damping[:, None]
    return values


class ComplianceEnv(RecoveryEnv):
    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if not self.cfg.commands.base_velocity.random_start:
            return
        m = self.sim.physics_manager._solver.mjw_model
        ref, imp = wp.to_torch(m.geom_solref), wp.to_torch(m.geom_solimp)
        if not hasattr(self, "original_contact"):
            self.geoms = torch.tensor([0, 6, 11], device=self.device)
            self.original_contact = torch.cat((ref[:, self.geoms, :2], imp[:, self.geoms, :3]), 2)
            print("V37E initial solver settings", self.original_contact[0].tolist(), flush=True)
            assert len(ref) == len(imp) == self.num_envs and (self.original_contact[:, :, 0] > 0).all()
        ids = torch.arange(self.num_envs, device=self.device)[env_ids] if isinstance(env_ids, slice) else env_ids.long()
        amount = ((torch.rand(len(ids), device=self.device) - 0.35) / 0.65).clamp_min(0)
        damping = torch.rand_like(amount) * 0.3 - 0.15
        vals = interpolate_contact(self.original_contact[ids], amount, damping)
        ref[ids[:, None], self.geoms, :2] = vals[:, :, :2]
        imp[ids[:, None], self.geoms, :3] = vals[:, :, 2:]


def launch_deficit(c):
    # dynamic_launch has already accumulated peak two-sample supported height in each scheduled window.
    side = ((c.tick + c.phase_offset) % 30 >= 15).long()
    peak = c.peak[c.rows, side]
    active = (c.tick >= 0) & (c.tick < 30) & (c.tick % 15 >= 8)
    return active * ((0.021 - peak) / 0.008).clamp(0, 2).square()


def reserve(env):
    return launch_deficit(env.command_manager.get_term("base_velocity"))


@configclass
class ComplianceCfg(AnchoredCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards.initial_reserve = RewardTermCfg(func=reserve, weight=-10.0)


@configclass
class ComplianceRunnerCfg(AnchoredRunnerCfg):
    experiment_name = "argo_sim2real_v37e_compliance"
    max_iterations = 120

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name = f"{__name__}:ProtectedPPO"
        self.algorithm.learning_rate = 0.00002
