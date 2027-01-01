"""V3.7D: constrain standing and launch means without constraining second-cycle recovery."""

from copy import deepcopy
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO

from isaaclab.utils import configclass

from .v33c_load_cfg import LoadEvents
from .v37c_cfg import RecoveryCfg, RecoveryRunnerCfg

PARENT = Path("logs/rsl_rl/argo_sim2real_v37b_support/2026-12-15_21-44-35_edges/model_6040.pt")


def anchor_loss(obs, mean, target):
    # Progress is 0 at rest, 1/36 ... 35/36 during initiation, then 1.
    # Always normalize over the full batch, including batches without any launch samples.
    weight = torch.where(obs[:, 6] <= 0, 0.35, (obs[:, 41] < 1).float())
    return (weight * (mean - target.detach()).square().mean(1)).mean()


class AnchoredPPO(PPO):
    teacher_checkpoint = PARENT
    anchor_coefficient = 12.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        teacher = deepcopy(self.actor)
        teacher.load_state_dict(
            torch.load(self.teacher_checkpoint, map_location=self.device, weights_only=False)["actor_state_dict"]
        )
        teacher.eval().requires_grad_(False)
        sym = self.symmetry
        if not sym or not sym.use_mirror_loss or sym.mirror_loss_coeff <= 0:
            raise ValueError("V3.7D needs the existing mirror objective")
        mirror = sym.compute_loss

        def constrained(actor, batch, original_batch_size):
            # PPO multiplies the result by mirror_loss_coeff. Keep its original symmetry term.
            x = batch.observations[:original_batch_size]
            loss = anchor_loss(x["policy"], actor(x), teacher(x))
            return mirror(actor, batch, original_batch_size) + self.anchor_coefficient * loss / sym.mirror_loss_coeff

        sym.compute_loss = constrained


@configclass
class AnchoredCfg(RecoveryCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.hip_response = LoadEvents().hip_response
        roll = self.scene.robot.actuators["hip_roll"]
        roll.saturation_effort = roll.actuator_effort_limit = 2.8


@configclass
class AnchoredRunnerCfg(RecoveryRunnerCfg):
    experiment_name = "argo_sim2real_v37d_anchored"
    max_iterations = 160

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name = f"{__name__}:AnchoredPPO"
