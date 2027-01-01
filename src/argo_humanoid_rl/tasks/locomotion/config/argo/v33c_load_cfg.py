"""V3.3C-2: contact and loaded tracking sensitivity, not a fitted EVA model."""

import newton
import torch
import warp as wp

from isaaclab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager

from ... import mdp
from ...mdp.transfer import stride_tracking
from .v3_cfg import V3EventsCfg
from .v33c_cfg import V33CEnvCfg, V33CRewardsCfg, V33CRunnerCfg


class NewtonFootContactManager(NewtonMJWarpManager):
    @classmethod
    def _create_solver(cls, model, solver_cfg):
        # Set before allocation so solver pyramids have the correct number of rows.
        body = wp.to_torch(model.shape_body)
        # The Newton viewer adds visual-only meshes on the same foot bodies.
        flags = wp.to_torch(model.shape_flags).int()
        colliding = (flags & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0
        feet = colliding & (body >= 0) & ((body % 11 == 5) | (body % 11 == 10))
        expected = torch.arange(model.world_count, device=body.device)[:, None] * 11 + body.new_tensor([5, 10])
        if not torch.equal(body[feet].sort().values, expected.flatten()):
            raise RuntimeError(f"Expected one collider per foot in {model.world_count} worlds, got {int(feet.sum())}")
        wp.to_torch(model.mujoco.condim)[feet] = 4
        torsion = wp.to_torch(model.shape_material_mu_torsional)
        torsion[body < 0] = 0.0005
        # MJWarp torsion parameter is a length. Stress envelope below the 26 mm half-width.
        torsion[feet] = torch.empty(2 * model.world_count, device=body.device).uniform_(0.001, 0.014)
        solver = super()._create_solver(model, solver_cfg)
        mj = solver.mj_model
        if not all((mj.geom_condim[mj.geom_bodyid == foot] == 4).any() for foot in (6, 11)):
            raise RuntimeError("Foot torsion was not enabled")
        return solver


@configclass
class LoadEvents(V3EventsCfg):
    hip_response = EventTermCfg(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll"]),
            "stiffness_distribution_params": (0.65, 1.10),
            "damping_distribution_params": (0.85, 1.15),
            "operation": "scale",
        },
    )


@configclass
class LoadRewards(V33CRewardsCfg):
    stride = RewardTermCfg(func=stride_tracking, weight=4.0)


@configclass
class LoadEnvCfg(V33CEnvCfg):
    rewards: LoadRewards = LoadRewards()
    events: LoadEvents = LoadEvents()

    def __post_init__(self):
        super().__post_init__()
        for cfg in (self.sim.physics.newton_mjwarp, self.sim.physics.default):
            cfg.class_type = cfg.solver_cfg.class_type = NewtonFootContactManager
            cfg.solver_cfg.njmax = 208


@configclass
class LoadRunnerCfg(V33CRunnerCfg):
    max_iterations = 600
