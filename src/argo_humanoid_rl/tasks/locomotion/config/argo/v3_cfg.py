"""PLA + EVA forward-only V3. The USD remains unchanged; approximate foam as rigid traction."""

from isaaclab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from ... import mdp
from ...mdp.gait import RampCommand, clock, forward_speed, stepping
from .env_cfg import ObservationsCfg
from .v2_cfg import HardwarePolicyCfg, V2EnvCfg, V2RewardsCfg, V2RunnerCfg
from .variants_cfg import Sim2RealEventCfg

PLA_FOOT_KG = 0.04669 + (0.06850 - 0.06325) / 2


@configclass
class V3ActorCfg(HardwarePolicyCfg):
    phase = ObservationTermCfg(func=clock)


@configclass
class V3CriticCfg(ObservationsCfg.CriticCfg):
    phase = ObservationTermCfg(func=clock)


@configclass
class V3EventsCfg(Sim2RealEventCfg):
    pla_mass = EventTermCfg(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=[".*_feet"]),
            "mass_distribution_params": (0.9 * PLA_FOOT_KG, 1.1 * PLA_FOOT_KG),
            "operation": "abs",
            "recompute_inertia": True,
        },
    )


@configclass
class V3RewardsCfg(V2RewardsCfg):
    track_lin_vel_xy_exp = RewardTermCfg(func=forward_speed, weight=4.0)
    stepping = RewardTermCfg(func=stepping, weight=1.0)
    feet_air_time = None


@configclass
class V3EnvCfg(V2EnvCfg):
    events: V3EventsCfg = V3EventsCfg()
    rewards: V3RewardsCfg = V3RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy = V3ActorCfg()
        self.observations.critic = V3CriticCfg()
        command = self.commands.base_velocity
        command.class_type = RampCommand
        command.ranges.lin_vel_x = (0.10, 0.25)
        command.ranges.lin_vel_y = command.ranges.ang_vel_z = (0.0, 0.0)
        command.rel_standing_envs = 0.04
        command.resampling_time_range = (15.0, 15.0)
        command.debug_vis = False
        ground = self.scene.ground.spawn.physics_material
        ground.static_friction = ground.dynamic_friction = 0.4
        self.events.physics_material.params.update(static_friction_range=(0.4, 1.8), dynamic_friction_range=(0.4, 1.8))
        self.rewards.track_ang_vel_z_exp.weight = 1.0
        self.rewards.feet_slide.weight = -0.6
        self.rewards.action_rate_l2.weight = -0.1
        self.rewards.acceleration.weight = -0.04
        self.rewards.mechanical_power.weight = -0.02
        self.rewards.feet_impact.weight = -0.015


@configclass
class V3RunnerCfg(V2RunnerCfg):
    experiment_name = "argo_sim2real_v3_pla"
    max_iterations = 1200

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.entropy_coef = 0.003
        self.algorithm.gamma = 0.995
