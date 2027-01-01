"""V3.4B physics evaluation. Unchanged V3.3B reward and observation contract."""

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils import configclass

from ...mdp.timed_bus import TimedCfg
from .v33b_cfg import V33BEnvCfg, V33BRunnerCfg
from .v33c_load_cfg import LoadEvents, NewtonFootContactManager


class PhysicsEnv(ManagerBasedRLEnv):
    def _init_sim(self):
        super()._init_sim()
        self.sim.physics_manager.set_decimation(1)
        self._physics_handles_decimation = False


@configclass
class PhysicsCfg(V33BEnvCfg):
    events: LoadEvents = LoadEvents()

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos = TimedCfg(asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True)
        self.events.com_bias_torque = None
        self.events.push_robot = None
        for cfg in (self.sim.physics.newton_mjwarp, self.sim.physics.default):
            cfg.class_type = cfg.solver_cfg.class_type = NewtonFootContactManager
            cfg.solver_cfg.njmax = 208
        # Keep bench torque nominal. Reduced margin is a separate stress test.
        self.events.hip_response = None
        motors = self.scene.robot.actuators
        motors["hip_roll"] = motors["legs"].replace(joint_names_expr=[".*_hip_roll"])
        motors["legs"] = motors["legs"].replace(joint_names_expr=[".*_hip_pitch", ".*_knee_pitch"])


@configclass
class PhysicsRunnerCfg(V33BRunnerCfg):
    experiment_name = "argo_sim2real_v34b_physics"
