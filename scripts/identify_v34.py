"""V3.4A: replay applied hardware targets, without a policy or robot I/O."""

import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from diagnose_v2_gait import add_launcher_args

from isaaclab.app import launch_simulation

from isaaclab_tasks.utils import resolve_task_config

import argo_humanoid_rl.tasks  # noqa: F401

TRIALS = ["walk_v33b_020_pla", "walk_v32_020_pla", "walk_v32_020_pla_02"]
TASK = "ArgoHumanoidRl-Locomotion-Argo-Sim2RealV3.3B"
START = 100
FIRST = 160
END = 229
DELAYS = [0, 4, 8, 12, 16, 20, 24]


def logs(folder):
    trials = []
    for name in TRIALS:
        rows = [json.loads(line) for line in (folder / (name + ".jsonl")).read_text().splitlines()]
        rows = [r for r in rows if r["record_type"] == "step"]
        assert (
            [r["step"] for r in rows] == list(range(len(rows))) and rows[180]["cmd"][0] > 0 and rows[179]["cmd"][0] == 0
        )
        trials.append(rows)

    def field(key):
        return np.stack(
            [np.array([r[key] for r in rows])[np.minimum(np.arange(END), len(rows) - 1)] for rows in trials], 1
        )

    return dict(
        names=TRIALS,
        q=field("joint_pos_rad"),
        target=field("q_applied_rad"),
        fresh=field("joint_fresh"),
        gravity=field("projected_gravity"),
        gyro=field("base_ang_vel"),
        t=field("t_s"),
        lengths=[len(r) for r in trials],
    )


class Replay:
    """At substep s of frame k apply the most recent target with emission time <= 8*k+s-delay."""

    def __init__(self, term, targets):
        self.term = term
        self.targets = targets
        self.original = term.apply_actions
        self.delay = 8
        self.step = START
        self.substep = 0

    def __call__(self):
        index = self.step + (self.substep - self.delay) // 8
        self.term.target = self.targets[index] - self.term.bias
        self.original()
        self.substep += 1


@torch.inference_mode()
def run(env, raw, n, seed, out, preload=False):
    u = env.unwrapped
    manager = u.sim.physics_manager
    assert u.cfg.decimation == 8 and abs(u.physics_dt - 1 / 240) < 1e-8
    manager.set_decimation(1)
    u._physics_handles_decimation = False
    term = u.action_manager.get_term("joint_pos")
    cmd = u.command_manager.get_term("base_velocity")
    d = u.scene["robot"].data
    targets = torch.tensor(raw["target"], device=u.device, dtype=torch.float32).repeat_interleave(n, dim=1)
    replay = Replay(term, targets)
    term.apply_actions = replay
    zeros = torch.zeros_like(targets[0])
    env.reset(seed=seed)
    env.step(zeros)
    mu = torch.linspace(0.4, 1.8, n, device=u.device).repeat(len(TRIALS))
    friction = wp.to_torch(manager._solver.mjw_model.geom_friction)[:, :, 0]
    results = []
    baseline = None
    torques = np.linspace(-0.60, 0.15, 11) if preload else np.full(len(DELAYS), np.nan)
    delays = [8] * len(torques) if preload else DELAYS
    for delay, torque in zip(delays, torques, strict=True):
        env.reset(seed=seed)
        if preload:
            # Vary the external roll moment only. Not a measurement of robot CoM.
            robot = u.scene["robot"]
            ids = robot.find_bodies("torso")[0]
            assert len(ids) == 1
            wrench = torch.zeros((len(mu), 1, 3), device=u.device)
            wrench[:, :, 0] = float(torque)
            robot.permanent_wrench_composer.set_forces_and_torques_index(
                forces=torch.zeros_like(wrench), torques=wrench, body_ids=ids, env_ids=slice(None)
            )
        static = torch.cat([term.bias, term.mount], 1).clone()
        if baseline is not None:
            torch.testing.assert_close(static, baseline)
        else:
            baseline = static
        failed = torch.zeros(len(mu), device=u.device, dtype=torch.bool)
        series = []
        for k in range(START, END):
            # Keep delay constant through the standing burn-in. Sample BEFORE each target.
            replay.step = k
            replay.substep = 0
            replay.delay = delay
            friction[:, [0, 6, 11]] = mu[:, None]
            if k >= FIRST:
                force = cmd.sensor.data.net_normal_forces_w.torch[:, cmd.sids, 2].abs()
                series.append(
                    torch.cat(
                        (term.encoder, d.projected_gravity_b.torch, d.root_ang_vel_b.torch, force, failed[:, None]), 1
                    )
                )
            _, _, done, trunc, _ = env.step(zeros)
            assert replay.substep == 8
            if k in (180, 186, 205):
                data = manager._solver.mjw_data
                size = int(wp.to_torch(data.nacon).item())
                c = data.contact
                pair = wp.to_torch(c.geom)[:size]
                foot = (pair == 0).any(1) & ((pair == 6) | (pair == 11)).any(1)
                ids = wp.to_torch(c.worldid)[:size][foot].long()
                assert ids.numel() and torch.allclose(wp.to_torch(c.friction)[:size, 0][foot], mu[ids])
                assert (wp.to_torch(c.dim)[:size][foot] == manager._solver.mj_model.geom_condim[6]).all()
            failed |= done | trunc | (d.projected_gravity_b.torch[:, 2] > -0.819152)
        a = torch.stack(series).cpu().numpy().reshape(END - FIRST, len(TRIALS), n, 19)
        print(
            "delay substeps",
            delay,
            "standing valid",
            n - a[20, :, :, -1].sum(1),
            "median prelaunch q diff deg",
            0 if not results else np.rad2deg(np.median(abs(a[20, :, :, :10] - results[0][20, :, :, :10]))),
            flush=True,
        )
        results.append(a)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        **raw,
        sim=np.stack(results),
        condim=manager._solver.mj_model.geom_condim[6],
        first=FIRST,
        seed=seed,
        delay=delays,
        roll_torque=torques,
        mu=mu[:n].cpu().numpy(),
        static=baseline.cpu().numpy(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--logs", type=Path, default=Path("../../logs"))
    p.add_argument("--out", type=Path, default=Path("outputs/v34a/replay.npz"))
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--seed", type=int, default=151)
    p.add_argument("--load", action="store_true", help="C-Load hip-gain and torsional contact sensitivity")
    p.add_argument("--preload", action="store_true", help="Sweep constant torso roll moment at 1 frame delay")
    add_launcher_args(p)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    if args.out == Path("outputs/v34a/replay.npz") and (args.load or args.preload):
        p.error("Provide a separate --out path for sensitivity sweeps")
    raw = logs(args.logs)
    task = TASK[:-1] + "C-Load" if args.load else TASK
    cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point")
    cfg.seed = args.seed
    cfg.scene.num_envs = len(TRIALS) * args.n
    cfg.events.push_robot = None
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.actions.joint_pos.drop_prob = 0.0
    with launch_simulation(cfg, args):
        env = gym.make(task, cfg=cfg)
        try:
            run(env, raw, args.n, args.seed, args.out, args.preload)
        finally:
            env.close()


if __name__ == "__main__":
    main()
