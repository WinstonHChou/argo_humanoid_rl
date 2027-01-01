"""Compare V4.1D and the frozen right branch, keeping reflection fixed including all standing frames."""

import argparse
import hashlib
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from capture_v41c import (
    MUS,
    SOURCE,
    TASK,
    ExportableArgoActor,
    Mechanics,
    T,
    add_launcher_args,
    launch_simulation,
    mirror,
    resolve_task_config,
)
from eval_v41 import probe

N = 320


class PitchPlay:
    """Optional simulation-only causal play on outgoing hip pitch commands, before the bus queue."""

    def __init__(self, bus, radius):
        self.bus = bus
        self.radius = radius
        self.process = bus.process_actions
        self.writes = None

    def __call__(self, actions):
        self.process(actions)
        q = self.bus.queue[:, :, ::5]
        if self.writes is None:
            self.writes = q.clone()
        current = torch.clamp(self.writes[0], q[0] - self.radius, q[0] + self.radius)
        self.writes = torch.cat((current[None], self.writes[:2]))
        q.copy_(self.writes)


@torch.inference_mode()
def run(env, args):
    assert (
        hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        == "4078316b51c34f1617deb9b60568244490aa179b0683c22ffc0e5c09918bba64"
    )
    u = env.unwrapped
    dev = u.device
    c = u.command_manager.get_term("base_velocity")
    d = c.robot.data
    b = u.action_manager.get_term("joint_pos")
    geom = T(u.sim.physics_manager._solver.mjw_model.geom_friction)
    goal = torch.tensor([-0.4, -0.2, 0.0, 0.0, 0.2, 0.4], device=dev).repeat_interleave(N)
    flip = (torch.arange(len(goal), device=dev) >= 3 * N)[:, None]
    mu = torch.tensor(MUS, device=dev).repeat_interleave(N // 5).repeat(6)
    if args.reversal:
        goal = torch.tensor([0.0, -0.2], device=dev).repeat(3).repeat_interleave(N)
        flip.zero_()
        radius = torch.tensor([0.0, 0.6, 1.0], device=dev).repeat_interleave(2 * N)[:, None].deg2rad()
    pre = torch.zeros_like(goal)
    start, end = (180, 150) if args.long else (90, 30)
    out = Path("outputs/v41d") / args.run.name / str(args.seed) / ("weak" if args.weak else "nominal")
    if args.aligned:
        from argo_humanoid_rl.tasks.locomotion.config.argo.v42a_cfg import geometry

        variant = out.name + ("_long" if args.long else "") + (f"_play{args.play_deg:g}" if args.play_deg else "")
        out = Path("outputs/v42a") / args.run.name / str(args.seed) / variant
    if args.reversal:
        out = Path("outputs/v42c" if args.neutral else "outputs/v42b") / args.run.name / str(args.seed) / variant
    out.mkdir(exist_ok=True, parents=True)
    env.reset(seed=args.seed)
    env.step(torch.zeros(len(goal), 10, device=dev))
    ref = None
    if args.play_deg or args.reversal:
        b.process_actions = PitchPlay(b, radius if args.reversal else np.deg2rad(args.play_deg))
    for k in args.models:
        ck = SOURCE if k == 200 else args.run / f"model_{k}.pt"
        if args.neutral and k == 319:
            from argo_humanoid_rl.tasks.locomotion.config.argo.v42c_cfg import NeutralPPO

            ck = NeutralPPO.teacher_path
            assert hashlib.sha256(ck.read_bytes()).hexdigest() == NeutralPPO.teacher_sha
        actor = (
            ExportableArgoActor(torch.load(ck, map_location="cpu", weights_only=False)["actor_state_dict"])
            .to(dev)
            .eval()
        )
        obs, _ = env.reset(seed=args.seed)
        if args.play_deg or args.reversal:
            b.process_actions.writes = None
        posture = []
        bad = torch.zeros_like(goal, dtype=torch.bool)
        frames = []
        static = torch.cat(
            (
                b.bias,
                b.mount,
                b.offset_xy,
                b.weight,
                b.rest,
                b.imu_phase,
                b.delay.reshape(-1, 1),
                mu[:, None],
                d.body_mass.torch,
                obs["policy"][:, :6],
            ),
            1,
        ).clone()
        if ref is None:
            ref = static
        torch.testing.assert_close(static, ref, atol=0, rtol=0)
        capture = Mechanics(u, b)
        fsum = torch.zeros(len(goal), 2, device=dev)

        def add(capture=capture, fsum=fsum):
            fsum.add_(c.sensor.data.net_normal_forces_w.torch[:, c.sids, 2].abs())
            capture()

        for i in range(start + 210 + end):
            geom[:, [0, 6, 11], 0] = mu[:, None]
            s = probe(i - start + 90, goal, pre, 60)
            x = torch.nn.functional.pad(obs["policy"][:, :39], (0, 4))
            x[:, 6:9] = 0
            x[:, 7] = s
            if args.aligned and i >= start - 30:
                mat = T(u.sim.physics_manager._solver.mjw_data.xmat)[:, 1]
                yaw = torch.atan2(mat[:, 1, 0], mat[:, 0, 0])
                posture.append(torch.cat((geometry(c), yaw[:, None], x[:, 9:19]), 1))
            if i == start:
                origin = d.body_link_pos_w.torch[:, c.feet, :2].clone()
                u.recorder_manager.record_post_physics_decimation_step = add
            fsum.zero_()
            raw = actor(torch.where(flip, mirror(x), x))
            act = torch.where(flip, mirror(raw), raw)
            obs, _, done, trunc, _ = env.step(act)
            g = d.projected_gravity_b.torch
            bad |= done | trunc | (g[:, 2] > -0.819152) | ~torch.isfinite(g).all(1)
            if i < start:
                continue
            drift = (d.body_link_pos_w.torch[:, c.feet, :2] - origin).norm(dim=2)
            frames.append(
                torch.cat(
                    (
                        s[:, None],
                        fsum / 8,
                        torch.zeros_like(drift),
                        drift,
                        g,
                        d.root_ang_vel_b.torch,
                        b.saturated[:, None],
                        bad[:, None],
                        x[:, :6],
                        x[:, 9:19],
                        b.pending[0],
                    ),
                    1,
                )
            )
        u.recorder_manager.record_post_physics_decimation_step = lambda: None
        assert len(capture.frames) == 8 * len(frames)
        if args.aligned:
            np.save(out / f"{k}_posture.npy", torch.stack(posture).cpu().numpy())
        np.savez(
            out / f"{k}.npz",
            frames=torch.stack(frames).cpu().numpy(),
            goal=goal.cpu().numpy(),
            pre=pre.cpu().numpy(),
            static=static.cpu().numpy(),
            mu=mu.cpu().numpy(),
            flip=flip[:, 0].cpu().numpy(),
            source=str(ck),
            **({"play": radius[:, 0].cpu().numpy()} if args.reversal else {}),
        )
        np.save(out / f"{k}.npy", torch.stack(capture.frames).cpu().numpy())
        print(out, k, "alive", (~bad).sum().item(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--models", type=int, nargs="+", required=True)
    p.add_argument("--seed", type=int, default=4131)
    p.add_argument("--long", action="store_true")
    p.add_argument("--weak", action="store_true")
    p.add_argument("--aligned", action="store_true")
    p.add_argument("--reversal", action="store_true")
    p.add_argument("--neutral", action="store_true", help="V4.2C, pinned V4.2B parent at 319")
    p.add_argument("--play-deg", type=float, choices=[0.0, 0.3, 0.6, 1.0], default=0.0)
    add_launcher_args(p)
    args = p.parse_args()
    if args.neutral:
        args.reversal = True
    if args.reversal:
        if args.play_deg or not args.long:
            p.error("Use --long and no fixed play for V4.2B")
        args.aligned = True
    if args.play_deg and not args.aligned:
        p.error("Use --aligned for pitch play")
    sys.argv = sys.argv[:1]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.seed = args.seed
    cfg.scene.num_envs = N * 6
    cfg.episode_length_s = 20.0
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    if args.weak:
        from argo_humanoid_rl.tasks.locomotion.config.argo.v33c_load_cfg import LoadEvents

        cfg.events.hip_response = LoadEvents().hip_response
        roll = cfg.scene.robot.actuators["hip_roll"]
        roll.saturation_effort = roll.actuator_effort_limit = 2.8
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            run(env, args)
        finally:
            env.close()
