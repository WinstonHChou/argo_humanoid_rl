"""V4.1C. Locked native/reflected 200 with matched draws and substep contact kinematics."""

import argparse
import hashlib
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from capture_v37a import Contact, T
from eval_v40a import MUS, TASK, ExportableArgoActor, add_launcher_args, launch_simulation, mirror, resolve_task_config
from eval_v41 import probe

SOURCE = Path("logs/rsl_rl/argo_sim2real_v41b_planted/2026-12-18_23-12-18_planted/model_200.pt")
N = 320


class Mechanics(Contact):
    def __call__(self):
        super().__call__()
        raw = self.frames.pop()
        feet = raw[:, 12:34].reshape(-1, 2, 11)
        ids = [6, 11]
        r = T(self.d.xmat)[:, ids]
        cv = T(self.d.cvel)[:, ids]
        pos = T(self.d.xpos)[:, ids]
        # Normal-weighted contact velocity equals velocity at CoP for a rigid body.
        # Use full contact heights via the ground-plane approximation z=0.
        horizontal = (r[:, :, :, :2] @ feet[:, :, 6:8, None]).squeeze(-1)
        local_z = (-pos[:, :, 2] - horizontal[:, :, 2]) / r[:, :, 2, 2].clamp_min(0.1)
        arm = horizontal + r[:, :, :, 2] * local_z[:, :, None]
        rotation = torch.linalg.cross(cv[:, :, :3], arm)
        velocity = cv[:, :, 3:] + torch.linalg.cross(cv[:, :, :3], pos - raw[:, None, :3])
        point = velocity + rotation
        roll = torch.atan2(r[:, :, 2, 1], r[:, :, 2, 2])
        pitch = torch.asin(-r[:, :, 2, 0].clamp(-1, 1))
        data = self.term._asset.data
        j = [1, 4, 6, 9]
        torque = data.applied_torque.torch[:, j].reshape(-1, 2, 2)
        error = (self.term.target[:, j] - data.joint_pos.torch[:, j]).reshape(-1, 2, 2)
        self.frames.append(
            torch.cat(
                (
                    feet[:, :, 2:3],
                    feet[:, :, 6:9],
                    point[:, :, :2],
                    -rotation[:, :, :2],
                    pos[:, :, :2],
                    roll[:, :, None],
                    pitch[:, :, None],
                    raw[:, 10:12, None],
                    torque,
                    error,
                ),
                2,
            )
        )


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
    goal = torch.arange(-3, 4, device=dev).repeat_interleave(N) / 5
    mu = torch.tensor(MUS, device=dev).repeat_interleave(N // 5).repeat(7)
    pre = torch.zeros_like(goal)
    span = 60
    if args.preload:
        pre[::2] = 0.5
        pre[1::2] = -0.5
        span = 105
    out = Path("outputs/v41c") / str(args.seed) / ("pre" if args.preload else "neutral")
    if args.sweep:
        out = out.parent / "sweep"
    out.mkdir(exist_ok=True, parents=True)
    actor = (
        ExportableArgoActor(torch.load(SOURCE, map_location="cpu", weights_only=False)["actor_state_dict"])
        .to(dev)
        .eval()
    )
    env.reset(seed=args.seed)
    env.step(torch.zeros(len(goal), 10, device=dev))
    ref = None
    modes = ["mu04", "mu10", "mu18"] if args.sweep else ["native", "reflected"]
    for mode in modes:
        if args.sweep:
            mu.fill_(int(mode[2:]) / 10)
        obs, _ = env.reset(seed=args.seed)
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
                torch.zeros_like(mu[:, None]) if args.sweep else mu[:, None],
                d.body_mass.torch,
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

        for i in range(270 + span + 90 * args.preload):
            geom[:, [0, 6, 11], 0] = mu[:, None]
            s = probe(i - 90 * args.preload, goal, pre, span)
            x = torch.nn.functional.pad(obs["policy"][:, :39], (0, 4))
            x[:, 6:9] = 0
            x[:, 7] = s
            if i == 90:
                origin = d.body_link_pos_w.torch[:, c.feet, :2].clone()
                u.recorder_manager.record_post_physics_decimation_step = add
            fsum.zero_()
            if args.sweep:
                act = torch.where((goal > 0)[:, None], mirror(actor(mirror(x))), actor(x))
            else:
                act = actor(x) if mode == "native" else mirror(actor(mirror(x)))
            obs, _, done, trunc, _ = env.step(act)
            g = d.projected_gravity_b.torch
            bad |= done | trunc | (g[:, 2] > -0.819152) | ~torch.isfinite(g).all(1)
            if i < 90:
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
                    ),
                    1,
                )
            )
        u.recorder_manager.record_post_physics_decimation_step = lambda: None
        assert len(capture.frames) == 8 * len(frames)
        np.savez(
            out / f"{mode}.npz",
            frames=torch.stack(frames).cpu().numpy(),
            goal=goal.cpu().numpy(),
            pre=pre.cpu().numpy(),
            static=static.cpu().numpy(),
            mu=mu.cpu().numpy(),
        )
        np.save(out / f"{mode}.npy", torch.stack(capture.frames).cpu().numpy())
        print(out, mode, "alive", (~bad).sum().item(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=4121)
    p.add_argument("--preload", action="store_true")
    p.add_argument("--sweep", action="store_true")
    add_launcher_args(p)
    args = p.parse_args()
    if args.sweep and args.preload:
        p.error("Friction sweep is neutral-start only")
    sys.argv = sys.argv[:1]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.seed = args.seed
    cfg.scene.num_envs = N * 7
    cfg.episode_length_s = 17.0
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            run(env, args)
        finally:
            env.close()
