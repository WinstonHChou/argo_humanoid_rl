"""Matched standing, cancellation and walking screens with measured gyro timing."""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from eval_v36b import MUS, quat_apply, quat_apply_inverse, sole_vertices, yaw_quat
from eval_v36d import (
    TASK,
    ExportableArgoActor,
    Timing,
    add_launcher_args,
    launch_simulation,
    resolve_task_config,
    startup_channels,
)
from summary_v36e import qualification


@torch.inference_mode()
def run(env, args):
    u = env.unwrapped
    dev = u.device
    term = u.action_manager.get_term("joint_pos")
    c = u.command_manager.get_term("base_velocity")
    d = c.robot.data
    fr = wp.to_torch(u.sim.physics_manager._solver.mjw_model.geom_friction)[:, :, 0]
    mu = torch.tensor(MUS, device=dev).repeat_interleave(64).repeat(5)
    hull = torch.tensor(sole_vertices(), device=dev, dtype=torch.float32)
    group = torch.arange(5, device=dev).repeat_interleave(320)
    side = 15 * (group == 4).long()
    end = torch.tensor([0, 270, 270, 480, 480], device=dev)[group]
    out = args.output / args.run.name / ("combined" if args.combined else "nominal") / str(args.seed)
    out.mkdir(parents=True, exist_ok=True)
    env.reset(seed=args.seed)
    env.step(torch.zeros(1600, 10, device=dev))
    base = None
    for name in args.models:
        actor = (
            torch.jit.load("outputs/exported/argo_sim2real_v34g_30hz.jit.pt", map_location=dev).eval()
            if name in ("source", "timer")
            else ExportableArgoActor(
                torch.load(
                    args.parent if name == "parent" else args.run / f"model_{name}.pt",
                    map_location="cpu",
                    weights_only=False,
                )["actor_state_dict"]
            )
            .to(dev)
            .eval()
        )
        obs, _ = env.reset(seed=args.seed)
        if args.soft_contact or args.mid_contact:
            # Interpolate once from the baseline, never from the previous policy's settings.
            m = u.sim.physics_manager._solver.mjw_model
            solref, imp = wp.to_torch(m.geom_solref), wp.to_torch(m.geom_solimp)
            ids = [0, 6, 11]
            if base is None:
                amount = 0.5 if args.mid_contact else 1.0
                ref_goal = torch.lerp(solref[:, ids, :2], solref.new_tensor([0.025, 1.0]), amount)
                imp_goal = torch.lerp(imp[:, ids, :3], imp.new_tensor([0.65, 0.93, 0.002]), amount)
            solref[:, ids, :2] = ref_goal
            imp[:, ids, :3] = imp_goal
        static = torch.cat((term.bias, term.delay, term.mount, term.offset_xy, term.weight, term.rest), 1).clone()
        if base is None:
            base = static
        torch.testing.assert_close(base, static, rtol=0, atol=0)
        bad = group < 0
        timer = Timing(mu)
        age = torch.full_like(group, -1)
        frames = []
        samples = []

        def record(samples=samples):
            f = c.sensor.data.net_normal_forces_w.torch[:, c.sids, 2].abs().amax(1)
            p = (d.applied_torque.torch * d.joint_vel.torch).abs().sum(1)
            samples.append(torch.stack((f, p), 1))

        for k in range(720):
            fr[:, [0, 6, 11]] = mu[:, None]
            if k == 180:
                u.recorder_manager.record_post_physics_decimation_step = record
                origin = d.body_link_pos_w.torch[:, [5, 10]].clone()
                ref = yaw_quat(d.root_quat_w.torch)
            if k == 420:
                u.recorder_manager.record_post_physics_decimation_step = lambda: None
            v = 0.006 * (end - k).clamp(0, max(0, min(30, k - 179)))
            v.masked_fill_((group == 1) & (k >= 186), 0.0)
            age = torch.where(v > 0, age + 1, -1)
            x = obs["policy"][:, :39]
            t = timer.update(age, side, x[:, :3])
            if name == "source" or args.fixed_clock:
                t = age
            if k == 186:
                delay = timer.delay.clone() if name != "source" and not args.fixed_clock else torch.zeros_like(age)
            x = torch.cat((x, startup_channels(t, side, 6)), 1)
            x[:, 6] = v
            prev = term.pending[0].clone()
            obs, _, done, trunc, _ = env.step(actor(x))
            tilt = torch.rad2deg(torch.acos((-d.projected_gravity_b.torch[:, 2]).clamp(-1, 1)))
            bad |= done | trunc | (tilt >= 35)
            if k < 180:
                continue
            pos = d.body_link_pos_w.torch[:, [5, 10]]
            rot = d.body_link_quat_w.torch[:, [5, 10]]
            gap = (pos[:, :, None, :] + quat_apply(rot[:, :, None, :], hull[None]))[..., 2].amin(-1)
            f = c.sensor.data.net_normal_forces_w.torch[:, c.sids, 2].abs()
            adv = quat_apply_inverse(ref[:, None, :], pos - origin)[:, :, 0]
            axis = torch.zeros_like(d.root_pos_w.torch)
            axis[:, 0] = 1.0
            direction = quat_apply_inverse(ref, quat_apply(d.root_quat_w.torch, axis))
            yaw = torch.rad2deg(torch.atan2(direction[:, 1], direction[:, 0]))
            frames.append(
                torch.cat(
                    (
                        gap,
                        f,
                        adv,
                        torch.stack(
                            (
                                bad,
                                tilt,
                                yaw,
                                (term.pending[0] - prev).abs().amax(1),
                                term.saturated,
                                d.root_lin_vel_b.torch[:, :2].norm(dim=1),
                                d.root_ang_vel_b.torch.norm(dim=1),
                            ),
                            1,
                        ),
                    ),
                    1,
                )
            )
        a = torch.stack(frames).cpu().numpy()
        b = torch.stack(samples).cpu().numpy()
        assert b.shape == (1920, 1600, 2) and np.isfinite(a).all() and np.isfinite(b).all()
        extra = delay.cpu().numpy()
        if args.soft_contact or args.mid_contact:
            torch.testing.assert_close(solref[:, ids, :2], ref_goal)
            torch.testing.assert_close(imp[:, ids, :3], imp_goal)
        np.savez(out / name, frames=a, samples=b, delay=extra, static=static.cpu().numpy())
        print(name, flush=True)
        for profile, scores in qualification(out / f"{name}.npz").items():
            print(profile, scores, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--parent", type=Path)
    p.add_argument("--models", nargs="+", default=["source", "timer", "6079"])
    p.add_argument("--seed", type=int, default=3701)
    p.add_argument("--combined", action="store_true")
    contacts = p.add_mutually_exclusive_group()
    contacts.add_argument("--soft-contact", action="store_true")
    contacts.add_argument("--mid-contact", action="store_true")
    p.add_argument("--fixed-clock", action="store_true", help="Use original six-frame G timing for all candidates")
    p.add_argument("--output", type=Path, default=Path("outputs/v36e/qualification"))
    add_launcher_args(p)
    args = p.parse_args()
    if args.soft_contact:
        args.output = args.output / "soft_proxy"
    elif args.mid_contact:
        args.output = args.output / "mid_proxy"
    sys.argv = sys.argv[:1]
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = 1600
    cfg.episode_length_s = 26.0
    cfg.seed = args.seed
    cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    cfg.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
    if args.combined:
        from argo_humanoid_rl.tasks.locomotion.config.argo.v33c_load_cfg import LoadEvents

        cfg.events.hip_response = LoadEvents().hip_response
        roll = cfg.scene.robot.actuators["hip_roll"]
        roll.saturation_effort = roll.actuator_effort_limit = 2.8
        cfg.actions.joint_pos.burst_prob = 0.002
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            run(env, args)
        finally:
            env.close()
