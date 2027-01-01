"""Isolate external horn/rod motion relative to a frozen shank; no motor rotor model."""

import numpy as np
from audit_v35c import read
from scipy.spatial.transform import Rotation as R

X, Y, _ = np.eye(3)


def turn(axis, theta):
    return R.from_rotvec(theta[:, None] * axis).as_matrix()


def dot(a, b):
    return (a * b).sum(-1)


def solve(branch, pitch, roll):
    pivot = np.array(branch["shaft_point_m"])
    v = np.array(branch["neutral_horn_vector_m"])
    length = branch["ball_spacing_m"]
    y = turn(Y, pitch)
    bottom = y @ turn(X, roll) @ branch["foot_to_rod_m"]
    theta = np.zeros_like(pitch)
    for _ in range(15):
        arm = turn(Y, theta) @ v
        line = pivot + arm - bottom
        den = dot(line, np.cross(Y, arm))
        assert np.min(abs(den)) > 1e-9
        residual = dot(line, line) - length**2
        if np.max(abs(residual)) < 1e-13:
            break
        theta -= residual / (2 * den)
    else:
        raise ValueError("ankle closure failed")
    jac = np.stack([dot(line, np.cross(axis, bottom)) / den for axis in [Y, y @ X]], 1)
    return theta, jac, pivot + arm, line / length


def articulate(bodies, states, q, dq):
    details = {b["name"]: b for b in read("detailed_rigid_bodies")["bodies"]}
    mechanisms = read("ankle_mechanism")["mechanisms"]
    result = dict(bodies)
    for side, j in [("left", 3), ("right", 8)]:
        mech = mechanisms[side]
        basis = np.array(mech["R_robot_from_ankle"])
        origin = mech["origin_robot_m"]
        p, v, _, _ = states[side + "_ankle"]
        _, _, r, w = states[side + "_shank"]
        for branch in mech["branches"].values():
            theta, jac, top, direction = solve(branch, q[:, j], q[:, j + 1])
            pivot = np.array(branch["shaft_point_m"])
            neutral = np.array(branch["horn_to_rod_m"])
            initial = (neutral - branch["foot_to_rod_m"]) / branch["ball_spacing_m"]
            axis = np.cross(initial, direction)
            sine = np.linalg.norm(axis, axis=1)
            rod = R.from_rotvec(
                axis * (np.arctan2(sine, dot(initial, direction)) / np.maximum(sine, 1e-14))[:, None]
            ).as_matrix()
            # Minimum rotation from reference. No independent ball-joint spin.
            rate = np.gradient(rod, 1 / 240, axis=0) @ rod.transpose(0, 2, 1)
            rate = (rate - rate.transpose(0, 2, 1)) * 0.5
            spin = np.stack([rate[:, 2, 1], rate[:, 0, 2], rate[:, 1, 0]], 1)
            drive = dot(jac, dq[:, j : j + 2])[:, None] * Y
            topvel = np.cross(drive, top - pivot)
            for kind, start, end, orient, omega, linear in [
                ("horn", pivot, np.broadcast_to(pivot, top.shape), turn(Y, theta), drive, 0 * top),
                ("rod", neutral, top, rod, spin, topvel),
            ]:
                name = branch[kind]
                b = details[name]
                m = b["mass_kg"]
                c = basis.T @ (np.array(b["com_robot_m"]) - origin) - start
                i = basis.T @ b["inertia_com_robot_kg_m2"] @ basis
                # Subtract the same group's frozen contribution before adding its moving one.
                result[name + "_fixed"] = (-m, c, -i, None)
                d = r @ start
                states[name + "_fixed"] = (p + d, v + np.cross(w, d), r, w)
                result[name] = (m, c, i, None)
                d = (r @ end[..., None])[..., 0]
                states[name] = (
                    p + d,
                    v + np.cross(w, d) + (r @ linear[..., None])[..., 0],
                    r @ orient,
                    w + (r @ omega[..., None])[..., 0],
                )
    return result
