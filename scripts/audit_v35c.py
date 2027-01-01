"""Compare SolidWorks, USD and live solver inertias in straight FLU axes."""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
from pxr import Usd, UsdPhysics
from scipy.spatial.transform import Rotation as R

ROOT = Path("outputs/v35c")
ZIP = Path("logs/argo_cad_inertia_audit.zip")
USD = Path("../../assets/usd/robot.usda")
PREFIX = "argo_cad_inertia_audit/"


def read(name):
    with zipfile.ZipFile(ZIP) as z:
        return json.loads(z.read(PREFIX + name + ".json"))


def verify():
    with zipfile.ZipFile(ZIP) as z:
        names = set()
        for line in z.read(PREFIX + "SHA256SUMS").decode("utf-8-sig").splitlines():
            key, name = line.split(maxsplit=1)
            name = PREFIX + name.lstrip("*")
            names.add(name)
            assert hashlib.sha256(z.read(name)).hexdigest() == key
        assert names == set(z.namelist()) - {PREFIX + "SHA256SUMS"}
        print("verified", len(names), "files")


def shift(d):
    return np.eye(3) * (d @ d) - np.outer(d, d)


def aggregate(parts):
    m = sum(v[0] for v in parts)
    p = sum(w * c for w, c, _ in parts) / m
    return m, p, sum(i + w * shift(c - p) for w, c, i in parts)


def cad(steel=False, pla=False):
    src = read("straight_reference")
    parts = read("components")["bodies"]
    tf = read("posture_mass_properties")["poses"]["straight"]["body_transforms_from_saved"]
    bodies = {}
    count = 0
    for b in src["bodies"]:
        key = b["name"]
        o = np.array(b["body_origin_robot_m"])
        items = []
        for v in parts:
            if v["equivalent_body"] != key:
                continue
            r, t = map(np.array, tf[key])
            scale = 1
            if steel and v["category"] == "hardware" and abs(v["effective_density_kg_m3"] - 1000) < 1:
                scale = 7800 / v["effective_density_kg_m3"]
                count += 1
            if pla and "/feet_pad-" in v["id"]:
                scale = 0.03425 / v["mass_kg"]
            items.append(
                (scale * v["mass_kg"], r @ v["com_robot_m"] + t - o, scale * r @ v["inertia_com_robot_kg_m2"] @ r.T)
            )
        props = aggregate(items)
        if not steel and not pla:
            for value, field in zip(props, ["mass_kg", "com_local_m", "inertia_com_local_kg_m2"], strict=True):
                np.testing.assert_allclose(value, b[field], atol=1e-10)
        bodies[key.replace("shin", "shank")] = (*props, o)
    assert count == (225 if steel else 0)
    return bodies


def usd():
    stage = Usd.Stage.Open(str(USD.resolve()))
    bodies = {}
    origins = {"torso": np.zeros(3)}
    joints = [UsdPhysics.RevoluteJoint(p) for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
    for _ in range(5):
        for j in joints:
            parent = j.GetBody0Rel().GetTargets()[0].name
            child = j.GetBody1Rel().GetTargets()[0].name
            if parent in origins:
                origins[child] = (
                    origins[parent] + np.array(j.GetLocalPos0Attr().Get()) - np.array(j.GetLocalPos1Attr().Get())
                )
    for name, o in origins.items():
        api = UsdPhysics.MassAPI(stage.GetPrimAtPath("/Robot/" + name))
        q = api.GetPrincipalAxesAttr().Get()
        r = (
            R.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()
            if api.GetPrincipalAxesAttr().HasAuthoredValue()
            else np.eye(3)
        )
        bodies[name] = (
            api.GetMassAttr().Get(),
            np.array(api.GetCenterOfMassAttr().Get()),
            r @ np.diag(api.GetDiagonalInertiaAttr().Get()) @ r.T,
            o,
        )
    assert len(bodies) == 11
    return bodies


def solver(z, index):
    origins = {1: np.zeros(3)}
    bodies = {}
    for j, name in enumerate(z["names"], 1):
        if j > 1:
            origins[j] = origins[z["parents"][j]] + z["body_pos"][index, j]
        rot = R.from_quat(np.roll(z["body_iquat"][index, j], -1)).as_matrix()
        bodies[str(name)] = (
            float(z["body_mass"][index, j]),
            z["body_ipos"][index, j].astype(float),
            rot @ np.diag(z["body_inertia"][index, j]) @ rot.T,
            origins[j],
        )
    return bodies


def whole(bodies):
    return aggregate([(m, c + o, i) for m, c, i, o in bodies.values()])


def surfaces():
    points = {}
    with zipfile.ZipFile(ZIP) as z:
        for side, f in read("foot_geometry")["feet"].items():
            with z.open(PREFIX + side + "_sole_heightmap.csv") as src:
                grid = np.genfromtxt(src, delimiter=",", skip_header=1)
            points[side] = np.vstack([f["lowest_vertices_local_m"], grid[np.isfinite(grid).all(1)]])
    return points


def sole(q, attitude, underside=None):
    feet = read("foot_geometry")["feet"]
    src = read("straight_reference")
    points = {}
    frames = {"torso": (np.zeros(3), attitude)}
    for angle, j in zip(q, src["joints"], strict=True):
        p, r = frames[j["parent"]]
        p = p + r @ j["point_parent_m"]
        r = r @ R.from_rotvec(angle * np.array(j["axis_child"])).as_matrix()
        frames[j["child"]] = p, r
    for side, f in feet.items():
        p, r = frames[side + "_feet"]
        vertices = np.array(f["lowest_vertices_local_m"]) if underside is None else underside[side]
        points[side] = (vertices @ r.T + p)[:, 2].min()
    return 1000 * (points["left"] - points["right"])


def main():
    verify()
    b = cad()
    u = usd()
    z = dict(np.load(ROOT / "live.npz"))
    worlds = [solver(z, k) for k in range(len(z["body_mass"]))]
    assert list(b) == list(z["names"])
    np.testing.assert_allclose(z["body_quat"][..., 0], 1)
    np.testing.assert_allclose(
        z["jnt_axis"][0, 1:], [j["axis_robot"] for j in read("straight_reference")["joints"]], atol=1e-7
    )
    print("body: CAD / USD g, COM and origin deltas mm, tensor error %, solver relative error after mass scaling")
    for name, (m, c, i, o) in b.items():
        w, d, h, p = u[name]
        err = max(np.linalg.norm(v[name][2] / v[name][0] - h / w) / np.linalg.norm(h / w) for v in worlds)
        print(
            name,
            np.round(
                [
                    m * 1000,
                    w * 1000,
                    np.linalg.norm(c - d) * 1000,
                    np.linalg.norm(o - p) * 1000,
                    np.linalg.norm(h - i) / np.linalg.norm(i) * 100,
                ],
                4,
            ),
            err,
        )
        assert err < 1e-5
    for key, model in [("CAD", b), ("PLA", cad(pla=True)), ("dense+PLA", cad(True, True)), ("USD", u)]:
        m, p, i = whole(model)
        print(key, m, p * 1000, "I", i, "torso", model["torso"][0])
    print(
        "solver mass, COM mm, Ixx/yy/zz",
        np.percentile([np.r_[m, p * 1000, np.diag(i)] for m, p, i in map(whole, worlds)], [5, 50, 95], axis=0),
    )
    print("armature", np.unique(z["dof_armature"], axis=0))
    pose = read("posture_mass_properties")["poses"]["C"]
    q = np.r_[pose["q_rad"]["left"], pose["q_rad"]["right"]]
    print("CAD C gap", sole(q, np.eye(3)))
    rows = [json.loads(x) for x in Path("../../logs/walk_v34g_018_pla.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["record_type"] == "step"]
    underside = surfaces()
    for k in (179, 186, 192, 200, 210, 238, 240):
        row = rows[k]
        q = row["joint_pos_rad"]
        att = R.from_quat(np.roll(row["base_quat_wxyz"], -1)).as_matrix()
        print(
            k,
            "L-R mm torso/world (flat), world with height map",
            sole(q, np.eye(3)),
            sole(q, att),
            sole(q, att, underside),
        )
    gaps = [
        sole(r["joint_pos_rad"], R.from_quat(np.roll(r["base_quat_wxyz"], -1)).as_matrix(), underside)
        for r in rows[186:201]
    ]
    print("initial left range mm", min(gaps), max(gaps))


if __name__ == "__main__":
    main()
