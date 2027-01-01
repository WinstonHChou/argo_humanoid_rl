"""V4.2C neutral symmetry, same-observation hardware probes and paired transfer outcomes."""

import argparse
from pathlib import Path

import numpy as np
import torch
from export_onnx import ExportableArgoActor
from report_v36a import physical
from report_v42b import report


def shape(q):
    # Inputs may be relative to the default: its pitch and knee terms cancel.
    return np.degrees(np.stack((q[..., 5] - q[..., 0], q[..., 7] - q[..., 2], q[..., 6] + q[..., 1]), axis=-1))


def probe(actor, x):
    # Fixed observations including true parent history, then fixed sensors with recurrent action history.
    v = torch.as_tensor(x, dtype=torch.float32).clone()
    fixed = actor(v)
    seq = []
    for i in range(len(v)):
        if i:
            v[i, 29:39] = seq[-1].clamp(-4, 4)
        seq.append(actor(v[i : i + 1])[0])
    return fixed.numpy(), torch.stack(seq).numpy()


@torch.inference_mode()
def recorded(models):
    for profile in ("stand", "right60"):
        rows = physical("v42b_319_" + profile + "_1")
        x = np.array([r["obs"] for r in rows])
        expected = np.array([r["raw_action"] for r in rows])
        assert len(rows) == 540 and not x[:, 39:].any()
        for k, actor in models.items():
            fixed, seq = probe(actor, x)
            if k == 319:
                for pred in (fixed, seq):
                    np.testing.assert_allclose(pred, expected, atol=1e-5, rtol=0)
            print(
                profile,
                k,
                "max abs recurrent action",
                round(float(abs(seq).max()), 3),
                "target R-L hip, knee; R+L roll deg: logged / fixed / recursive",
            )
            for phase in (slice(120, 180), slice(240, 330), slice(480, 540)):
                print(phase.start, *[shape(0.25 * a[phase]).mean(0).round(3) for a in (expected, fixed, seq)])


def summarize(folder, models):
    actors = {}
    ref = None
    for k in models:
        with np.load(folder / f"{k}.npz") as z:
            source = Path(str(z["source"]))
            static = z["static"]
        if ref is None:
            ref = static
        np.testing.assert_array_equal(static, ref)
        actors[k] = ExportableArgoActor(
            torch.load(source, map_location="cpu", weights_only=False)["actor_state_dict"]
        ).eval()
        with np.load(folder / f"{k}_aligned.npz") as f:
            m = dict(f)
        a = np.load(folder / f"{k}_posture.npy", mmap_mode="r")
        pre = shape(a[:30, :, 4:]).mean(0)
        end = shape(a[-60:, :, 4:]).mean(0)
        print(
            k,
            "n live quiet tight aligned | p50 abs pre / end / p95 abs drift [hip knee roll] "
            "| median peak yaw, final yaw, drift mm",
        )
        for name, mask in [("stand", m["goal"] == 0), ("transfer", m["goal"] < 0)]:
            ok = mask & m["live"]
            print(
                name,
                mask.sum(),
                *[m[key][mask].sum() for key in ("live", "quiet", "tight", "aligned")],
                "|",
                *[np.percentile(abs(v[ok]), p, axis=0).round(3) for v, p in [(pre, 50), (end, 50), (end - pre, 95)]],
                "|",
                *[round(float(np.median(m[key][ok])), 3) for key in ("yaw_base", "yaw_end", "drift")],
            )
        if k == 319:
            parent = m
        else:
            for field in ("tight", "aligned"):
                moving = m["goal"] < 0
                print(
                    field,
                    "wins/losses",
                    sum(moving & m[field] & ~parent[field]),
                    sum(moving & ~m[field] & parent[field]),
                )
    recorded(actors)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("models", nargs="+", type=int)
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    assert args.models[0] == 319
    if not args.cached:
        report(args.folder, args.models)
    summarize(args.folder, args.models)
