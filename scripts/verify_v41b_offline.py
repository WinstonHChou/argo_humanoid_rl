"""B200 CPU verifier: reconstruct support channels and closed action history, no robot imports."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from support_v41b import CONTRACT, STEPS, support_command


def main():
    root = Path(__file__).resolve().parent
    meta = json.loads((root / "policy.json").read_text())
    graph = root / meta["onnx_file"]
    digest = hashlib.sha256(graph.read_bytes()).hexdigest()
    if not (
        digest == meta["onnx_sha256"] == "c7fa77684aba9bebe08bcf2e516f94e2297da3b3e5443591c11397ae6ec47d2b"
        and meta["contract"] == CONTRACT == "argo.v41b.200.support.right.v1"
        and meta["iteration"] == 200
        and not any(meta[k] for k in ["gait_clock", "reflection_embedded", "external_reflection"])
    ):
        raise ValueError("Wrong graph or contract")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(graph), sess_options=opts, providers=["CPUExecutionProvider"])
    if sess.get_modelmeta().custom_metadata_map.get("contract") != CONTRACT:
        raise ValueError("Graph metadata mismatch")

    def infer(v):
        return sess.run(["actions"], {"obs": v})[0]

    np.testing.assert_allclose(infer(np.zeros((1, 43), np.float32))[0], meta["zero_obs_action"], rtol=0, atol=1e-5)
    with np.load(root / meta["parity_file"], allow_pickle=False) as f:
        x = f["obs"]
        a = f["actions"]
    if x.shape != (540, 4, 43) or a.shape != (540, 4, 10) or not np.isfinite(x).all() or not np.isfinite(a).all():
        raise ValueError("Bad fixtures")
    direct = infer(x.reshape(-1, 43)).reshape(a.shape)
    live = x.copy()
    actual = np.empty_like(a)
    elapsed = []
    profiles = ["stand", "right60", "stand", "right60"]
    if profiles != meta["streams"] or STEPS != 540:
        raise ValueError("Bad profile")
    live[:, :, 6:9] = 0
    live[:, :, 29:] = 0
    for i in range(STEPS):
        if i:
            live[i, :, 29:39] = actual[i - 1].clip(-4, 4)
        for j, profile in enumerate(profiles):
            live[i, j, 7] = support_command(i, profile)
            t = time.perf_counter_ns()
            actual[i, j] = infer(live[i, j : j + 1])[0]
            elapsed.append((time.perf_counter_ns() - t) / 1e6)
    np.testing.assert_array_equal(x[:, :, 39:], 0)
    np.testing.assert_array_equal(x[0, :, 29:39], 0)
    np.testing.assert_allclose(live[:, :, 6:9], x[:, :, 6:9], rtol=0, atol=1e-7)
    np.testing.assert_allclose(live[:, :, 29:39], x[:, :, 29:39], rtol=0, atol=1e-5)
    for output in (direct, actual):
        np.testing.assert_allclose(output, a, rtol=0, atol=1e-5)
    print(
        "max errors: direct",
        abs(direct - a).max(),
        "integrated",
        abs(actual - a).max(),
        "history",
        abs(live[:, :, 29:39] - x[:, :, 29:39]).max(),
        "command",
        abs(live[:, :, 7] - x[:, :, 7]).max(),
    )
    print(
        "PASS offline only:",
        len(elapsed),
        "samples, ORT",
        ort.__version__,
        "CPU p50/p99 ms",
        np.percentile(elapsed, [50, 99]),
    )


if __name__ == "__main__":
    main()
