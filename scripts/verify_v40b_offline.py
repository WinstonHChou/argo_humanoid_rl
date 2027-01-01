"""CPU-only parity for both fixed-direction 498 graphs. No robot imports or actuation."""

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from side_clock import SideClock


def main():
    root = Path(__file__).resolve().parent
    meta = json.loads((root / "policy.json").read_text())
    if meta["contract"] != "argo.v40b.498.fixed.side.v1" or meta["iteration"] != 498:
        raise ValueError("Unexpected policy")
    with np.load(root / meta["parity_file"], allow_pickle=False) as f:
        x = f["obs"]
        a = f["actions"]
    if x.shape != (420, 4, 43) or a.shape != (420, 4, 10) or not np.isfinite(x).all() or not np.isfinite(a).all():
        raise ValueError("Invalid fixtures")
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = opts.intra_op_num_threads = 1
    for j, name in enumerate(("left", "right")):
        model = meta["models"][name]
        session = ort.InferenceSession(
            str(root / model["onnx_file"]), sess_options=opts, providers=["CPUExecutionProvider"]
        )

        def infer(v, session=session):
            return session.run(["actions"], {"obs": v})[0]

        np.testing.assert_allclose(infer(np.zeros((1, 43), np.float32))[0], model["zero_obs_action"], atol=1e-5, rtol=0)
        sl = slice(j * 2, 2 * j + 2)
        obs = x[:, sl]
        expected = a[:, sl]
        clocks = [SideClock(name), SideClock(name)]
        np.testing.assert_array_equal(obs[0, :, 29:39], 0)
        np.testing.assert_allclose(obs[1:, :, 29:39], expected[:-1].clip(-4, 4), atol=1e-5, rtol=0)
        live = obs.copy()
        actual = np.empty_like(expected)
        elapsed = []
        for k in range(420):
            live[k, :, 6:9] = 0
            live[k, 1, 7] = (1 - 2 * j) * 0.04 * max(0, min(k - 179, 306 - k, 30)) / 30
            if k:
                live[k, :, 29:39] = actual[k - 1].clip(-4, 4)
            for i, clock in enumerate(clocks):
                live[k, i, 39:] = clock.step(float(live[k, i, 7]))
                t = time.perf_counter_ns()
                actual[k, i] = infer(live[k, i : i + 1])[0]
                elapsed.append((time.perf_counter_ns() - t) / 1e6)
        direct = infer(obs.reshape(-1, 43)).reshape(expected.shape)
        if not np.isfinite(actual).all():
            raise ValueError("Nonfinite actions")
        for output in (direct, actual):
            np.testing.assert_allclose(output, expected, rtol=0, atol=1e-5)
        np.testing.assert_allclose(live[:, :, 6:9], obs[:, :, 6:9], rtol=0, atol=1e-7)
        np.testing.assert_allclose(live[:, :, 39:], obs[:, :, 39:], rtol=0, atol=1e-6)
        print(
            name,
            "samples",
            len(elapsed),
            "direct",
            float(abs(direct - expected).max()),
            "integrated",
            float(abs(actual - expected).max()),
            "clock",
            float(abs(live[:, :, 39:] - obs[:, :, 39:]).max()),
            "p50/p99 ms",
            np.percentile(elapsed, [50, 99]),
        )
    print("PASS (offline only), ONNX Runtime", ort.__version__)


if __name__ == "__main__":
    main()
