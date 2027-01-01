"""CPU-only V3.4G transfer verification. No robot imports, bus access, or actuation."""

import json
import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def channels(age):
    if age < 0:
        return (0.0, 0.0, 0.0, 0.0)
    if age < 6:
        return (0.0, 0.0, (age + 1) / 36, 1.0)
    phase = math.tau * ((age - 6) % 30) / 30
    return (math.sin(phase), math.cos(phase), min((age + 1) / 36, 1.0), 0.0)


def main():
    root = Path(__file__).resolve().parent
    meta = json.loads((root / "argo_sim2real_v34g_30hz.json").read_text())
    if (
        meta["iteration"],
        meta["obs_dim"],
        meta["action_dim"],
        meta["control_hz"],
        meta["gait_clock"]["preparation_steps"],
    ) != (5920, 43, 10, 30, 6):
        raise ValueError("Wrong deployment contract")
    with np.load(root / meta["parity_file"], allow_pickle=False) as f:
        x = f["obs"]
        expected = f["actions"]
    if x.shape != (2880, 43) or expected.shape != (2880, 10) or not np.isfinite(x).all():
        raise ValueError("Invalid fixtures")
    age = [-1] * 4
    clock = []
    commands = []
    for k in range(720):
        for j, stop in enumerate((0, 270, 480, 270)):
            vx = 0.0 if j == 3 and k >= 186 else 0.18 * max(0, min(k - 179, stop - k, 30)) / 30
            commands.append((vx, 0.0, 0.0))
            age[j] = age[j] + 1 if vx > 0 else -1
            clock.append(channels(age[j]))
    np.testing.assert_allclose(x[:, 6:9], commands, atol=1e-7, rtol=0)
    np.testing.assert_allclose(x[:, 39:], clock, atol=1e-6, rtol=0)
    np.testing.assert_allclose(x[:4, 29:39], 0, atol=1e-6)
    np.testing.assert_allclose(x[4:, 29:39], expected[:-4].clip(-4, 4), atol=1e-5, rtol=0)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(root / meta["onnx_file"]), sess_options=opts, providers=["CPUExecutionProvider"])

    def infer(v):
        return session.run(["actions"], {"obs": v})[0]

    zero = infer(np.zeros((1, 43), np.float32))[0]
    np.testing.assert_allclose(zero, meta["verification"]["test_zero_obs_action"], atol=1e-5, rtol=0)
    actual = np.empty_like(expected)
    times = []
    for i in range(len(x)):
        tic = time.perf_counter_ns()
        actual[i] = infer(x[i : i + 1])[0]
        times.append((time.perf_counter_ns() - tic) / 1e6)
    if not np.isfinite(actual).all():
        raise ValueError("Nonfinite output")
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)
    print(
        json.dumps(
            dict(
                status="PASS (offline only)",
                runtime=ort.__version__,
                samples=len(x),
                max_action_error=float(abs(actual - expected).max()),
                max_clock_error=float(abs(x[:, 39:] - clock).max()),
                batch1_ms_p50_p99=np.percentile(times, [50, 99]).tolist(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
