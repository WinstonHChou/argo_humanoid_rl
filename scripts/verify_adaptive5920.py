"""Run offline from extracted package; no Isaac Lab, Torch or robot required."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from adaptive5920 import CONTRACT, AdaptiveClock


def check(root):
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, file = line.split("  ", 1)
        if hashlib.sha256((root / file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Hash mismatch: {file}")
    meta = json.loads((root / "adaptive5920.json").read_text())
    if meta["contract"] != CONTRACT or meta["iteration"] != 5920:
        raise ValueError("Wrong contract")
    session = ort.InferenceSession(str(root / meta["onnx_file"]), providers=["CPUExecutionProvider"])
    with np.load(root / meta["parity_file"], allow_pickle=False) as data:
        obs, actions, delay, age = (data[key] for key in ("obs", "actions", "delay", "age"))
    clocks = [AdaptiveClock() for _ in range(obs.shape[1])]
    inputs = obs.copy()
    for k, step in enumerate(obs):
        for j, x in enumerate(step):
            clock = clocks[j]
            inputs[k, j, 39:] = clock.step(float(x[6]), x[:3])
            if clock.age != age[k, j] or clock.delay != delay[k, j]:
                raise ValueError(f"clock state mismatch at {k=} {j=}")
    if set(np.unique(delay)) != set(range(10)):
        raise ValueError("Missing delay coverage")
    np.testing.assert_allclose(inputs, obs, rtol=0, atol=1e-6)
    pred = session.run(None, {"obs": inputs.reshape(-1, 43)})[0].reshape(actions.shape)
    if not all(np.isfinite(a).all() for a in (pred, actions, inputs)):
        raise ValueError("Nonfinite values")
    np.testing.assert_allclose(pred, actions, rtol=0, atol=1e-5)
    np.testing.assert_allclose(obs[1:, :, 29:39], actions[:-1].clip(-4, 4), rtol=0, atol=1e-6)
    print(
        "PASS",
        CONTRACT,
        "samples",
        len(pred) * len(clocks),
        "clock max error",
        abs(inputs - obs).max(),
        "action max error",
        abs(pred - actions).max(),
    )


if __name__ == "__main__":
    check(Path(__file__).resolve().parent)
