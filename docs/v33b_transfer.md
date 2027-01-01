# Argo V3.3B — 3895 diagnostic candidate, not hardware qualified

Keep separate from V3.2. Verify `sha256sum -c SHA256SUMS` after extraction. Use the V3.3B ONNX and matching JSON together. Check Jetson parity offline, with no robot I/O:

```python
import numpy as np
import onnxruntime as ort
base = 'argo_sim2real_v33b_30hz'
f = np.load(base + '.parity.npz')
s = ort.InferenceSession(base + '.onnx', providers=['CPUExecutionProvider'])
y = np.concatenate([s.run(['actions'], {'obs': x[None]})[0] for x in f['obs']])
assert y.shape == (2160, 10) and np.isfinite(y).all()
np.testing.assert_allclose(y, f['actions'], atol=1e-4, rtol=1e-5)
print('max abs error:', abs(y-f['actions']).max())
```

The 2,160 samples interleave three 720-frame simulated sequences: `[0::3]` stand, `[1::3]` historical 0.20 m/s ramp, `[2::3]` longer 0.20 m/s plateau. For zero-based frame i, vx = 0.20 * max(0,min(i-179,stop-i,30))/30, stop = 270 or 300. Fixtures test inference, not a hardware motion script. `transfer.json` reports 24 s nominal V3.3B simulations, not C-Comms or physical trials.

Same observation/action contract as the 41-D V3.2 runner, new weights and training range (0.18–0.22 m/s). Use the JSON joint order and embedded normalization. 30 Hz, 30-tick period, phase zero at first positive command (sin,cos)=(0,1); advance once per positive decision including ramp-down. At nonpositive commands reset phase to (0,0), not previous action. Never randomize deployment leg. Store clipped actions before slew and ankle projection. Preserve existing limits, command_time_ms=0 and 14-iteration ankle projection. No extra delay or filtering.

Low initial clearance and loaded hip tracking remain unverified physically. Before any physical walk: post-fall inspection, communication fault mitigation and screening, overhead protection, independent tilt E-stop, upright initialization and stable protected stand. No physical trial authorized by this export.
