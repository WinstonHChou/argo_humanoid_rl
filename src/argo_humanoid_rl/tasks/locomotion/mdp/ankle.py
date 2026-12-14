"""Batched Argo CAD/EEPROM target projection (parent bcc5a93, mm and radians)."""

import torch
import warp as wp


@wp.func
def _valid(p: float, r: float, left: bool):
    # R_y(p) R_x(r) acting on the two foot attachment points.
    for i in range(2):
        y = -29.85
        shaft_y = -29.75
        shaft_z = 124.95048
        ex = -23.51144
        ez = -4.81794
        branch = -1.0
        l2 = 0.00735 * 0.00735 + 0.01 + 129.99996 * 129.99996
        lower = -47.5
        upper = 37.9
        if left:
            lower = -44.4
            upper = 37.0
        if i == 1:
            y = 29.85
            shaft_y = 29.75
            shaft_z = 151.68952
            ex = -23.94941
            ez = -1.55755
            branch = 1.0
            l2 = 0.43062 * 0.43062 + 0.01 + 159.99939 * 159.99939
            lower = -33.1
            upper = 47.5
        z = wp.sin(r) * y - wp.cos(r) * 9.86742
        dx = -33.58026 * wp.cos(p) + wp.sin(p) * z + 10.06147
        dy = wp.cos(r) * y + wp.sin(r) * 9.86742 - shaft_y
        dz = 33.58026 * wp.sin(p) + wp.cos(p) * z - shaft_z
        a = dx * ex + dz * ez
        b = branch * (dx * ez - dz * ex)
        rhs = 0.5 * (dx * dx + dy * dy + dz * dz + ex * ex + ez * ez - l2)
        amp = wp.sqrt(a * a + b * b)
        if amp < 1.0e-12 or wp.abs(rhs) > amp + 1.0e-9:
            return False
        theta = wp.atan2(b, a) + branch * wp.acos(wp.clamp(rhs / amp, -1.0, 1.0))
        deg = wp.degrees(wp.atan2(wp.sin(theta), wp.cos(theta)))
        if deg < lower or deg > upper:
            return False
    return True


@wp.kernel
def _project(q: wp.array2d(dtype=float)):
    row, side = wp.tid()
    j = 3 + side * 5
    p = wp.clamp(q[row, j], wp.radians(-25.0), wp.radians(35.0))
    r = wp.clamp(q[row, j + 1], wp.radians(-20.0), wp.radians(20.0))
    if not _valid(p, r, side == 0):
        # Warp needs dynamic scalars for a loop-carried variable.
        lo = float(0.0)  # noqa: UP018
        hi = float(1.0)  # noqa: UP018
        for _k in range(14):
            mid = (lo + hi) * 0.5
            if _valid(p * mid, r * mid, side == 0):
                lo = mid
            else:
                hi = mid
        p *= lo
        r *= lo
    q[row, j] = p
    q[row, j + 1] = r


def project_ankles_(targets: torch.Tensor):
    """Project both ankles in place; one GPU thread per leg, no host synchronization."""
    if targets.ndim != 2 or targets.shape[1] != 10 or targets.dtype != torch.float32:
        raise ValueError("Expected float32 (batch,10) canonical joint targets")
    device = targets.device
    wp.launch(
        _project,
        dim=(targets.shape[0], 2),
        inputs=[wp.from_torch(targets)],
        device=str(device),
        stream=wp.stream_from_torch(torch.cuda.current_stream(device)) if device.type == "cuda" else None,
    )
