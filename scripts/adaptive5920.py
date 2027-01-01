"""Adaptive 5920 experimental left-first clock. NumPy only, no robot I/O."""

import math

import numpy as np

CONTRACT = "argo.adaptive5920.left.v1"
CENTER = np.array([-0.10975579, 0.09749276, 0.00818076], dtype=np.float32)
PRECISION = np.array(
    [[553.33262, 54.14331, -26.05349], [54.14331, 794.09957, 330.91103], [-26.05349, 330.91103, 3126.98650]],
    dtype=np.float32,
)


class AdaptiveClock:
    """One instance per stream. Call once per decision BEFORE actor inference."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.wall_age = self.age = -1
        self.delay = 0
        self.features = np.zeros(3, dtype=np.float32)
        self.distance = None

    def step(self, vx, gyro):
        gyro = np.asarray(gyro, dtype=np.float32)
        if gyro.shape != (3,) or not np.isfinite(gyro).all() or not math.isfinite(vx):
            raise ValueError("Expected finite vx and body gyro xyz in rad/s")
        if vx <= 0:
            self.reset()
            return np.zeros(4, dtype=np.float32)
        self.wall_age += 1
        k = self.wall_age
        if k in (2, 3):
            self.features[0] += gyro[0] * np.float32(0.5)
        if k in (5, 6):
            self.features[1] += gyro[0] * np.float32(0.5)
        if 3 <= k <= 6:
            self.features[2] += gyro[2] * np.float32(0.25)
        if k == 6:
            d = self.features - CENTER
            self.distance = float(np.sqrt(np.maximum(np.sum((d @ PRECISION) * d), np.float32(0))))
            self.delay = int(np.clip(np.rint((self.distance - 4) * 2), 0, 9))
        self.age = k if k < 6 else max(5, k - self.delay)
        progress = min(1.0, (self.age + 1) / 36.0)
        if self.age < 6:
            return np.array([0, 0, progress, 1], dtype=np.float32)
        angle = math.tau * ((self.age - 6) % 30) / 30
        return np.array([math.sin(angle), math.cos(angle), progress, 0], dtype=np.float32)
