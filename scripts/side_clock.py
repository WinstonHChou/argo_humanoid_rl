"""V4.0B physical-frame clock. No hardware dependencies. One instance per fixed-direction trial."""

import math


class SideClock:
    def __init__(self, direction):
        if direction not in ("left", "right"):
            raise ValueError("Select left or right before the initial standing hold")
        self._sign = 1 if direction == "left" else -1
        self.age = -1

    def step(self, vy):
        """Call once before inference. Zero resets the clock, not the graph choice or action history."""
        if not math.isfinite(vy) or not 0 <= self._sign * vy <= 0.04000001:
            raise ValueError("Invalid speed or direction change")
        if vy == 0:
            self.age = -1
            return (0.0, 0.0, 0.0, 0.0)
        self.age += 1
        progress = min((self.age + 1) / 36, 1.0)
        if self.age < 6:
            return (0.0, 0.0, progress, float(self._sign))
        tick = (self.age - 6 + (15 if self._sign < 0 else 0)) % 30
        angle = math.tau * tick / 30
        return (math.sin(angle), math.cos(angle), progress, 0.0)
