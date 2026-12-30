"""One Euro filter + velocity predictor for landmark streams."""
from __future__ import annotations

import math
import numpy as np


def _alpha(dt: float, cutoff: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / max(dt, 1e-5))


class OneEuro:
    """Adaptive low-pass: heavy smoothing when slow, low lag when fast."""

    def __init__(self, min_cutoff: float = 1.1, beta: float = 0.06,
                 d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev: float | None = None
        self.dx_prev = 0.0
        self.t_prev: float | None = None

    def reset(self) -> None:
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    def __call__(self, x: float, t: float) -> float:
        if self.x_prev is None or self.t_prev is None:
            self.x_prev = float(x)
            self.t_prev = float(t)
            return float(x)
        dt = t - self.t_prev
        if dt <= 0:
            return self.x_prev
        dx = (x - self.x_prev) / dt
        a_d = _alpha(dt, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _alpha(dt, cutoff)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat


class LandmarkFilter:
    """21-landmark 2D filter with velocity and acceleration for prediction."""

    def __init__(self, n: int = 21, min_cutoff: float = 8.0, beta: float = 2.0,
                 raw_beta: float = 0.55):
        self.n = n
        self.filters = [[OneEuro(min_cutoff, beta), OneEuro(min_cutoff, beta)]
                        for _ in range(n)]
        self.prev: np.ndarray | None = None
        self.raw_prev: np.ndarray | None = None
        self.vel = np.zeros((n, 2), dtype=np.float64)
        self.raw_vel = np.zeros((n, 2), dtype=np.float64)
        self.acc = np.zeros((n, 2), dtype=np.float64)
        self.raw_beta = raw_beta
        self.t_prev: float | None = None

    def reset(self) -> None:
        for pair in self.filters:
            pair[0].reset()
            pair[1].reset()
        self.prev = None
        self.raw_prev = None
        self.vel[:] = 0.0
        self.raw_vel[:] = 0.0
        self.acc[:] = 0.0
        self.t_prev = None

    def update(self, pts: np.ndarray, t: float) -> np.ndarray:
        out = np.empty((self.n, 2), dtype=np.float64)
        for i in range(self.n):
            out[i, 0] = self.filters[i][0](float(pts[i, 0]), t)
            out[i, 1] = self.filters[i][1](float(pts[i, 1]), t)
        if self.prev is not None and self.t_prev is not None:
            dt = max(t - self.t_prev, 1e-3)
            raw_v = (out - self.prev) / dt
            raw_v = np.clip(raw_v, -9.0, 9.0)
            new_v = 0.62 * self.vel + 0.38 * raw_v
            self.acc = 0.7 * self.acc + 0.3 * ((new_v - self.vel) / dt)
            self.vel = new_v
        if self.raw_prev is not None and self.t_prev is not None:
            dt = max(t - self.t_prev, 1e-3)
            rv = np.clip((pts - self.raw_prev) / dt, -9.0, 9.0)
            self.raw_vel = ((1.0 - self.raw_beta) * self.raw_vel
                            + self.raw_beta * rv)
        self.prev = out.copy()
        self.raw_prev = np.asarray(pts, dtype=np.float64).copy()
        self.t_prev = t
        return out

    def predict(self, dt: float) -> np.ndarray | None:
        """Extrapolate forward using the low-latency raw-input velocity.

        Acceleration is deliberately not used: at 30 fps it is dominated by
        landmark noise and makes a 20-45 ms extrapolation worse.
        """
        if self.prev is None:
            return None
        dt = float(np.clip(dt, 0.0, 0.14))
        pred = self.prev + self.raw_vel * dt
        return np.clip(pred, -0.6, 1.6)
