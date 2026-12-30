"""Hand -> screen mapping with optional 4-point homography calibration."""
from __future__ import annotations

import time

import numpy as np


def solve_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """DLT homography from >=4 point pairs (Nx2 each)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if len(src) < 4:
        return None
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        A.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    A = np.asarray(A, dtype=np.float64)
    try:
        _, _, vt = np.linalg.svd(A)
    except np.linalg.LinAlgError:
        return None
    H = vt[-1].reshape(3, 3)
    if abs(H[2, 2]) < 1e-12:
        return None
    H /= H[2, 2]
    return H


class Calibration:
    def __init__(self, settings: dict, data: dict | None = None):
        self.settings = settings
        self.H: np.ndarray | None = None
        self.corners: list[np.ndarray] = []
        if data and isinstance(data.get("H"), list):
            H = np.asarray(data["H"], dtype=np.float64)
            if H.shape == (3, 3):
                self.H = H

    @property
    def active(self) -> bool:
        return self.H is not None

    def map(self, palm: np.ndarray) -> np.ndarray:
        # mirror X so the on-screen racket sits under the player's hand in
        # the mirrored camera preview
        x = 1.0 - float(palm[0])
        y = float(palm[1])
        if self.H is not None:
            v = self.H @ np.array([x, y, 1.0])
            if abs(v[2]) > 1e-6:
                return np.array([v[0] / v[2], v[1] / v[2]])
        g = float(self.settings.get("sensitivity", 1.85))
        yo = float(self.settings.get("y_offset", 0.10))
        return np.array([0.5 + (x - 0.5) * g, 0.5 + (y - 0.5 - yo) * g])

    def to_pixels(self, screen_norm: np.ndarray, w: int, h: int) -> np.ndarray:
        return np.array([screen_norm[0] * w, screen_norm[1] * h])

    def set_from_points(self, src: list[np.ndarray], dst: list[np.ndarray]) -> bool:
        H = solve_homography(np.asarray(src), np.asarray(dst))
        if H is None:
            return False
        self.H = H
        self.corners = [np.asarray(d, dtype=np.float64) for d in dst]
        return True

    def clear(self) -> None:
        self.H = None
        self.corners = []

    def serialise(self) -> dict:
        return {
            "H": (self.H.tolist() if self.H is not None else None),
            "points": [c.tolist() for c in self.corners],
            "ts": time.time(),
        }
