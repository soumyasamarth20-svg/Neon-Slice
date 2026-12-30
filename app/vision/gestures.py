"""Deterministic geometric gesture recognition on MediaPipe hand landmarks."""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

FINGER_CHAINS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
PALM_IDX = (0, 5, 9, 13, 17)


@dataclass
class HandState:
    present: bool = False
    confident: bool = False
    pts: np.ndarray | None = None          # (21,2) filtered normalized
    pts_3d: np.ndarray | None = None       # (21,3) normalized incl. z
    world: np.ndarray | None = None        # (21,3) meters
    palm: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.6]))
    screen: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.6]))
    size: float = 0.10
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    speed: float = 0.0
    pose: str = "none"
    fingers: tuple[bool, ...] = (False,) * 5
    pinch: float = 1.0
    swipe: str | None = None
    swipe_age: float = 9.0
    open_hold: float = 0.0
    handedness: str = "?"
    score: float = 0.0
    ts: float = 0.0
    light: float = 1.0


def _angle(a, b, c) -> float:
    v1 = b - a
    v2 = c - b
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return math.pi
    cth = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.acos(cth)


class GestureEngine:
    def __init__(self) -> None:
        from app.vision.smoothing import LandmarkFilter
        self.filter = LandmarkFilter()
        self.history: deque[tuple[float, np.ndarray]] = deque(maxlen=40)
        self.last_swipe = ""
        self.last_swipe_t = -9.0
        self.open_since: float | None = None
        self._last_hand_t = -9.0
        self._last_state = HandState()

    def reset(self) -> None:
        self.filter.reset()
        self.history.clear()
        self.open_since = None
        self._last_state = HandState()

    def update(self, packet, now: float) -> HandState:
        if packet is None or packet.pts is None or len(packet.pts) < 21:
            st = self._last_state
            st.present = False
            st.confident = False
            st.open_hold = 0.0
            self.open_since = None
            return st

        pts3 = np.asarray(packet.pts, dtype=np.float64)
        filtered = self.filter.update(pts3[:, :2], packet.ts_done)
        world = packet.world
        use_world = world is not None and len(world) >= 21
        geo = np.asarray(world, dtype=np.float64) if use_world else pts3

        palm = np.average(filtered[list(PALM_IDX)], axis=0,
                          weights=[0.34, 0.165, 0.165, 0.165, 0.165])
        size = float(np.linalg.norm(filtered[0] - filtered[9]))
        size = max(size, 1e-3)

        fingers = []
        for name, chain in FINGER_CHAINS.items():
            mcp, pip, dip, tip = chain
            ang = _angle(geo[mcp], geo[pip], geo[tip])
            if name == "thumb":
                reach = np.linalg.norm(geo[tip] - geo[0]) > np.linalg.norm(geo[mcp] - geo[0]) * 1.22
                ext = ang < 1.02 and reach
            else:
                reach = np.linalg.norm(geo[tip] - geo[0]) > np.linalg.norm(geo[pip] - geo[0]) * 1.10
                ext = ang < 1.02 and reach
            fingers.append(bool(ext))

        n_ext = sum(fingers)
        pinch_metric = 1.0
        if use_world:
            pinch_dist = float(np.linalg.norm(world[4] - world[8]))
            pinch_metric = pinch_dist / 0.08
        else:
            pinch_dist = float(np.linalg.norm(filtered[4] - filtered[8])) / size
            pinch_metric = pinch_dist / 0.55

        index_long = (np.linalg.norm(geo[8] - geo[0])
                      > np.linalg.norm(geo[5] - geo[0]) * 1.45)
        if pinch_metric < 1.0 and index_long:
            pose = "pinch"
        elif n_ext >= 4:
            pose = "open"
        elif n_ext == 0:
            pose = "fist"
        elif fingers[1] and n_ext == 1:
            pose = "point"
        elif fingers[0] and n_ext == 1:
            pose = "thumbs"
        else:
            pose = "other"

        # ----- swipe from recent palm trail
        self.history.append((now, palm.copy()))
        while self.history and now - self.history[0][0] > 0.17:
            self.history.popleft()
        swipe = None
        if len(self.history) >= 3:
            t0, p0 = self.history[0]
            dt = max(now - t0, 1e-3)
            delta = palm - p0
            dist = float(np.linalg.norm(delta))
            speed = dist / dt
            if dist > 0.075 and speed > 1.05:
                if abs(delta[0]) >= abs(delta[1]):
                    swipe = "right" if delta[0] > 0 else "left"
                else:
                    swipe = "down" if delta[1] > 0 else "up"
                if swipe != self.last_swipe or now - self.last_swipe_t > 0.18:
                    self.last_swipe = swipe
                    self.last_swipe_t = now
        if now - self.last_swipe_t < 0.24:
            swipe = self.last_swipe

        # ----- open palm hold (used for serve / confirm)
        if pose == "open":
            if self.open_since is None:
                self.open_since = now
            open_hold = now - self.open_since
        else:
            self.open_since = None
            open_hold = 0.0

        vel = self.filter.vel[list(PALM_IDX)].mean(axis=0)
        speed = float(np.linalg.norm(vel))

        st = HandState(
            present=True,
            confident=packet.score >= 0.45,
            pts=filtered,
            pts_3d=pts3,
            world=world,
            palm=palm,
            size=size,
            vel=vel,
            speed=speed,
            pose=pose,
            fingers=tuple(fingers),
            pinch=pinch_metric,
            swipe=swipe,
            swipe_age=now - self.last_swipe_t,
            open_hold=open_hold,
            handedness=packet.handedness,
            score=packet.score,
            ts=packet.ts_done,
        )
        self._last_state = st
        return st

    def last_state(self) -> HandState:
        return self._last_state

    def predicted_palm(self, now: float, comp: float) -> np.ndarray | None:
        if self.filter.prev is None:
            return None
        dt = (now - self.filter.t_prev) + comp
        pred = self.filter.predict(dt)
        if pred is None:
            return None
        return pred[list(PALM_IDX)].mean(axis=0)
