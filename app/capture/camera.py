"""Background webcam capture thread with a lock-free-ish latest-frame slot."""
from __future__ import annotations

import threading
import time
from collections import deque

import cv2
import numpy as np


class Camera:
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720,
                 fps: int = 30):
        self.index = index
        self.width = width
        self.height = height
        self.fps_req = fps
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._ts = 0.0
        self._seq = 0
        self._times: deque[float] = deque(maxlen=40)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.status = "starting"
        self.real_fps = 0.0
        self.brightness = 0.5
        self.cap: cv2.VideoCapture | None = None

    # ------------------------------------------------------------------ life
    def start(self) -> "Camera":
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)

    def reconfigure(self, index: int) -> None:
        self.stop()
        self.index = index
        self._stop = threading.Event()
        self._seq += 1
        self.status = "starting"
        self.start()

    # ------------------------------------------------------------------ data
    def latest(self):
        with self._lock:
            return self._frame, self._ts, self._seq

    @property
    def ready(self) -> bool:
        return self.status == "ok" and self._seq > 0

    # ---------------------------------------------------------------- thread
    def _open(self) -> bool:
        try:
            if self.cap is not None:
                self.cap.release()
            cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(self.index)
            if not cap.isOpened():
                self.status = "no camera"
                self.cap = None
                return False
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps_req)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.cap = cap
            self.status = "ok"
            return True
        except Exception as exc:  # pragma: no cover - hardware dependent
            self.status = f"error: {exc}"
            return False

    def _run(self) -> None:
        while not self._stop.is_set():
            if self.cap is None or not self.cap.isOpened():
                if not self._open():
                    if self._stop.wait(2.0):
                        break
                    continue
            try:
                ok, frame = self.cap.read()
            except Exception:
                ok, frame = False, None
            if not ok or frame is None:
                self.status = "stream lost"
                try:
                    if self.cap is not None:
                        self.cap.release()
                except Exception:
                    pass
                self.cap = None
                if self._stop.wait(0.5):
                    break
                continue
            self.status = "ok"
            now = time.perf_counter()
            with self._lock:
                self._frame = frame
                self._ts = now
                self._seq += 1
                self._times.append(now)
            if frame is not None and frame.size:
                self.brightness = float(frame[::32, ::32].mean()) / 255.0
            if len(self._times) > 4:
                span = self._times[-1] - self._times[0]
                if span > 0:
                    self.real_fps = (len(self._times) - 1) / span
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass
