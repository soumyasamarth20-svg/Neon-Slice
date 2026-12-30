"""MediaPipe HandLandmarker worker thread."""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass

os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np

from app.vision.identity import (
    HAND_MATCH_MIN,
    HAND_MATCH_SWITCH_MIN,
    FACE_MATCH_MIN,
    FaceDetector,
    extract_face_descriptor,
    extract_hand_descriptor,
    face_similarity,
    hand_similarity,
)


@dataclass
class TrackPacket:
    seq: int = 0
    ts_capture: float = 0.0
    ts_done: float = 0.0
    infer_ms: float = 0.0
    pts: np.ndarray | None = None
    world: np.ndarray | None = None
    handedness: str = "?"
    score: float = 0.0
    fps: float = 0.0
    error: str = ""
    frame_id: int = 0
    # Identity locking telemetry
    owner_locked: bool = False
    lock_enabled: bool = False
    identity_score: float = 0.0
    ignored_hands: int = 0
    rejected_pts: list[np.ndarray] | None = None
    face_box: tuple[float, float, float, float] | None = None
    face_verified: bool = False
    face_score: float = 0.0
    all_faces: list[tuple[float, float, float, float]] | None = None


class HandTracker:
    def __init__(self, camera, model_path):
        self.camera = camera
        self.model_path = str(model_path)
        self._lock = threading.Lock()
        self._packet = TrackPacket()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_cam_seq = -1
        self._last_ts_ms = 0
        self._last_label = ""
        self._last_palm: np.ndarray | None = None
        self._last_palm_t = -9.0
        self._fps = 0.0
        self._t_prev = 0.0
        self._fail = 0
        self.ready = False
        self.status = "starting"
        self.landmarker = None

        # Identity lock state (protected by _id_lock)
        self._id_lock = threading.Lock()
        self._owner_name = ""
        self._face_template: dict | None = None
        self._hand_template: dict | None = None
        self._bypass_lock = False
        self.face_detector = FaceDetector()
        self._face_tick = 0
        self._face_box: tuple[float, float, float, float] | None = None
        self._face_verified = False
        self._face_score = 0.0
        self._all_faces: list[tuple[float, float, float, float]] = []

    # -------------------------------------------------------------- identity
    def set_identity(self, name: str, face_template: dict | None,
                     hand_template: dict | None) -> None:
        with self._id_lock:
            self._owner_name = name or ""
            self._face_template = face_template
            self._hand_template = hand_template
            self._last_palm = None
            self._last_palm_t = -9.0
            self._last_label = (hand_template or {}).get("handedness", "")
            self._face_box = None
            self._face_verified = False
            self._face_score = 0.0

    def clear_identity(self) -> None:
        self.set_identity("", None, None)

    def set_bypass_lock(self, bypass: bool) -> None:
        with self._id_lock:
            self._bypass_lock = bool(bypass)
            if bypass:
                self._last_palm = None
                self._last_palm_t = -9.0

    def _get_identity(self):
        with self._id_lock:
            return (self._owner_name, self._face_template,
                    self._hand_template, self._bypass_lock)

    # ------------------------------------------------------------------ life
    def start(self) -> "HandTracker":
        self._thread = threading.Thread(target=self._run, name="hands", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        try:
            if self.landmarker is not None:
                self.landmarker.close()
        except Exception:
            pass

    def latest(self) -> TrackPacket:
        with self._lock:
            return self._packet

    # ---------------------------------------------------------------- engine
    def _create(self) -> bool:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mpp
            from mediapipe.tasks.python import vision
        except Exception as exc:
            self.status = f"mediapipe import failed: {exc}"
            return False
        try:
            options = vision.HandLandmarkerOptions(
                base_options=mpp.BaseOptions(model_asset_path=self.model_path),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=4,
                min_hand_detection_confidence=0.45,
                min_hand_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            self.landmarker = vision.HandLandmarker.create_from_options(options)
            self._mp = mp
            self.status = "ok"
            self.ready = True
            return True
        except Exception as exc:
            self.status = f"model init failed: {exc}"
            return False

    # ------------------------------------------------------------------ loop
    def _run(self) -> None:
        if not self._create():
            return
        while not self._stop.is_set():
            frame, ts, seq = self.camera.latest()
            if frame is None or seq == self._last_cam_seq:
                if self._stop.wait(0.002):
                    break
                continue
            self._last_cam_seq = seq
            t0 = time.perf_counter()
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = self._mp.Image(
                    image_format=self._mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(rgb))
                ts_ms = int(ts * 1000.0)
                if ts_ms <= self._last_ts_ms:
                    ts_ms = self._last_ts_ms + 1
                self._last_ts_ms = ts_ms
                result = self.landmarker.detect_for_video(image, ts_ms)
                t1 = time.perf_counter()
                _, face_tpl, hand_tpl, bypass = self._get_identity()
                lock_enabled = bool(hand_tpl) and not bypass
                self._maybe_verify_face(frame, face_tpl, bypass)
                (pts, world, label, score, owner_locked, id_score,
                 ignored_hands, rejected_pts) = self._pick(
                    result, frame, t1, hand_tpl, bypass)
                infer_ms = (t1 - t0) * 1000.0
                now = time.perf_counter()
                if self._t_prev > 0:
                    inst = 1.0 / max(now - self._t_prev, 1e-4)
                    self._fps = 0.90 * self._fps + 0.10 * inst if self._fps > 0 else inst
                self._t_prev = now
                pkt = TrackPacket(
                    seq=self._last_cam_seq,
                    ts_capture=ts,
                    ts_done=t1,
                    infer_ms=infer_ms,
                    pts=pts,
                    world=world,
                    handedness=label,
                    score=score,
                    fps=self._fps,
                    error="",
                    frame_id=seq,
                    owner_locked=owner_locked,
                    lock_enabled=lock_enabled,
                    identity_score=id_score,
                    ignored_hands=ignored_hands,
                    rejected_pts=rejected_pts,
                    face_box=self._face_box,
                    face_verified=self._face_verified,
                    face_score=self._face_score,
                    all_faces=list(self._all_faces),
                )
                with self._lock:
                    self._packet = pkt
                self._fail = 0
            except Exception as exc:
                self._fail += 1
                with self._lock:
                    self._packet = TrackPacket(
                        seq=seq, ts_capture=ts, ts_done=time.perf_counter(),
                        error=str(exc), fps=self._fps, frame_id=seq)
                if self._fail > 40:
                    self.status = f"tracker error: {exc}"
                    break
                if self._stop.wait(0.05):
                    break

    # ------------------------------------------------------------------ face
    def _maybe_verify_face(self, frame_bgr: np.ndarray,
                           face_template: dict | None, bypass: bool) -> None:
        self._face_tick += 1
        # Check face ~5-6 times per second so hand tracking stays fast.
        if self._face_tick % 5 != 1:
            return
        if not self.face_detector.available:
            self._face_box = None
            self._face_verified = False
            self._face_score = 0.0
            self._all_faces = []
            return
        try:
            boxes = self.face_detector.detect(frame_bgr)
        except Exception:
            boxes = []
        self._all_faces = boxes
        if not boxes:
            self._face_box = None
            self._face_verified = False
            self._face_score = 0.0
            return
        if face_template is None or bypass:
            self._face_box = boxes[0]
            self._face_verified = True
            self._face_score = 1.0
            return
        best_box = None
        best_sim = -1.0
        for box in boxes:
            desc = extract_face_descriptor(frame_bgr, box)
            sim = face_similarity(desc, face_template)
            if sim > best_sim:
                best_sim = sim
                best_box = box
        self._face_score = max(0.0, float(best_sim))
        if best_box is not None and best_sim >= FACE_MATCH_MIN:
            self._face_box = best_box
            self._face_verified = True
        else:
            self._face_box = None
            self._face_verified = False

    # ------------------------------------------------------------------ parse
    def _pick(self, result, frame_bgr: np.ndarray | None, now: float,
              hand_template: dict | None, bypass: bool):
        hands = list(getattr(result, "hand_landmarks", []) or [])
        worlds = list(getattr(result, "hand_world_landmarks", []) or [])
        handed = list(getattr(result, "handedness", []) or [])
        if not hands:
            if now - self._last_palm_t > 0.65:
                self._last_palm = None
            return None, None, "?", 0.0, False, 0.0, 0, []

        candidates = []
        for i, hand in enumerate(hands):
            try:
                pts = np.array([[lm.x, lm.y, lm.z] for lm in hand], dtype=np.float64)
            except Exception:
                continue
            if len(pts) < 21:
                continue
            world = None
            if i < len(worlds) and worlds[i]:
                try:
                    w_arr = np.array([[lm.x, lm.y, lm.z] for lm in worlds[i]],
                                     dtype=np.float64)
                    if len(w_arr) >= 21:
                        world = w_arr
                except Exception:
                    world = None
            label, score = "?", 0.0
            if i < len(handed) and handed[i]:
                try:
                    label = handed[i][0].category_name or "?"
                    score = float(handed[i][0].score)
                except Exception:
                    pass
            palm = np.array([pts[[0, 5, 9, 13, 17], 0].mean(),
                             pts[[0, 5, 9, 13, 17], 1].mean()])
            candidates.append((pts, world, label, score, palm))

        if not candidates:
            return None, None, "?", 0.0, False, 0.0, 0, []

        use_lock = bool(hand_template) and not bypass
        if use_lock:
            last_age = now - self._last_palm_t
            best_idx = -1
            best_id_score = -1.0
            scored = []
            for idx, (pts, world, label, score, palm) in enumerate(candidates):
                desc = extract_hand_descriptor(
                    frame_bgr, pts, world, label, self._face_box)
                if desc is None:
                    scored.append(0.0)
                    continue
                id_score, _ = hand_similarity(
                    desc,
                    hand_template,
                    last_palm=self._last_palm,
                    last_seen_age=last_age,
                    face_box=self._face_box,
                    face_verified=self._face_verified,
                )
                scored.append(id_score)
                # Require stricter match if jumping far away from active palm.
                threshold = HAND_MATCH_MIN
                if self._last_palm is not None and last_age < 0.55:
                    dist = float(np.hypot(palm[0] - self._last_palm[0],
                                          palm[1] - self._last_palm[1]))
                    if dist > 0.34:
                        threshold = HAND_MATCH_SWITCH_MIN
                if id_score >= threshold and id_score > best_id_score:
                    best_id_score = id_score
                    best_idx = idx

            if best_idx < 0:
                # Reject EVERY hand — none matched the registered player!
                rejected = [c[0][:, :2] for c in candidates]
                if now - self._last_palm_t > 0.65:
                    self._last_palm = None
                top_score = max(scored) if scored else 0.0
                return None, None, "?", 0.0, False, top_score, len(candidates), rejected

            pts, world, label, score, palm = candidates[best_idx]
            rejected = [c[0][:, :2] for j, c in enumerate(candidates) if j != best_idx]
            self._last_label = label
            self._last_palm = palm
            self._last_palm_t = now
            return pts, world, label, score, True, best_id_score, len(rejected), rejected

        # Unlocked / enrollment mode: pick best confident continuous hand.
        best_i = 0
        best_key = -1e9
        for i, (pts, world, label, score, palm) in enumerate(candidates):
            key = score
            if self._last_palm is not None and (now - self._last_palm_t) < 0.65:
                d = float(np.hypot(palm[0] - self._last_palm[0],
                                   palm[1] - self._last_palm[1]))
                key += max(0.0, 0.35 - d)
            if label == self._last_label:
                key += 0.12
            if key > best_key:
                best_key = key
                best_i = i

        pts, world, label, score, palm = candidates[best_i]
        self._last_label = label
        self._last_palm = palm
        self._last_palm_t = now
        return pts, world, label, score, False, 1.0, 0, []
