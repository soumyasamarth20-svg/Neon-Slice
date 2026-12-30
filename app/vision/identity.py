"""Biometric face, hand-geometry, skin-color & gesture matching and enrollment.

Uses only OpenCV + NumPy + MediaPipe hand landmarks (no extra model downloads).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

# Standard MediaPipe hand skeleton edges (20 bones).
BONE_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)
PALM_IDX = (0, 5, 9, 13, 17)
FINGER_CHAINS = (
    (1, 2, 3, 4),
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
)

# Matching thresholds tuned to let the enrolled player move freely while
# blocking another person's hand from stealing control.
HAND_MATCH_MIN = 0.56         # minimum score to accept an enrolled user's hand
HAND_MATCH_SWITCH_MIN = 0.68  # stricter bar to re-acquire far from last palm
FACE_MATCH_MIN = 0.58         # minimum cosine/hist similarity to verify face
GESTURE_MATCH_MIN = 0.72      # angle similarity for enrollment gesture check


def _cosine(a, b) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    if va.shape != vb.shape or va.size == 0:
        return 0.0
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))


def _hist_sim(h1, h2) -> float:
    a = np.asarray(h1, dtype=np.float32)
    b = np.asarray(h2, dtype=np.float32)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    sa = float(a.sum())
    sb = float(b.sum())
    if sa < 1e-6 or sb < 1e-6:
        return 0.0
    a = a / sa
    b = b / sb
    # Bhattacharyya coefficient in [0, 1] (robust for skin/lighting).
    return float(np.clip(np.sum(np.sqrt(a * b)), 0.0, 1.0))


def _angle(a, b, c) -> float:
    v1 = b - a
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return math.pi
    cth = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.acos(cth)


def _round_list(arr, decimals: int = 4) -> list[float]:
    return [round(float(x), decimals) for x in arr]


def _classify_pose(geo: np.ndarray, pinch_metric: float) -> tuple[str, list[float]]:
    angles = []
    fingers = []
    for i, (mcp, pip, dip, tip) in enumerate(FINGER_CHAINS):
        ang = _angle(geo[mcp], geo[pip], geo[tip])
        angles.append(ang)
        if i == 0:
            reach = np.linalg.norm(geo[tip] - geo[0]) > np.linalg.norm(geo[mcp] - geo[0]) * 1.22
        else:
            reach = np.linalg.norm(geo[tip] - geo[0]) > np.linalg.norm(geo[pip] - geo[0]) * 1.10
        fingers.append(bool(ang < 1.02 and reach))
    n_ext = sum(fingers)
    index_long = np.linalg.norm(geo[8] - geo[0]) > np.linalg.norm(geo[5] - geo[0]) * 1.45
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
    elif fingers[1] and fingers[2] and n_ext == 2:
        pose = "peace"
    else:
        pose = "other"
    return pose, angles


# ----------------------------------------------------------------- face module
class FaceDetector:
    """Lightweight OpenCV Haar face detector with graceful fallback."""

    def __init__(self) -> None:
        self.cascade = None
        try:
            xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cc = cv2.CascadeClassifier(xml)
            if not cc.empty():
                self.cascade = cc
        except Exception:
            self.cascade = None

    @property
    def available(self) -> bool:
        return self.cascade is not None

    def detect(self, frame_bgr: np.ndarray) -> list[tuple[float, float, float, float]]:
        """Return list of normalized boxes (x, y, w, h) sorted largest first."""
        if frame_bgr is None or frame_bgr.size == 0 or self.cascade is None:
            return []
        h, w = frame_bgr.shape[:2]
        scale = 320.0 / max(w, 1)
        sw = max(64, int(w * scale))
        sh = max(48, int(h * scale))
        small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.cascade.detectMultiScale(
            gray, scaleFactor=1.12, minNeighbors=5, minSize=(34, 34))
        boxes = []
        for (fx, fy, fw, fh) in faces:
            boxes.append((fx / sw, fy / sh, fw / sw, fh / sh))
        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        return boxes


def extract_face_descriptor(frame_bgr: np.ndarray,
                            box: tuple[float, float, float, float]) -> dict | None:
    if frame_bgr is None or frame_bgr.size == 0 or box is None:
        return None
    h, w = frame_bgr.shape[:2]
    bx, by, bw, bh = box
    x0 = max(0, int((bx + bw * 0.08) * w))
    y0 = max(0, int((by + bh * 0.08) * h))
    x1 = min(w, int((bx + bw * 0.92) * w))
    y1 = min(h, int((by + bh * 0.92) * h))
    if x1 - x0 < 24 or y1 - y0 < 24:
        return None
    crop = frame_bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray64 = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    gray64 = cv2.equalizeHist(gray64)

    # 1) Normalized 16x16 intensity pattern (zero-mean unit-norm)
    patch = cv2.resize(gray64, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float64)
    patch -= patch.mean()
    pn = float(np.linalg.norm(patch))
    if pn < 1e-6:
        return None
    gray_vec = (patch / pn).ravel()

    # 2) Spatial 4x4 gradient orientation histogram (128 dims, robust to light)
    gx = cv2.Sobel(gray64, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray64, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    bins = np.clip((ang / 45.0).astype(np.int32), 0, 7) % 8
    grad_cells = []
    for r in range(4):
        for c in range(4):
            m_cell = mag[r * 16:(r + 1) * 16, c * 16:(c + 1) * 16].ravel()
            b_cell = bins[r * 16:(r + 1) * 16, c * 16:(c + 1) * 16].ravel()
            hc = np.bincount(b_cell, weights=m_cell, minlength=8).astype(np.float64)
            grad_cells.append(hc)
    grad_vec = np.concatenate(grad_cells)
    gn = float(np.linalg.norm(grad_vec))
    if gn > 1e-6:
        grad_vec /= gn

    # 3) Inner-face HSV color histogram (skin/hair tone cue)
    hsv = cv2.cvtColor(cv2.resize(crop, (64, 64)), cv2.COLOR_BGR2HSV)
    mask = np.zeros((64, 64), dtype=np.uint8)
    cv2.ellipse(mask, (32, 32), (24, 28), 0, 0, 360, 255, -1)
    hist = cv2.calcHist([hsv], [0, 1], mask, [16, 8], [0, 180, 0, 256]).ravel().astype(np.float64)
    hs = float(hist.sum())
    if hs > 1e-6:
        hist /= hs

    return {
        "gray_vec": _round_list(gray_vec, 4),
        "grad_vec": _round_list(grad_vec, 4),
        "color_hist": _round_list(hist, 5),
        "aspect": round(float(bw / max(bh, 1e-4)), 4),
    }


def make_face_thumbnail(frame_bgr: np.ndarray,
                        box: tuple[float, float, float, float],
                        size: int = 128) -> bytes | None:
    if frame_bgr is None or box is None:
        return None
    h, w = frame_bgr.shape[:2]
    bx, by, bw, bh = box
    pad = max(bw, bh) * 0.22
    x0 = max(0, int((bx - pad) * w))
    y0 = max(0, int((by - pad) * h))
    x1 = min(w, int((bx + bw + pad) * w))
    y1 = min(h, int((by + bh + pad) * h))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    crop = frame_bgr[y0:y1, x0:x1]
    crop = cv2.flip(crop, 1)
    crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return buf.tobytes() if ok else None


def average_face_templates(samples: list[dict]) -> dict | None:
    if not samples:
        return None
    g = np.mean([s["gray_vec"] for s in samples], axis=0)
    gn = float(np.linalg.norm(g))
    if gn > 1e-6:
        g /= gn
    gr = np.mean([s["grad_vec"] for s in samples], axis=0)
    grn = float(np.linalg.norm(gr))
    if grn > 1e-6:
        gr /= grn
    ch = np.mean([s["color_hist"] for s in samples], axis=0)
    cs = float(ch.sum())
    if cs > 1e-6:
        ch /= cs
    asp = float(np.mean([s["aspect"] for s in samples]))
    return {
        "gray_vec": _round_list(g, 4),
        "grad_vec": _round_list(gr, 4),
        "color_hist": _round_list(ch, 5),
        "aspect": round(asp, 4),
        "samples": len(samples),
    }


def face_similarity(desc: dict | None, template: dict | None) -> float:
    if not desc or not template:
        return 0.0
    # Cosine similarities in [-1, 1] mapped to [0, 1]
    cg = max(0.0, _cosine(desc.get("gray_vec", []), template.get("gray_vec", [])))
    cr = max(0.0, _cosine(desc.get("grad_vec", []), template.get("grad_vec", [])))
    cc = _hist_sim(desc.get("color_hist", []), template.get("color_hist", []))
    return float(np.clip(0.38 * cg + 0.40 * cr + 0.22 * cc, 0.0, 1.0))


# ----------------------------------------------------------------- hand module
def _extract_skin_hist(frame_bgr: np.ndarray, pts_2d: np.ndarray) -> np.ndarray | None:
    if frame_bgr is None or frame_bgr.size == 0 or pts_2d is None or len(pts_2d) < 21:
        return None
    h, w = frame_bgr.shape[:2]
    poly = pts_2d[list(PALM_IDX), :2].copy()
    center = poly.mean(axis=0)
    # Shrink toward palm centre so background edges don't pollute skin histogram.
    poly = center + (poly - center) * 0.78
    px = np.column_stack([
        np.clip(poly[:, 0] * w, 0, w - 1),
        np.clip(poly[:, 1] * h, 0, h - 1),
    ]).astype(np.int32)
    x0, y0 = px.min(axis=0)
    x1, y1 = px.max(axis=0)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    roi = frame_bgr[y0:y1 + 1, x0:x1 + 1]
    if roi.size == 0:
        return None
    mask = np.zeros(roi.shape[:2], dtype=np.uint8)
    shifted = px - np.array([x0, y0])
    cv2.fillConvexPoly(mask, shifted, 255)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Ignore very dark pixels and blown-out highlights.
    v_ok = ((hsv[:, :, 2] > 35) & (hsv[:, :, 2] < 245)).astype(np.uint8) * 255
    mask = cv2.bitwise_and(mask, v_ok)
    if int(cv2.countNonZero(mask)) < 20:
        return None
    hist = cv2.calcHist([hsv], [0, 1], mask, [18, 10], [0, 180, 0, 256]).ravel().astype(np.float64)
    s = float(hist.sum())
    if s < 1e-6:
        return None
    return hist / s


def _bone_vector(geo: np.ndarray) -> np.ndarray | None:
    palm_len = float(np.linalg.norm(geo[0] - geo[9]))
    if palm_len < 1e-6:
        return None
    lengths = [float(np.linalg.norm(geo[a] - geo[b])) / palm_len
               for a, b in BONE_EDGES]
    return np.asarray(lengths, dtype=np.float64)


def _finger_ratios(geo: np.ndarray) -> np.ndarray | None:
    palm_len = float(np.linalg.norm(geo[0] - geo[9]))
    if palm_len < 1e-6:
        return None
    palm_w = float(np.linalg.norm(geo[5] - geo[17])) / palm_len
    k1 = float(np.linalg.norm(geo[5] - geo[9])) / palm_len
    k2 = float(np.linalg.norm(geo[9] - geo[13])) / palm_len
    k3 = float(np.linalg.norm(geo[13] - geo[17])) / palm_len
    # Anatomical finger sums (distance-invariant even when fingers curl!)
    sums = []
    for chain in FINGER_CHAINS:
        tot = 0.0
        for j in range(len(chain) - 1):
            tot += float(np.linalg.norm(geo[chain[j]] - geo[chain[j + 1]]))
        sums.append(tot / palm_len)
    return np.asarray([palm_w, k1, k2, k3] + sums, dtype=np.float64)


def extract_hand_descriptor(frame_bgr: np.ndarray | None,
                            pts: np.ndarray,
                            world: np.ndarray | None,
                            handedness: str = "?",
                            face_box: tuple[float, float, float, float] | None = None) -> dict | None:
    if pts is None or len(pts) < 21:
        return None
    pts_arr = np.asarray(pts, dtype=np.float64)
    use_world = world is not None and len(world) >= 21
    w_arr = np.asarray(world, dtype=np.float64) if use_world else pts_arr

    bones_3d = _bone_vector(w_arr)
    bones_2d = _bone_vector(pts_arr[:, :2])
    ratios = _finger_ratios(w_arr)
    if bones_3d is None or bones_2d is None or ratios is None:
        return None

    size_2d = float(np.linalg.norm(pts_arr[0, :2] - pts_arr[9, :2]))
    if use_world:
        pinch_metric = float(np.linalg.norm(w_arr[4] - w_arr[8])) / 0.08
    else:
        pinch_metric = float(np.linalg.norm(pts_arr[4, :2] - pts_arr[8, :2])) / max(size_2d, 1e-4) / 0.55

    pose, angles = _classify_pose(w_arr, pinch_metric)
    palm_2d = pts_arr[list(PALM_IDX), :2].mean(axis=0)
    skin_hist = _extract_skin_hist(frame_bgr, pts_arr[:, :2]) if frame_bgr is not None else None

    rel_face = None
    if face_box is not None:
        fcx = face_box[0] + face_box[2] * 0.5
        fcy = face_box[1] + face_box[3] * 0.5
        rel_face = [round(float(palm_2d[0] - fcx), 4),
                    round(float(palm_2d[1] - fcy), 4)]

    return {
        "handedness": handedness or "?",
        "use_world": bool(use_world),
        "bone_ratios": _round_list(bones_3d, 4),
        "bone_ratios_2d": _round_list(bones_2d, 4),
        "finger_ratios": _round_list(ratios, 4),
        "skin_hist": _round_list(skin_hist, 5) if skin_hist is not None else None,
        "gesture_pose": pose,
        "gesture_angles": _round_list(angles, 4),
        "palm_size": round(size_2d, 4),
        "palm": _round_list(palm_2d, 4),
        "rel_face": rel_face,
    }


def average_hand_templates(samples: list[dict]) -> dict | None:
    if not samples:
        return None
    # Dominant handedness
    counts: dict[str, int] = {}
    for s in samples:
        h = s.get("handedness", "?")
        if h in ("Left", "Right"):
            counts[h] = counts.get(h, 0) + 1
    handedness = max(counts, key=counts.get) if counts else "?"

    # Dominant gesture pose
    pcounts: dict[str, int] = {}
    for s in samples:
        p = s.get("gesture_pose", "open")
        pcounts[p] = pcounts.get(p, 0) + 1
    gesture_pose = max(pcounts, key=pcounts.get) if pcounts else "open"

    b3 = np.mean([s["bone_ratios"] for s in samples], axis=0)
    b2 = np.mean([s["bone_ratios_2d"] for s in samples], axis=0)
    fr = np.mean([s["finger_ratios"] for s in samples], axis=0)
    ang = np.mean([s["gesture_angles"] for s in samples], axis=0)
    psize = float(np.median([s["palm_size"] for s in samples]))

    hists = [s["skin_hist"] for s in samples if s.get("skin_hist") is not None]
    if hists:
        sh = np.mean(hists, axis=0)
        ss = float(sh.sum())
        skin_hist = _round_list(sh / ss, 5) if ss > 1e-6 else None
    else:
        skin_hist = None

    rels = [s["rel_face"] for s in samples if s.get("rel_face") is not None]
    rel_face = _round_list(np.mean(rels, axis=0), 4) if rels else None

    return {
        "handedness": handedness,
        "use_world": any(s.get("use_world", False) for s in samples),
        "bone_ratios": _round_list(b3, 4),
        "bone_ratios_2d": _round_list(b2, 4),
        "finger_ratios": _round_list(fr, 4),
        "skin_hist": skin_hist,
        "gesture_pose": gesture_pose,
        "gesture_angles": _round_list(ang, 4),
        "palm_size": round(psize, 4),
        "rel_face": rel_face,
        "samples": len(samples),
    }


def _ratio_sim(a, b, tolerance: float = 0.22) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    if va.shape != vb.shape or va.size == 0:
        return 0.0
    rel_err = np.mean(np.abs(va - vb) / np.maximum(np.abs(vb), 0.15))
    return float(np.clip(1.0 - rel_err / tolerance, 0.0, 1.0))


def gesture_similarity(cand_angles, saved_angles,
                       cand_pose: str = "", saved_pose: str = "") -> float:
    if not cand_angles or not saved_angles:
        return 0.0
    va = np.asarray(cand_angles, dtype=np.float64)
    vb = np.asarray(saved_angles, dtype=np.float64)
    if va.shape != vb.shape or va.size == 0:
        return 0.0
    ang_err = float(np.mean(np.abs(va - vb))) / math.pi
    sim = float(np.clip(1.0 - ang_err * 2.4, 0.0, 1.0))
    if cand_pose and saved_pose and cand_pose == saved_pose:
        sim = min(1.0, sim + 0.14)
    return sim


def hand_similarity(cand: dict,
                    template: dict,
                    last_palm: np.ndarray | None = None,
                    last_seen_age: float = 99.0,
                    face_box: tuple[float, float, float, float] | None = None,
                    face_verified: bool = False) -> tuple[float, dict]:
    """Score how strongly a candidate hand matches the registered owner."""
    if not cand or not template:
        return 0.0, {}

    # 1) Scale-invariant hand bone proportions (world 3D preferred).
    if cand.get("use_world") and template.get("use_world"):
        bone_sim = _ratio_sim(cand.get("bone_ratios", []),
                              template.get("bone_ratios", []), tolerance=0.26)
    else:
        bone_sim = _ratio_sim(cand.get("bone_ratios_2d", []),
                              template.get("bone_ratios_2d", []), tolerance=0.34)
    finger_sim = _ratio_sim(cand.get("finger_ratios", []),
                            template.get("finger_ratios", []), tolerance=0.24)
    geom_sim = 0.55 * bone_sim + 0.45 * finger_sim

    # 2) Skin color histogram similarity (clothing/background excluded).
    if cand.get("skin_hist") is not None and template.get("skin_hist") is not None:
        skin_sim = _hist_sim(cand["skin_hist"], template["skin_hist"])
        base = 0.62 * geom_sim + 0.38 * skin_sim
    else:
        skin_sim = 0.5
        base = geom_sim

    # 3) Handedness check: different hand side strongly penalized.
    th = template.get("handedness", "?")
    ch = cand.get("handedness", "?")
    if th in ("Left", "Right") and ch in ("Left", "Right"):
        if ch == th:
            base += 0.12
        else:
            base -= 0.28

    # 4) Soft hand size consistency (filters very distant background people).
    ref_size = float(template.get("palm_size", 0.0))
    cand_size = float(cand.get("palm_size", 0.0))
    if ref_size > 0.03 and cand_size > 0.02:
        sr = cand_size / ref_size
        if sr < 0.45 or sr > 2.2:
            base -= 0.20
        elif sr < 0.62 or sr > 1.65:
            base -= 0.08

    # 5) Owner-face spatial anchor: prefer the hand near the verified player.
    palm = np.asarray(cand.get("palm", [0.5, 0.5]), dtype=np.float64)
    if face_box is not None and face_verified:
        fcx = face_box[0] + face_box[2] * 0.5
        fcy = face_box[1] + face_box[3] * 0.5
        df = float(math.hypot(palm[0] - fcx, palm[1] - fcy))
        if df < 0.48:
            base += 0.06
        elif df > 0.72:
            base -= 0.16

    # 6) Temporal continuity: prevent sudden jumps to a stranger's hand.
    dist_prev = None
    if last_palm is not None and last_seen_age < 0.55:
        dist_prev = float(math.hypot(palm[0] - float(last_palm[0]),
                                     palm[1] - float(last_palm[1])))
        if dist_prev < 0.18:
            base += 0.08
        elif dist_prev > 0.34:
            base -= 0.18

    score = float(np.clip(base, 0.0, 1.0))
    info = {
        "geom": round(geom_sim, 3),
        "skin": round(skin_sim, 3),
        "handed_match": (ch == th) if (th in ("Left", "Right") and ch in ("Left", "Right")) else None,
        "dist_prev": round(dist_prev, 3) if dist_prev is not None else None,
        "score": round(score, 3),
    }
    return score, info


# ------------------------------------------------------------------ enrollment
@dataclass
class EnrollSnapshot:
    step: str = "face"           # face | hand | done
    progress: float = 0.0        # 0..1 within current step
    overall: float = 0.0         # 0..1 across whole flow
    hint: str = ""
    face_box: tuple[float, float, float, float] | None = None
    hand_pts: np.ndarray | None = None
    hand_pose: str = ""
    handedness: str = "?"
    done: bool = False
    face_template: dict | None = None
    hand_template: dict | None = None
    face_thumb_bytes: bytes | None = None


class IdentityEnroller:
    """Captures a new player's face, playing hand, and signature gesture."""

    FACE_TARGET = 12
    HAND_TARGET = 16

    def __init__(self, face_detector: FaceDetector | None = None) -> None:
        self.detector = face_detector or FaceDetector()
        self.reset()

    def reset(self) -> None:
        self.step = "face"
        self.face_samples: list[dict] = []
        self.hand_samples: list[dict] = []
        self.last_face_box: tuple[float, float, float, float] | None = None
        self.best_thumb: bytes | None = None
        self.best_thumb_area = 0.0
        self.face_template: dict | None = None
        self.hand_template: dict | None = None
        self._last_frame_seq = -1
        self._last_hand_seq = -1
        self.last_snapshot = EnrollSnapshot()

    def update(self, frame_bgr: np.ndarray | None, frame_seq: int,
               packet) -> EnrollSnapshot:
        if self.step == "done":
            return self.last_snapshot

        snap = EnrollSnapshot(step=self.step)

        # ---- Step 1: Capture player's face
        if self.step == "face":
            if frame_bgr is None:
                snap.hint = "WAITING FOR CAMERA..."
                self.last_snapshot = snap
                return snap
            if frame_seq != self._last_frame_seq:
                self._last_frame_seq = frame_seq
                if self.detector.available:
                    boxes = self.detector.detect(frame_bgr)
                    if boxes:
                        box = boxes[0]
                        self.last_face_box = box
                        snap.face_box = box
                        if box[2] >= 0.14 and box[3] >= 0.14:
                            desc = extract_face_descriptor(frame_bgr, box)
                            if desc is not None:
                                self.face_samples.append(desc)
                                area = box[2] * box[3]
                                if area > self.best_thumb_area:
                                    thumb = make_face_thumbnail(frame_bgr, box)
                                    if thumb:
                                        self.best_thumb = thumb
                                        self.best_thumb_area = area
                                snap.hint = f"HOLD STILL... CAPTURING FACE ({len(self.face_samples)}/{self.FACE_TARGET})"
                        else:
                            snap.hint = "MOVE CLOSER TO THE CAMERA"
                    else:
                        snap.hint = "LOOK AT THE CAMERA INSIDE THE OVAL"
                else:
                    # Fallback if OpenCV haarcascade XML is absent
                    box = (0.30, 0.16, 0.40, 0.56)
                    self.last_face_box = box
                    snap.face_box = box
                    desc = extract_face_descriptor(frame_bgr, box)
                    if desc is not None:
                        self.face_samples.append(desc)
                        if self.best_thumb is None:
                            self.best_thumb = make_face_thumbnail(frame_bgr, box)
                    snap.hint = "CENTER YOUR FACE IN THE OVAL"

                if len(self.face_samples) >= self.FACE_TARGET:
                    self.face_template = average_face_templates(self.face_samples)
                    self.step = "hand"
                    snap.step = "hand"
                    snap.hint = "NOW SHOW YOUR HAND & SIGNATURE GESTURE"

            snap.face_box = snap.face_box or self.last_face_box
            snap.progress = min(1.0, len(self.face_samples) / self.FACE_TARGET)
            snap.overall = snap.progress * 0.45
            if self.step == "hand":
                snap.progress = 0.0
                snap.overall = 0.45
            self.last_snapshot = snap
            return snap

        # ---- Step 2: Capture player's hand & signature gesture
        if self.step == "hand":
            if packet is not None and packet.pts is not None and len(packet.pts) >= 21:
                snap.hand_pts = packet.pts[:, :2]
                snap.handedness = getattr(packet, "handedness", "?")
                if packet.seq != self._last_hand_seq and frame_bgr is not None:
                    self._last_hand_seq = packet.seq
                    desc = extract_hand_descriptor(
                        frame_bgr, packet.pts, packet.world,
                        getattr(packet, "handedness", "?"),
                        self.last_face_box,
                    )
                    if desc is not None:
                        snap.hand_pose = desc["gesture_pose"]
                        # Keep only steady hands matching the initial handedness
                        if self.hand_samples:
                            first_h = self.hand_samples[0].get("handedness", "?")
                            cur_h = desc.get("handedness", "?")
                            if first_h in ("Left", "Right") and cur_h in ("Left", "Right") and cur_h != first_h:
                                snap.hint = f"KEEP USING YOUR {first_h.upper()} HAND"
                            else:
                                self.hand_samples.append(desc)
                                snap.hint = f"HOLD {desc['gesture_pose'].upper()} ({len(self.hand_samples)}/{self.HAND_TARGET})"
                        else:
                            self.hand_samples.append(desc)
                            snap.hint = f"HOLD STEADY... ({len(self.hand_samples)}/{self.HAND_TARGET})"
                else:
                    if self.hand_samples:
                        snap.hand_pose = self.hand_samples[-1].get("gesture_pose", "")
                        snap.hint = f"HOLD {snap.hand_pose.upper()} ({len(self.hand_samples)}/{self.HAND_TARGET})"
            else:
                snap.hint = "SHOW YOUR PLAYING HAND & HOLD A GESTURE"

            snap.progress = min(1.0, len(self.hand_samples) / self.HAND_TARGET)
            snap.overall = 0.45 + snap.progress * 0.55
            snap.face_box = self.last_face_box

            if len(self.hand_samples) >= self.HAND_TARGET:
                self.hand_template = average_hand_templates(self.hand_samples)
                self.step = "done"
                snap.step = "done"
                snap.done = True
                snap.progress = 1.0
                snap.overall = 1.0
                snap.hint = "IDENTITY LOCKED & SAVED"
                snap.face_template = self.face_template
                snap.hand_template = self.hand_template
                snap.face_thumb_bytes = self.best_thumb

            self.last_snapshot = snap
            return snap

        return snap
