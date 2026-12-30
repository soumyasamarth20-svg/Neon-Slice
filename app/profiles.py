"""Persistent player profiles, biometric templates, and ranked leaderboard."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from app.config import FACES_DIR, PROFILES_PATH, load_best, save_best

MAX_HISTORY = 20
MAX_NAME_LEN = 16


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return s or "player"


def sanitize_name(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(name)).strip()
    cleaned = "".join(ch for ch in cleaned if 32 <= ord(ch) < 127)
    return cleaned[:MAX_NAME_LEN].strip()


class ProfileStore:
    """Stores all players, their saved face/hand/gesture templates, and scores."""

    def __init__(self, path: Path = PROFILES_PATH, faces_dir: Path = FACES_DIR):
        self.path = Path(path)
        self.faces_dir = Path(faces_dir)
        self.profiles: dict[str, dict] = {}
        self.last_user_id: str | None = None
        self.load()

    # ------------------------------------------------------------------ I/O
    def load(self) -> None:
        self.profiles = {}
        self.last_user_id = None
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                users = raw.get("users", {})
                if isinstance(users, dict):
                    for uid, data in users.items():
                        if isinstance(data, dict) and data.get("name"):
                            self.profiles[str(uid)] = data
                last = raw.get("last_user_id")
                if isinstance(last, str) and last in self.profiles:
                    self.last_user_id = last
        except Exception:
            pass

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 1,
                "last_user_id": self.last_user_id,
                "users": self.profiles,
            }
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)
            if self.path.resolve() == PROFILES_PATH.resolve():
                save_best(self.global_best())
        except Exception:
            pass

    # ---------------------------------------------------------------- queries
    def global_best(self) -> int:
        best = load_best() if self.path.resolve() == PROFILES_PATH.resolve() else 0
        for u in self.profiles.values():
            try:
                best = max(best, int(u.get("best_score", 0)))
            except Exception:
                pass
        return best

    def get(self, user_id: str | None) -> dict | None:
        if not user_id:
            return None
        return self.profiles.get(user_id)

    def find_by_name(self, name: str) -> dict | None:
        target = sanitize_name(name).lower()
        if not target:
            return None
        for u in self.profiles.values():
            if str(u.get("name", "")).strip().lower() == target:
                return u
        return None

    def count(self) -> int:
        return len(self.profiles)

    def is_enrolled(self, user_id: str | None) -> bool:
        u = self.get(user_id)
        if not u:
            return False
        return bool(u.get("hand_template")) or bool(u.get("face_template"))

    def has_full_biometrics(self, user_id: str | None) -> bool:
        u = self.get(user_id)
        if not u:
            return False
        return bool(u.get("hand_template")) and bool(u.get("face_template"))

    def face_thumb_path(self, user_id: str) -> Path | None:
        p = self.faces_dir / f"{user_id}.jpg"
        return p if p.exists() else None

    # --------------------------------------------------------------- mutations
    def set_last_user(self, user_id: str | None) -> None:
        if user_id is None or user_id in self.profiles:
            self.last_user_id = user_id
            self.save()

    def create_user(self, name: str) -> dict:
        clean = sanitize_name(name)
        if not clean:
            raise ValueError("Name cannot be empty")
        existing = self.find_by_name(clean)
        if existing is not None:
            raise ValueError(f"User '{existing['name']}' already exists")
        base = _slugify(clean)
        uid = base
        idx = 2
        while uid in self.profiles:
            uid = f"{base}_{idx}"
            idx += 1
        now = time.time()
        profile = {
            "id": uid,
            "name": clean,
            "created_at": now,
            "last_played_at": 0.0,
            "best_score": 0,
            "last_score": 0,
            "games_played": 0,
            "total_sliced": 0,
            "best_combo": 0,
            "history": [],
            "face_template": None,
            "hand_template": None,
        }
        self.profiles[uid] = profile
        self.last_user_id = uid
        self.save()
        return profile

    def delete_user(self, user_id: str) -> bool:
        if user_id not in self.profiles:
            return False
        self.profiles.pop(user_id, None)
        thumb = self.faces_dir / f"{user_id}.jpg"
        try:
            if thumb.exists():
                thumb.unlink()
        except Exception:
            pass
        if self.last_user_id == user_id:
            lb = self.leaderboard()
            self.last_user_id = lb[0]["id"] if lb else None
        self.save()
        return True

    def set_biometrics(self, user_id: str, face_template: dict | None,
                       hand_template: dict | None,
                       face_thumb_bytes: bytes | None = None) -> None:
        u = self.profiles.get(user_id)
        if u is None:
            return
        if face_template is not None:
            u["face_template"] = face_template
        if hand_template is not None:
            u["hand_template"] = hand_template
        if face_thumb_bytes:
            try:
                self.faces_dir.mkdir(parents=True, exist_ok=True)
                (self.faces_dir / f"{user_id}.jpg").write_bytes(face_thumb_bytes)
            except Exception:
                pass
        self.save()

    # ------------------------------------------------------------ leaderboard
    def leaderboard(self) -> list[dict]:
        rows = []
        for uid, u in self.profiles.items():
            hand_t = u.get("hand_template") or {}
            face_t = u.get("face_template") or {}
            has_hand = bool(hand_t)
            has_face = bool(face_t)
            rows.append({
                "id": uid,
                "name": str(u.get("name", uid)),
                "best_score": int(u.get("best_score", 0)),
                "last_score": int(u.get("last_score", 0)),
                "games_played": int(u.get("games_played", 0)),
                "total_sliced": int(u.get("total_sliced", 0)),
                "best_combo": int(u.get("best_combo", 0)),
                "has_face": has_face,
                "has_hand": has_hand,
                "enrolled": has_face or has_hand,
                "gesture_pose": str(hand_t.get("gesture_pose", "")),
                "handedness": str(hand_t.get("handedness", "?")),
                "thumb": str(self.faces_dir / f"{uid}.jpg")
                if (self.faces_dir / f"{uid}.jpg").exists() else "",
            })
        rows.sort(key=lambda r: (
            -r["best_score"],
            -r["best_combo"],
            -r["total_sliced"],
            r["name"].lower(),
        ))
        for i, r in enumerate(rows, start=1):
            r["rank"] = i
        return rows

    def rank_of(self, user_id: str | None) -> tuple[int, int]:
        lb = self.leaderboard()
        total = len(lb)
        if not user_id:
            return 0, total
        for r in lb:
            if r["id"] == user_id:
                return int(r["rank"]), total
        return 0, total

    def live_standings(self, active_user_id: str | None, live_score: int) -> list[dict]:
        """Rank everyone using the active player's live run score vs others' best."""
        live_score = int(max(0, live_score))
        rows = []
        found_active = False
        for uid, u in self.profiles.items():
            is_active = (uid == active_user_id)
            if is_active:
                found_active = True
            best = int(u.get("best_score", 0))
            cmp_score = live_score if is_active else best
            rows.append({
                "id": uid,
                "name": str(u.get("name", uid)),
                "score": cmp_score,
                "best_score": best,
                "is_active": is_active,
                "beating_pb": is_active and live_score > best and best > 0,
            })
        if active_user_id and not found_active:
            rows.append({
                "id": active_user_id,
                "name": "YOU",
                "score": live_score,
                "best_score": 0,
                "is_active": True,
                "beating_pb": False,
            })
        rows.sort(key=lambda r: (
            -r["score"],
            0 if r["is_active"] else 1,
            r["name"].lower(),
        ))
        for i, r in enumerate(rows, start=1):
            r["rank"] = i
        return rows

    def record_run(self, user_id: str | None, result: dict) -> dict:
        score = int(result.get("score", 0))
        sliced = int(result.get("sliced", 0))
        max_combo = int(result.get("max_combo", 0))
        gold = int(result.get("gold", 0))
        bombs = int(result.get("bombs", 0))
        accuracy = float(result.get("accuracy", 0.0))

        prev_global_best = self.global_best()
        u = self.get(user_id)
        if u is None:
            if score > prev_global_best:
                save_best(score)
            return {
                "rank_before": 0,
                "rank_after": 0,
                "rank_delta": 0,
                "total_players": self.count(),
                "new_personal_best": score > prev_global_best,
                "new_global_best": score > prev_global_best,
                "standings": self.leaderboard(),
            }

        rank_before, _ = self.rank_of(user_id)
        prev_best = int(u.get("best_score", 0))
        new_pb = score > prev_best
        u["last_score"] = score
        u["best_score"] = max(prev_best, score)
        u["games_played"] = int(u.get("games_played", 0)) + 1
        u["total_sliced"] = int(u.get("total_sliced", 0)) + sliced
        u["best_combo"] = max(int(u.get("best_combo", 0)), max_combo)
        u["last_played_at"] = time.time()

        hist = list(u.get("history", []))
        hist.append({
            "score": score,
            "sliced": sliced,
            "max_combo": max_combo,
            "gold": gold,
            "bombs": bombs,
            "accuracy": round(accuracy, 1),
            "ts": time.time(),
        })
        u["history"] = hist[-MAX_HISTORY:]
        self.last_user_id = user_id
        self.save()

        lb = self.leaderboard()
        rank_after = 0
        for r in lb:
            if r["id"] == user_id:
                rank_after = int(r["rank"])
                break
        total = len(lb)
        rank_delta = (rank_before - rank_after) if (rank_before > 0 and rank_after > 0) else 0
        new_global = score > prev_global_best or (rank_after == 1 and new_pb)
        return {
            "rank_before": rank_before,
            "rank_after": rank_after,
            "rank_delta": rank_delta,
            "total_players": total,
            "new_personal_best": new_pb,
            "new_global_best": new_global,
            "standings": lb,
        }
