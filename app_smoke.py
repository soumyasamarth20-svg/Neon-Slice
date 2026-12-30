"""Headless NEON SLICE smoke test: profiles, rankings, identity lock, screens."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame

from app.game.slice import SliceGame
from app.profiles import ProfileStore
from app.ui.renderer import Renderer
from app.vision.identity import (
    EnrollSnapshot,
    extract_hand_descriptor,
    hand_similarity,
)

ROOT = Path(__file__).resolve().parent
SHOTS = ROOT / "screenshots"


class FakeHand:
    def __init__(self, x: float, y: float, pose: str = "open"):
        self.present = True
        self.pts = None
        self.screen = np.array([x, y])
        self.pose = pose


class FakePacket:
    def __init__(self, owner_locked=True, lock_enabled=True, ignored_hands=0):
        self.owner_locked = owner_locked
        self.lock_enabled = lock_enabled
        self.ignored_hands = ignored_hands
        self.identity_score = 0.88
        self.rejected_pts = []
        self.face_box = None
        self.face_verified = True
        self.face_score = 0.84
        self.all_faces = []


def _test_profiles_and_identity() -> tuple[ProfileStore, dict]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="neonslice_smoke_"))
    store = ProfileStore(tmp_dir / "profiles.json", tmp_dir / "faces")

    a = store.create_user("Alice")
    b = store.create_user("Bob")
    c = store.create_user("Zara")

    # Synthetic 21-point hand matching test
    base_pts = np.zeros((21, 3), dtype=np.float64)
    for i in range(21):
        base_pts[i] = [0.5 + (i % 5) * 0.03, 0.7 - (i // 5) * 0.06, 0.0]
    tpl = extract_hand_descriptor(None, base_pts, base_pts, "Right")
    assert tpl is not None, "hand descriptor extraction failed"
    same_sim, _ = hand_similarity(tpl, tpl)
    assert same_sim > 0.90, f"expected high self-similarity, got {same_sim}"

    # Opposite hand should score much lower
    other = extract_hand_descriptor(None, base_pts, base_pts, "Left")
    opp_sim, _ = hand_similarity(other, tpl)
    assert opp_sim < same_sim - 0.25, f"opposite hand penalty too weak: {opp_sim} vs {same_sim}"

    store.set_biometrics(a["id"], {"gray_vec": [0.1] * 256}, tpl)
    store.set_biometrics(b["id"], {"gray_vec": [0.2] * 256}, tpl)

    store.record_run(b["id"], {"score": 18200, "sliced": 31, "max_combo": 15,
                               "gold": 2, "bombs": 0, "accuracy": 100.0})
    store.record_run(c["id"], {"score": 12450, "sliced": 22, "max_combo": 11,
                               "gold": 1, "bombs": 1, "accuracy": 96.0})
    summary = store.record_run(a["id"], {"score": 26750, "sliced": 42, "max_combo": 24,
                                         "gold": 3, "bombs": 1, "accuracy": 98.0})
    assert summary["rank_after"] == 1, f"expected Alice #1, got {summary}"
    assert summary["new_personal_best"] is True
    return store, summary


def main() -> None:
    store, summary = _test_profiles_and_identity()
    lb = store.leaderboard()
    alice = store.find_by_name("Alice")

    pygame.init()
    pygame.display.set_mode((1600, 900))
    screen = pygame.display.get_surface()
    renderer = Renderer(1600, 900)
    SHOTS.mkdir(exist_ok=True)

    # Title -----------------------------------------------------------------
    renderer.draw_title(screen, 0, store.global_best(), None, None,
                        {"preview": False}, 1.0, 0.0,
                        "SHOW YOUR PALM - OR PRESS ENTER TO SELECT PLAYER",
                        leaderboard=lb, active_user=alice)
    pygame.image.save(screen, str(SHOTS / "title.png"))

    # Profile select --------------------------------------------------------
    renderer.draw_profile_select(
        screen, lb, 0, False, "", "", False, None, None,
        {"preview": False}, 2.0)
    pygame.image.save(screen, str(SHOTS / "profiles.png"))

    # Enrollment ------------------------------------------------------------
    snap = EnrollSnapshot(
        step="hand",
        progress=0.62,
        overall=0.79,
        hint="HOLD OPEN (10/16)",
        hand_pose="open",
        handedness="Right",
        face_template={"ok": True},
    )
    renderer.draw_enroll(screen, "Alice", snap, None, {"preview": False}, 3.0)
    pygame.image.save(screen, str(SHOTS / "enroll.png"))

    # Gameplay --------------------------------------------------------------
    game = SliceGame(1600, 900, None, best=26750, countdown=False)
    game.phase = "playing"
    game.time_left = 38.4
    game.elapsed = 23.0
    game.score = 18450
    game.display_score = 18450
    game.combo = 9
    game.combo_timer = 0.9
    game.max_combo = 9
    game.focus_energy = 74.0
    game.spawn_timer = 99.0
    game._spawn_one("shard", 520)
    game._spawn_one("gold", 930)
    game._spawn_one("bomb", 1230)
    for s, y in zip(game.shards, (390, 340, 430)):
        s.y = y
        s.vy = 80.0
        s.vx = 22.0
    hand = FakeHand(0.22, 0.44)
    t = 100.0
    for i in range(3):
        hand.screen = np.array([0.22 + i * 0.17, 0.44 - i * 0.02])
        t += 1 / 60
        game.update(1 / 60, hand, t)
    for _ in range(18):
        hand.screen = np.array([0.56 + 0.002, 0.40])
        t += 1 / 60
        game.update(1 / 60, hand, t)
    game.display_score = game.score
    live = store.live_standings(alice["id"], int(game.score))
    renderer.draw_game(screen, game, hand, None, {"preview": True}, 5.0,
                       active_user=alice, live_standings=live,
                       packet=FakePacket(owner_locked=True, ignored_hands=1))
    pygame.image.save(screen, str(SHOTS / "gameplay.png"))

    # Countdown -------------------------------------------------------------
    countdown = SliceGame(1600, 900, None, best=26750, countdown=True)
    countdown.countdown = 2.25
    countdown.update(1 / 60, hand, 20.0)
    renderer.draw_game(screen, countdown, hand, None, {"preview": False}, 6.0,
                       active_user=alice, live_standings=live)
    pygame.image.save(screen, str(SHOTS / "countdown.png"))

    # Game over -------------------------------------------------------------
    final = SliceGame(1600, 900, None, best=12450, countdown=False)
    final.phase = "over"
    final.score = 26750
    final.display_score = 26750
    final.best = 26750
    final.best_before = 12450
    final.new_best = True
    final.sliced = 42
    final.max_combo = 24
    final.gold_taken = 3
    final.bombs_hit = 1
    final.time_left = 0.0
    renderer.draw_game(screen, final, hand, None, {"preview": False}, 7.0,
                       active_user=alice, live_standings=live)
    renderer.draw_over(screen, final, 0, 7.0, active_user=alice,
                       run_summary=summary)
    pygame.image.save(screen, str(SHOTS / "gameover.png"))

    print(f"smoke OK - score={game.score} sliced={game.sliced} "
          f"halves={len(game.halves)} particles={len(game.particles)} "
          f"players={len(lb)} leader={lb[0]['name']}({lb[0]['best_score']})")
    print(f"screenshots: {SHOTS}")
    pygame.quit()


if __name__ == "__main__":
    main()
