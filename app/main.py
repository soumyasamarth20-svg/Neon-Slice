"""NEON SLICE entry point: window, camera tracking, profiles, state machine."""
from __future__ import annotations

import ctypes
import os
import time

import numpy as np

os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")

import pygame

from app.audio.synth import Audio
from app.capture.camera import Camera
from app.config import (
    FPS_CAP, MODEL_PATH, SCREEN_H, SCREEN_W, load_settings, save_best,
    save_settings,
)
from app.game.slice import SliceGame
from app.profiles import MAX_NAME_LEN, ProfileStore
from app.ui import theme
from app.ui.renderer import Renderer
from app.vision.calibration import Calibration
from app.vision.gestures import GestureEngine
from app.vision.identity import EnrollSnapshot, IdentityEnroller
from app.vision.tracker import HandTracker


def _dpi() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def make_screen(settings: dict):
    flags = pygame.SCALED
    if settings.get("fullscreen"):
        flags |= pygame.FULLSCREEN
    else:
        flags |= pygame.RESIZABLE
    return pygame.display.set_mode((SCREEN_W, SCREEN_H), flags, vsync=1)


class VirtualHand:
    """Keyboard fallback that drives the same slicing trail as a real hand."""

    def __init__(self):
        self.present = True
        self.pts = None
        self.screen = np.array([0.5, 0.60])
        self.pose = "none"
        self.pinch = 1.0
        self.size = 0.11
        self.speed = 0.0
        self.vel = np.zeros(2)
        self.open_hold = 0.0

    def update(self, keys, dt: float) -> None:
        v = np.zeros(2)
        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            v[0] -= 1.0
        if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            v[0] += 1.0
        if keys[pygame.K_UP] or keys[pygame.K_w]:
            v[1] -= 1.0
        if keys[pygame.K_DOWN] or keys[pygame.K_s]:
            v[1] += 1.0
        if np.any(v):
            v /= float(np.linalg.norm(v))
        self.screen = np.clip(self.screen + v * 1.30 * dt, 0.02, 0.98)
        self.vel = v * 1.30 * SCREEN_H
        self.speed = float(np.linalg.norm(self.vel))
        if keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]:
            self.pose = "pinch"
            self.pinch = 0.2
        elif keys[pygame.K_SPACE]:
            self.pose = "open"
            self.open_hold += dt
            self.pinch = 1.0
        else:
            self.pose = "none"
            self.open_hold = 0.0
            self.pinch = 1.0


class App:
    def __init__(self, settings: dict):
        self.settings = settings
        self.profiles = ProfileStore()
        self.active_user_id: str | None = self.profiles.last_user_id
        self.best = self.profiles.global_best()

        self.audio = Audio(settings["volume"], settings["music"])
        self.camera = Camera(int(settings["camera_index"])).start()
        self.tracker = HandTracker(self.camera, MODEL_PATH).start()
        self.enroller = IdentityEnroller()
        self.calib = Calibration(settings, None)
        self.gestures = GestureEngine()
        self.renderer = Renderer(SCREEN_W, SCREEN_H)
        self.renderer.quality = "high" if settings.get("quality") == "high" else "low"
        self.virtual = VirtualHand()
        self.virtual_active_until = 0.0

        self.state = "title"
        self.menu_index = 0
        self.pause_index = 0
        self.over_index = 0

        # Profile select state
        self.profile_index = 0
        self.creating_new = False
        self.name_input = ""
        self.input_error = ""
        self.confirm_delete = False

        # Enrollment state
        self.enroll_user_id: str | None = None
        self.enroll_snap = EnrollSnapshot()
        self.enroll_done_at = 0.0
        self.enroll_saved = False

        # Gameplay & live rankings state
        self.game: SliceGame | None = None
        self.run_summary: dict | None = None
        self.live_standings: list[dict] = []
        self.live_rank_prev: int = 0
        self.hand = None
        self.last_pkt = None
        self.last_seq = -1
        self.time = 0.0
        self.title_enter = 0.0
        self.start_progress = 0.0
        self.over_enter = 0.0
        self.fps_ema = 60.0
        self.slow_frames = 0
        self.muted = False
        self.screen = None

        self._apply_identity()

    # -------------------------------------------------------------- identity
    def _active_user(self) -> dict | None:
        return self.profiles.get(self.active_user_id)

    def _apply_identity(self) -> None:
        u = self._active_user()
        if u is None:
            self.tracker.clear_identity()
            return
        self.tracker.set_identity(
            name=u.get("name", ""),
            face_template=u.get("face_template"),
            hand_template=u.get("hand_template"),
        )
        self.gestures.reset()

    # ------------------------------------------------------------------- run
    def run(self) -> None:
        pygame.display.set_caption("NEON SLICE  -  multi-user gesture shard score attack")
        self.audio.start_music()
        clock = pygame.time.Clock()
        running = True
        while running:
            dt = min(clock.tick(FPS_CAP) / 1000.0, 0.05)
            self.time += dt
            running = self._events()
            self._sense(dt)
            self._tick(dt)
            self._draw()
            pygame.display.flip()
            if dt > 0.001:
                self.fps_ema = 0.95 * self.fps_ema + 0.05 * (1.0 / dt)
            if self.fps_ema < 48 and self.renderer.quality == "high":
                self.slow_frames += 1
                if self.slow_frames > 90:
                    self.renderer.quality = "low"
            else:
                self.slow_frames = 0
        self.shutdown()

    def shutdown(self) -> None:
        try:
            self.tracker.stop()
            self.camera.stop()
            save_settings(self.settings)
            self.profiles.save()
            best = self.profiles.global_best()
            if self.game is not None:
                best = max(best, self.game.score)
            save_best(best)
        except Exception:
            pass

    # ----------------------------------------------------------- transitions
    def _to_title(self) -> None:
        self.state = "title"
        self.menu_index = 0
        self.title_enter = self.time
        self.start_progress = 0.0
        self.tracker.set_bypass_lock(False)
        self._apply_identity()
        self.best = self.profiles.global_best()
        self.game = None

    def _open_profile_select(self, auto_new_if_empty: bool = False) -> None:
        self.state = "profile"
        self.creating_new = False
        self.name_input = ""
        self.input_error = ""
        self.confirm_delete = False
        self.start_progress = 0.0
        self.tracker.set_bypass_lock(False)
        lb = self.profiles.leaderboard()
        if not lb:
            self.profile_index = 0
            if auto_new_if_empty:
                self.creating_new = True
        else:
            sel = 0
            for i, row in enumerate(lb):
                if row["id"] == self.active_user_id:
                    sel = i
                    break
            self.profile_index = sel
        self.audio.play("ui", 0.6)

    def _begin_enroll(self, user_id: str) -> None:
        self.enroll_user_id = user_id
        self.active_user_id = user_id
        self.profiles.set_last_user(user_id)
        self.enroller.reset()
        self.enroll_snap = EnrollSnapshot()
        self.enroll_done_at = 0.0
        self.enroll_saved = False
        self.tracker.set_bypass_lock(True)
        self.state = "enroll"
        self.audio.play("ui", 0.7)

    def _start_game(self) -> None:
        self.tracker.set_bypass_lock(False)
        self._apply_identity()
        u = self._active_user()
        user_best = int(u.get("best_score", 0)) if u else self.profiles.global_best()
        self.best = self.profiles.global_best()
        self.game = SliceGame(SCREEN_W, SCREEN_H, self.audio, user_best)
        self.run_summary = None
        self.live_standings = self.profiles.live_standings(self.active_user_id, 0)
        my_row = next((r for r in self.live_standings if r.get("is_active")), None)
        self.live_rank_prev = int(my_row["rank"]) if my_row else 0
        self.state = "play"
        self.start_progress = 0.0
        self.audio.play("ui", 0.7)

    # ----------------------------------------------------------------- input
    def _events(self) -> bool:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return False
            if e.type == pygame.KEYDOWN:
                # Global shortcuts (avoid intercepting typing inside name input)
                if not (self.state == "profile" and self.creating_new):
                    if e.key == pygame.K_F11:
                        self.settings["fullscreen"] = not self.settings["fullscreen"]
                        save_settings(self.settings)
                        self.screen = make_screen(self.settings)
                        continue
                    if e.key == pygame.K_p:
                        self.settings["preview"] = not self.settings["preview"]
                        save_settings(self.settings)
                        continue
                    if e.key == pygame.K_m:
                        self.muted = not self.muted
                        self.audio.set_volume(0.0 if self.muted else self.settings["volume"])
                        continue
                    if e.key in (pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT,
                                 pygame.K_RIGHT, pygame.K_SPACE,
                                 pygame.K_LSHIFT, pygame.K_RSHIFT,
                                 pygame.K_w, pygame.K_a, pygame.K_s, pygame.K_d):
                        self.virtual_active_until = self.time + 4.0
                self._key(e)
        return True

    def _key(self, event) -> None:
        key = event.key
        if self.state == "title":
            if key in (pygame.K_UP, pygame.K_w):
                self.menu_index = (self.menu_index - 1) % 3
                self.audio.play("ui")
            elif key in (pygame.K_DOWN, pygame.K_s):
                self.menu_index = (self.menu_index + 1) % 3
                self.audio.play("ui")
            elif key == pygame.K_u:
                self._open_profile_select()
            elif key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                if self.menu_index == 0:
                    # Always ask/confirm user before starting a game!
                    self._open_profile_select(auto_new_if_empty=True)
                elif self.menu_index == 1:
                    self._open_profile_select(auto_new_if_empty=False)
                else:
                    pygame.event.post(pygame.event.Event(pygame.QUIT))
            elif key == pygame.K_ESCAPE:
                pygame.event.post(pygame.event.Event(pygame.QUIT))

        elif self.state == "profile":
            self._key_profile(event)

        elif self.state == "enroll":
            if key == pygame.K_ESCAPE:
                self.tracker.set_bypass_lock(False)
                self._open_profile_select()
            elif key == pygame.K_s:
                # Skip biometric scan (keyboard-only fallback)
                self.tracker.set_bypass_lock(False)
                self._start_game()
            elif key == pygame.K_r:
                self.enroller.reset()
                self.enroll_snap = EnrollSnapshot()
                self.enroll_saved = False
                self.audio.play("ui")

        elif self.state == "play":
            if key == pygame.K_ESCAPE:
                self.state = "pause"
                self.pause_index = 0
                self.audio.play("ui")

        elif self.state == "pause":
            if key in (pygame.K_UP, pygame.K_w, pygame.K_LEFT, pygame.K_a):
                self.pause_index = (self.pause_index - 1) % 4
                self.audio.play("ui")
            elif key in (pygame.K_DOWN, pygame.K_s, pygame.K_RIGHT, pygame.K_d):
                self.pause_index = (self.pause_index + 1) % 4
                self.audio.play("ui")
            elif key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                if self.pause_index == 0:
                    self.state = "play"
                elif self.pause_index == 1:
                    self._start_game()
                elif self.pause_index == 2:
                    self._open_profile_select()
                else:
                    self._to_title()
            elif key == pygame.K_ESCAPE:
                self.state = "play"

        elif self.state == "over":
            if key in (pygame.K_LEFT, pygame.K_a, pygame.K_UP, pygame.K_w):
                self.over_index = (self.over_index - 1) % 3
                self.audio.play("ui")
            elif key in (pygame.K_RIGHT, pygame.K_d, pygame.K_DOWN, pygame.K_s):
                self.over_index = (self.over_index + 1) % 3
                self.audio.play("ui")
            elif key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                if self.over_index == 0:
                    self._start_game()
                elif self.over_index == 1:
                    self._open_profile_select()
                else:
                    self._to_title()
            elif key == pygame.K_r:
                self._start_game()
            elif key == pygame.K_u:
                self._open_profile_select()
            elif key == pygame.K_ESCAPE:
                self._to_title()

    def _key_profile(self, event) -> None:
        key = event.key
        lb = self.profiles.leaderboard()
        total_rows = len(lb) + 1

        if self.creating_new:
            if key == pygame.K_ESCAPE:
                self.creating_new = False
                self.input_error = ""
                self.audio.play("ui")
                return
            if key == pygame.K_BACKSPACE:
                self.name_input = self.name_input[:-1]
                self.input_error = ""
                return
            if key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                try:
                    profile = self.profiles.create_user(self.name_input)
                except ValueError as exc:
                    self.input_error = str(exc).upper()
                    self.audio.play("net", 0.4)
                    return
                self.creating_new = False
                self.name_input = ""
                self.input_error = ""
                # Always capture face, hand & gesture for every new user!
                self._begin_enroll(profile["id"])
                return
            ch = event.unicode
            if ch and len(ch) == 1 and 32 <= ord(ch) < 127:
                if len(self.name_input) < MAX_NAME_LEN:
                    self.name_input += ch
                    self.input_error = ""
            return

        if self.confirm_delete:
            if key in (pygame.K_y, pygame.K_DELETE):
                if self.profile_index < len(lb):
                    uid = lb[self.profile_index]["id"]
                    self.profiles.delete_user(uid)
                    if self.active_user_id == uid:
                        self.active_user_id = self.profiles.last_user_id
                        self._apply_identity()
                    self.best = self.profiles.global_best()
                    new_lb = self.profiles.leaderboard()
                    self.profile_index = min(self.profile_index, len(new_lb))
                self.confirm_delete = False
                self.audio.play("ui")
            elif key in (pygame.K_ESCAPE, pygame.K_n):
                self.confirm_delete = False
                self.audio.play("ui")
            return

        if key in (pygame.K_UP, pygame.K_w):
            self.profile_index = (self.profile_index - 1) % total_rows
            self.audio.play("ui")
        elif key in (pygame.K_DOWN, pygame.K_s):
            self.profile_index = (self.profile_index + 1) % total_rows
            self.audio.play("ui")
        elif key == pygame.K_n:
            self.creating_new = True
            self.name_input = ""
            self.input_error = ""
            self.audio.play("ui")
        elif key == pygame.K_r and self.profile_index < len(lb):
            self._begin_enroll(lb[self.profile_index]["id"])
        elif key in (pygame.K_DELETE, pygame.K_BACKSPACE) and self.profile_index < len(lb):
            self.confirm_delete = True
            self.audio.play("ui")
        elif key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
            if self.profile_index >= len(lb):
                self.creating_new = True
                self.name_input = ""
                self.input_error = ""
                self.audio.play("ui")
            else:
                chosen = lb[self.profile_index]
                self.active_user_id = chosen["id"]
                self.profiles.set_last_user(chosen["id"])
                self._apply_identity()
                self._start_game()
        elif key == pygame.K_ESCAPE:
            self._to_title()

    # ------------------------------------------------------------------ sense
    def _sense(self, dt: float) -> None:
        pkt = self.tracker.latest()
        self.last_pkt = pkt
        if pkt.seq != self.last_seq:
            now = time.perf_counter()
            self.hand = self.gestures.update(pkt, now)
            self.last_seq = pkt.seq
        else:
            self.hand = self.gestures.last_state()
        if self.hand is not None and self.hand.present:
            pred = self.gestures.predicted_palm(
                time.perf_counter(), float(self.settings["latency_ms"]) / 1000.0)
            src = pred if pred is not None else self.hand.palm
            self.hand.screen = self.calib.map(src)
            self.virtual_active_until = self.time + 2.5
        self.virtual.update(pygame.key.get_pressed(), dt)

        if self.state == "title":
            actual = self.hand is not None and self.hand.present
            ready = self.time - self.title_enter > 0.65
            if actual and ready and self.hand.pose == "open":
                self.start_progress = min(1.0, self.start_progress + dt / 1.15)
                if self.start_progress >= 1.0:
                    self._open_profile_select(auto_new_if_empty=True)
            else:
                self.start_progress = max(0.0, self.start_progress - dt * 2.2)

        elif self.state == "enroll":
            frame, fseq = None, -1
            if self.camera is not None:
                frame, _, fseq = self.camera.latest()
            snap = self.enroller.update(frame, fseq, pkt)
            self.enroll_snap = snap
            if snap.done and not self.enroll_saved:
                self.enroll_saved = True
                self.enroll_done_at = self.time
                if self.enroll_user_id:
                    old_thumb = self.profiles.face_thumb_path(self.enroll_user_id)
                    if old_thumb:
                        self.renderer.invalidate_avatar(str(old_thumb))
                    self.profiles.set_biometrics(
                        self.enroll_user_id,
                        snap.face_template,
                        snap.hand_template,
                        snap.face_thumb_bytes,
                    )
                    new_thumb = self.profiles.face_thumb_path(self.enroll_user_id)
                    if new_thumb:
                        self.renderer.invalidate_avatar(str(new_thumb))
                self.audio.play("point_win", 0.8)
            elif snap.done and self.enroll_saved and (self.time - self.enroll_done_at) >= 1.05:
                self._start_game()

    def control(self):
        if self.hand is not None and self.hand.present:
            return self.hand
        # When an intruder's hand is actively blocked, don't move unless keys pressed
        if self.last_pkt is not None and self.last_pkt.lock_enabled and self.last_pkt.ignored_hands > 0:
            if self.virtual.speed > 1.0:
                return self.virtual
            return None
        if self.time < self.virtual_active_until:
            return self.virtual
        return None

    def _tick(self, dt: float) -> None:
        if self.state != "play" or self.game is None:
            return
        self.game.update(dt, self.control(), time.perf_counter())

        # Refresh live rankings comparison in real time
        self.live_standings = self.profiles.live_standings(
            self.active_user_id, int(self.game.score))
        my_row = next((r for r in self.live_standings if r.get("is_active")), None)
        if my_row:
            new_rank = int(my_row["rank"])
            if self.live_rank_prev > 0 and new_rank < self.live_rank_prev and self.game.score > 0:
                passed = next(
                    (r for r in self.live_standings if r["rank"] == new_rank + 1),
                    None,
                )
                msg = (f"PASSED {passed['name'][:10].upper()} -> #{new_rank}!"
                       if passed else f"RANK #{new_rank}!")
                self.game._add_popup(SCREEN_W * 0.5, 190, msg, theme.GOLD, 1.25)
                self.audio.play("point_win", 0.5)
            self.live_rank_prev = new_rank

        if self.game.phase == "over":
            self.state = "over"
            self.over_index = 0
            self.over_enter = self.time
            self.run_summary = self.profiles.record_run(
                self.active_user_id, self.game.result())
            self.best = self.profiles.global_best()
            self.game.flash = 0.0

    def _status(self) -> str:
        if not self.tracker.ready:
            return "INITIALISING HAND TRACKER..."
        if self.camera.status != "ok":
            return f"CAMERA: {self.camera.status.upper()} - USE ARROWS / WASD"
        if self.last_pkt is not None and self.last_pkt.lock_enabled:
            if self.last_pkt.ignored_hands > 0 and not self.last_pkt.owner_locked:
                return "OTHER HAND IGNORED - WAITING FOR REGISTERED PLAYER"
            if self.last_pkt.owner_locked:
                u = self._active_user()
                nm = u["name"].upper() if u else "OWNER"
                return f"LOCKED TO {nm} - SWIPE OR PRESS ENTER"
        if self.hand is None or not self.hand.present:
            return "SHOW YOUR PALM - OR PRESS ENTER TO SELECT PLAYER"
        return "TRACKING - HOLD PALM OR PRESS ENTER TO START"

    # ------------------------------------------------------------------- draw
    def _draw(self) -> None:
        if self.screen is None:
            return
        if self.state == "title":
            self.renderer.draw_title(
                self.screen, self.menu_index, self.best, self.hand,
                self.tracker, self.settings, self.time,
                self.start_progress, self._status(),
                leaderboard=self.profiles.leaderboard(),
                active_user=self._active_user())
            return
        if self.state == "profile":
            self.renderer.draw_profile_select(
                self.screen, self.profiles.leaderboard(),
                self.profile_index, self.creating_new,
                self.name_input, self.input_error,
                self.confirm_delete, self.tracker,
                self.hand, self.settings, self.time)
            return
        if self.state == "enroll":
            u = self.profiles.get(self.enroll_user_id)
            uname = u["name"] if u else "PLAYER"
            self.renderer.draw_enroll(
                self.screen, uname, self.enroll_snap,
                self.tracker, self.settings, self.time)
            return
        if self.game is None:
            return
        self.renderer.draw_game(
            self.screen, self.game, self.hand,
            self.tracker, self.settings, self.time,
            show_countdown=self.state == "play",
            active_user=self._active_user(),
            live_standings=self.live_standings,
            packet=self.last_pkt)
        if self.state == "pause":
            self.renderer.draw_pause(
                self.screen, self.game, self.pause_index, self.time,
                active_user=self._active_user(),
                live_standings=self.live_standings)
        elif self.state == "over":
            self.renderer.draw_over(
                self.screen, self.game, self.over_index, self.time,
                active_user=self._active_user(),
                run_summary=self.run_summary)


def main() -> None:
    _dpi()
    pygame.mixer.pre_init(44100, -16, 2, 512)
    pygame.init()
    pygame.display.set_caption("NEON SLICE")
    try:
        icon = pygame.Surface((32, 32), pygame.SRCALPHA)
        pygame.draw.polygon(icon, theme.CYAN,
                            [(16, 2), (29, 16), (16, 30), (3, 16)], 2)
        pygame.draw.circle(icon, theme.MAGENTA, (16, 16), 4)
        pygame.display.set_icon(icon)
    except Exception:
        pass
    settings = load_settings()
    app = App(settings)
    app.screen = make_screen(settings)
    try:
        app.run()
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
