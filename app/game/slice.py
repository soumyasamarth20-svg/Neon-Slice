"""NEON SLICE game simulation: shards, cuts, combos, focus, particles.

Pure logic and cheap data objects.  The renderer owns all drawing; this module
only needs the screen size and an optional audio object.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np

from app.ui import theme

GRAVITY = 1420.0
SLOW_SCALE = 0.34
RUN_SECONDS = 60.0
MAX_TIME = 75.0


# ------------------------------------------------------------------ geometry
def _seg_hits_circle(p, q, centre, radius: float) -> bool:
    """Distance from a moving hand segment to a shard centre."""
    px, py = float(p[0]), float(p[1])
    qx, qy = float(q[0]), float(q[1])
    dx, dy = qx - px, qy - py
    cx, cy = float(centre[0]), float(centre[1])
    length2 = dx * dx + dy * dy
    if length2 < 4.0:            # stationary hand should not pop shards
        return False
    t = ((cx - px) * dx + (cy - py) * dy) / length2
    t = max(0.0, min(1.0, t))
    nx, ny = px + dx * t, py + dy * t
    return (nx - cx) ** 2 + (ny - cy) ** 2 <= radius * radius


def _clip_poly(poly, nx, ny, sign):
    """Keep the half plane sign*(n . p) >= 0; returns a new vertex list."""
    out = []
    if not poly:
        return out
    prev = poly[-1]
    prev_d = sign * (nx * prev[0] + ny * prev[1])
    for cur in poly:
        cur_d = sign * (nx * cur[0] + ny * cur[1])
        if cur_d >= 0.0:
            if prev_d < 0.0:
                t = prev_d / (prev_d - cur_d)
                out.append((prev[0] + (cur[0] - prev[0]) * t,
                            prev[1] + (cur[1] - prev[1]) * t))
            out.append(cur)
        elif prev_d >= 0.0:
            t = prev_d / (prev_d - cur_d)
            out.append((prev[0] + (cur[0] - prev[0]) * t,
                        prev[1] + (cur[1] - prev[1]) * t))
        prev, prev_d = cur, cur_d
    return out


def split_polygon(poly, cut_dir):
    """Cut a polygon through the origin into two halves."""
    dx, dy = float(cut_dir[0]), float(cut_dir[1])
    n = math.hypot(dx, dy)
    if n < 1e-6:
        dx, dy, n = 1.0, 0.0, 1.0
    nx, ny = -dy / n, dx / n
    a = _clip_poly(poly, nx, ny, 1.0)
    b = _clip_poly(poly, nx, ny, -1.0)
    return a, b


def polygon_area(poly) -> float:
    area = 0.0
    for i in range(len(poly)):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % len(poly)]
        area += x0 * y1 - x1 * y0
    return abs(area) * 0.5


def rotate_points(pts, angle: float):
    c, s = math.cos(angle), math.sin(angle)
    return [(x * c - y * s, x * s + y * c) for x, y in pts]


# -------------------------------------------------------------------- objects
@dataclass
class TrailPoint:
    x: float
    y: float
    t: float


@dataclass
class Shard:
    kind: str                   # shard | gold | bomb
    x: float
    y: float
    vx: float
    vy: float
    rot: float
    spin: float
    verts: list[tuple[float, float]]
    radius: float
    colour: tuple[int, int, int]
    phase: float
    age: float = 0.0


@dataclass
class Half:
    x: float
    y: float
    vx: float
    vy: float
    rot: float
    spin: float
    verts: list[tuple[float, float]]
    colour: tuple[int, int, int]
    life: float = 0.9
    max_life: float = 0.9


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    colour: tuple[int, int, int]
    size: float
    gravity: float = 650.0
    streak: bool = False


@dataclass
class Popup:
    x: float
    y: float
    text: str
    colour: tuple[int, int, int]
    life: float = 1.0
    max_life: float = 1.0
    scale: float = 1.0


@dataclass
class Wave:
    x: float
    y: float
    colour: tuple[int, int, int]
    radius: float = 12.0
    life: float = 0.45
    max_life: float = 0.45


# ---------------------------------------------------------------------- game
class SliceGame:
    def __init__(self, w: int, h: int, audio=None, best: int = 0,
                 countdown: bool = True):
        self.w, self.h = w, h
        self.audio = audio
        self.best_before = int(best)
        self.best = int(best)
        self.countdown_enabled = countdown
        self.rng = random.Random()
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self) -> None:
        self.phase = "countdown" if self.countdown_enabled else "playing"
        self.countdown = 3.6 if self.countdown_enabled else 0.0
        self._count_number = None
        self.now = 0.0
        self.elapsed = 0.0
        self.time_left = RUN_SECONDS
        self.score = 0
        self.display_score = 0.0
        self.best = self.best_before
        self.new_best = False
        self.combo = 0
        self.combo_timer = 0.0
        self.max_combo = 0
        self.sliced = 0
        self.gold_taken = 0
        self.bombs_hit = 0
        self.shards: list[Shard] = []
        self.halves: list[Half] = []
        self.particles: list[Particle] = []
        self.popups: list[Popup] = []
        self.waves: list[Wave] = []
        self.trail: list[TrailPoint] = []
        self.pointer = np.array([self.w * 0.5, self.h * 0.60])
        self.pointer_present = False
        self.prev_pointer = None
        self.pointer_from = None
        self.spawn_timer = 0.65
        self.focus_energy = 100.0
        self.focus_active = False
        self.focus_lock = 0.0
        self.shake = 0.0
        self.flash = 0.0
        self.flash_colour = (255, 255, 255)
        self.hit_stop = 0.0
        self.hint_timer = 3.8
        self.sfx_timer = 0.0
        self.start_fired = False

    # --------------------------------------------------------------- helpers
    @property
    def multiplier(self) -> int:
        if self.combo <= 0:
            return 1
        return min(8, 1 + (self.combo - 1) // 3)

    @property
    def progress(self) -> float:
        return max(0.0, min(1.0, self.elapsed / RUN_SECONDS))

    def _sfx(self, name: str, gain: float = 1.0) -> None:
        if self.audio is not None:
            try:
                self.audio.play(name, gain)
            except Exception:
                pass

    def _add_popup(self, x, y, text, colour, scale=1.0):
        self.popups.append(Popup(x, y, text, colour, 1.05, 1.05, scale))
        if len(self.popups) > 26:
            self.popups = self.popups[-26:]

    def _spark_burst(self, x, y, colour, count=12, speed=300.0, size=3.0):
        for _ in range(count):
            a = self.rng.uniform(0.0, math.tau)
            s = self.rng.uniform(speed * 0.25, speed)
            life = self.rng.uniform(0.28, 0.72)
            self.particles.append(Particle(
                x, y, math.cos(a) * s, math.sin(a) * s,
                life, life, colour, self.rng.uniform(1.4, size),
                self.rng.uniform(300.0, 800.0),
                streak=self.rng.random() < 0.45))
        if len(self.particles) > 420:
            self.particles = self.particles[-420:]

    # ---------------------------------------------------------------- spawning
    def spawn_wave(self) -> None:
        p = self.progress
        roll = self.rng.random()
        if roll < 0.10 + 0.26 * p:
            count = 3
        elif roll < 0.43 + 0.18 * p:
            count = 2
        else:
            count = 1
        group_x = self.rng.uniform(0.18, 0.82) * self.w
        spacing = self.rng.uniform(120.0, 260.0)
        used_bomb = False
        used_gold = False
        for i in range(count):
            x = group_x + (i - (count - 1) / 2.0) * spacing
            x = max(self.w * 0.08, min(self.w * 0.92, x + self.rng.uniform(-35, 35)))
            kind = "shard"
            if self.elapsed > 3.5 and not used_bomb and self.rng.random() < (0.10 + 0.12 * p):
                kind = "bomb"
                used_bomb = True
            elif not used_gold and self.rng.random() < (0.07 + 0.02 * p):
                kind = "gold"
                used_gold = True
            self._spawn_one(kind, x)
        if count > 1:
            self._sfx("ai_hit", 0.35)

    def _spawn_one(self, kind: str, x: float) -> None:
        y = self.h + self.rng.uniform(70.0, 145.0)
        apex = self.rng.uniform(70.0, 300.0)
        vy = -math.sqrt(2.0 * GRAVITY * max(80.0, y - apex))
        vx = self.rng.uniform(-245.0, 245.0)
        vx += (self.w * 0.5 - x) * 0.10
        if kind == "gold":
            radius = self.rng.uniform(31.0, 37.0)
            verts = [(0, -radius), (radius * 0.72, 0), (0, radius * 0.88),
                     (-radius * 0.72, 0)]
            colour = theme.GOLD
            spin = self.rng.uniform(-2.0, 2.0)
        elif kind == "bomb":
            radius = self.rng.uniform(43.0, 52.0)
            verts = []
            n = 10
            for i in range(n):
                a = math.tau * i / n
                rr = radius * (1.10 if i % 2 == 0 else 0.62)
                verts.append((math.cos(a) * rr, math.sin(a) * rr))
            colour = theme.RED
            spin = self.rng.uniform(-1.5, 1.5)
        else:
            radius = self.rng.uniform(44.0, 60.0)
            colour = self.rng.choice((theme.CYAN, theme.MAGENTA, theme.LIME))
            n = self.rng.choice((3, 4, 4, 5))
            angles = sorted(self.rng.uniform(0.0, math.tau) for _ in range(n))
            verts = []
            for j, a in enumerate(angles):
                # Keep shards angular and glassy rather than round.
                rr = radius * self.rng.uniform(0.62, 1.0)
                if j == 0:
                    rr = radius * self.rng.uniform(0.9, 1.05)
                verts.append((math.cos(a) * rr, math.sin(a) * rr))
            # Re-centre the irregular polygon around its centroid.
            cx = sum(v[0] for v in verts) / len(verts)
            cy = sum(v[1] for v in verts) / len(verts)
            verts = [(vx0 - cx, vy0 - cy) for vx0, vy0 in verts]
            spin = self.rng.uniform(-3.6, 3.6)

        self.shards.append(Shard(
            kind=kind, x=x, y=y, vx=vx, vy=vy,
            rot=self.rng.uniform(0.0, math.tau), spin=spin,
            verts=verts, radius=radius, colour=colour,
            phase=self.rng.uniform(0.0, math.tau)))

    # ------------------------------------------------------------------ input
    def _update_pointer(self, hand, now: float) -> None:
        present = bool(hand is not None and getattr(hand, "present", False))
        self.pointer_present = present
        self.pointer_from = self.prev_pointer
        if not present:
            self.prev_pointer = None
            return
        screen = np.asarray(hand.screen, dtype=np.float64)
        if screen.shape[0] < 2 or not np.all(np.isfinite(screen)):
            self.prev_pointer = None
            return
        p = np.array([screen[0] * self.w, screen[1] * self.h])
        self.pointer = p
        self.trail.append(TrailPoint(float(p[0]), float(p[1]), now))
        cutoff = now - 0.22
        while self.trail and self.trail[0].t < cutoff:
            self.trail.pop(0)
        if len(self.trail) > 36:
            self.trail = self.trail[-36:]
        self.prev_pointer = p

    # ----------------------------------------------------------------- update
    def update(self, dt: float, hand, now: float) -> None:
        dt = max(0.0, min(0.05, float(dt)))
        self.now = now
        self._update_pointer(hand, now)
        self.shake = max(0.0, self.shake - dt * 2.7)
        self.flash = max(0.0, self.flash - dt * 2.5)
        self.hit_stop = max(0.0, self.hit_stop - dt)
        self.display_score += (self.score - self.display_score) * min(1.0, dt * 12.0)

        if self.phase == "over":
            return

        if self.phase == "countdown":
            self.countdown -= dt
            number = self._countdown_number()
            if number is not None and number != self._count_number:
                self._count_number = number
                self._sfx("tick", 0.8)
            if self.countdown <= 0.0:
                self.phase = "playing"
                self.spawn_timer = 0.25
                self.hint_timer = 4.0
                self._sfx("start", 0.8)
            return

        # ---- focus mode: slow the world, not the clock
        wants_focus = (hand is not None and getattr(hand, "present", False)
                       and getattr(hand, "pose", "") == "pinch"
                       and self.focus_energy > 1.0)
        if wants_focus and self.focus_lock <= 0.0:
            self.focus_active = True
        else:
            self.focus_active = False
        if self.focus_active:
            self.focus_energy = max(0.0, self.focus_energy - dt * 27.0)
            if self.focus_energy <= 0.0:
                self.focus_active = False
                self.focus_lock = 0.55
        else:
            if hand is None or getattr(hand, "pose", "") != "pinch":
                self.focus_energy = min(100.0, self.focus_energy + dt * 8.5)
        self.focus_lock = max(0.0, self.focus_lock - dt)

        self.elapsed += dt
        self.time_left -= dt
        self.hint_timer = max(0.0, self.hint_timer - dt)
        if self.combo_timer > 0.0:
            self.combo_timer -= dt
            if self.combo_timer <= 0.0:
                self.combo = 0

        sdt = dt * (SLOW_SCALE if self.focus_active else 1.0)
        self.spawn_timer -= sdt
        if self.spawn_timer <= 0.0:
            self.spawn_wave()
            interval = 1.25 - 0.57 * self.progress
            self.spawn_timer = interval + self.rng.uniform(0.0, 0.38)

        # ---- hand slicing (use the actual frame movement, not slowed motion)
        if self.pointer_from is not None and self.pointer is not None:
            px, py = float(self.pointer_from[0]), float(self.pointer_from[1])
            if math.hypot(self.pointer[0] - px, self.pointer[1] - py) < 480.0:
                self._slice_segment(self.pointer_from, self.pointer)

        offscreen = []
        for shard in self.shards:
            shard.age += sdt
            shard.vy += GRAVITY * sdt
            shard.x += shard.vx * sdt
            shard.y += shard.vy * sdt
            shard.rot += shard.spin * sdt
            if shard.y > self.h + 180 or shard.x < -220 or shard.x > self.w + 220:
                offscreen.append(shard)
        if offscreen:
            off_ids = {id(s) for s in offscreen}
            self.shards = [s for s in self.shards if id(s) not in off_ids]

        for half in self.halves:
            half.life -= sdt
            half.vy += GRAVITY * 0.72 * sdt
            half.x += half.vx * sdt
            half.y += half.vy * sdt
            half.rot += half.spin * sdt
        self.halves = [h for h in self.halves if h.life > 0.0]

        for part in self.particles:
            part.life -= sdt
            part.vy += part.gravity * sdt
            part.x += part.vx * sdt
            part.y += part.vy * sdt
        self.particles = [p for p in self.particles if p.life > 0.0]

        for popup in self.popups:
            popup.life -= dt
            popup.y -= 44.0 * dt
        self.popups = [p for p in self.popups if p.life > 0.0]

        for wave in self.waves:
            wave.life -= dt
            wave.radius += dt * 520.0
        self.waves = [w for w in self.waves if w.life > 0.0]

        if self.time_left <= 0.0:
            self._finish()
        elif self.score > self.best:
            self.best = self.score
            if not self.new_best:
                self.new_best = True

    def _countdown_number(self) -> int | None:
        if self.countdown <= 0.6:
            return 0
        return max(1, min(3, int(math.ceil(self.countdown - 0.6))))

    def countdown_label(self) -> str:
        number = self._countdown_number()
        if number is None or number > 0:
            return str(number if number is not None else 3)
        return "SLICE!"

    def countdown_progress(self) -> float:
        return max(0.0, min(1.0, 1.0 - max(0.0, self.countdown - 0.6) / 3.0))

    # ---------------------------------------------------------------- cutting
    def _slice_segment(self, p, q) -> None:
        dx, dy = q[0] - p[0], q[1] - p[1]
        if dx * dx + dy * dy < 12.0:
            return
        hits: list[Shard] = []
        bombs: list[Shard] = []
        for shard in list(self.shards):
            if _seg_hits_circle(p, q, (shard.x, shard.y), shard.radius * 0.92 + 4.0):
                if shard.kind == "bomb":
                    bombs.append(shard)
                else:
                    hits.append(shard)

        # Remove everything that was touched before mutating the lists.
        touched = {id(s) for s in hits} | {id(s) for s in bombs}
        if not touched:
            return
        self.shards = [s for s in self.shards if id(s) not in touched]

        if hits:
            for shard in hits:
                self._cut_shard(shard, (dx, dy))
            if len(hits) > 1:
                gain = (len(hits) - 1) * 55 * self.multiplier
                self.score += gain
                self._add_popup(
                    sum(s.x for s in hits) / len(hits),
                    min(s.y for s in hits) - 50,
                    f"MULTI x{len(hits)}  +{gain}",
                    theme.LIME, 1.15)
                self.waves.append(Wave(
                    sum(s.x for s in hits) / len(hits),
                    sum(s.y for s in hits) / len(hits), theme.LIME, 22, 0.55, 0.55))
                self._sfx("smash", 0.55)
                self.hit_stop = max(self.hit_stop, 0.035)
            else:
                self._sfx("serve", 0.48)
        for shard in bombs:
            self._hit_bomb(shard)

    def _cut_shard(self, shard: Shard, cut_dir) -> None:
        self.sliced += 1
        self.combo = self.combo + 1 if self.combo_timer > 0.0 else 1
        self.combo_timer = 1.35
        self.max_combo = max(self.max_combo, self.combo)
        mult = self.multiplier
        base = 250 if shard.kind == "gold" else 100
        gain = base * mult
        self.score += gain
        if shard.kind == "gold":
            self.gold_taken += 1
            self.time_left = min(MAX_TIME, self.time_left + 2.0)
            self.focus_energy = min(100.0, self.focus_energy + 18.0)
            self._add_popup(shard.x, shard.y - 6, "CHRONO +2s", theme.GOLD, 1.15)
            self._add_popup(shard.x, shard.y - 54, f"+{gain}", theme.WHITE, 1.0)
            self._spark_burst(shard.x, shard.y, theme.GOLD, 24, 430.0, 4.2)
            self.waves.append(Wave(shard.x, shard.y, theme.GOLD, 18, 0.55, 0.55))
            self._sfx("point_win", 0.42)
        else:
            self._add_popup(shard.x, shard.y - 10, f"+{gain}", shard.colour, 1.0)
            self._spark_burst(shard.x, shard.y, shard.colour, 15, 340.0, 3.4)
            self.waves.append(Wave(shard.x, shard.y, shard.colour, 13, 0.38, 0.38))
        self.shake = max(self.shake, 0.12 if shard.kind == "shard" else 0.22)

        # Split the real polygon so both pieces fly apart.
        c, s = math.cos(-shard.rot), math.sin(-shard.rot)
        lx = cut_dir[0] * c - cut_dir[1] * s
        ly = cut_dir[0] * s + cut_dir[1] * c
        a, b = split_polygon(shard.verts, (lx, ly))
        n = math.hypot(cut_dir[0], cut_dir[1]) or 1.0
        nx, ny = -cut_dir[1] / n, cut_dir[0] / n
        for poly, sign in ((a, 1.0), (b, -1.0)):
            if len(poly) >= 3 and polygon_area(poly) > 12.0:
                self.halves.append(Half(
                    shard.x, shard.y,
                    shard.vx * 0.22 + nx * 120.0 * sign,
                    shard.vy * 0.18 + ny * 120.0 * sign - 40.0,
                    shard.rot, shard.spin + sign * 1.4,
                    poly, shard.colour, 0.92, 0.92))
        if self.halves and len(self.halves) > 110:
            self.halves = self.halves[-110:]

    def _hit_bomb(self, shard: Shard) -> None:
        self.bombs_hit += 1
        self.combo = 0
        self.combo_timer = 0.0
        self.time_left = max(0.0, self.time_left - 5.0)
        self.focus_energy = max(0.0, self.focus_energy - 28.0)
        self.shake = 1.0
        self.flash = 1.0
        self.flash_colour = (255, 46, 61)
        self.hit_stop = 0.10
        self._add_popup(shard.x, shard.y - 16, "-5 SEC", theme.RED, 1.35)
        self._spark_burst(shard.x, shard.y, theme.RED, 34, 520.0, 5.0)
        self.waves.append(Wave(shard.x, shard.y, theme.RED, 24, 0.75, 0.75))
        self._sfx("smash", 1.0)
        self._sfx("net", 0.5)
        if self.time_left <= 0.0:
            self._finish()

    def _finish(self) -> None:
        if self.phase == "over":
            return
        self.phase = "over"
        self.time_left = 0.0
        self.focus_active = False
        self.display_score = self.score
        self.best = max(self.best, self.score)
        self.new_best = self.score > self.best_before
        self._sfx("point_win" if self.new_best else "whistle", 0.8)

    # ---------------------------------------------------------------- results
    def result(self) -> dict:
        return {
            "score": int(self.score),
            "best": int(self.best),
            "new_best": bool(self.new_best),
            "sliced": int(self.sliced),
            "max_combo": int(self.max_combo),
            "gold": int(self.gold_taken),
            "bombs": int(self.bombs_hit),
            "accuracy": (self.sliced / max(1, self.sliced + self.bombs_hit) * 100.0),
        }

    def trail_alpha_points(self):
        """Return (x, y, alpha) for the fading swipe ribbon."""
        if not self.trail:
            return []
        now = self.now
        out = []
        for p in self.trail:
            age = now - p.t
            if age > 0.24:
                continue
            a = max(0.0, 1.0 - age / 0.24)
            out.append((p.x, p.y, a))
        return out
