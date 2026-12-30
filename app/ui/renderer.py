"""NEON SLICE renderer: neon void, shards, swipe ribbon, HUD and screens."""
from __future__ import annotations

import math
import random

import cv2
import numpy as np
import pygame

from app.ui import theme
from app.ui.effects import Glow, scanlines, vertical_gradient, vignette

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


def _ipt(p):
    return int(p[0]), int(p[1])


def _dim(colour, f):
    f = max(0.0, min(1.0, f))
    return int(colour[0] * f), int(colour[1] * f), int(colour[2] * f)


def thick_line(surface, colour, p0, p1, width=2):
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 0.5:
        return
    nx = -dy / length * width * 0.5
    ny = dx / length * width * 0.5
    pygame.draw.polygon(surface, colour, [
        (p0[0] + nx, p0[1] + ny), (p1[0] + nx, p1[1] + ny),
        (p1[0] - nx, p1[1] - ny), (p0[0] - nx, p0[1] - ny),
    ])
    pygame.draw.aaline(surface, colour, p0, p1)


class CamView:
    """Flip + resize the latest webcam frame, keyed by camera sequence."""

    def __init__(self):
        self.surf = None
        self.seq = -1
        self.size = (0, 0)

    def get(self, tracker, size):
        cam = getattr(tracker, "camera", None) if tracker is not None else None
        if cam is None:
            return None
        frame, ts, seq = cam.latest()
        if frame is None:
            return None
        if seq != self.seq or size != self.size:
            small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            small = cv2.flip(small, 1)
            small = cv2.convertScaleAbs(small, alpha=0.92)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            self.surf = pygame.image.frombuffer(rgb.tobytes(), size, "RGB").copy()
            self.seq, self.size = seq, size
        return self.surf


def draw_skeleton(surface, pts, rect, colour=theme.CYAN, alpha_scale=1.0):
    if pts is None:
        return
    overlay = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
    la = max(0, min(255, int(165 * alpha_scale)))
    da = max(0, min(255, int(235 * alpha_scale)))
    for a, b in HAND_CONNECTIONS:
        pa = (int((1 - pts[a][0]) * rect.w), int(pts[a][1] * rect.h))
        pb = (int((1 - pts[b][0]) * rect.w), int(pts[b][1] * rect.h))
        pygame.draw.line(overlay, (*colour, la), pa, pb, 2)
    for i, p in enumerate(pts):
        c = (255, 245, 225, da) if i in (4, 8, 12, 16, 20) else (*colour, da)
        pygame.draw.circle(overlay, c,
                           (int((1 - p[0]) * rect.w), int(p[1] * rect.h)), 3)
    surface.blit(overlay, rect.topleft)


def _rank_colour(rank: int):
    if rank == 1:
        return theme.GOLD
    if rank == 2:
        return theme.CYAN
    if rank == 3:
        return theme.MAGENTA
    return theme.GREY


class Renderer:
    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.ui_time = 0.0
        self.quality = "high"
        self.bg = self._build_bg()
        self.vign = vignette(w, h, 205)
        self.scan = scanlines(w, h, 4, 10)
        self.post = self.vign.copy()
        self.post.blit(self.scan, (0, 0))
        self.glow = Glow(w, h, 4)
        self.cam_view = CamView()
        self.trail_surf = pygame.Surface((w, h), pygame.SRCALPHA)
        self.focus_overlay = self._build_focus_overlay()
        self.dim_light = pygame.Surface((w, h), pygame.SRCALPHA)
        self.dim_light.fill((3, 1, 9, 130))
        self.dim_pause = pygame.Surface((w, h), pygame.SRCALPHA)
        self.dim_pause.fill((3, 1, 9, 175))
        self.dim_over = pygame.Surface((w, h), pygame.SRCALPHA)
        self.dim_over.fill((3, 1, 9, 210))
        self.flash = pygame.Surface((w, h), pygame.SRCALPHA)
        self.flash.fill((255, 255, 255, 255))
        self.deco = self._build_decor()
        self.stars = self._build_stars()
        self._thumb_cache: dict[tuple[str, int], pygame.Surface | None] = {}

    def _avatar(self, path: str, size: int = 34) -> pygame.Surface | None:
        if not path:
            return None
        key = (path, size)
        if key in self._thumb_cache:
            return self._thumb_cache[key]
        try:
            img = pygame.image.load(path).convert()
            img = pygame.transform.smoothscale(img, (size, size))
            mask = pygame.Surface((size, size), pygame.SRCALPHA)
            pygame.draw.rect(mask, (255, 255, 255, 255), (0, 0, size, size),
                             border_radius=max(4, size // 5))
            out = pygame.Surface((size, size), pygame.SRCALPHA)
            out.blit(img, (0, 0))
            out.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
            self._thumb_cache[key] = out
            return out
        except Exception:
            self._thumb_cache[key] = None
            return None

    def invalidate_avatar(self, path: str) -> None:
        for k in [k for k in self._thumb_cache if k[0] == path]:
            self._thumb_cache.pop(k, None)

    def _draw_avatar(self, surface, rect: pygame.Rect, name: str,
                     thumb_path: str = "", colour=theme.CYAN):
        av = self._avatar(thumb_path, min(rect.w, rect.h)) if thumb_path else None
        if av is not None:
            surface.blit(av, rect.topleft)
            pygame.draw.rect(surface, colour, rect, 1,
                             border_radius=max(4, rect.w // 5))
        else:
            pygame.draw.rect(surface, (16, 10, 32), rect,
                             border_radius=max(4, rect.w // 5))
            pygame.draw.rect(surface, colour, rect, 1,
                             border_radius=max(4, rect.w // 5))
            initial = (name[:1] or "?").upper()
            theme.text(surface, initial, "display", max(12, int(rect.h * 0.48)),
                       colour, rect.center, center=True, shadow=False)

    # --------------------------------------------------------------- backdrop
    def _build_bg(self):
        surf = vertical_gradient(self.w, self.h, [
            (0.0, (3, 1, 10)), (0.32, (10, 3, 27)),
            (0.62, (22, 6, 42)), (0.78, (12, 4, 28)),
            (1.0, (5, 2, 14)),
        ])
        nebula = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        rng = random.Random(42)
        for _ in range(18):
            x = rng.randint(-100, self.w + 100)
            y = rng.randint(-50, int(self.h * 0.78))
            r = rng.randint(90, 330)
            col = rng.choice(((34, 227, 255), (255, 46, 136), (138, 86, 255)))
            for k in range(7, 0, -1):
                rr = int(r * k / 7)
                a = int(15 * (1 - k / 8) ** 1.4)
                pygame.draw.circle(nebula, (*col, a), (x, y), rr)
        surf.blit(nebula, (0, 0))

        # Distant orbital rings: the arena feels like a machine in deep space.
        rings = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        cx, cy = self.w * 0.5, self.h * 0.44
        for radius, alpha in ((520, 20), (430, 26), (338, 34), (246, 26)):
            pygame.draw.circle(rings, (96, 126, 220, alpha), (int(cx), int(cy)),
                               radius, 1)
        for i in range(36):
            a = math.tau * i / 36
            r0, r1 = 430, 442 if i % 3 == 0 else 436
            pygame.draw.line(rings, (96, 160, 230, 28),
                             (cx + math.cos(a) * r0, cy + math.sin(a) * r0),
                             (cx + math.cos(a) * r1, cy + math.sin(a) * r1), 1)

        # Perspective floor and a distant neon horizon.
        horizon = int(self.h * 0.80)
        pygame.draw.line(rings, (255, 46, 136, 52), (0, horizon), (self.w, horizon), 1)
        for i in range(12):
            y = horizon + int((self.h - horizon) * (i / 11) ** 1.7)
            pygame.draw.line(rings, (34, 227, 255, 16 + i * 3),
                             (0, y), (self.w, y), 1)
        for k in range(-15, 16):
            x = self.w // 2 + k * 112
            pygame.draw.line(rings, (34, 227, 255, 17),
                             (self.w // 2, horizon), (x, self.h), 1)
        surf.blit(rings, (0, 0))

        # Side light slits.
        slits = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        for side in (0, 1):
            x = 14 if side == 0 else self.w - 14
            for i in range(12):
                a = 22 + i * 4
                pygame.draw.line(slits, (255, 46, 136, a),
                                 (x, 110 + i * 56), (x, 148 + i * 56), 2)
        surf.blit(slits, (0, 0))
        return surf

    def _build_stars(self):
        surf = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        rng = random.Random(8)
        for _ in range(160):
            x = rng.randint(0, self.w)
            y = rng.randint(0, int(self.h * 0.82))
            a = rng.randint(16, 80)
            r = 1 if rng.random() < 0.86 else 2
            pygame.draw.circle(surf, (210, 230, 255, a), (x, y), r)
        return surf

    def _build_focus_overlay(self):
        surf = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        surf.fill((17, 68, 138, 34))
        for i in range(22):
            side = i % 2
            y = 90 + i * 36
            length = 90 + (i * 37) % 130
            if side == 0:
                x0 = 0
                x1 = length
            else:
                x0 = self.w
                x1 = self.w - length
            pygame.draw.line(surf, (34, 227, 255, 20), (x0, y), (x1, y), 1)
        return surf

    def _build_decor(self):
        rng = random.Random(77)
        shards = []
        colours = (theme.CYAN, theme.MAGENTA, theme.LIME, theme.GOLD)
        for i in range(7):
            r = rng.uniform(36, 92)
            n = rng.choice((3, 4, 5))
            angles = sorted(rng.uniform(0, math.tau) for _ in range(n))
            verts = [(math.cos(a) * r * rng.uniform(0.62, 1.0),
                      math.sin(a) * r * rng.uniform(0.62, 1.0)) for a in angles]
            shards.append({
                "x": rng.uniform(70, self.w - 70),
                "y": rng.uniform(95, self.h - 95),
                "r": r, "verts": verts, "rot": rng.uniform(0, math.tau),
                "spin": rng.uniform(-0.35, 0.35), "phase": rng.uniform(0, 6.28),
                "colour": rng.choice(colours),
            })
        return shards

    # ---------------------------------------------------------------- helpers
    def _poly(self, verts, x, y, rot, scale=1.0):
        c, s = math.cos(rot), math.sin(rot)
        return [(x + (vx * c - vy * s) * scale,
                 y + (vx * s + vy * c) * scale) for vx, vy in verts]

    def _panel(self, surface, rect, fill=(10, 5, 22), alpha=210,
               border=(52, 72, 104), radius=14, width=1):
        theme.panel(surface, rect, fill=fill, alpha=alpha, border=border,
                    radius=radius, width=width)

    def _button(self, surface, rect, label, selected, colour=theme.CYAN,
                size=26):
        self._panel(surface, rect,
                    fill=(15, 28, 44) if selected else (7, 4, 16),
                    alpha=244,
                    border=colour if selected else (43, 50, 72),
                    radius=10, width=2 if selected else 1)
        if selected:
            pygame.draw.rect(surface, colour,
                             (rect.x + 3, rect.y + 15, 4, rect.h - 30),
                             border_radius=2)
            theme.text(surface, ">", "display", 17, colour,
                       (rect.right - 24, rect.centery), center=True)
        theme.text(surface, label, "body_bold", size,
                   theme.WHITE if selected else theme.GREY,
                   (rect.centerx, rect.centery), center=True)

    def _draw_ambient(self, surface, now, energy=0.0):
        cx, cy = self.w * 0.5, self.h * 0.44
        overlay = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        spin = now * 0.055
        for k, (radius, col, alpha) in enumerate((
                (470, (34, 227, 255), 24), (382, (255, 46, 136), 19),
                (300, (140, 90, 255), 22))):
            start = spin * (1 + k * 0.3) + k * 1.4
            pygame.draw.arc(overlay, (*col, alpha),
                            (cx - radius, cy - radius, radius * 2, radius * 2),
                            start, start + 1.5 + k * 0.55, 2)
        for i in range(24):
            a = -spin * 0.7 + math.tau * i / 24
            r0, r1 = 396, 410 if i % 4 == 0 else 403
            pygame.draw.line(overlay, (120, 150, 230, 18),
                             (cx + math.cos(a) * r0, cy + math.sin(a) * r0),
                             (cx + math.cos(a) * r1, cy + math.sin(a) * r1), 1)
        if energy > 0.02:
            pygame.draw.circle(overlay, (255, 46, 136, int(38 * energy)),
                               (int(cx), int(cy)), 520, 2)
        surface.blit(overlay, (0, 0))

    # ------------------------------------------------------------------ title
    def draw_title(self, surface, index, best, hand, tracker, settings,
                   now, start_progress=0.0, status="",
                   leaderboard=None, active_user=None):
        self.ui_time = now
        surface.blit(self.bg, (0, 0))
        surface.blit(self.stars, (0, 0))
        self._draw_ambient(surface, now, 0.0)

        self.glow.clear()
        for d in self.deco:
            x = d["x"] + math.sin(now * 0.8 + d["phase"]) * 15
            y = d["y"] + math.cos(now * 0.65 + d["phase"]) * 12
            rot = d["rot"] + now * d["spin"]
            pts = [_ipt(p) for p in self._poly(d["verts"], x, y, rot)]
            self.glow.polygon(d["colour"], pts, 50)
            pygame.draw.polygon(surface, (8, 4, 18), pts)
            pygame.draw.polygon(surface, d["colour"], pts, 2)
            pygame.draw.aalines(surface, _dim(d["colour"], 0.65), True, pts)
        self.glow.composite(surface, 74 if self.quality == "high" else 45)

        cx = self.w // 2
        wobble = math.sin(now * 1.25) * 2.0
        theme.text(surface, "N E O N", "display", 58, theme.WHITE,
                   (cx, 112 + wobble), center=True)
        theme.text(surface, "SLICE", "display", 158, theme.MAGENTA,
                   (cx + 8, 240 + wobble), center=True, shadow=False)
        theme.text(surface, "SLICE", "display", 158, theme.CYAN,
                   (cx - 2, 232 + wobble), center=True)
        theme.text(surface, "A   N E O N   S H A R D   S C O R E   A T T A C K",
                   "body_semi", 19, theme.GREY, (cx, 348), center=True)
        pygame.draw.line(surface, (58, 86, 120), (cx - 310, 376), (cx + 310, 376), 1)

        # best / active user badge
        badge = pygame.Rect(cx - 220, 392, 440, 44)
        self._panel(surface, badge, fill=(8, 4, 18), alpha=215,
                    border=(58, 72, 102), radius=9, width=1)
        if active_user:
            uname = active_user.get("name", "PLAYER").upper()
            ubest = int(active_user.get("best_score", 0))
            theme.text(surface, f"PLAYER  {uname}", "mono", 12, theme.CYAN,
                       (badge.x + 16, badge.centery - 7), shadow=False)
            theme.text_right(surface, f"TOP {best:,}" if best > ubest else f"BEST {ubest:,}",
                             "display", 18, theme.GOLD, badge.right - 16, badge.centery - 11)
        else:
            theme.text(surface, "HIGH SCORE", "mono", 12, theme.GREY,
                       (badge.x + 18, badge.centery - 7), shadow=False)
            theme.text_right(surface, f"{best:,}", "display", 22, theme.GOLD,
                             badge.right - 18, badge.centery - 13)

        menu_y = 458
        for i, label in enumerate(("PLAY", "PLAYERS & RANKINGS", "QUIT")):
            r = pygame.Rect(cx - 220, menu_y + i * 64, 440, 54)
            self._button(surface, r, label, i == index, size=24)

        if start_progress > 0.02:
            bar = pygame.Rect(cx - 180, 652, 360, 28)
            self._panel(surface, bar, fill=(8, 4, 18), alpha=225,
                        border=(56, 76, 106), radius=8, width=1)
            pygame.draw.rect(surface, theme.LIME,
                             (bar.x + 5, bar.y + 5,
                              int((bar.w - 10) * min(1.0, start_progress)),
                              bar.h - 10), border_radius=6)
            theme.text(surface, "HOLD PALM TO CONTINUE", "body_bold", 14,
                       theme.INK, (bar.centerx, bar.centery), center=True,
                       shadow=False)

        panel = pygame.Rect(cx - 500, 688, 860, 128)
        self._panel(surface, panel, fill=(6, 3, 15), alpha=220,
                    border=(42, 58, 82), radius=12, width=1)
        theme.text(surface, "SWIPE THROUGH SHARDS", "body_bold", 18,
                   theme.CYAN, (panel.x + 26, panel.y + 16), shadow=False)
        theme.text(surface, "gold = +2 seconds      red core = -5 seconds",
                   "body", 17, theme.GREY, (panel.x + 26, panel.y + 44),
                   shadow=False)
        theme.text(surface, "PINCH to slow time       chain cuts to raise the multiplier",
                   "body_semi", 17, theme.MAGENTA, (panel.x + 26, panel.y + 72),
                   shadow=False)
        theme.text(surface, "ARROWS/WASD move    U users    ESC quit    P preview    M mute",
                   "mono", 12, (116, 132, 158), (panel.x + 26, panel.y + 100),
                   shadow=False)

        # Top leaderboard card on the right side
        if leaderboard is not None:
            lb_rect = pygame.Rect(self.w - 356, 392, 320, 268)
            self._panel(surface, lb_rect, fill=(6, 3, 16), alpha=220,
                        border=(46, 68, 102), radius=12, width=1)
            theme.text(surface, "LEADERBOARD", "mono", 12, theme.CYAN,
                       (lb_rect.x + 18, lb_rect.y + 14), shadow=False)
            theme.text_right(surface, f"{len(leaderboard)} USERS", "mono", 10,
                             theme.GREY, lb_rect.right - 16, lb_rect.y + 15)
            pygame.draw.line(surface, (42, 56, 82),
                             (lb_rect.x + 14, lb_rect.y + 38),
                             (lb_rect.right - 14, lb_rect.y + 38), 1)
            if not leaderboard:
                theme.text(surface, "NO PLAYERS YET", "mono", 12, theme.GREY,
                           (lb_rect.centerx, lb_rect.y + 128), center=True, shadow=False)
                theme.text(surface, "Hit PLAY to register", "body", 16,
                           (120, 136, 162), (lb_rect.centerx, lb_rect.y + 158),
                           center=True, shadow=False)
            else:
                active_id = active_user.get("id") if active_user else None
                for row_i, row in enumerate(leaderboard[:5]):
                    ry = lb_rect.y + 48 + row_i * 42
                    is_act = (row["id"] == active_id)
                    if is_act:
                        hi = pygame.Rect(lb_rect.x + 10, ry - 2, lb_rect.w - 20, 36)
                        pygame.draw.rect(surface, (16, 36, 56), hi, border_radius=6)
                        pygame.draw.rect(surface, theme.CYAN, hi, 1, border_radius=6)
                    rcol = _rank_colour(row["rank"])
                    theme.text(surface, f"#{row['rank']}", "mono", 13, rcol,
                               (lb_rect.x + 18, ry + 7), shadow=False)
                    nm = row["name"][:11]
                    theme.text(surface, nm, "body_bold", 18,
                               theme.WHITE if is_act else (218, 226, 240),
                               (lb_rect.x + 56, ry + 4), shadow=False)
                    if row.get("enrolled"):
                        pygame.draw.circle(surface, theme.LIME,
                                           (lb_rect.x + 48, ry + 15), 3)
                    theme.text_right(surface, f"{row['best_score']:,}",
                                     "mono", 13, rcol if row["rank"] == 1 else theme.WHITE,
                                     lb_rect.right - 18, ry + 7)

        if settings.get("preview", True):
            rect = pygame.Rect(self.w - 356, 684, 320, 180)
            self._draw_preview(surface, rect, tracker, hand, settings,
                               "CAMERA / YOU")
        theme.text(surface, status, "mono", 13,
                   theme.GOLD if "TRACKER" in status else theme.GREY,
                   (cx, 846), center=True, shadow=False)
        theme.text(surface, "v1.1  /  FACE + HAND IDENTITY LOCK", "mono", 11,
                   (94, 110, 138), (24, self.h - 26), shadow=False)
        theme.text(surface, "NEON RALLY UNIVERSE", "mono", 11,
                   (94, 110, 138), (self.w - 190, self.h - 26), shadow=False)

    # --------------------------------------------------------- profile select
    def draw_profile_select(self, surface, leaderboard, selected_index,
                            creating_new, name_input, input_error,
                            confirm_delete, tracker, hand, settings, now):
        """User picker + new-user creator + full ranked leaderboard before play."""
        self.ui_time = now
        surface.blit(self.bg, (0, 0))
        surface.blit(self.stars, (0, 0))
        self._draw_ambient(surface, now, 0.0)
        surface.blit(self.dim_pause, (0, 0))

        cx = self.w // 2
        theme.text(surface, "SELECT PLAYER", "display", 52, theme.WHITE,
                   (cx, 66), center=True)
        theme.text(surface, "Pick your profile to load your face & hand lock, or register a new user.",
                   "body_semi", 19, theme.GREY, (cx, 112), center=True, shadow=False)

        # Left panel: selectable player list
        left = pygame.Rect(80, 148, 560, 626)
        self._panel(surface, left, fill=(6, 3, 16), alpha=236,
                    border=(34, 227, 255), radius=14, width=1)
        theme.text(surface, "CHOOSE USER", "mono", 12, theme.CYAN,
                   (left.x + 22, left.y + 18), shadow=False)
        theme.text_right(surface, f"{len(leaderboard)} SAVED", "mono", 11,
                         theme.GREY, left.right - 22, left.y + 18)
        pygame.draw.line(surface, (42, 56, 82),
                         (left.x + 18, left.y + 44), (left.right - 18, left.y + 44), 1)

        total_rows = len(leaderboard) + 1  # +1 for "+ NEW USER"
        visible = 7
        if total_rows <= visible:
            start_i = 0
        else:
            start_i = max(0, min(selected_index - visible // 2, total_rows - visible))

        y0 = left.y + 58
        row_h = 68
        for vis_idx in range(min(visible, total_rows - start_i)):
            idx = start_i + vis_idx
            ry = y0 + vis_idx * (row_h + 6)
            r = pygame.Rect(left.x + 18, ry, left.w - 36, row_h)
            is_sel = (idx == selected_index) and not creating_new
            if idx < len(leaderboard):
                row = leaderboard[idx]
                self._panel(surface, r,
                            fill=(15, 30, 50) if is_sel else (10, 5, 22),
                            alpha=242,
                            border=theme.CYAN if is_sel else (40, 50, 72),
                            radius=10, width=2 if is_sel else 1)
                if is_sel:
                    pygame.draw.rect(surface, theme.CYAN,
                                     (r.x + 3, r.y + 14, 4, r.h - 28), border_radius=2)
                rcol = _rank_colour(row["rank"])
                av_rect = pygame.Rect(r.x + 16, r.y + 12, 44, 44)
                self._draw_avatar(surface, av_rect, row["name"],
                                  row.get("thumb", ""), rcol)
                theme.text(surface, f"#{row['rank']}  {row['name']}", "body_bold", 22,
                           theme.WHITE if is_sel else (218, 226, 240),
                           (r.x + 74, r.y + 10), shadow=False)
                # Lock badge
                if row["has_face"] and row["has_hand"]:
                    lock_txt, lock_col = "FACE + HAND LOCK", theme.LIME
                elif row["has_hand"]:
                    lock_txt, lock_col = "HAND LOCK", theme.CYAN
                else:
                    lock_txt, lock_col = "NO LOCK (PRESS R)", (130, 140, 165)
                gest = row.get("gesture_pose", "")
                if gest:
                    lock_txt = f"{lock_txt}  •  {gest.upper()}"
                theme.text(surface, lock_txt, "mono", 10, lock_col,
                           (r.x + 74, r.y + 40), shadow=False)
                theme.text_right(surface, f"{row['best_score']:,}", "display", 20,
                                 rcol if row["rank"] == 1 else theme.WHITE,
                                 r.right - 16, r.y + 16)
                n_runs = row["games_played"]
                runs_lbl = "1 RUN" if n_runs == 1 else f"{n_runs} RUNS"
                theme.text_right(surface, runs_lbl, "mono", 10,
                                 theme.GREY, r.right - 16, r.y + 42)
            else:
                # "+ NEW USER" button row
                self._panel(surface, r,
                            fill=(24, 14, 40) if is_sel else (12, 7, 24),
                            alpha=242,
                            border=theme.MAGENTA if is_sel else (86, 52, 92),
                            radius=10, width=2 if is_sel else 1)
                theme.text(surface, "+   NEW USER  (SCAN FACE, HAND & GESTURE)",
                           "body_bold", 20,
                           theme.WHITE if is_sel else theme.MAGENTA,
                           r.center, center=True, shadow=False)

        if confirm_delete and selected_index < len(leaderboard):
            target = leaderboard[selected_index]["name"]
            warn = pygame.Rect(left.x + 18, left.bottom - 52, left.w - 36, 38)
            self._panel(surface, warn, fill=(46, 10, 18), alpha=240,
                        border=theme.RED, radius=8, width=1)
            theme.text(surface, f"DELETE '{target}'?  PRESS Y / DEL TO CONFIRM  •  ESC CANCEL",
                       "mono", 11, theme.RED, warn.center, center=True, shadow=False)

        # Inline name creation modal overlay inside left panel
        if creating_new:
            modal = pygame.Rect(left.x + 26, left.centery - 115, left.w - 52, 230)
            self._panel(surface, modal, fill=(10, 5, 26), alpha=252,
                        border=theme.MAGENTA, radius=14, width=2)
            theme.text(surface, "NEW USER REGISTRATION", "display", 22,
                       theme.MAGENTA, (modal.centerx, modal.y + 34), center=True)
            theme.text(surface, "Enter your player name, then we'll scan your face & hand:",
                       "body", 17, theme.GREY, (modal.centerx, modal.y + 68),
                       center=True, shadow=False)
            box = pygame.Rect(modal.x + 32, modal.y + 92, modal.w - 64, 52)
            self._panel(surface, box, fill=(5, 2, 14), alpha=255,
                        border=theme.CYAN, radius=8, width=2)
            cursor = "|" if int(now * 2.5) % 2 == 0 else ""
            shown = name_input + cursor if name_input else cursor
            if not name_input:
                theme.text(surface, "TYPE YOUR NAME...", "mono", 16,
                           (86, 100, 128), (box.x + 18, box.centery - 9), shadow=False)
            theme.text(surface, shown, "display", 24, theme.WHITE,
                       (box.x + 16, box.centery - 14), shadow=False)
            if input_error:
                theme.text(surface, input_error, "mono", 12, theme.RED,
                           (modal.centerx, modal.y + 164), center=True, shadow=False)
            else:
                theme.text(surface, "ENTER confirm & scan     ESC cancel", "mono", 12,
                           theme.GREY, (modal.centerx, modal.y + 164), center=True,
                           shadow=False)
            theme.text(surface, "MAX 16 CHARACTERS", "mono", 10, (98, 114, 140),
                       (modal.centerx, modal.y + 196), center=True, shadow=False)

        # Right panel: full ranked leaderboard comparison
        right = pygame.Rect(668, 148, 852, 626)
        self._panel(surface, right, fill=(6, 3, 16), alpha=236,
                    border=(52, 74, 108), radius=14, width=1)
        theme.text(surface, "RANKED LEADERBOARD", "display", 22, theme.GOLD,
                   (right.x + 24, right.y + 18), shadow=False)
        theme.text_right(surface, "ALL PLAYERS COMPARED", "mono", 11,
                         theme.GREY, right.right - 24, right.y + 24)
        # Table header
        hy = right.y + 62
        theme.text(surface, "RANK", "mono", 11, theme.GREY, (right.x + 24, hy), shadow=False)
        theme.text(surface, "PLAYER", "mono", 11, theme.GREY, (right.x + 92, hy), shadow=False)
        theme.text_right(surface, "BEST SCORE", "mono", 11, theme.GREY, right.x + 480, hy)
        theme.text_right(surface, "VS #1", "mono", 11, theme.GREY, right.x + 590, hy)
        theme.text_right(surface, "COMBO", "mono", 11, theme.GREY, right.x + 690, hy)
        theme.text_right(surface, "GAMES", "mono", 11, theme.GREY, right.right - 24, hy)
        pygame.draw.line(surface, (48, 66, 98),
                         (right.x + 20, hy + 22), (right.right - 20, hy + 22), 1)

        if not leaderboard:
            theme.text(surface, "NO SCORES RECORDED YET", "display", 24,
                       (94, 110, 140), (right.centerx, right.y + 250), center=True,
                       shadow=False)
            theme.text(surface, "Create the first user on the left to start the leaderboard!",
                       "body", 19, theme.GREY, (right.centerx, right.y + 292),
                       center=True, shadow=False)
        else:
            top_score = leaderboard[0]["best_score"]
            for i, row in enumerate(leaderboard[:9]):
                ry = hy + 34 + i * 48
                is_sel = (i == selected_index) and not creating_new
                if is_sel:
                    bg_r = pygame.Rect(right.x + 14, ry - 4, right.w - 28, 42)
                    pygame.draw.rect(surface, (16, 34, 54), bg_r, border_radius=7)
                    pygame.draw.rect(surface, theme.CYAN, bg_r, 1, border_radius=7)
                rcol = _rank_colour(row["rank"])
                theme.text(surface, f"#{row['rank']}", "display", 18, rcol,
                           (right.x + 24, ry + 5), shadow=False)
                theme.text(surface, row["name"], "body_bold", 21,
                           theme.WHITE if is_sel else (216, 224, 240),
                           (right.x + 92, ry + 3), shadow=False)
                if row["enrolled"]:
                    pygame.draw.circle(surface, theme.LIME,
                                       (right.x + 76, ry + 15), 4)
                theme.text_right(surface, f"{row['best_score']:,}", "display", 18,
                                 rcol if row["rank"] == 1 else theme.WHITE,
                                 right.x + 480, ry + 5)
                if row["rank"] == 1:
                    theme.text_right(surface, "LEADER", "mono", 12, theme.GOLD,
                                     right.x + 590, ry + 9)
                else:
                    gap = row["best_score"] - top_score
                    theme.text_right(surface, f"{gap:,}", "mono", 12,
                                     theme.RED, right.x + 590, ry + 9)
                theme.text_right(surface, f"{row['best_combo']}", "mono", 13,
                                 theme.MAGENTA, right.x + 690, ry + 9)
                theme.text_right(surface, f"{row['games_played']}", "mono", 13,
                                 theme.GREY, right.right - 24, ry + 9)

        # Selected user summary bar at bottom of right panel
        if selected_index < len(leaderboard):
            sel = leaderboard[selected_index]
            foot = pygame.Rect(right.x + 18, right.bottom - 94, right.w - 36, 76)
            self._panel(surface, foot, fill=(10, 6, 24), alpha=230,
                        border=(46, 68, 102), radius=10, width=1)
            av_r = pygame.Rect(foot.x + 14, foot.y + 12, 52, 52)
            self._draw_avatar(surface, av_r, sel["name"], sel.get("thumb", ""),
                              theme.CYAN)
            theme.text(surface, f"{sel['name']}  •  LAST SCORE: {sel['last_score']:,}",
                       "body_bold", 20, theme.WHITE, (foot.x + 80, foot.y + 12),
                       shadow=False)
            detail = (f"HAND: {sel.get('handedness', '?').upper()}   "
                      f"GESTURE: {(sel.get('gesture_pose') or 'NONE').upper()}   "
                      f"TOTAL SHARDS: {sel.get('total_sliced', 0):,}")
            theme.text(surface, detail, "mono", 11, theme.CYAN,
                       (foot.x + 80, foot.y + 44), shadow=False)
            theme.text_right(surface, "PRESS R TO RE-SCAN", "mono", 11,
                             theme.GOLD, foot.right - 18, foot.y + 32)

        theme.text(surface,
                   "UP/DOWN select    ENTER play    N new user    R re-scan face & hand    DEL delete    ESC back",
                   "mono", 12, theme.GREY, (cx, 818), center=True, shadow=False)
        if settings.get("preview", True):
            rect = pygame.Rect(self.w - 252, 16, 220, 120)
            self._draw_preview(surface, rect, tracker, hand, settings, "CAMERA")

    # ------------------------------------------------------------- enrollment
    def draw_enroll(self, surface, user_name, snapshot, tracker, settings, now):
        """Guided camera scan for capturing a new user's face, hand & gesture."""
        self.ui_time = now
        surface.blit(self.bg, (0, 0))
        surface.blit(self.stars, (0, 0))
        surface.blit(self.dim_pause, (0, 0))

        cx = self.w // 2
        theme.text(surface, f"REGISTERING  {user_name.upper()}", "display", 42,
                   theme.WHITE, (cx, 62), center=True)
        theme.text(surface, "Saving your face, hand & gesture so other hands can't disturb your game.",
                   "body_semi", 19, theme.GREY, (cx, 106), center=True, shadow=False)

        # Step indicator pills
        step = getattr(snapshot, "step", "face")
        steps = (("face", "1. FACE SCAN"), ("hand", "2. HAND & GESTURE"),
                 ("done", "3. SAVED & LOCKED"))
        pill_w, gap = 250, 22
        sx0 = cx - (pill_w * 3 + gap * 2) // 2
        for i, (sid, label) in enumerate(steps):
            pr = pygame.Rect(sx0 + i * (pill_w + gap), 138, pill_w, 40)
            active = (step == sid)
            done = (step == "hand" and sid == "face") or (step == "done")
            col = theme.LIME if done and not active else (theme.CYAN if active else (58, 70, 96))
            self._panel(surface, pr,
                        fill=(14, 34, 48) if active else ((12, 26, 18) if done else (8, 5, 18)),
                        alpha=235, border=col, radius=8, width=2 if active else 1)
            theme.text(surface, label, "mono", 12,
                       theme.WHITE if (active or done) else theme.GREY,
                       pr.center, center=True, shadow=False)

        # Main camera preview (large, mirrored)
        cam_rect = pygame.Rect(130, 206, 760, 428)
        frame = self.cam_view.get(tracker, (cam_rect.w, cam_rect.h))
        if frame is not None:
            surface.blit(frame, cam_rect.topleft)
        else:
            pygame.draw.rect(surface, (10, 6, 20), cam_rect)
            theme.text(surface, "CAMERA OFFLINE", "display", 26, theme.RED,
                       cam_rect.center, center=True, shadow=False)
            theme.text(surface, "Press S to skip and play with keyboard", "body",
                       18, theme.GREY, (cam_rect.centerx, cam_rect.centery + 40),
                       center=True, shadow=False)

        # Step-specific live AR guides inside preview
        if step == "face":
            # Centered oval guide
            oval_w, oval_h = 230, 300
            oval = pygame.Rect(cam_rect.centerx - oval_w // 2,
                               cam_rect.centery - oval_h // 2, oval_w, oval_h)
            col = theme.LIME if getattr(snapshot, "face_box", None) else theme.CYAN
            pygame.draw.ellipse(surface, col, oval, 2)
            fb = getattr(snapshot, "face_box", None)
            if fb is not None:
                fx = int((1.0 - (fb[0] + fb[2])) * cam_rect.w) + cam_rect.x
                fy = int(fb[1] * cam_rect.h) + cam_rect.y
                fw = int(fb[2] * cam_rect.w)
                fh = int(fb[3] * cam_rect.h)
                pygame.draw.rect(surface, theme.LIME, (fx, fy, fw, fh), 2, border_radius=6)
                theme.text(surface, "FACE DETECTED", "mono", 11, theme.LIME,
                           (fx, max(cam_rect.y + 8, fy - 18)), shadow=False)
        elif step == "hand":
            pts = getattr(snapshot, "hand_pts", None)
            if pts is not None:
                draw_skeleton(surface, pts, cam_rect, theme.CYAN)
                pose = getattr(snapshot, "hand_pose", "").upper()
                hand_side = getattr(snapshot, "handedness", "?")
                badge = pygame.Rect(cam_rect.x + 16, cam_rect.y + 16, 260, 34)
                self._panel(surface, badge, fill=(6, 18, 28), alpha=220,
                            border=theme.LIME, radius=6, width=1)
                theme.text(surface, f"{hand_side.upper()} HAND  •  {pose or 'HOLD'}",
                           "mono", 12, theme.LIME, badge.center, center=True, shadow=False)
            else:
                theme.text(surface, "RAISE ONE HAND IN VIEW", "display", 22,
                           theme.CYAN, (cam_rect.centerx, cam_rect.bottom - 48),
                           center=True)
        elif step == "done":
            done_ov = pygame.Surface((cam_rect.w, cam_rect.h), pygame.SRCALPHA)
            done_ov.fill((18, 60, 30, 120))
            surface.blit(done_ov, cam_rect.topleft)
            theme.text(surface, "IDENTITY LOCKED!", "display", 42, theme.LIME,
                       cam_rect.center, center=True)

        pygame.draw.rect(surface, theme.CYAN if step != "done" else theme.LIME,
                         cam_rect, 2, border_radius=8)

        # Right side status & progress panel
        info = pygame.Rect(926, 206, 544, 428)
        self._panel(surface, info, fill=(6, 3, 16), alpha=236,
                    border=(48, 72, 108), radius=14, width=1)

        title_txt = ("STEP 1: SCAN YOUR FACE" if step == "face"
                     else "STEP 2: HAND & GESTURE" if step == "hand"
                     else "ALL SET!")
        theme.text(surface, title_txt, "display", 24,
                   theme.LIME if step == "done" else theme.CYAN,
                   (info.x + 28, info.y + 28), shadow=False)
        hint = getattr(snapshot, "hint", "")
        theme.text(surface, hint, "body_bold", 22, theme.WHITE,
                   (info.x + 28, info.y + 72), shadow=False)

        # Progress bar
        prog = float(getattr(snapshot, "progress", 0.0))
        bar = pygame.Rect(info.x + 28, info.y + 122, info.w - 56, 22)
        pygame.draw.rect(surface, (20, 14, 34), bar, border_radius=6)
        fill_w = int((bar.w - 4) * max(0.0, min(1.0, prog)))
        if fill_w > 0:
            pygame.draw.rect(surface, theme.LIME if step == "done" else theme.CYAN,
                             (bar.x + 2, bar.y + 2, fill_w, bar.h - 4),
                             border_radius=5)
        theme.text_right(surface, f"{int(prog * 100)}%", "mono", 12,
                         theme.WHITE, bar.right, bar.y - 20)

        # Biometric checklist
        ft = getattr(snapshot, "face_template", None)
        ht = getattr(snapshot, "hand_template", None)
        face_ok = (step in ("hand", "done")) or (ft is not None)
        hand_ok = (step == "done") or (ht is not None)
        checks = [
            ("FACE DESCRIPTOR & AVATAR", face_ok),
            ("HAND BONE GEOMETRY (21-PT)", hand_ok),
            ("PALM SKIN COLOR SIGNATURE", hand_ok),
            ("SIGNATURE GESTURE PROFILE", hand_ok),
        ]
        for i, (label, ok) in enumerate(checks):
            cy_row = info.y + 178 + i * 44
            dot_col = theme.LIME if ok else (70, 82, 108)
            pygame.draw.circle(surface, dot_col, (info.x + 40, cy_row + 10), 7)
            theme.text(surface, label, "mono", 13,
                       theme.WHITE if ok else theme.GREY,
                       (info.x + 60, cy_row + 2), shadow=False)
            theme.text_right(surface, "SAVED" if ok else "WAITING", "mono", 11,
                             theme.LIME if ok else (106, 118, 144),
                             info.right - 28, cy_row + 3)

        note = pygame.Rect(info.x + 24, info.bottom - 96, info.w - 48, 76)
        self._panel(surface, note, fill=(10, 18, 28), alpha=220,
                    border=(38, 86, 110), radius=8, width=1)
        theme.text(surface, "ANTI-DISTURBANCE LOCK", "mono", 11, theme.CYAN,
                   (note.x + 14, note.y + 10), shadow=False)
        theme.text(surface, "If another person's hand enters the camera view,",
                   "body", 16, theme.GREY, (note.x + 14, note.y + 29), shadow=False)
        theme.text(surface, "it is automatically ignored during your game.",
                   "body", 16, theme.GREY, (note.x + 14, note.y + 49), shadow=False)

        # Overall bar
        ov = float(getattr(snapshot, "overall", 0.0))
        ob = pygame.Rect(130, 672, 1340, 8)
        pygame.draw.rect(surface, (24, 16, 38), ob, border_radius=4)
        pygame.draw.rect(surface, theme.MAGENTA,
                         (ob.x, ob.y, int(ob.w * max(0.0, min(1.0, ov))), ob.h),
                         border_radius=4)

        theme.text(surface, "S skip (keyboard mode)     R restart scan     ESC cancel",
                   "mono", 13, theme.GREY, (cx, 728), center=True, shadow=False)

    # ------------------------------------------------------------------- game
    def draw_game(self, surface, game, hand, tracker, settings, now,
                  show_countdown=True, active_user=None, live_standings=None,
                  packet=None):
        self.ui_time = now
        surface.blit(self.bg, (0, 0))
        surface.blit(self.stars, (0, 0))
        self._draw_ambient(surface, now,
                           (1.0 - game.focus_energy / 100.0) if game.focus_active else 0.0)

        amp = min(17.0, game.shake * 17.0)
        ox = math.sin(now * 91.0) * amp
        oy = math.cos(now * 77.0) * amp
        self.glow.clear()

        # world glow pass (also draws crisp geometry)
        for shard in game.shards:
            self._draw_shard(surface, shard, ox, oy, now)
        for half in game.halves:
            self._draw_half(surface, half, ox, oy)
        for wave in game.waves:
            self._draw_wave(surface, wave, ox, oy)
        for part in game.particles:
            self._draw_particle(surface, part, ox, oy)
        self._draw_trail(surface, game, ox, oy)
        self._draw_pointer(surface, game, ox, oy, now)
        self.glow.composite(surface, 125 if self.quality == "high" else 72)

        # world-space labels stay readable above bloom
        for popup in game.popups:
            self._draw_popup(surface, popup, ox, oy)

        surface.blit(self.post, (0, 0))

        if game.focus_active:
            overlay = self.focus_overlay.copy()
            overlay.set_alpha(180 + int(math.sin(now * 8.0) * 35))
            surface.blit(overlay, (0, 0))

        self._draw_hud(surface, game, now, active_user=active_user,
                       live_standings=live_standings, packet=packet)
        if settings.get("preview", True):
            rect = pygame.Rect(self.w - 286, self.h - 190, 256, 148)
            self._draw_preview(surface, rect, tracker, hand, settings, "LIVE",
                               packet=packet, active_user=active_user)
            if packet is not None and getattr(packet, "ignored_hands", 0) > 0:
                warn = pygame.Rect(rect.x, rect.y - 30, rect.w, 24)
                pulse = 200 + int(55 * math.sin(now * 14.0))
                self._panel(surface, warn, fill=(48, 8, 16), alpha=min(245, pulse),
                            border=theme.RED, radius=6, width=1)
                n_blk = int(packet.ignored_hands)
                lbl = f"OTHER HAND IGNORED ({n_blk})" if n_blk > 1 else "OTHER HAND IGNORED"
                theme.text(surface, lbl, "mono", 10, theme.RED,
                           warn.center, center=True, shadow=False)
        if show_countdown and game.phase == "countdown":
            self._draw_countdown(surface, game, now, active_user=active_user)
        if game.flash > 0.01 and game.phase != "over":
            f = self.flash.copy()
            f.fill((*game.flash_colour, int(90 * game.flash)))
            surface.blit(f, (0, 0))

    # ---------------------------------------------------------------- objects
    def _draw_shard(self, surface, s, ox, oy, now):
        pts = [_ipt(p) for p in self._poly(s.verts, s.x + ox, s.y + oy, s.rot)]
        if s.kind == "bomb":
            self.glow.circle(theme.RED, (s.x + ox, s.y + oy), s.radius * 1.55, 120)
            pygame.draw.polygon(surface, (26, 4, 14), pts)
            pygame.draw.polygon(surface, theme.RED, pts, 3)
            pygame.draw.aalines(surface, (255, 155, 160), True, pts)
            inner = s.radius * (0.43 + 0.03 * math.sin(now * 9.0 + s.phase))
            pygame.draw.circle(surface, (20, 2, 9),
                               _ipt((s.x + ox, s.y + oy)), int(inner))
            pygame.draw.circle(surface, theme.MAGENTA,
                               _ipt((s.x + ox, s.y + oy)), int(inner), 2)
            for a in (0.4, 2.4, 4.4):
                ang = now * 2.7 + a
                p0 = (s.x + ox + math.cos(ang) * inner * 0.2,
                      s.y + oy + math.sin(ang) * inner * 0.2)
                p1 = (s.x + ox + math.cos(ang) * inner * 0.78,
                      s.y + oy + math.sin(ang) * inner * 0.78)
                pygame.draw.line(surface, theme.RED, p0, p1, 2)
            return
        if s.kind == "gold":
            pulse = 1.0 + 0.055 * math.sin(now * 7.0 + s.phase)
            gpts = [_ipt(p) for p in self._poly(s.verts, s.x + ox, s.y + oy,
                                                s.rot, pulse)]
            self.glow.circle(theme.GOLD, (s.x + ox, s.y + oy), s.radius * 1.8, 135)
            pygame.draw.polygon(surface, (32, 22, 5), gpts)
            pygame.draw.polygon(surface, theme.GOLD, gpts, 3)
            pygame.draw.aalines(surface, theme.WHITE, True, gpts)
            pygame.draw.circle(surface, theme.WHITE,
                               _ipt((s.x + ox, s.y + oy)), 3)
            return
        fill = _dim(s.colour, 0.105)
        self.glow.polygon(s.colour, pts, 92)
        self.glow.circle(s.colour, (s.x + ox, s.y + oy), s.radius * 0.55, 35)
        pygame.draw.polygon(surface, fill, pts)
        pygame.draw.polygon(surface, s.colour, pts, 3)
        pygame.draw.aalines(surface, _dim(s.colour, 0.55), True, pts)
        # wet-glass highlight
        if len(pts) >= 3:
            cxp, cyp = s.x + ox, s.y + oy
            p0 = pts[0]
            p1 = (int(cxp + (p0[0] - cxp) * 0.32),
                  int(cyp + (p0[1] - cyp) * 0.32))
            pygame.draw.line(surface, _dim(s.colour, 0.8), p0, p1, 2)
            pygame.draw.circle(surface, theme.WHITE, p1, 1)

    def _draw_half(self, surface, half, ox, oy):
        t = max(0.0, half.life / half.max_life)
        if len(half.verts) < 3:
            return
        pts = [_ipt(p) for p in self._poly(half.verts, half.x + ox, half.y + oy, half.rot)]
        fill = _dim(half.colour, 0.07 * t + 0.02)
        pygame.draw.polygon(surface, fill, pts)
        pygame.draw.polygon(surface, _dim(half.colour, t), pts, 2)
        self.glow.polygon(half.colour, pts, int(48 * t))

    def _draw_particle(self, surface, p, ox, oy):
        t = max(0.0, p.life / p.max_life)
        col = _dim(p.colour, 0.25 + 0.75 * t)
        x, y = p.x + ox, p.y + oy
        if p.streak:
            x2, y2 = x - p.vx * 0.016, y - p.vy * 0.016
            pygame.draw.line(surface, col, (x, y), (x2, y2),
                             max(1, int(p.size * t)))
            self.glow.line(p.colour, [(x, y), (x2, y2)], 4, int(55 * t))
        else:
            pygame.draw.circle(surface, col, (int(x), int(y)),
                               max(1, int(p.size * t)))
            if p.size > 3:
                self.glow.circle(p.colour, (x, y), p.size * 2.2, int(35 * t))

    def _draw_wave(self, surface, wave, ox, oy):
        t = max(0.0, wave.life / wave.max_life)
        radius = max(2, int(wave.radius))
        surf = pygame.Surface((radius * 2 + 4, radius * 2 + 4), pygame.SRCALPHA)
        pygame.draw.circle(surf, (*wave.colour, int(120 * t)),
                           (radius + 2, radius + 2), radius, max(1, int(2 * t + 1)))
        surface.blit(surf, (wave.x + ox - radius - 2, wave.y + oy - radius - 2))
        self.glow.circle(wave.colour, (wave.x + ox, wave.y + oy),
                         wave.radius, int(50 * t))

    def _draw_trail(self, surface, game, ox, oy):
        pts = game.trail_alpha_points()
        if len(pts) < 2:
            return
        self.trail_surf.fill((0, 0, 0, 0))
        for i in range(1, len(pts)):
            x0, y0, a0 = pts[i - 1]
            x1, y1, a1 = pts[i]
            a = int(210 * a1)
            if a <= 0:
                continue
            width = max(1, int(2 + 9 * a1))
            pygame.draw.line(self.trail_surf, (*theme.CYAN, min(150, a)),
                             (x0 + ox, y0 + oy), (x1 + ox, y1 + oy),
                             max(1, width + 3))
            pygame.draw.line(self.trail_surf, (*theme.WHITE, a),
                             (x0 + ox, y0 + oy), (x1 + ox, y1 + oy), width)
            self.glow.line(theme.CYAN,
                           [(x0 + ox, y0 + oy), (x1 + ox, y1 + oy)],
                           max(2, width + 5), int(110 * a1))
        surface.blit(self.trail_surf, (0, 0))

    def _draw_pointer(self, surface, game, ox, oy, now):
        if not game.pointer_present:
            return
        x, y = game.pointer[0] + ox, game.pointer[1] + oy
        ring = 21 + math.sin(now * 8.0) * 3
        col = theme.MAGENTA if game.focus_active else theme.WHITE
        pygame.draw.circle(surface, (7, 3, 15), (int(x), int(y)), int(ring + 4), 0)
        pygame.draw.circle(surface, col, (int(x), int(y)), int(ring), 1)
        pygame.draw.circle(surface, theme.WHITE, (int(x), int(y)), 4)
        self.glow.circle(col, (x, y), ring * 1.55, 105)
        if game.focus_active:
            for a in (0, 1.9, 3.8, 5.7):
                x0 = x + math.cos(a + now * 2.0) * (ring + 6)
                y0 = y + math.sin(a + now * 2.0) * (ring + 6)
                x1 = x + math.cos(a + now * 2.0) * (ring + 18)
                y1 = y + math.sin(a + now * 2.0) * (ring + 18)
                pygame.draw.line(surface, theme.CYAN, (x0, y0), (x1, y1), 2)

    def _draw_popup(self, surface, popup, ox, oy):
        t = max(0.0, popup.life / popup.max_life)
        alpha = int(255 * min(1.0, t * 2.2))
        size = int(24 * popup.scale * (0.8 + 0.2 * min(1.0, (1 - t) * 4)))
        theme.text(surface, popup.text, "display", max(12, size),
                   popup.colour, (int(popup.x + ox), int(popup.y + oy)),
                   center=True, alpha=alpha)

    # -------------------------------------------------------------------- HUD
    def _draw_hud(self, surface, game, now, active_user=None,
                  live_standings=None, packet=None):
        # score
        panel = pygame.Rect(34, 26, 318, 108)
        self._panel(surface, panel, fill=(5, 2, 13), alpha=182,
                    border=(38, 48, 70), radius=10, width=1)
        uname = (active_user.get("name", "SCORE").upper()
                 if active_user else "SCORE")
        theme.text(surface, uname, "mono", 12,
                   theme.CYAN if active_user else theme.GREY,
                   (panel.x + 18, panel.y + 12), shadow=False)
        if live_standings:
            my_row = next((r for r in live_standings if r.get("is_active")), None)
            if my_row:
                rcol = _rank_colour(my_row["rank"])
                theme.text_right(surface,
                                 f"RANK #{my_row['rank']}/{len(live_standings)}",
                                 "mono", 11, rcol, panel.right - 16, panel.y + 13)
        theme.text(surface, f"{int(game.display_score):,}", "display", 42,
                   theme.WHITE, (panel.x + 16, panel.y + 32), shadow=True)
        lock_status = ""
        if packet is not None and getattr(packet, "lock_enabled", False):
            lock_status = "  •  LOCKED" if packet.owner_locked else "  •  WAIT OWNER"
        theme.text(surface, f"BEST  {game.best:,}{lock_status}", "mono", 11,
                   theme.LIME if (packet is not None and getattr(packet, "owner_locked", False)) else (129, 144, 168),
                   (panel.x + 18, panel.y + 84), shadow=False)

        # Live standings comparison panel (shows everyone's score in real time!)
        if live_standings:
            shown_rows = live_standings[:5]
            my_row = next((r for r in live_standings if r.get("is_active")), None)
            if my_row and my_row not in shown_rows:
                shown_rows = shown_rows[:4] + [my_row]
            lb_h = 34 + len(shown_rows) * 26 + 26
            lb = pygame.Rect(34, 144, 272, lb_h)
            self._panel(surface, lb, fill=(5, 2, 13), alpha=165,
                        border=(38, 56, 84), radius=10, width=1)
            theme.text(surface, "LIVE STANDINGS", "mono", 10, theme.CYAN,
                       (lb.x + 14, lb.y + 9), shadow=False)
            theme.text_right(surface, "SCORE", "mono", 10, theme.GREY,
                             lb.right - 14, lb.y + 9)
            pygame.draw.line(surface, (36, 48, 72),
                             (lb.x + 10, lb.y + 26), (lb.right - 10, lb.y + 26), 1)
            for i, row in enumerate(shown_rows):
                ry = lb.y + 32 + i * 26
                is_act = bool(row.get("is_active"))
                if is_act:
                    hi = pygame.Rect(lb.x + 6, ry - 2, lb.w - 12, 23)
                    pygame.draw.rect(surface, (16, 40, 62), hi, border_radius=5)
                rcol = _rank_colour(row["rank"])
                theme.text(surface, f"#{row['rank']}", "mono", 11, rcol,
                           (lb.x + 14, ry + 2), shadow=False)
                nm = row["name"][:10]
                theme.text(surface, nm, "body_bold", 15,
                           theme.CYAN if is_act else (206, 214, 230),
                           (lb.x + 42, ry), shadow=False)
                theme.text_right(surface, f"{row['score']:,}", "mono", 11,
                                 theme.LIME if (is_act and row.get("beating_pb")) else (theme.WHITE if is_act else theme.GREY),
                                 lb.right - 14, ry + 2)
            # Target to beat footer
            foot_y = lb.bottom - 20
            if my_row:
                rank_now = my_row["rank"]
                if rank_now == 1:
                    theme.text(surface, "YOU ARE IN #1 LEAD!", "mono", 10,
                               theme.GOLD, (lb.centerx, foot_y + 4),
                               center=True, shadow=False)
                else:
                    ahead = next((r for r in live_standings if r["rank"] == rank_now - 1), None)
                    if ahead:
                        diff = max(0, ahead["score"] - my_row["score"])
                        theme.text(surface, f"NEXT: {ahead['name'][:8].upper()}  +{diff:,}",
                                   "mono", 10, theme.MAGENTA, (lb.centerx, foot_y + 4),
                                   center=True, shadow=False)

        # timer
        cx = self.w // 2
        remaining = max(0, int(math.ceil(game.time_left)))
        mm, ss = divmod(remaining, 60)
        tstr = f"{mm}:{ss:02d}"
        urgent = game.time_left <= 10.0
        tcol = theme.RED if urgent and int(now * 6) % 2 == 0 else theme.WHITE
        theme.text(surface, "TIME", "mono", 12, theme.GREY,
                   (cx, 22), center=True, shadow=False)
        theme.text(surface, tstr, "display", 52, tcol,
                   (cx, 58), center=True)
        bar = pygame.Rect(cx - 170, 102, 340, 5)
        pygame.draw.rect(surface, (26, 18, 38), bar, border_radius=3)
        frac = max(0.0, min(1.0, game.time_left / 60.0))
        fill_col = theme.RED if urgent else (theme.GOLD if game.time_left > 60 else theme.CYAN)
        pygame.draw.rect(surface, fill_col,
                         (bar.x, bar.y, int(bar.w * frac), bar.h),
                         border_radius=3)
        if game.time_left > 60:
            theme.text(surface, "CHRONO", "mono", 10, theme.GOLD,
                       (cx, 113), center=True, shadow=False)

        # combo multiplier
        if game.combo > 1:
            theme.text_right(surface, "COMBO", "mono", 12, theme.GREY,
                             self.w - 52, 26, shadow=False)
            mult = game.multiplier
            col = theme.LIME if mult >= 6 else theme.MAGENTA
            img = theme.font("display", 48).render(f"x{mult}", True, col)
            surface.blit(img, (self.w - 52 - img.get_width(), 42))
            theme.text_right(surface, f"{game.combo} CUTS", "mono", 11,
                             theme.GREY, self.w - 52, 98, shadow=False)
            bar = pygame.Rect(self.w - 208, 116, 156, 4)
            pygame.draw.rect(surface, (28, 18, 38), bar, border_radius=2)
            if game.combo_timer > 0:
                pygame.draw.rect(surface, col,
                                 (bar.x, bar.y,
                                  int(bar.w * min(1.0, game.combo_timer / 1.35)),
                                  bar.h), border_radius=2)

        # focus energy
        fx = cx - 235
        fy = self.h - 38
        theme.text(surface, "FOCUS", "mono", 11,
                   theme.MAGENTA if game.focus_active else theme.GREY,
                   (fx, fy - 18), shadow=False)
        theme.text(surface, "SLOW-MO" if game.focus_active else "PINCH TO ENGAGE",
                   "mono", 10,
                   theme.CYAN if game.focus_active else (98, 112, 138),
                   (fx + 470, fy - 18), shadow=False)
        bar = pygame.Rect(fx, fy, 470, 7)
        pygame.draw.rect(surface, (25, 17, 36), bar, border_radius=4)
        f = max(0.0, min(1.0, game.focus_energy / 100.0))
        if f > 0:
            bar_col = theme.MAGENTA if game.focus_active else theme.CYAN
            pygame.draw.rect(surface, bar_col,
                             (bar.x, bar.y, int(bar.w * f), bar.h),
                             border_radius=4)
        for i in range(1, 10):
            x = bar.x + int(bar.w * i / 10)
            pygame.draw.line(surface, (5, 2, 12), (x, bar.y), (x, bar.bottom), 1)

        # corner hint
        if game.hint_timer > 0.0 and game.phase == "playing":
            a = int(210 * min(1.0, game.hint_timer))
            theme.text(surface, "SWIPE  /  CHAIN  /  PINCH", "mono", 12,
                       theme.GREY, (34, self.h - 34), alpha=a, shadow=False)

    def _draw_countdown(self, surface, game, now, active_user=None):
        surface.blit(self.dim_light, (0, 0))
        cx, cy = self.w // 2, self.h // 2 - 40
        label = game.countdown_label()
        t = game.countdown
        ring = 165
        pygame.draw.circle(surface, (14, 6, 28), (cx, cy), ring)
        pygame.draw.circle(surface, (34, 227, 255), (cx, cy), ring, 2)
        pygame.draw.circle(surface, (255, 46, 136), (cx, cy), ring + 14, 1)
        start = -math.pi / 2
        frac = game.countdown_progress()
        pygame.draw.arc(surface, theme.CYAN,
                        (cx - ring - 8, cy - ring - 8, (ring + 8) * 2, (ring + 8) * 2),
                        start, start + math.tau * frac, 4)
        if label == "SLICE!":
            size = 76 + int(6 * math.sin(now * 12))
            theme.text(surface, label, "display", size, theme.LIME,
                       (cx, cy), center=True)
            theme.text(surface, "GO!", "mono", 14, theme.WHITE,
                       (cx, cy + 82), center=True, shadow=False)
        else:
            bump = 1.0 + 0.08 * (1.0 - min(1.0, (t % 1.0) * 3.5))
            theme.text(surface, label, "display", int(148 * bump), theme.WHITE,
                       (cx, cy), center=True)
        who = (active_user.get("name", "").upper() if active_user else "")
        theme.text(surface, f"GET READY  {who}".strip(), "mono", 13, theme.CYAN if who else theme.GREY,
                   (cx, cy - 124), center=True, shadow=False)
        theme.text(surface, "Swipe through the shards. Avoid the red cores.",
                   "body", 22, theme.WHITE, (cx, cy + 220), center=True,
                   shadow=False)
        theme.text(surface, "PINCH to slow time", "body_semi", 18,
                   theme.MAGENTA, (cx, cy + 252), center=True, shadow=False)

    # ----------------------------------------------------------------- preview
    def _draw_preview(self, surface, rect, tracker, hand, settings, title,
                      packet=None, active_user=None):
        frame = self.cam_view.get(tracker, (rect.w, rect.h))
        if frame is not None:
            surface.blit(frame, rect.topleft)
        else:
            pygame.draw.rect(surface, (9, 5, 18), rect)
            theme.text(surface, "CAMERA OFFLINE", "mono", 12, theme.RED,
                       rect.center, center=True, shadow=False)

        # Draw rejected/intruder faces dimmed in red, verified owner face in lime/cyan
        if packet is not None:
            owner_fb = getattr(packet, "face_box", None)
            all_faces = getattr(packet, "all_faces", None) or []
            for fb in all_faces:
                if owner_fb is not None and fb == owner_fb:
                    continue
                fx = int((1.0 - (fb[0] + fb[2])) * rect.w) + rect.x
                fy = int(fb[1] * rect.h) + rect.y
                fw = max(2, int(fb[2] * rect.w))
                fh = max(2, int(fb[3] * rect.h))
                pygame.draw.rect(surface, theme.RED, (fx, fy, fw, fh), 1)
            if owner_fb is not None and getattr(packet, "face_verified", False):
                fx = int((1.0 - (owner_fb[0] + owner_fb[2])) * rect.w) + rect.x
                fy = int(owner_fb[1] * rect.h) + rect.y
                fw = max(2, int(owner_fb[2] * rect.w))
                fh = max(2, int(owner_fb[3] * rect.h))
                pygame.draw.rect(surface, theme.LIME, (fx, fy, fw, fh), 1)

        if settings.get("skeleton", True):
            # Rejected hands drawn faintly in red so player sees lock blocking them
            if packet is not None and getattr(packet, "rejected_pts", None):
                for rpts in packet.rejected_pts:
                    draw_skeleton(surface, rpts, rect, theme.RED, alpha_scale=0.55)
            # Active owner hand skeleton
            if hand is not None and getattr(hand, "present", False):
                pts = getattr(hand, "pts", None)
                if pts is not None:
                    draw_skeleton(surface, pts, rect, theme.CYAN, alpha_scale=1.0)

        border_col = (58, 82, 116)
        if packet is not None and getattr(packet, "ignored_hands", 0) > 0:
            border_col = theme.RED
        elif packet is not None and getattr(packet, "owner_locked", False):
            border_col = theme.LIME
        pygame.draw.rect(surface, border_col, rect, 1, border_radius=6)
        pygame.draw.rect(surface, (7, 3, 14), (rect.x, rect.y, rect.w, 24))
        dot_col = theme.LIME if (packet and getattr(packet, "owner_locked", False)) else (
            theme.RED if self.cam_view.seq >= 0 else theme.GREY)
        pygame.draw.circle(surface, dot_col, (rect.x + 12, rect.y + 12), 4)
        theme.text(surface, title, "mono", 10, theme.GREY,
                   (rect.x + 23, rect.y + 5), shadow=False)
        if packet is not None and getattr(packet, "lock_enabled", False):
            if getattr(packet, "owner_locked", False):
                badge_txt, badge_col = "LOCKED", theme.LIME
            elif getattr(packet, "ignored_hands", 0) > 0:
                badge_txt, badge_col = "BLOCKED", theme.RED
            else:
                badge_txt, badge_col = "SEARCHING", theme.GOLD
            theme.text_right(surface, badge_txt, "mono", 10, badge_col,
                             rect.right - 8, rect.y + 5)
        elif hand is not None and getattr(hand, "present", False):
            theme.text_right(surface, f"{getattr(hand, 'pose', '')}".upper(),
                             "mono", 10, theme.CYAN, rect.right - 8, rect.y + 5)

    # ----------------------------------------------------------------- overlay
    def draw_pause(self, surface, game, index, now, active_user=None,
                   live_standings=None):
        surface.blit(self.dim_pause, (0, 0))
        cx = self.w // 2
        theme.text(surface, "PAUSED", "display", 72, theme.WHITE,
                   (cx, 152), center=True)
        who = f"{active_user['name']}  •  " if active_user else ""
        theme.text(surface, f"{who}Take a breath. The shards will wait.",
                   "body", 20, theme.GREY, (cx, 206), center=True, shadow=False)
        for i, label in enumerate(("RESUME", "RESTART", "SWITCH USER", "QUIT TO TITLE")):
            r = pygame.Rect(cx - 220, 266 + i * 68, 440, 56)
            self._button(surface, r, label, i == index, size=23)
        if live_standings:
            my_row = next((r for r in live_standings if r.get("is_active")), None)
            if my_row:
                theme.text(surface,
                           f"CURRENT SCORE  {int(game.score):,}   •   LIVE RANK  #{my_row['rank']} / {len(live_standings)}",
                           "mono", 13, theme.CYAN, (cx, 568), center=True, shadow=False)
        theme.text(surface, "UP / DOWN select    ENTER confirm    ESC resume",
                   "mono", 13, theme.GREY, (cx, 608), center=True, shadow=False)

    def draw_over(self, surface, game, index, now, active_user=None,
                  run_summary=None):
        surface.blit(self.dim_over, (0, 0))
        cx = self.w // 2
        panel = pygame.Rect(cx - 520, 58, 1040, 786)
        self._panel(surface, panel, fill=(6, 2, 14), alpha=246,
                    border=(34, 227, 255), radius=18, width=2)

        uname = (active_user.get("name", "PLAYER").upper()
                 if active_user else "PLAYER")
        theme.text(surface, f"RUN COMPLETE  •  {uname}", "display", 38,
                   theme.WHITE, (cx, 106), center=True)

        summary = run_summary or {}
        rank_after = int(summary.get("rank_after", 0))
        total_players = int(summary.get("total_players", 0))
        rank_delta = int(summary.get("rank_delta", 0))
        new_pb = bool(summary.get("new_personal_best", game.new_best))
        new_global = bool(summary.get("new_global_best", False))

        tags = []
        if rank_after > 0 and total_players > 0:
            tags.append(f"RANK #{rank_after} OF {total_players}")
        if rank_delta > 0:
            tags.append(f"UP +{rank_delta}")
        if new_global and rank_after == 1:
            tags.append("NEW #1 CHAMPION!")
        elif new_pb:
            tags.append("NEW PERSONAL BEST")
        else:
            tags.append(f"BEST {game.best:,}")
        tag_col = theme.GOLD if (new_global or rank_after == 1) else (
            theme.LIME if new_pb else theme.GREY)
        theme.text(surface, "   •   ".join(tags), "mono", 14, tag_col,
                   (cx, 148), center=True, shadow=False)

        theme.text(surface, f"{int(game.score):,}", "display", 76,
                   theme.CYAN, (cx, 212), center=True)

        # Compact stats row
        stats = [
            ("SHARDS", f"{game.sliced}"),
            ("MAX COMBO", f"{game.max_combo}"),
            ("CHRONO", f"{game.gold_taken}"),
            ("CORES HIT", f"{game.bombs_hit}"),
            ("ACCURACY", f"{game.result()['accuracy']:0.0f}%"),
        ]
        card_w = 180
        gap = 12
        total = card_w * len(stats) + gap * (len(stats) - 1)
        x0 = cx - total // 2
        for i, (label, value) in enumerate(stats):
            r = pygame.Rect(x0 + i * (card_w + gap), 278, card_w, 72)
            self._panel(surface, r, fill=(10, 5, 22), alpha=230,
                        border=(44, 58, 78), radius=9, width=1)
            theme.text(surface, label, "mono", 10, theme.GREY,
                       (r.centerx, r.y + 15), center=True, shadow=False)
            theme.text(surface, value, "display", 26, theme.WHITE,
                       (r.centerx, r.y + 43), center=True)

        # Ranked leaderboard table comparing all players
        standings = summary.get("standings") or []
        lb_rect = pygame.Rect(cx - 472, 368, 944, 304)
        self._panel(surface, lb_rect, fill=(9, 4, 20), alpha=232,
                    border=(48, 68, 102), radius=12, width=1)
        theme.text(surface, "RANKINGS  —  ALL USERS COMPARED", "mono", 12,
                   theme.GOLD, (lb_rect.x + 22, lb_rect.y + 14), shadow=False)
        theme.text_right(surface, "BEST", "mono", 11, theme.GREY,
                         lb_rect.x + 560, lb_rect.y + 14)
        theme.text_right(surface, "GAP", "mono", 11, theme.GREY,
                         lb_rect.x + 690, lb_rect.y + 14)
        theme.text_right(surface, "COMBO", "mono", 11, theme.GREY,
                         lb_rect.x + 800, lb_rect.y + 14)
        theme.text_right(surface, "RUNS", "mono", 11, theme.GREY,
                         lb_rect.right - 22, lb_rect.y + 14)
        pygame.draw.line(surface, (42, 56, 84),
                         (lb_rect.x + 16, lb_rect.y + 38),
                         (lb_rect.right - 16, lb_rect.y + 38), 1)

        if not standings:
            theme.text(surface, "Play via player select to track rankings across users.",
                       "body", 18, theme.GREY, lb_rect.center, center=True, shadow=False)
        else:
            active_id = active_user.get("id") if active_user else None
            top_score = standings[0]["best_score"]
            shown = standings[:6]
            my_entry = next((r for r in standings if r["id"] == active_id), None)
            if my_entry and my_entry not in shown:
                shown = shown[:5] + [my_entry]
            for i, row in enumerate(shown):
                ry = lb_rect.y + 46 + i * 42
                is_me = (row["id"] == active_id)
                if is_me:
                    hi = pygame.Rect(lb_rect.x + 12, ry - 2, lb_rect.w - 24, 36)
                    pygame.draw.rect(surface, (16, 38, 60), hi, border_radius=7)
                    pygame.draw.rect(surface, theme.CYAN, hi, 1, border_radius=7)
                rcol = _rank_colour(row["rank"])
                theme.text(surface, f"#{row['rank']}", "display", 17, rcol,
                           (lb_rect.x + 24, ry + 5), shadow=False)
                nm = row["name"] + ("  (YOU)" if is_me else "")
                theme.text(surface, nm, "body_bold", 20,
                           theme.CYAN if is_me else (218, 226, 240),
                           (lb_rect.x + 86, ry + 3), shadow=False)
                theme.text_right(surface, f"{row['best_score']:,}", "display", 17,
                                 rcol if row["rank"] == 1 else theme.WHITE,
                                 lb_rect.x + 560, ry + 5)
                if row["rank"] == 1:
                    theme.text_right(surface, "LEADER", "mono", 12, theme.GOLD,
                                     lb_rect.x + 690, ry + 8)
                else:
                    gap_val = row["best_score"] - top_score
                    theme.text_right(surface, f"{gap_val:,}", "mono", 12,
                                     theme.RED, lb_rect.x + 690, ry + 8)
                theme.text_right(surface, f"{row['best_combo']}", "mono", 12,
                                 theme.MAGENTA, lb_rect.x + 800, ry + 8)
                theme.text_right(surface, f"{row['games_played']}", "mono", 12,
                                 theme.GREY, lb_rect.right - 22, ry + 8)

        # Horizontal action buttons
        btn_y = 696
        btn_w = 290
        btn_gap = 24
        bx0 = cx - (btn_w * 3 + btn_gap * 2) // 2
        for i, label in enumerate(("PLAY AGAIN", "SWITCH USER", "TITLE")):
            br = pygame.Rect(bx0 + i * (btn_w + btn_gap), btn_y, btn_w, 56)
            col = theme.MAGENTA if i == 1 else theme.CYAN
            self._button(surface, br, label, index == i, colour=col, size=22)

        theme.text(surface,
                   "LEFT/RIGHT select    ENTER confirm    R replay    U switch user    ESC title",
                   "mono", 12, (112, 128, 152), (cx, 782), center=True, shadow=False)
        theme.text(surface, "NEON SLICE", "display", 15, theme.MAGENTA,
                   (cx, 818), center=True, shadow=False)
