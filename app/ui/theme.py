"""Visual language: palette, fonts, helpers."""
from __future__ import annotations

from pathlib import Path

import pygame

from app.config import FONT_DIR

BG_TOP = (5, 1, 13)
BG_MID = (18, 7, 38)
BG_BOT = (28, 10, 52)
INK = (7, 2, 15)
CYAN = (34, 227, 255)
CYAN_DIM = (20, 120, 150)
MAGENTA = (255, 46, 136)
MAGENTA_DIM = (140, 25, 80)
LIME = (198, 255, 61)
WHITE = (255, 244, 230)
GOLD = (255, 205, 90)
RED = (255, 72, 96)
PURPLE = (26, 11, 46)
GREY = (146, 160, 186)
DARK_GREY = (44, 48, 66)

FONT_FILES = {
    "display": "Audiowide-Regular.ttf",
    "body": "Rajdhani-Regular.ttf",
    "body_bold": "Rajdhani-Bold.ttf",
    "body_semi": "Rajdhani-SemiBold.ttf",
    "mono": "JetBrainsMono.ttf",
}

_cache: dict[tuple[str, int], pygame.font.Font] = {}
_render_cache: dict[tuple, pygame.Surface] = {}


def _render_cached(s: str, role: str, size: int,
                   colour) -> pygame.Surface:
    key = (s, role, size, colour)
    img = _render_cache.get(key)
    if img is None:
        img = font(role, size).render(s, True, colour)
        if len(_render_cache) > 768:
            _render_cache.clear()
        _render_cache[key] = img
    return img


def font(role: str, size: int) -> pygame.font.Font:
    key = (role, size)
    f = _cache.get(key)
    if f is not None:
        return f
    path = FONT_DIR / FONT_FILES.get(role, FONT_FILES["body"])
    try:
        f = pygame.font.Font(str(path), size)
    except Exception:
        f = pygame.font.SysFont("bahnschrift" if role != "mono" else "consolas",
                                 size, bold=(role == "display"))
    _cache[key] = f
    return f


def text(surface, s, role, size, colour, pos, center=False, shadow=True,
         alpha=255, shadow_colour=(0, 0, 0)):
    img = _render_cached(s, role, size, colour)
    if alpha < 255:
        img = img.copy()
        img.set_alpha(alpha)
    rect = img.get_rect()
    if center:
        rect.center = pos
    else:
        rect.topleft = pos
    if shadow:
        sh = _render_cached(s, role, size, shadow_colour)
        if alpha < 255:
            sh = sh.copy()
            sh.set_alpha(alpha // 2)
        sh_rect = sh.get_rect()
        sh_rect.topleft = (rect.x + 2, rect.y + 2)
        surface.blit(sh, sh_rect)
    surface.blit(img, rect)
    return rect


def text_right(surface, s, role, size, colour, x, y, shadow=False,
               alpha=255):
    img = _render_cached(s, role, size, colour)
    if alpha < 255:
        img = img.copy()
        img.set_alpha(alpha)
    surface.blit(img, (x - img.get_width(), y))


def panel(surface, rect, fill=(10, 5, 22), alpha=200, border=CYAN, radius=14,
          width=2):
    w, h = rect[2], rect[3]
    s = pygame.Surface((w, h), pygame.SRCALPHA)
    pygame.draw.rect(s, (*fill, alpha), (0, 0, w, h), border_radius=radius)
    if width > 0:
        pygame.draw.rect(s, (*border, min(255, alpha + 40)), (0, 0, w, h),
                         width=width, border_radius=radius)
    surface.blit(s, (rect[0], rect[1]))


def lerp_colour(a, b, t):
    t = max(0.0, min(1.0, t))
    return (int(a[0] + (b[0] - a[0]) * t),
            int(a[1] + (b[1] - a[1]) * t),
            int(a[2] + (b[2] - a[2]) * t))


def glow_circle(surface, colour, pos, radius, alpha=90, steps=5):
    if radius < 1:
        return
    for i in range(steps, 0, -1):
        r = int(radius * (1 + i * 0.45))
        a = int(alpha * (1 - i / (steps + 1)) ** 2 * 0.7)
        if a <= 0:
            continue
        s = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)
        pygame.draw.circle(s, (*colour, a), (r, r), r)
        surface.blit(s, (pos[0] - r, pos[1] - r))
