"""Cheap post-processing: bloom, gradient, vignette, scanlines."""
from __future__ import annotations

import numpy as np
import pygame


def vertical_gradient(w: int, h: int, stops) -> pygame.Surface:
    """stops = [(pos 0..1, (r,g,b)), ...]"""
    small = pygame.Surface((2, 256))
    for y in range(256):
        t = y / 255.0
        c = stops[0][1]
        for i in range(1, len(stops)):
            p0, c0 = stops[i - 1]
            p1, c1 = stops[i]
            if t <= p1 or i == len(stops) - 1:
                f = (t - p0) / max(p1 - p0, 1e-6)
                f = max(0.0, min(1.0, f))
                c = (int(c0[0] + (c1[0] - c0[0]) * f),
                     int(c0[1] + (c1[1] - c0[1]) * f),
                     int(c0[2] + (c1[2] - c0[2]) * f))
                break
        pygame.draw.line(small, c, (0, y), (2, y))
    return pygame.transform.smoothscale(small, (w, h))


def vignette(w: int, h: int, strength: float = 190) -> pygame.Surface:
    sw, sh = w // 4, h // 4
    yy, xx = np.mgrid[0:sh, 0:sw]
    cx, cy = sw / 2, sh / 2
    d = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
    d = np.clip(d / 1.35, 0, 1)
    alpha = (d ** 2.2 * strength).astype(np.uint8)
    surf = pygame.Surface((sw, sh), pygame.SRCALPHA)
    arr = pygame.surfarray.pixels_alpha(surf)
    arr[:, :] = alpha.T
    del arr
    return pygame.transform.smoothscale(surf, (w, h))


def scanlines(w: int, h: int, gap: int = 3, alpha: int = 26) -> pygame.Surface:
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    for y in range(0, h, gap):
        pygame.draw.line(surf, (0, 0, 0, alpha), (0, y), (w, y))
    return surf


def radial_glow(radius: int, colour, alpha: int = 90, steps: int = 8) -> pygame.Surface:
    surf = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
    for i in range(steps, 0, -1):
        r = int(radius * i / steps)
        a = int(alpha * (1 - i / (steps + 1)) ** 1.5)
        pygame.draw.circle(surf, (*colour, a), (radius, radius), r)
    return surf


class Glow:
    """Additive bloom layer rendered at 1/4 resolution.

    Colours are pre-multiplied by their alpha before drawing because
    BLEND_RGB_ADD ignores the source alpha channel.
    """

    def __init__(self, w: int, h: int, scale: int = 4):
        self.w, self.h = w, h
        self.scale = scale
        self.sw, self.sh = max(1, w // scale), max(1, h // scale)
        self.surf = pygame.Surface((self.sw, self.sh), pygame.SRCALPHA)
        self.surf.fill((0, 0, 0, 0))

    def clear(self) -> None:
        self.surf.fill((0, 0, 0, 0))

    def _p(self, pos):
        return (pos[0] / self.scale, pos[1] / self.scale)

    @staticmethod
    def _c(colour, alpha):
        k = max(0, min(255, int(alpha))) / 255.0
        return (int(colour[0] * k), int(colour[1] * k), int(colour[2] * k), 255)

    def circle(self, colour, pos, radius, alpha=110):
        r = max(1, int(radius / self.scale))
        pygame.draw.circle(self.surf, self._c(colour, alpha), self._p(pos), r)

    def line(self, colour, pts, width=3, alpha=110, closed=False):
        p = [self._p(q) for q in pts]
        if len(p) < 2:
            return
        pygame.draw.lines(self.surf, self._c(colour, alpha), closed, p,
                          max(1, int(width / self.scale)))

    def polygon(self, colour, pts, alpha=80):
        p = [self._p(q) for q in pts]
        if len(p) < 3:
            return
        pygame.draw.polygon(self.surf, self._c(colour, alpha), p)

    def composite(self, target: pygame.Surface, strength: int = 120) -> None:
        up = pygame.transform.smoothscale(self.surf, (self.w, self.h))
        if strength < 255:
            up.fill((strength, strength, strength),
                    special_flags=pygame.BLEND_RGB_MULT)
        target.blit(up, (0, 0), special_flags=pygame.BLEND_RGB_ADD)


def additive_circle(surface, colour, pos, radius, alpha=120):
    size = radius * 2 + 2
    s = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.draw.circle(s, (*colour, alpha), (radius + 1, radius + 1), radius)
    surface.blit(s, (pos[0] - radius - 1, pos[1] - radius - 1),
                 special_flags=pygame.BLEND_RGBA_ADD)


def hline_glow(surface, colour, y, width, alpha=150):
    s = pygame.Surface((width, 3), pygame.SRCALPHA)
    s.fill((*colour, alpha))
    surface.blit(s, (0, y))
