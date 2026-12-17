"""Equatorial rings in the same orthographic projection as the rotating globe."""

from functools import lru_cache
from math import ceil, cos, pi, radians, sin, sqrt
from random import Random
from typing import NamedTuple

import pygame

from .sol import WORLDS
from .stars import BY_NAME
from .systems import TYPES


class Rings(NamedTuple):
    tilt: int       # rotation of the axis on screen, in degrees
    opening: int    # elevation of the viewer above the equator
    inner: float    # in equatorial radii
    outer: float
    color: tuple[int, int, int]
    profile: str


# C, B and A rings. Keep the much fainter dust rings below the display threshold.
SATURN = Rings(WORLDS["Saturn"].tilt, 20, 1.24, 2.27, (241, 220, 185), "saturn")


@lru_cache(maxsize=256)
def giant_rings(system, planet):
    # A separate visual seed keeps FillOrbits, saves and exploration RNG intact.
    x, y = BY_NAME[system].point
    rng = Random((x << 32) | (y << 16) | planet.radius)
    if rng.randrange(7) and TYPES[planet.kind] != "redgas":
        return None
    return Rings(rng.choice((-44, -21, 12, 33, 59)), rng.choice((12, 22, 32)),
                 rng.choice((1.18, 1.36, 1.53)), rng.choice((1.82, 2.02, 2.18)),
                 rng.choice(((232, 195, 150), (182, 204, 230), (219, 210, 195))),
                 rng.choice(("double", "bright", "diffuse")))


def band(rings, fraction):
    # Fraction of the radial span. On Saturn the B ring begins at 1.53 R
    # and the Cassini Division separates it from A at 1.95 to 2.03 R.
    if rings.profile == "double":
        brightness, opacity = (.48, 32) if .32 < fraction < .52 else (.9, 214)
    elif rings.profile == "bright":
        brightness, opacity = (.98, 240) if .56 < fraction < .88 else (.74, 135)
    elif rings.profile == "diffuse":
        brightness, opacity = .82, round(70 + 105 * sin(pi * fraction))
    elif fraction < .28:
        brightness, opacity = .67, 88
    elif fraction < .69:
        brightness, opacity = .85 + .15 * fraction, 238
    elif fraction < .765:
        brightness, opacity = .45, 36
    else:
        brightness, opacity = (.54, 95) if .933 < fraction < .949 else (.81, 200)
    brightness += .05 * sin(94 * fraction) + .038 * sin(221 * fraction)
    return tuple(min(255, round(channel * brightness)) for channel in rings.color) + (opacity,)


@lru_cache(maxsize=32)
def ring_overlay(rings, size):
    """Cache the stationary front and rear arcs, supersampled for small views."""
    c, s = cos(radians(rings.tilt)), sin(radians(rings.tilt))
    opening, depth = sin(radians(rings.opening)), cos(radians(rings.opening))
    scale = 4 if size < 64 else 2
    side = ceil(size * rings.outer) + 2
    side += (side - size) % 2
    layer = pygame.Surface((side * scale,) * 2, pygame.SRCALPHA)
    colors = [band(rings, i / 256) for i in range(257)]
    shadow = [(r // 4, g // 4, b // 3, a) for r, g, b, a in colors]
    step = 2 / (size * scale)
    center = layer.width / 2
    inner2, outer2 = rings.inner**2, rings.outer**2
    columns = [(col + .5 - center) * step for col in range(layer.width)]
    for row in range(layer.height):
        y = (row + .5 - center) * step
        for col, x in enumerate(columns):
            u, v = x*c - y*s, (x*s + y*c) / opening
            radius2 = u*u + v*v
            if not inner2 <= radius2 <= outer2:
                continue
            # Mask the far side by the globe before filtering, so the
            # two ends of the projected ellipse have no blending seam.
            if v < 0 and x*x + y*y < 1:
                continue
            # Trace the ray towards the globe's light. A closest approach
            # inside one radius on the night side falls in planetary shadow.
            z = v * depth
            dot = -.62*x - .36*y + .69*z
            palette = shadow if dot < 0 and radius2 - dot*dot < 1 else colors
            i = round(256 * (sqrt(radius2) - rings.inner) / (rings.outer - rings.inner))
            layer.set_at((col, row), palette[i])
    return pygame.transform.smoothscale(layer, (side, side))


def composite(globe, rings):
    overlay = ring_overlay(rings, globe.width)
    result = pygame.Surface(overlay.size, pygame.SRCALPHA)
    result.blit(globe, globe.get_rect(center=result.get_rect().center))
    result.blit(overlay, (0, 0))
    return result
