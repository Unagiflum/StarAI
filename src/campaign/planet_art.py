"""Project the supplied Sol texture maps onto illuminated, rotating spheres."""

from array import array
from math import asin, atan2, cos, pi, radians, sin, sqrt, tau
from pathlib import PurePosixPath

import pygame

from .content import ContentError
from .media import load_png
from .sol import WORLDS


def sphere(name, size, width, height):
    """Precompute texture addresses and the fixed lighting for one projection."""
    # CreateSphereTiltMap adds the tilt to the screen-space angle.
    tilt = -radians(WORLDS[name].tilt)
    c, s = cos(tilt), sin(tilt)
    offsets = array("I")
    light = pygame.Surface((size, size), pygame.SRCALPHA)
    rim = pygame.Surface((size, size), pygame.SRCALPHA)
    for row in range(size):
        y = (2 * row + 1) / size - 1
        for col in range(size):
            x = (2 * col + 1) / size - 1
            depth = 1 - x*x - y*y
            if depth <= 0:
                offsets.append(0)
                continue
            z = sqrt(depth)
            longitude = .5 + atan2(x*c + y*s, z) / tau
            latitude = .5 + asin(y*c - x*s) / pi
            offsets.append(int(latitude * (height - 1)) * 2 * width + int(longitude * width))
            level = min(255, int(37 + 275 * max(0, .69*z - .62*x - .36*y) ** .65))
            edge = (1 - z) ** 4
            alpha = min(255, int(depth * size * 64 + 128))
            if name == "Earth":
                shade = (int(level*.85), int(level*.44), int(level*.39), alpha)
                glow = (int(70 + 180*edge), int(32*edge), int(37*edge))
            else:
                shade = (level, level, level, alpha)
                glow = (int(45*edge), int(66*edge), int(88*edge))
            light.set_at((col, row), shade)
            rim.set_at((col, row), glow)
    return offsets, light, rim


class Art:
    def __init__(self, content):
        self.content = content
        self.frames = {}
        self.images = {}
        self.geometry = {}
        self.globes = {}

    def image(self, key, index=0):
        if key not in self.frames:
            path = self.content.lookup(key, "GFXRES")
            parent = PurePosixPath(path).parent
            self.frames[key] = [str(parent / row.split()[0])
                                for row in self.content.text(path).splitlines() if row.strip()]
        try:
            path = self.frames[key][index]
        except IndexError as exc:
            raise ContentError(f"Missing frame {index} in {key}") from exc
        if path not in self.images:
            self.images[path] = load_png(self.content, path).convert_alpha()
        return self.images[path]

    def texture(self, name):
        key = "luna" if name == "Moon" else name.lower()
        return self.image(f"graphics.{key}mask")

    def globe(self, name, size, frame=0):
        key = name, size
        if key in self.globes and self.globes[key][0] == frame:
            return self.globes[key][1]
        if size >= 300:
            # Keep only one large survey projection resident.
            for old in list(self.geometry):
                if old != key and old[1] >= 300:
                    del self.geometry[old]
                    del self.globes[old]
        if key not in self.geometry:
            # Repeat each row so longitude wraps with one offset per frame.
            w, h = size * 3, size
            texture = pygame.transform.smoothscale(self.texture(name), (w, h))
            strip = pygame.Surface((2*w, h))
            strip.blit(texture, (0, 0))
            strip.blit(texture, (w, 0))
            pixels = memoryview(pygame.image.tobytes(strip, "RGBA")).cast("I")
            self.geometry[key] = pixels, *sphere(name, size, w, h)
        pixels, offsets, light, rim = self.geometry[key]
        # plangen.c / pl_stuff.c step the source pointer backwards for
        # odd axial tilts. Features move opposite to the sampling offset.
        # HD Luna is observed to turn left-to-right like Earth, despite
        # its zero tilt in gensol.c. Keep the actual tilt for projection.
        direction = -1 if name == "Moon" else 1 - 2 * (WORLDS[name].tilt & 1)
        shift = (direction * frame % 240) * size * 3 // 240
        mapped = array("I", (pixels[offset + shift] for offset in offsets))
        result = pygame.image.frombuffer(mapped, (size, size), "RGBA")
        result.blit(light, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        result.blit(rim, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        self.globes[key] = frame, result
        return result
