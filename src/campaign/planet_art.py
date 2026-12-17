"""HD campaign globes and stellar animation."""

from array import array
from math import asin, atan2, cos, pi, radians, sin, sqrt, tau
from pathlib import PurePosixPath

import pygame

from .content import ContentError
from .lander import ZOOM
from .media import load_png
from .rings import composite
from .sol import WORLDS


def rotation_index(frame, period):
    # Advance surface features by sampling earlier longitudes. Wrap within
    # the current body's strip, including the 32-frame HD sun sequences.
    return -frame % period


def sphere(name, size, width, height, rings=None):
    """Precompute texture addresses and the fixed lighting for one projection."""
    # CreateSphereTiltMap adds the tilt to the screen-space angle.
    tilt = -radians(rings.tilt if rings else WORLDS[name].tilt if name in WORLDS else 0)
    c, s = cos(tilt), sin(tilt)
    opening = radians(rings.opening) if rings else 0
    co, so = cos(opening), sin(opening)
    sun_lat = (-.36*c + .62*s) * co - .69*so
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
            v = y*c - x*s
            south = v*co - z*so
            longitude = .5 + atan2(x*c + y*s, z*co + v*so) / tau
            latitude = .5 + asin(south) / pi
            offsets.append(int(latitude * (height - 1)) * 2 * width + int(longitude * width) % width)
            sun = .69*z - .62*x - .36*y
            level = min(255, int(37 + 275 * max(0, sun) ** .65))
            if rings and sun > 0 and south * sun_lat < 0:
                # Follow sunlight back to its intersection with the ring plane.
                t = -south / sun_lat
                if rings.inner**2 < 1 + 2*t*sun + t*t < rings.outer**2:
                    level = int(level * .68)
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


# Inclination of the cloud bands on screen (clockwise) and elevation of
# the viewpoint, measured on the HD portraits before applying a new axis.
BAND_ANGLES = {
    "purplegas": (15, 12), "greengas": (14.75, 10),
    "greygas": (14.5, 3.5), "violetgas": (14.5, 3.5),
    "bluegas": (-1, 22), "cyangas": (-.5, 19), "yellowgas": (-1, 20),
}


def planet_texture(image, width, height, angles=None):
    """Recover a longitude map from a single HD planet portrait.

    Sample the lit interior of the disc, avoiding its baked-in limb. The
    unseen hemisphere continues the same terrain in reverse at the seam.
    """
    # Stretch each latitude uniformly so a single edge texel doesn't
    # become a horizontal streak when the limb turns towards the viewer.
    half = width // 2
    face = pygame.Surface((half, height), pygame.SRCALPHA)
    cx, cy = image.get_rect().center
    radius = .82 * min(cx, cy)
    if angles:
        tilt, opening = map(radians, angles)
        c, s = cos(tilt), sin(tilt)
        co, so = cos(opening), sin(opening)
        # Sample the illuminated part of each projected parallel. Straight
        # scanlines would bake the original tilt into the rotating texture.
        radius = .98 * min(cx, cy)
        columns = (1.12 * (i + .5) / half - .4 for i in range(half))
        meridians = [(x, sqrt(1 - x*x)) for x in columns]
    for y in range(height):
        lat = pi * ((y + .5) / height - .5)
        if angles:
            south = .86 * sin(lat)
            span = sqrt(1 - south*south)
            for i, (x, z) in enumerate(meridians):
                u, v = span*x, south*co + span*z*so
                source = (round(cx - .5 + radius * (u*c - v*s)), round(cy - .5 + radius * (u*s + v*c)))
                face.set_at((i, y), image.get_at(source))
            continue
        row = round(cy + radius * sin(lat))
        span = max(1, round(radius * cos(lat)))
        band = image.subsurface(cx - span, row, 2 * span, 1)
        face.blit(pygame.transform.smoothscale(band, (half, 1)), (0, y))
    texture = pygame.Surface((width, height))
    reverse = pygame.transform.flip(face, True, False)
    left = width // 4
    texture.blit(face, (left, 0))
    texture.blit(reverse, (left - half, 0))
    texture.blit(reverse, (left + half, 0))
    return texture


class Art:
    def __init__(self, content):
        self.content = content
        self.frames = {}
        self.surface_frames = {}
        self.images = {}
        self.geometry = {}
        self.globes = {}

    def frame_info(self, key, index):
        if key not in self.frames:
            path = self.content.lookup(key, "GFXRES")
            parent = PurePosixPath(path).parent
            self.frames[key] = [(str(parent / fields[0]), fields[3:5])
                                for row in self.content.text(path).splitlines() if (fields := row.split())]
        try:
            return self.frames[key][index]
        except IndexError as exc:
            raise ContentError(f"Missing frame {index} in {key}") from exc

    def image(self, key, index=0):
        path, _ = self.frame_info(key, index)
        if path not in self.images:
            self.images[path] = load_png(self.content, path).convert_alpha()
        return self.images[path]

    def surface_frame(self, kind, index):
        """Use the same HD hotspot and non-transparent pixels for drawing and contact."""
        key = "graphics." + kind
        if (key, index) not in self.surface_frames:
            image = self.image(key, index)
            scale = 4 // self.content.scale
            if scale != 1:
                image = pygame.transform.scale_by(image, scale)
            try:
                x, y = self.frames[key][index][1]
                origin = int(x) * scale, int(y) * scale
            except ValueError as exc:
                raise ContentError(f"Invalid hotspot for frame {index} in {key}") from exc
            self.surface_frames[key, index] = image, origin, pygame.mask.from_surface(image, 0)
        return self.surface_frames[key, index]

    def hazard_overlap(self, heading, offset, kind, index):
        _, (lx, ly), lander = self.surface_frame("lander", heading)
        _, (hx, hy), ground = self.surface_frame(kind, index)
        dx, dy = offset
        return lander.overlap(ground, (round(dx * ZOOM) + lx - hx, round(dy * ZOOM) + ly - hy)) is not None

    def texture(self, name):
        if name == "Charon":
            # HD BETA has a Selenic world portrait but no separate Charon
            # map. Use one longitude map for flight, scans and the lander.
            if name not in self.images:
                self.images[name] = planet_texture(self.image("planet.selenic.large"), 968, 300)
            return self.images[name]
        key = "luna" if name == "Moon" else name.lower()
        return self.image(f"graphics.{key}mask")

    def globe(self, name, size, frame=0, rings=None):
        key = name, size, rings
        if key in self.globes and self.globes[key][0] == frame:
            return self.globes[key][1]
        if size > 146:
            # Keep only one survey projection resident.
            for old in list(self.geometry):
                if old != key and old[1] > 146:
                    del self.geometry[old]
                    del self.globes[old]
        if key not in self.geometry:
            # Repeat each row so longitude wraps with one offset per frame.
            w, h = size * 3, size
            if name in WORLDS:
                texture = pygame.transform.smoothscale(self.texture(name), (w, h))
            elif rings and name in BAND_ANGLES:
                texture = planet_texture(self.image(f"planet.{name}.large"), w, h, BAND_ANGLES[name])
            else:
                disc = self.image(f"planet.{name}.small")
                if name == "redgas":
                    # The red giant's portrait includes rings. Unwrap only
                    # the unobstructed surface below the foreground arc.
                    unit = disc.height / 10
                    disc = disc.subsurface(round(unit * 6), round(unit * 4), round(unit * 4), round(unit * 4))
                texture = planet_texture(disc, w, h)
            strip = pygame.Surface((2*w, h))
            strip.blit(texture, (0, 0))
            strip.blit(texture, (w, 0))
            pixels = memoryview(pygame.image.tobytes(strip, "RGBA")).cast("I")
            self.geometry[key] = pixels, *sphere(name, size, w, h, rings)
        pixels, offsets, light, rim = self.geometry[key]
        # Blend adjacent longitudes before lighting. Small moons move
        # less than one texel per tick, so reuse the two projections.
        width = size * 3
        longitude = rotation_index(frame, 240) * width / 240
        shift = int(longitude)
        alpha = round((longitude - shift) * 255)
        previous = self.globes[key][2] if key in self.globes else {}
        projections = {}
        for column in (shift, (shift + 1) % width):
            if column in previous:
                projections[column] = previous[column]
            else:
                mapped = array("I", (pixels[offset + column] for offset in offsets))
                projections[column] = pygame.image.frombuffer(mapped, (size, size), "RGBA")
            if not alpha:
                break
        result = projections[shift].copy()
        if alpha:
            neighbor = projections[(shift + 1) % width]
            neighbor.set_alpha(alpha)
            result.blit(neighbor, (0, 0))
            neighbor.set_alpha(255)
        result.blit(light, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        result.blit(rim, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        if rings:
            result = composite(result, rings)
        self.globes[key] = frame, result, projections
        return result
