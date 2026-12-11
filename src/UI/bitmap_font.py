"""Text in UQM's HD bitmap fonts: one black, alpha-edged picture per
character, named by its code point in hex (00041.png is "A"), each picture
as wide as the character's ink. UQM sets one of its own pixels between
characters (gfxload.c gives each a display width of its picture's plus one);
the HD glyphs are drawn at about two and a half times UQM's, so here that
gap is LETTER_SPACING pixels.

Scaled text is redrawn from the letters' edges rather than stretched. A
glyph's edge alpha is how much of each pixel the letter covers, so a smooth
interpolation of the alpha, cut at one half, traces the letter's outline at
any size; the outline is cut on a grid finer than the size asked, and each
pixel at the size keeps the share of its fine points inside. Stretching the
picture instead smears each edge across as many pixels as the scale. Only
pygame is used: the lightweight build leaves numpy out.

Interpolated linearly, the outline bends at every pixel of the glyph, and
once each is several pixels on screen (the battle countdown draws an 11 by
17 glyph about 190 pixels tall) its edges look wavy. From SMOOTH_FROM_SCALE
on, the alpha is blurred over SMOOTH_RADIUS of a glyph pixel before it is
cut, which rounds the bends into curves and keeps the strokes' weight.
"""

import math
from collections import OrderedDict

import pygame

_TEXT_CACHE_LIMIT = 256
LETTER_SPACING = 2
# The fine grid has at least this many points a side for each pixel of the
# size asked.
_SUPERSAMPLE = 4
# Text scaled this much or more has its outline smoothed, by a blur this
# share of a glyph pixel wide.
SMOOTH_FROM_SCALE = 4
SMOOTH_RADIUS = 0.6
_WHITE = (255, 255, 255, 255)
_CLEAR = (255, 255, 255, 0)


def outline_scaled(surface, size):
    """surface's alpha redrawn in white at size from the outline it traces."""
    width, height = surface.get_size()
    scale = max(size[0] / width, size[1] / height)
    smooth = scale >= SMOOTH_FROM_SCALE
    # Each pixel becomes k by k fine points, k odd, interpolated linearly
    # between the pixels' centres. smoothscale puts its output pixel i at
    # source x = i * (w - 1) / n, off centre and stretching narrow text, so
    # it enlarges the surface with clear pixels added all round (one, or
    # two to blur into) to k * (w + 2 * pad - 1) by k * (h + 2 * pad - 1),
    # and the fine grid starts (k + 1) / 2 + k * (pad - 1) in: there i is
    # at x = (i + 1/2) / k - 1/2, as it should be.
    k = 2 * math.ceil(_SUPERSAMPLE * scale / 2) + 1
    pad = 2 if smooth else 1
    padded = pygame.Surface((width + 2 * pad, height + 2 * pad), pygame.SRCALPHA)
    padded.fill(_CLEAR)
    padded.blit(surface, (pad, pad))
    enlarged = pygame.transform.smoothscale(
        padded, (k * (width + 2 * pad - 1), k * (height + 2 * pad - 1))
    )
    if smooth:
        enlarged = pygame.transform.gaussian_blur(enlarged, max(1, round(SMOOTH_RADIUS * k)))
    start = (k + 1) // 2 + k * (pad - 1)
    fine = enlarged.subsurface((start, start, k * width, k * height))
    inside = pygame.mask.from_surface(fine, 127).to_surface(setcolor=_WHITE, unsetcolor=_CLEAR)
    # Shrinking averages the fine points, but rounds a pixel wholly inside
    # a little short of opaque: make those opaque again.
    scaled = pygame.transform.smoothscale(inside, size)
    pygame.mask.from_surface(scaled, 249).to_surface(scaled, setcolor=_WHITE, unsetcolor=None)
    return scaled


# The HD StarCon set draws its full stop and comma halfway up the letters,
# where UQM's own StarCon sets them on the line the capitals stand on, the
# comma's tail just below: how many pixels below the line each ends.
STARCON_ON_THE_LINE = {".": 0, ",": 1}


def seated_on_the_line(glyphs, below_the_line):
    """glyphs with each character in below_the_line moved down so its ink
    ends that many pixels below the line the capital H stands on."""
    capital = glyphs.get("H")
    if capital is None:
        return dict(glyphs)
    line = capital.get_bounding_rect().bottom
    seated = dict(glyphs)
    for char, below in below_the_line.items():
        glyph = glyphs.get(char)
        ink = glyph.get_bounding_rect() if glyph is not None else None
        if not ink:
            continue
        moved = pygame.Surface(glyph.get_size(), pygame.SRCALPHA)
        moved.blit(glyph, (0, line + below - ink.bottom))
        seated[char] = moved
    return seated


class BitmapFont:
    def __init__(self, glyphs, spacing=LETTER_SPACING):
        self.glyphs = dict(glyphs)
        self.spacing = spacing
        # The letters' height: a few symbols in the fonts stand taller.
        capital = self.glyphs.get("H")
        self.height = capital.get_height() if capital else max(
            (glyph.get_height() for glyph in self.glyphs.values()), default=0
        )
        self._texts = OrderedDict()

    def _glyph(self, char):
        return self.glyphs.get(char) or self.glyphs.get("?")

    def width(self, text):
        """The text's width at the font's own size, a gap between each
        character and the next."""
        widths = [glyph.get_width() for glyph in map(self._glyph, text) if glyph]
        return sum(widths) + self.spacing * max(0, len(widths) - 1)

    def render(self, text, colour, scale=1.0, outline_colour=None):
        """The text in colour, scaled, and edged one pixel all round in
        outline_colour when one is given."""
        key = (text, tuple(colour), scale, outline_colour and tuple(outline_colour))
        surface = self._texts.get(key)
        if surface is not None:
            self._texts.move_to_end(key)
            return surface
        shape = self._shape(text, scale)
        surface = _coloured(shape, colour)
        if outline_colour is not None:
            edge = _coloured(shape, outline_colour)
            outlined = pygame.Surface(
                (surface.get_width() + 2, surface.get_height() + 2), pygame.SRCALPHA
            )
            for dx in (0, 1, 2):
                for dy in (0, 1, 2):
                    if dx != 1 or dy != 1:
                        outlined.blit(edge, (dx, dy))
            outlined.blit(surface, (1, 1))
            surface = outlined
        self._texts[key] = surface
        if len(self._texts) > _TEXT_CACHE_LIMIT:
            self._texts.popitem(last=False)
        return surface

    def capitals(self, scale=1.0, outline=False):
        """Where a capital's ink lies in text rendered at this scale, so
        texts with and without descenders line up."""
        return self.render("H", (255, 255, 255), scale, (0, 0, 0) if outline else None).get_bounding_rect()

    def _shape(self, text, scale):
        """The text in white at the scale, its alpha the letters' coverage."""
        glyphs = [glyph for glyph in map(self._glyph, text) if glyph is not None]
        height = max([self.height] + [glyph.get_height() for glyph in glyphs])
        surface = pygame.Surface((max(1, self.width(text)), max(1, height)), pygame.SRCALPHA)
        x = 0
        for glyph in glyphs:
            surface.blit(glyph, (x, 0))
            x += glyph.get_width() + self.spacing
        # The glyphs are black: keep their alpha and make them white.
        surface.fill((255, 255, 255, 0), special_flags=pygame.BLEND_RGBA_ADD)
        if scale == 1.0:
            return surface
        size = (
            max(1, round(surface.get_width() * scale)),
            max(1, round(surface.get_height() * scale)),
        )
        return outline_scaled(surface, size)


def _coloured(shape, colour):
    """A copy of the white shape in colour."""
    surface = shape.copy()
    surface.fill((*colour[:3], 255), special_flags=pygame.BLEND_RGBA_MULT)
    return surface


class SizedFont:
    """A BitmapFont at one size, standing in for a ``pygame.font.Font``
    with the calls the menus make: render, size, get_height and
    get_linesize. Rendered text is the font's own, cached: draw it, don't
    change it."""

    def __init__(self, font, scale, point_size=None):
        self.font = font
        self.scale = scale
        # The pygame font size this one stands in for, where it has one.
        self.point_size = point_size

    def render(self, text, antialias=True, color=(255, 255, 255), background=None):
        surface = self.font.render(text, color, self.scale)
        if background is None:
            return surface
        filled = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        filled.fill(background)
        filled.blit(surface, (0, 0))
        return filled

    def size(self, text):
        return (max(1, round(self.font.width(text) * self.scale)), self.get_height())

    def get_height(self):
        return max(1, round(self.font.height * self.scale))

    def get_linesize(self):
        # A quarter of the letters' height between lines.
        return round(self.get_height() * 1.25)
