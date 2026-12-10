"""Text in UQM's HD bitmap fonts: one black, alpha-edged picture per
character, named by its code point in hex (00041.png is "A"), each picture
as wide as the character's advance."""

from collections import OrderedDict

import pygame

_TEXT_CACHE_LIMIT = 256


class BitmapFont:
    def __init__(self, glyphs):
        self.glyphs = dict(glyphs)
        # The letters' height: a few symbols in the fonts stand taller.
        capital = self.glyphs.get("H")
        self.height = capital.get_height() if capital else max(
            (glyph.get_height() for glyph in self.glyphs.values()), default=0
        )
        self._texts = OrderedDict()

    def _glyph(self, char):
        return self.glyphs.get(char) or self.glyphs.get("?")

    def width(self, text):
        """The text's width at the font's own size."""
        return sum(glyph.get_width() for glyph in map(self._glyph, text) if glyph)

    def render(self, text, colour, scale=1.0, outline_colour=None):
        """The text in colour, scaled, and edged one pixel all round in
        outline_colour when one is given."""
        key = (text, tuple(colour), scale, outline_colour and tuple(outline_colour))
        surface = self._texts.get(key)
        if surface is not None:
            self._texts.move_to_end(key)
            return surface
        surface = self._painted(text, colour, scale)
        if outline_colour is not None:
            edge = self._painted(text, outline_colour, scale)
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

    def _painted(self, text, colour, scale):
        glyphs = [glyph for glyph in map(self._glyph, text) if glyph is not None]
        height = max([self.height] + [glyph.get_height() for glyph in glyphs])
        surface = pygame.Surface((max(1, self.width(text)), max(1, height)), pygame.SRCALPHA)
        x = 0
        for glyph in glyphs:
            surface.blit(glyph, (x, 0))
            x += glyph.get_width()
        # The glyphs are black: keep their alpha and add the colour.
        surface.fill((*colour[:3], 0), special_flags=pygame.BLEND_RGBA_ADD)
        if scale != 1.0:
            surface = pygame.transform.smoothscale(
                surface,
                (max(1, round(surface.get_width() * scale)), max(1, round(surface.get_height() * scale))),
            )
        return surface
