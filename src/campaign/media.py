"""Image and bitmap font decoding shared by HD slides and communication."""

from contextlib import contextmanager
from io import BytesIO

import pygame

from .content import ContentError


@contextmanager
def campaign_music(audio, module, volume):
    """Borrow the stream for one scene and release it on every exit path."""
    music = pygame.mixer.music if pygame.mixer.get_init() and audio and audio.enabled else None
    if music:
        previous_volume = music.get_volume()
    try:
        if music:
            music.load(BytesIO(module), "ogg" if module.startswith(b"OggS") else "mod")
            music.set_volume(volume)
        yield music
    except (pygame.error, ValueError) as exc:
        raise ContentError(f"Cannot play UQM HD media. {exc}") from exc
    finally:
        if music and pygame.mixer.get_init():
            music.stop()
            music.unload()
            music.set_volume(previous_volume)


def load_png(content, path):
    try:
        return pygame.image.load(BytesIO(content.read(path)), "png")
    except (pygame.error, ValueError) as exc:
        raise ContentError(f"Invalid UQM HD image {path}") from exc


def text_mask(content, font, text, glyphs, *, line_spacing=2):
    """Compose the supplied alpha glyphs at native resolution, centred line by line."""
    if not text.strip():
        raise ContentError("Empty UQM HD caption.")
    lines = []
    for line in text.splitlines():
        row = []
        for char in line:
            path = f"{font}/{ord(char):05x}.png"
            if path not in glyphs:
                glyph = load_png(content, path)
                # The space in slides.fon is an opaque black RGB intensity map.
                if char == " ":
                    glyph = pygame.Surface(glyph.get_size(), pygame.SRCALPHA)
                glyph.fill("white", special_flags=pygame.BLEND_RGB_MAX)
                glyphs[path] = glyph
            row.append(glyphs[path])
        lines.append(row)
    leading = max(g.get_height() for row in lines for g in row) + line_spacing
    widths = [sum(g.get_width() + 1 for g in row) for row in lines]
    mask = pygame.Surface((max(widths), leading * len(lines)), pygame.SRCALPHA)
    for i, row in enumerate(lines):
        x = (mask.get_width() - widths[i]) // 2
        for glyph in row:
            mask.blit(glyph, (x, (i + 1) * leading - glyph.get_height()))
            x += glyph.get_width() + 1
    return mask


def tinted(mask, color):
    surface = mask.copy()
    surface.fill(color, special_flags=pygame.BLEND_RGB_MULT)
    return surface
