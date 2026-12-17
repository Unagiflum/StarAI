"""The lander's continuous surface readout, based on planets/report.c."""

from bisect import bisect_right
from textwrap import wrap

import pygame

from .media import text_mask, tinted
from .starmap import FIELD


COLUMNS = 40


class SurfaceReport:
    def __init__(self, text):
        self.text = text
        rows = [row for line in text.splitlines() for row in (wrap(line.strip(), COLUMNS) or [""])]
        self.letters = []
        self.times = []
        delay = 0
        for y, row in enumerate(rows):
            left = (COLUMNS - len(row)) // 2 if row.startswith(("----", "!!!!")) else 0
            for x, char in enumerate(row):
                if char == " ":
                    delay += 50
                    continue
                self.letters.append((x + left, y, char))
                self.times.append(delay)
                delay += 500 if char in ".!?" else 300 if char == "," else 50
        self.rows = len(rows)
        self.start = None
        self.visible = 0
        self.printed = 0
        self.layer = None

    @property
    def complete(self):
        return self.visible == len(self.letters)

    def reveal(self):
        self.visible = len(self.letters)

    def update(self, now):
        if self.complete:
            return False
        if self.start is None:
            self.start = now
        previous = self.visible
        self.visible = bisect_right(self.times, now - self.start)
        return self.visible > previous

    def prepare(self, art):
        # Report cells use the green SpaceJunkFrame tile and a fixed
        # character pitch, even though BETA's lander glyph widths vary.
        self.layer = pygame.Surface(FIELD.size)
        self.pitch = min(30, (FIELD.h - 24) // self.rows)
        self.cell = pygame.Rect(0, 0, 24, self.pitch)
        self.cell.x = (FIELD.w - COLUMNS * self.cell.w) // 2
        self.cell.y = (FIELD.h - (FIELD.h - 24) // self.pitch * self.pitch) // 2
        tile = pygame.transform.smoothscale(art.image("graphics.orbitbackground", 18),
                                            self.cell.inflate(-2, -2).size)
        tile.fill((0, 50, 0), special_flags=pygame.BLEND_RGB_MULT)
        for y in range(self.cell.y, FIELD.h - self.pitch + 1, self.pitch):
            for x in range(self.cell.x, self.cell.x + COLUMNS * self.cell.w, self.cell.w):
                self.layer.blit(tile, (x + 1, y + 1))
        font = art.content.lookup("font.lander", "FONTRES")
        glyphs = {}
        self.ink = {}
        for char in {ch for _, _, ch in self.letters}:
            mask = text_mask(art.content, font, char, glyphs)
            scale = self.pitch * 4 / (3 * mask.height)
            image = pygame.transform.smoothscale_by(mask, scale)
            self.ink[char] = tinted(image, (106, 255, 131))

    def draw(self, view):
        if self.layer is None:
            self.prepare(view.art)
        for x, y, char in self.letters[self.printed:self.visible]:
            cell = self.cell.move(x * self.cell.w, y * self.pitch)
            image = self.ink[char]
            self.layer.blit(image, image.get_rect(center=cell.center))
        self.printed = self.visible
        view.canvas.blit(self.layer, FIELD)
