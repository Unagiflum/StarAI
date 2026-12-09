"""A popup chart of a pilot's results over its training, drawn over a screen
that keeps running beneath it, like ``ConfirmDialog``.

Each result is a dot at its iteration, with its margin as an error bar when
it has one, coloured as the training screen colours results: green when
clearly better, red when clearly worse, else neutral. The axes fit the
results, and the value axis always reaches zero, the line between doing
better and worse. The playable pilot's dot is ringed. Hovering a dot shows its numbers. Escape, Close or a click outside
the chart closes it.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

import pygame
import pygame.gfxdraw

from src.UI import ui, ui_button

SCRIM_ALPHA = 170
PANEL_COLOR = (22, 24, 34)
PANEL_BORDER_COLOR = (85, 90, 115)
SHADOW = (0, 0, 0, 120)
SHADOW_OFFSET = 8
# Recessive structure; results coloured as the training screen colours
# them: clearly better, clearly worse (the margin clear of zero), or not
# clear; the playable pilot's ring in the screen's heading yellow.
GRID_COLOR = (45, 48, 64)
AXIS_COLOR = (95, 100, 125)
ZERO_COLOR = (175, 178, 195)
GUIDE_COLOR = (120, 125, 150)
BETTER_COLOR = (110, 215, 120)
WORSE_COLOR = (235, 95, 95)
UNCLEAR_COLOR = (150, 165, 200)
TRAIL_COLOR = (80, 88, 115)
PLAYABLE_COLOR = (255, 255, 0)
HOVER_COLOR = ui.WHITE
# Bars in their dot's colour, this much darker.
BAR_SHADE = 0.7
DOT_RADIUS = 5
HOVER_RADIUS = 7
PLAYABLE_RADIUS = 10
CAP_HALF = 4
# A dot answers the mouse this far away, in pixels.
HIT_RADIUS = 12
TICKS = 6
PAD = 28
# Room under the title and summary for this many lines of notes.
NOTE_LINES = 2
PLAYABLE_LABEL = "Flown in the game"
KEYS = {
    True: (("Clearly better", BETTER_COLOR), ("Not clear", UNCLEAR_COLOR), ("Clearly worse", WORSE_COLOR)),
    False: (("Better", BETTER_COLOR), ("Worse", WORSE_COLOR)),
}


def nice_ticks(low: float, high: float, count: int = TICKS, *, whole: bool = False) -> list[float]:
    """About ``count`` evenly spaced round values from ``low`` to ``high``
    (steps of 1, 2, 2.5 or 5 times a power of ten; whole numbers with
    ``whole``)."""

    span = high - low
    if span <= 0 or not math.isfinite(span):
        return [low]
    rough = span / max(1, count)
    power = 10 ** math.floor(math.log10(rough))
    step = next(
        (power * factor for factor in (1, 2, 2.5, 5, 10) if power * factor >= rough),
        power * 10,
    )
    if whole:
        step = max(1, round(step))
    index = math.ceil(low / step - 1e-9)
    ticks = []
    while index * step <= high + step * 1e-9:
        ticks.append(round(index * step, 10) + 0.0)
        index += 1
    return ticks


def value_range(points: Sequence[tuple]) -> tuple[float, float]:
    """The value axis for ``points`` ((iteration, value[, margin])): every
    value and its margin, and zero, with a little room beyond."""

    lows = [0.0] + [point[1] - (point[2] if len(point) > 2 else 0.0) for point in points]
    highs = [0.0] + [point[1] + (point[2] if len(point) > 2 else 0.0) for point in points]
    low, high = min(lows), max(highs)
    if high - low < 1e-6:
        low, high = low - 0.5, high + 0.5
    room = (high - low) * 0.08
    return low - room, high + room


def iteration_range(points: Sequence[tuple]) -> tuple[float, float]:
    """The iteration axis for ``points``, with room beyond the first and
    last so their dots aren't on the edge."""

    iterations = [point[0] for point in points] or [0]
    low, high = min(iterations), max(iterations)
    room = max(1.0, (high - low) * 0.04) if high > low else 5.0
    return low - room, high + room


def _format_value(value: float) -> str:
    return f"{value:+.2f}" if value else "0"


def verdict(point) -> bool | None:
    """Whether a result is clearly better (True), clearly worse (False), or
    not clear (None): a margin reaching past zero, or a result of zero."""

    margin = point[2] if len(point) > 2 else 0.0
    if point[1] == 0 or abs(point[1]) <= margin:
        return None
    return point[1] > 0


def _shaded(color, share):
    return tuple(round(channel * share) for channel in color)


class HistoryChart:
    """A chart of ``points``, each (iteration, value) or (iteration, value,
    margin). ``set_data`` replaces them, so the chart follows training while
    it is open."""

    def __init__(self, screen_rect: pygame.Rect, title: str, font, small, *, value_label: str):
        self.title = title
        self.font = font
        self.small = small
        self.title_font = pygame.font.SysFont(None, round(screen_rect.height * 0.036), bold=True)
        self.value_label = value_label
        self.closed = False
        self.points: tuple = ()
        self.note = ""
        self.playable: int | None = None
        width = min(int(screen_rect.width * 0.72), 1320)
        height = min(int(screen_rect.height * 0.72), 800)
        self.rect = pygame.Rect(0, 0, width, height)
        self.rect.center = screen_rect.center
        line, small_line = font.get_linesize(), small.get_linesize()
        button_height = max(36, int(line * 1.7))
        button_width = max(120, int(width * 0.11))
        self.close_button = ui_button.Button(
            self.rect.right - PAD - button_width, self.rect.bottom - 20 - button_height,
            button_width, button_height, "Close", self.close, ui.MENU_BUTTON_COLOR, ui.MENU_BUTTON_COLOR_HI,
        )
        self.summary_top = self.rect.y + 22 + self.title_font.get_linesize()
        self.note_top = self.summary_top + line + 2
        top = self.note_top + NOTE_LINES * small_line + 22
        bottom = self.close_button.rect.y - 18 - 2 * small_line - 8
        label_room = small.size("+9.99")[0] + small_line + 24
        self.plot = pygame.Rect(self.rect.x + PAD + label_room, top, 0, 0)
        self.plot.width = self.rect.right - PAD - small.size("better")[0] - 14 - self.plot.x
        self.plot.height = max(40, bottom - top)
        self.scrim = pygame.Surface(screen_rect.size, pygame.SRCALPHA)
        self.scrim.fill((0, 0, 0, SCRIM_ALPHA))

    def set_data(self, points: Sequence[tuple], *, note: str = "", playable: int | None = None) -> None:
        self.points = tuple(points)
        self.note = note
        self.playable = playable

    @property
    def margins(self) -> bool:
        return any(len(point) > 2 for point in self.points)

    def close(self) -> None:
        self.closed = True

    def handle_event(self, event, sounds=None) -> None:
        if event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_RETURN, pygame.K_KP_ENTER):
            self.close()
            return
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if not self.rect.collidepoint(event.pos):
                self.close()
                return
            self.close_button.handle_event(event, sounds)

    # ----- geometry -------------------------------------------------------

    def _scales(self):
        x_low, x_high = iteration_range(self.points)
        y_low, y_high = value_range(self.points)
        plot = self.plot

        def x_at(iteration):
            return plot.x + (iteration - x_low) / (x_high - x_low) * plot.width

        def y_at(value):
            return plot.bottom - (value - y_low) / (y_high - y_low) * plot.height

        return (x_low, x_high, x_at), (y_low, y_high, y_at)

    def point_at(self, mouse) -> tuple | None:
        """The result whose dot is nearest ``mouse``, within ``HIT_RADIUS``."""

        if not self.points:
            return None
        (_xl, _xh, x_at), (_yl, _yh, y_at) = self._scales()
        best, nearest = None, HIT_RADIUS ** 2
        for point in self.points:
            distance = (x_at(point[0]) - mouse[0]) ** 2 + (y_at(point[1]) - mouse[1]) ** 2
            if distance <= nearest:
                best, nearest = point, distance
        return best

    def color(self, point):
        """A result's colour, by its ``verdict``."""

        found = verdict(point)
        return UNCLEAR_COLOR if found is None else (BETTER_COLOR if found else WORSE_COLOR)

    def summary(self) -> str:
        """The latest result, and the pilot the game flies."""

        if not self.points:
            return ""
        latest = self.points[-1]
        text = f"Latest {latest[1]:+.2f}"
        if len(latest) > 2:
            text += f" ±{latest[2]:.2f}"
        text += f" at iteration {latest[0]}"
        if self.playable is not None and any(point[0] == self.playable for point in self.points):
            text += f"   ·   the game flies iteration {self.playable}"
        return text

    # ----- drawing --------------------------------------------------------

    def _text(self, surface, font, text, color, **where):
        rendered = font.render(text, True, color)
        surface.blit(rendered, rendered.get_rect(**where))

    @staticmethod
    def _dot(surface, centre, radius, color):
        x, y = round(centre[0]), round(centre[1])
        pygame.gfxdraw.filled_circle(surface, x, y, radius, color)
        pygame.gfxdraw.aacircle(surface, x, y, radius, color)

    @staticmethod
    def _ring(surface, centre, radius, color):
        x, y = round(centre[0]), round(centre[1])
        for r in (radius, radius - 1):
            pygame.gfxdraw.aacircle(surface, x, y, r, color)

    def _draw_panel(self, surface):
        surface.blit(self.scrim, (0, 0))
        shadow = pygame.Surface(self.rect.size, pygame.SRCALPHA)
        pygame.draw.rect(shadow, SHADOW, shadow.get_rect(), border_radius=12)
        surface.blit(shadow, self.rect.move(SHADOW_OFFSET, SHADOW_OFFSET).topleft)
        pygame.draw.rect(surface, PANEL_COLOR, self.rect, border_radius=12)
        pygame.draw.rect(surface, PANEL_BORDER_COLOR, self.rect, 1, border_radius=12)
        left = self.rect.x + PAD
        self._text(surface, self.title_font, self.title, ui.WHITE, topleft=(left, self.rect.y + 18))
        self._text(surface, self.font, self.summary(), ui.WHITE, topleft=(left, self.summary_top))
        y = self.note_top
        for line in self.note.splitlines()[:NOTE_LINES]:
            self._text(surface, self.small, line, ui.LIGHT_GREY, topleft=(left, y))
            y += self.small.get_linesize()

    def draw(self, surface, mouse=None) -> None:
        mouse = pygame.mouse.get_pos() if mouse is None else mouse
        self._draw_panel(surface)
        self.close_button.draw(surface, self.font, mouse)
        if not self.points:
            self._text(surface, self.font, "No results yet.", ui.LIGHT_GREY, center=self.plot.center)
            return
        (x_low, x_high, x_at), (y_low, y_high, y_at) = self._scales()
        plot = self.plot
        # Horizontal grid with the values; the iterations ticked on the axis.
        for value in nice_ticks(y_low, y_high):
            y = round(y_at(value))
            if value:
                pygame.draw.line(surface, GRID_COLOR, (plot.x, y), (plot.right, y), 1)
            self._text(surface, self.small, _format_value(value), ui.LIGHT_GREY, midright=(plot.x - 10, y))
        pygame.draw.line(surface, AXIS_COLOR, plot.bottomleft, plot.bottomright, 1)
        for iteration in nice_ticks(x_low, x_high, whole=True):
            x = round(x_at(iteration))
            pygame.draw.line(surface, AXIS_COLOR, (x, plot.bottom), (x, plot.bottom + 5), 1)
            self._text(surface, self.small, f"{iteration:.0f}", ui.LIGHT_GREY, midtop=(x, plot.bottom + 8))
        zero = round(y_at(0.0))
        pygame.draw.line(surface, ZERO_COLOR, (plot.x, zero), (plot.right, zero), 1)
        self._text(surface, self.small, "better", BETTER_COLOR, bottomleft=(plot.right + 8, zero - 2))
        self._text(surface, self.small, "worse", WORSE_COLOR, topleft=(plot.right + 8, zero + 2))
        self._text(
            surface, self.small, "Iteration", ui.LIGHT_GREY,
            midtop=(plot.centerx, plot.bottom + 10 + self.small.get_linesize()),
        )
        label = pygame.transform.rotate(self.small.render(self.value_label, True, ui.LIGHT_GREY), 90)
        surface.blit(label, label.get_rect(midleft=(self.rect.x + PAD - 6, plot.centery)))
        hovered = self.point_at(mouse) if self.rect.collidepoint(mouse) else None
        clip = surface.get_clip()
        surface.set_clip(plot.inflate(2 * PLAYABLE_RADIUS, 2 * PLAYABLE_RADIUS))
        centres = [(x_at(point[0]), y_at(point[1])) for point in self.points]
        if hovered is not None:
            x = round(x_at(hovered[0]))
            pygame.draw.line(surface, GUIDE_COLOR, (x, plot.y), (x, plot.bottom), 1)
        if len(centres) > 1:
            pygame.draw.aalines(surface, TRAIL_COLOR, False, centres)
        for point, (x, y) in zip(self.points, centres):
            if len(point) > 2 and point[2] > 0:
                color = _shaded(self.color(point), BAR_SHADE)
                top, bottom = y_at(point[1] + point[2]), y_at(point[1] - point[2])
                pygame.draw.line(surface, color, (x, top), (x, bottom), 2)
                pygame.draw.line(surface, color, (x - CAP_HALF, top), (x + CAP_HALF, top), 2)
                pygame.draw.line(surface, color, (x - CAP_HALF, bottom), (x + CAP_HALF, bottom), 2)
        for point, centre in zip(self.points, centres):
            radius = HOVER_RADIUS if point is hovered else DOT_RADIUS
            # A ring of the panel's colour keeps overlapping dots apart.
            self._dot(surface, centre, radius + 2, PANEL_COLOR)
            self._dot(surface, centre, radius, HOVER_COLOR if point is hovered else self.color(point))
            if self.playable is not None and point[0] == self.playable:
                self._ring(surface, centre, PLAYABLE_RADIUS + (radius - DOT_RADIUS), PLAYABLE_COLOR)
        surface.set_clip(clip)
        self._draw_key(surface)
        if hovered is not None:
            anchor = pygame.Rect(0, 0, 2 * HIT_RADIUS, 2 * HIT_RADIUS)
            anchor.center = (round(x_at(hovered[0])), round(y_at(hovered[1])))
            ui.draw_tooltip(surface, self.small, self.point_text(hovered), mouse, anchor)

    def _draw_key(self, surface):
        """What the dots' colours mean, and the playable pilot's ring, left
        of Close."""

        middle = self.close_button.rect.centery
        x = self.rect.x + PAD
        entries = list(KEYS[self.margins])
        playable = self.playable is not None and any(point[0] == self.playable for point in self.points)
        for label, color in entries + ([(PLAYABLE_LABEL, None)] if playable else []):
            if color is None:
                self._ring(surface, (x + PLAYABLE_RADIUS, middle), PLAYABLE_RADIUS, PLAYABLE_COLOR)
                x += 2 * PLAYABLE_RADIUS + 8
            else:
                self._dot(surface, (x + DOT_RADIUS, middle), DOT_RADIUS, color)
                x += 2 * DOT_RADIUS + 8
            rendered = self.small.render(label, True, ui.LIGHT_GREY)
            surface.blit(rendered, rendered.get_rect(midleft=(x, middle)))
            x += rendered.get_width() + 26

    def point_text(self, point) -> str:
        text = f"Iteration {point[0]}: {point[1]:+.2f}"
        if len(point) > 2:
            text += f" ±{point[2]:.2f}"
            found = verdict(point)
            text += {True: ", clearly better", False: ", clearly worse", None: ", not clear"}[found]
        if self.playable is not None and point[0] == self.playable:
            text += "\nThe game flies this pilot."
        return text
