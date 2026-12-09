"""A popup chart of a pilot's results over its training, drawn over a screen
that keeps running beneath it, like ``ConfirmDialog``.

Each result is a dot at its iteration, with its margin as an error bar when
it has one. The axes fit the results, and the value axis always reaches
zero, the line between doing better and worse. The playable pilot's dot is
ringed. Hovering a dot shows its numbers. Escape, Close or a click outside
the chart closes it.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

import pygame

from src.UI import ui, ui_button

SCRIM_ALPHA = 170
PANEL_COLOR = (25, 25, 35)
PANEL_BORDER_COLOR = (190, 190, 190)
# Recessive structure; one hue for the results; the playable pilot's ring
# in the training screen's heading yellow.
GRID_COLOR = (55, 55, 70)
AXIS_COLOR = (120, 120, 135)
ZERO_COLOR = (200, 200, 210)
DOT_COLOR = (110, 175, 255)
BAR_COLOR = (85, 135, 205)
TRAIL_COLOR = (60, 90, 140)
PLAYABLE_COLOR = (255, 255, 0)
HOVER_COLOR = ui.WHITE
# Room under the title for this many lines of notes.
NOTE_LINES = 2
DOT_RADIUS = 5
PLAYABLE_RADIUS = 9
CAP_HALF = 4
# A dot answers the mouse this far away, in pixels.
HIT_RADIUS = 12
TICKS = 6
PLAYABLE_LABEL = "The pilot the game flies"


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


class HistoryChart:
    """A chart of ``points``, each (iteration, value) or (iteration, value,
    margin). ``set_data`` replaces them, so the chart follows training while
    it is open."""

    def __init__(self, screen_rect: pygame.Rect, title: str, font, small, *, value_label: str):
        self.title = title
        self.font = font
        self.small = small
        self.value_label = value_label
        self.closed = False
        self.points: tuple = ()
        self.note = ""
        self.playable: int | None = None
        width = min(int(screen_rect.width * 0.7), 1300)
        height = min(int(screen_rect.height * 0.66), 760)
        self.rect = pygame.Rect(0, 0, width, height)
        self.rect.center = screen_rect.center
        line = font.get_linesize()
        button_height = max(36, int(line * 1.7))
        button_width = max(120, int(width * 0.12))
        self.close_button = ui_button.Button(
            self.rect.right - 24 - button_width, self.rect.bottom - 20 - button_height,
            button_width, button_height, "Close", self.close, ui.MENU_BUTTON_COLOR, ui.MENU_BUTTON_COLOR_HI,
        )
        small_line = small.get_linesize()
        label_room = small.size("+9.99")[0] + small_line + 22
        top = self.rect.y + 24 + line + 6 + NOTE_LINES * small_line + 18
        bottom = self.close_button.rect.y - 16 - 2 * small_line - 6
        self.plot = pygame.Rect(self.rect.x + 24 + label_room, top, 0, 0)
        self.plot.width = self.rect.right - 32 - self.plot.x
        self.plot.height = max(40, bottom - top)
        self.scrim = pygame.Surface(screen_rect.size, pygame.SRCALPHA)
        self.scrim.fill((0, 0, 0, SCRIM_ALPHA))

    def set_data(self, points: Sequence[tuple], *, note: str = "", playable: int | None = None) -> None:
        self.points = tuple(points)
        self.note = note
        self.playable = playable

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

    # ----- drawing --------------------------------------------------------

    def _text(self, surface, font, text, color, **where):
        rendered = font.render(text, True, color)
        surface.blit(rendered, rendered.get_rect(**where))

    def draw(self, surface, mouse=None) -> None:
        mouse = pygame.mouse.get_pos() if mouse is None else mouse
        surface.blit(self.scrim, (0, 0))
        pygame.draw.rect(surface, PANEL_COLOR, self.rect, border_radius=8)
        pygame.draw.rect(surface, PANEL_BORDER_COLOR, self.rect, 3, border_radius=8)
        self._text(surface, self.font, self.title, ui.WHITE, topleft=(self.rect.x + 24, self.rect.y + 20))
        y = self.rect.y + 24 + self.font.get_linesize() + 4
        for line in self.note.splitlines()[:NOTE_LINES]:
            self._text(surface, self.small, line, ui.LIGHT_GREY, topleft=(self.rect.x + 24, y))
            y += self.small.get_linesize()
        self.close_button.draw(surface, self.font, mouse)
        if not self.points:
            self._text(surface, self.font, "No results yet.", ui.LIGHT_GREY, center=self.plot.center)
            return
        (x_low, x_high, x_at), (y_low, y_high, y_at) = self._scales()
        plot = self.plot
        clip = surface.get_clip()
        # Grid and value labels.
        for value in nice_ticks(y_low, y_high):
            y = round(y_at(value))
            pygame.draw.line(surface, GRID_COLOR, (plot.x, y), (plot.right, y), 1)
            self._text(surface, self.small, _format_value(value), ui.LIGHT_GREY, midright=(plot.x - 8, y))
        for iteration in nice_ticks(x_low, x_high, whole=True):
            x = round(x_at(iteration))
            pygame.draw.line(surface, GRID_COLOR, (x, plot.y), (x, plot.bottom), 1)
            self._text(surface, self.small, f"{iteration:.0f}", ui.LIGHT_GREY, midtop=(x, plot.bottom + 6))
        pygame.draw.rect(surface, AXIS_COLOR, plot, 1)
        zero = round(y_at(0.0))
        pygame.draw.line(surface, ZERO_COLOR, (plot.x, zero), (plot.right - 1, zero), 1)
        # Axis titles.
        self._text(
            surface, self.small, "Iteration", ui.LIGHT_GREY,
            midtop=(plot.centerx, plot.bottom + 8 + self.small.get_linesize()),
        )
        label = pygame.transform.rotate(self.small.render(self.value_label, True, ui.LIGHT_GREY), 90)
        surface.blit(label, label.get_rect(midleft=(self.rect.x + 16, plot.centery)))
        surface.set_clip(plot)
        centres = [(x_at(point[0]), y_at(point[1])) for point in self.points]
        if len(centres) > 1:
            pygame.draw.lines(surface, TRAIL_COLOR, False, centres, 1)
        for point, (x, y) in zip(self.points, centres):
            if len(point) > 2 and point[2] > 0:
                top, bottom = y_at(point[1] + point[2]), y_at(point[1] - point[2])
                pygame.draw.line(surface, BAR_COLOR, (x, top), (x, bottom), 2)
                pygame.draw.line(surface, BAR_COLOR, (x - CAP_HALF, top), (x + CAP_HALF, top), 2)
                pygame.draw.line(surface, BAR_COLOR, (x - CAP_HALF, bottom), (x + CAP_HALF, bottom), 2)
        hovered = self.point_at(mouse) if self.rect.collidepoint(mouse) else None
        for point, (x, y) in zip(self.points, centres):
            centre = (round(x), round(y))
            # A ring of the panel's colour keeps overlapping dots apart.
            pygame.draw.circle(surface, PANEL_COLOR, centre, DOT_RADIUS + 2)
            pygame.draw.circle(surface, HOVER_COLOR if point is hovered else DOT_COLOR, centre, DOT_RADIUS)
            if self.playable is not None and point[0] == self.playable:
                pygame.draw.circle(surface, PLAYABLE_COLOR, centre, PLAYABLE_RADIUS, 2)
        surface.set_clip(clip)
        self._draw_key(surface)
        if hovered is not None:
            anchor = pygame.Rect(0, 0, 2 * HIT_RADIUS, 2 * HIT_RADIUS)
            anchor.center = (round(x_at(hovered[0])), round(y_at(hovered[1])))
            ui.draw_tooltip(surface, self.small, self.point_text(hovered), mouse, anchor)

    def _draw_key(self, surface):
        """The playable pilot's ring, named, left of Close."""

        if self.playable is None or not any(point[0] == self.playable for point in self.points):
            return
        middle = self.close_button.rect.centery
        left = self.rect.x + 24 + PLAYABLE_RADIUS
        pygame.draw.circle(surface, PLAYABLE_COLOR, (left, middle), PLAYABLE_RADIUS, 2)
        self._text(surface, self.small, PLAYABLE_LABEL, ui.LIGHT_GREY, midleft=(left + PLAYABLE_RADIUS + 8, middle))

    def point_text(self, point) -> str:
        text = f"Iteration {point[0]}: {point[1]:+.2f}"
        if len(point) > 2:
            text += f" ±{point[2]:.2f}"
        if self.playable is not None and point[0] == self.playable:
            text += "\nThe game flies this pilot."
        return text
