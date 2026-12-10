"""A popup chart of a pilot's results over its training, drawn over a screen
that keeps running beneath it, like ``ConfirmDialog``.

Each result is a dot at its iteration, with its margin as an error bar when
it has one, each coloured by the screen's rule for its own result (the
``color`` given). The axes fit the results, and the value axis always
reaches zero, the line between doing better and worse. The selected
(playable) pilot's dot is ringed, over every dot. Hovering a dot shows its numbers. Escape, Close or a click outside
the chart closes it.

However many results there are, the chart keeps its size: crowded dots
shrink to fit their spacing (``dot_size``), and crowded margins become one
shaded band (``band_layer``) instead of bars.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import functools
import math
import statistics

import pygame

from src.UI import ui, ui_button

SCRIM_ALPHA = 170
# The popup dark grey; the plot itself, inside its axes, black.
PANEL_COLOR = (38, 38, 42)
PLOT_COLOR = (0, 0, 0)
PANEL_BORDER_COLOR = (225, 225, 235)
SHADOW = (0, 0, 0, 120)
SHADOW_OFFSET = 8
# The value lines see-through white: the major ones half seen, and fainter
# ones between them (``minor_step``); the selected pilot's ring in the
# screen's heading yellow.
MAJOR_COLOR = (255, 255, 255, round(0.50 * 255))
MINOR_COLOR = (255, 255, 255, round(0.20 * 255))
# Fainter lines only while they are at least this far apart, in pixels.
MINOR_SPACING = 6
AXIS_COLOR = (215, 215, 225)
GUIDE_COLOR = (170, 170, 180)
# The line joining the dots, smoothed and opaque, over the value lines and
# the zero line, edged in black, running under the dots but stopping
# ``TRAIL_GAP`` short of the selected pilot's ring.
TRAIL_COLOR = (150, 200, 255)
TRAIL_WIDTH = 4
TRAIL_BORDER = 1
TRAIL_GAP = 3
# The line is drawn this many times larger, then shrunk smoothly.
TRAIL_SUPERSAMPLE = 3
# The zero line, between doing better and worse.
ZERO_COLOR = (255, 255, 0)
ZERO_WIDTH = 3
PLAYABLE_COLOR = (255, 255, 0)
DOT_COLOR = ui.WHITE
# Error bars: solid, edged in black, without caps, stopping short of their
# dot.
BAR_WIDTH = 6
BAR_BORDER = 1
BAR_GAP = 3
DOT_RADIUS = 7
HOVER_RADIUS = 9
# The black edge round each dot, keeping overlapping dots apart.
DOT_BORDER = 2
PLAYABLE_RADIUS = 14
PLAYABLE_WIDTH = 2
# Dots and rings are drawn this many times larger, then shrunk smoothly.
DOT_SUPERSAMPLE = 4
# Dots closer than they are wide shrink to fit their spacing, with a thinner
# black edge, down to this radius; past that they overlap.
MIN_DOT_RADIUS = 2
THIN_BORDER = 1
# Dots closer than this, in pixels, have their margins drawn as one shaded
# band in the line's colour, edged a little brighter, instead of bars.
BAND_SPACING = 12
# Dots closer than this overlap even at their least, and the joining line
# would only scribble between them: it is left out, and the dots alone show
# the trend.
TRAIL_SPACING = 2 * (MIN_DOT_RADIUS + THIN_BORDER)
BAND_ALPHA = round(0.25 * 255)
BAND_EDGE_ALPHA = round(0.55 * 255)
# A dot answers the mouse this far away, in pixels.
HIT_RADIUS = 14
TICKS = 6
PAD = 28
# Room under the title and summary for this many lines of notes.
NOTE_LINES = 2
PLAYABLE_LABEL = "Pilot Selected"


def nice_step(span: float, count: int = TICKS, *, whole: bool = False) -> float:
    """A round step giving about ``count`` steps across ``span``: 1, 2, 2.5
    or 5 times a power of ten (a whole number with ``whole``)."""

    if span <= 0 or not math.isfinite(span):
        return 1.0
    rough = span / max(1, count)
    power = 10 ** math.floor(math.log10(rough))
    step = next((power * factor for factor in (1, 2, 2.5, 5) if power * factor >= rough), power * 10)
    return max(1, round(step)) if whole else step


def minor_step(step: float) -> float:
    """The fainter lines' step between major lines ``step`` apart: quarters
    of a step of 2 (times a power of ten), else fifths."""

    leading = step / 10 ** math.floor(math.log10(step) + 1e-9)
    return step / 4 if abs(leading - 2) < 1e-6 else step / 5


def nice_ticks(
    low: float, high: float, count: int = TICKS, *, whole: bool = False, step: float | None = None
) -> list[float]:
    """Evenly spaced round values from ``low`` to ``high``: every ``step``,
    or about ``count`` of them (``nice_step``)."""

    span = high - low
    if span <= 0 or not math.isfinite(span):
        return [low]
    step = step or nice_step(span, count, whole=whole)
    index = math.ceil(low / step - 1e-9)
    ticks = []
    while index * step <= high + step * 1e-9:
        ticks.append(round(index * step, 10) + 0.0)
        index += 1
    return ticks


def value_range(points: Sequence[tuple]) -> tuple[float, float, float]:
    """The value axis for ``points`` ((iteration, value[, margin])): from a
    major line to a major line, taking in every value, its margin, and zero;
    and the major lines' step."""

    lows = [0.0] + [point[1] - (point[2] if len(point) > 2 else 0.0) for point in points]
    highs = [0.0] + [point[1] + (point[2] if len(point) > 2 else 0.0) for point in points]
    low, high = min(lows), max(highs)
    if high - low < 1e-6:
        low, high = low - 0.5, high + 0.5
    step = nice_step(high - low)
    low = round(math.floor(low / step + 1e-9) * step, 10) + 0.0
    high = round(math.ceil(high / step - 1e-9) * step, 10) + 0.0
    return low, high, step


def iteration_range(points: Sequence[tuple]) -> tuple[float, float]:
    """The iteration axis for ``points``, with room beyond the first and
    last so their dots aren't on the edge."""

    iterations = [point[0] for point in points] or [0]
    low, high = min(iterations), max(iterations)
    room = max(1.0, (high - low) * 0.04) if high > low else 5.0
    return low - room, high + room


def _format_value(value: float) -> str:
    return f"{value:+.2f}" if value else "0"


@functools.lru_cache(maxsize=64)
def circle_sprite(radius: int, color: tuple, *, border: int = 0, width: int = 0) -> pygame.Surface:
    """A smoothed circle centred on the sprite's middle pixel: a disc of
    ``color`` edged by ``border`` pixels of black, or with ``width`` a ring
    of that width, ``radius`` its outside. Drawn ``DOT_SUPERSAMPLE`` times
    larger and shrunk smoothly; its clear pixels carry the colour of the
    edge they fade from, so the edges don't darken."""

    scale = DOT_SUPERSAMPLE
    outer = radius + border
    size = 2 * outer + 3
    large = pygame.Surface((size * scale, size * scale), pygame.SRCALPHA)
    large.fill((0, 0, 0, 0) if border else (*color, 0))
    centre = (size * scale // 2, size * scale // 2)
    if border:
        pygame.draw.circle(large, (0, 0, 0, 255), centre, outer * scale)
    pygame.draw.circle(large, (*color, 255), centre, radius * scale, width * scale)
    return pygame.transform.smoothscale(large, (size, size))


def dot_spacing(xs: Sequence[float]) -> float:
    """The usual distance between neighbouring dots at ``xs``, in pixels:
    the median gap, so a few close or far pairs don't decide it; infinite
    for one dot."""

    gaps = [b - a for a, b in zip(xs, xs[1:])]
    return statistics.median(gaps) if gaps else math.inf


def dot_size(spacing: float) -> tuple[int, int]:
    """The dots' (radius, black edge) for dots ``spacing`` pixels apart:
    full size while they don't touch, else shrunk to fit with a thinner
    edge, no smaller than ``MIN_DOT_RADIUS``."""

    full = DOT_RADIUS + DOT_BORDER
    if spacing >= 2 * full:
        return DOT_RADIUS, DOT_BORDER
    return max(MIN_DOT_RADIUS, math.floor(spacing / 2) - THIN_BORDER), THIN_BORDER


def margin_runs(points: Sequence[tuple]) -> list[list[tuple]]:
    """``points`` with margins, in runs of neighbours: a result without one
    breaks the band."""

    runs, run = [], []
    for point in points:
        if len(point) > 2 and point[2] > 0:
            run.append(point)
        elif run:
            runs.append(run)
            run = []
    if run:
        runs.append(run)
    return runs


def band_layer(area: pygame.Rect, runs) -> pygame.Surface:
    """The margins as one see-through band over ``area``: ``runs`` are lists
    of (x, top, bottom) in screen pixels, each a shape from its tops along
    and its bottoms back, edged a little brighter (a run of one, a bar).
    Drawn ``TRAIL_SUPERSAMPLE`` times larger, then shrunk smoothly."""

    scale = TRAIL_SUPERSAMPLE
    large = pygame.Surface((area.width * scale, area.height * scale), pygame.SRCALPHA)
    large.fill((*TRAIL_COLOR, 0))
    for run in runs:
        tops = [((x - area.x) * scale, (top - area.y) * scale) for x, top, _bottom in run]
        bottoms = [((x - area.x) * scale, (bottom - area.y) * scale) for x, _top, bottom in run]
        if len(run) == 1:
            (x, top), (_x, bottom) = tops[0], bottoms[0]
            half = BAR_WIDTH * scale / 2
            pygame.draw.rect(large, (*TRAIL_COLOR, BAND_ALPHA), pygame.Rect(x - half, top, 2 * half, bottom - top))
            continue
        pygame.draw.polygon(large, (*TRAIL_COLOR, BAND_ALPHA), tops + bottoms[::-1])
        for edge in (tops, bottoms):
            pygame.draw.lines(large, (*TRAIL_COLOR, BAND_EDGE_ALPHA), False, edge, scale)
    return pygame.transform.smoothscale(large, area.size)


def dot_clearance(ringed: bool = False) -> float:
    """How far short of a dot's centre the joining line stops: at the
    centre, under the dot, unless the dot is the selected pilot's
    (``ringed``), then ``TRAIL_GAP`` past its ring at its hovered size."""

    if not ringed:
        return 0.0
    return PLAYABLE_RADIUS + (HOVER_RADIUS - DOT_RADIUS) + TRAIL_GAP


def _capsule(surface, color, start, end, width):
    """A straight piece ``width`` wide from ``start`` to ``end``, with round ends."""

    (x1, y1), (x2, y2) = start, end
    length = math.hypot(x2 - x1, y2 - y1)
    half = width / 2
    if length > 0:
        nx, ny = -(y2 - y1) / length * half, (x2 - x1) / length * half
        pygame.draw.polygon(surface, color, [(x1 + nx, y1 + ny), (x2 + nx, y2 + ny), (x2 - nx, y2 - ny), (x1 - nx, y1 - ny)])
    pygame.draw.circle(surface, color, start, half)
    pygame.draw.circle(surface, color, end, half)


def trail_pieces(centres, clearances) -> list[tuple]:
    """The joining line's pieces, (start, end): one between each pair of
    neighbouring dots, stopping each dot's clearance short of it; none
    where the dots are too close for a piece between them."""

    pieces = []
    for (a, gap_a), (b, gap_b) in zip(zip(centres, clearances), zip(centres[1:], clearances[1:])):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        if length <= gap_a + gap_b:
            continue
        ux, uy = dx / length, dy / length
        pieces.append(((a[0] + ux * gap_a, a[1] + uy * gap_a), (b[0] - ux * gap_b, b[1] - uy * gap_b)))
    return pieces


def trail_layer(area: pygame.Rect, centres, clearances=None) -> pygame.Surface:
    """The line joining ``centres`` over ``area``, in pieces between the
    dots, stopping short of the ringed one (``trail_pieces``; ``clearances``
    default to an unringed dot's), edged in ``TRAIL_BORDER`` pixels of black: drawn solid
    ``TRAIL_SUPERSAMPLE`` times larger with round ends, then shrunk
    smoothly, which smooths its edges; opaque inside."""

    if clearances is None:
        clearances = [dot_clearance()] * len(centres)
    scale = TRAIL_SUPERSAMPLE
    large = pygame.Surface((area.width * scale, area.height * scale), pygame.SRCALPHA)
    large.fill((0, 0, 0, 0))
    pieces = [
        tuple(((x - area.x) * scale, (y - area.y) * scale) for x, y in piece)
        for piece in trail_pieces(list(centres), list(clearances))
    ]
    width = TRAIL_WIDTH * scale
    for start, end in pieces:
        _capsule(large, (0, 0, 0, 255), start, end, width + 2 * TRAIL_BORDER * scale)
    for start, end in pieces:
        _capsule(large, (*TRAIL_COLOR, 255), start, end, width)
    return pygame.transform.smoothscale(large, area.size)


class HistoryChart:
    """A chart of ``points``, each (iteration, value) or (iteration, value,
    margin). ``set_data`` replaces them, so the chart follows training while
    it is open."""

    def __init__(
        self, screen_rect: pygame.Rect, title: str, font, small, *, value_label: str,
        color: Callable[[tuple], tuple] = lambda _point: DOT_COLOR,
    ):
        self.title = title
        self.color = color
        self.font = font
        self.small = small
        self.title_font = pygame.font.SysFont(None, round(screen_rect.height * 0.036), bold=True)
        self.value_label = value_label
        self.closed = False
        self.points: tuple = ()
        self.note = ""
        self.playable: int | None = None
        # The smoothed joining line, the margins' band and the dots, each
        # kept until the dots move: (key, layer).
        self._trail = None
        self._band = None
        self._dots = None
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
        self.plot.width = self.rect.right - PAD - self.plot.x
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
        y_low, y_high, self.value_step = value_range(self.points)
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
            text += f"   ·   {PLAYABLE_LABEL}: iteration {self.playable}"
        return text

    # ----- drawing --------------------------------------------------------

    def _text(self, surface, font, text, color, **where):
        rendered = font.render(text, True, color)
        surface.blit(rendered, rendered.get_rect(**where))

    @staticmethod
    def _sprite(surface, centre, sprite):
        half = sprite.get_width() // 2
        surface.blit(sprite, (round(centre[0]) - half, round(centre[1]) - half))

    def _dot(self, surface, centre, radius, color, border=DOT_BORDER):
        self._sprite(surface, centre, circle_sprite(radius, tuple(color[:3]), border=border))

    def _ring(self, surface, centre, radius, color):
        self._sprite(surface, centre, circle_sprite(radius, tuple(color[:3]), width=PLAYABLE_WIDTH))

    def _draw_bar(self, surface, point, centre, radius, y_at, border=DOT_BORDER):
        """``point``'s error bar, in two pieces either side of its dot,
        stopping ``BAR_GAP`` short of the dot's edge, each edged in black."""

        x, y = centre
        left = round(x - BAR_WIDTH / 2)
        clear = radius + border + BAR_GAP
        color = self.color(point)[:3]
        for start, end in ((y_at(point[1] + point[2]), y - clear), (y + clear, y_at(point[1] - point[2]))):
            top, bottom = round(start), round(end)
            if bottom <= top:
                continue
            bar = pygame.Rect(left, top, BAR_WIDTH, bottom - top)
            pygame.draw.rect(surface, PLOT_COLOR, bar.inflate(2 * BAR_BORDER, 2 * BAR_BORDER))
            pygame.draw.rect(surface, color, bar)

    def _draw_trail(self, surface, area, centres):
        """The line joining the dots, ``TRAIL_WIDTH`` wide, smoothed,
        opaque and edged in black, clear of the selected pilot's ring (``trail_layer``), kept until the dots or the ring move.
        Drawn after the value lines and the zero line, so it covers them."""

        clearances = tuple(dot_clearance(point[0] == self.playable) for point in self.points)
        key = (tuple(area), tuple((round(x, 1), round(y, 1)) for x, y in centres), clearances)
        if self._trail is None or self._trail[0] != key:
            self._trail = key, trail_layer(area, centres, clearances)
        surface.blit(self._trail[1], area.topleft)

    def _draw_band(self, surface, area, x_at, y_at):
        """The margins as one shaded band (``band_layer``), kept until the
        dots move."""

        key = (tuple(area), self.points)
        if self._band is None or self._band[0] != key:
            runs = [
                [(x_at(point[0]), y_at(point[1] + point[2]), y_at(point[1] - point[2])) for point in run]
                for run in margin_runs(self.points)
            ]
            self._band = key, band_layer(area, runs)
        surface.blit(self._band[1], area.topleft)

    def _draw_dots(self, surface, area, centres, radius, border):
        """Every dot at ``radius`` with a ``border`` black edge, in order,
        drawn once into a layer kept until the dots move: their colours
        vary with their results, too many to keep a sprite of each."""

        key = (tuple(area), self.points, radius, border)
        if self._dots is None or self._dots[0] != key:
            layer = pygame.Surface(area.size, pygame.SRCALPHA)
            layer.fill((0, 0, 0, 0))
            for point, (x, y) in zip(self.points, centres):
                self._dot(layer, (x - area.x, y - area.y), radius, self.color(point), border)
            self._dots = key, layer
        surface.blit(self._dots[1], area.topleft)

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
        pygame.draw.rect(surface, PLOT_COLOR, plot)
        # Value lines, see-through: fainter ones between the major ones,
        # which have their values; the iterations ticked on the axis.
        majors = nice_ticks(y_low, y_high, step=self.value_step)
        minor = minor_step(self.value_step)
        lines = pygame.Surface(plot.size, pygame.SRCALPHA)
        if y_at(0.0) - y_at(minor) >= MINOR_SPACING:
            index = math.ceil(y_low / minor - 1e-9)
            while index * minor <= y_high + minor * 1e-9:
                value = index * minor
                if all(abs(value - major) > minor * 1e-6 for major in majors):
                    y = round(y_at(value)) - plot.y
                    pygame.draw.line(lines, MINOR_COLOR, (0, y), (plot.width, y), 1)
                index += 1
        for value in majors:
            y = round(y_at(value))
            pygame.draw.line(lines, MAJOR_COLOR, (0, y - plot.y), (plot.width, y - plot.y), 1)
            self._text(surface, self.small, _format_value(value), ui.LIGHT_GREY, midright=(plot.x - 10, y))
        surface.blit(lines, plot.topleft)
        # The axes, and a border along the top and right.
        pygame.draw.rect(surface, AXIS_COLOR, plot, 1)
        zero = round(y_at(0.0))
        pygame.draw.line(surface, ZERO_COLOR, (plot.x, zero), (plot.right - 1, zero), ZERO_WIDTH)
        for iteration in nice_ticks(x_low, x_high, whole=True):
            x = round(x_at(iteration))
            pygame.draw.line(surface, AXIS_COLOR, (x, plot.bottom), (x, plot.bottom + 5), 1)
            self._text(surface, self.small, f"{iteration:.0f}", ui.LIGHT_GREY, midtop=(x, plot.bottom + 8))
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
        area = plot.inflate(4 * PLAYABLE_RADIUS, 4 * PLAYABLE_RADIUS)
        # Crowded dots shrink to fit, and their margins become a band.
        spacing = dot_spacing([x for x, _y in centres])
        radius, border = dot_size(spacing)
        grown = HOVER_RADIUS - DOT_RADIUS
        crowded = spacing < BAND_SPACING
        if crowded:
            self._draw_band(surface, area, x_at, y_at)
        if len(centres) > 1 and spacing >= TRAIL_SPACING:
            self._draw_trail(surface, area, centres)
        if not crowded:
            for point, centre in zip(self.points, centres):
                if len(point) > 2 and point[2] > 0:
                    size = radius + grown if point is hovered else radius
                    self._draw_bar(surface, point, centre, size, y_at, border)
        self._draw_dots(surface, area, centres, radius, border)
        # The hovered dot, grown, over its neighbours; the ring over all.
        ringed = None
        for point, centre in zip(self.points, centres):
            if point is hovered:
                self._dot(surface, centre, radius + grown, self.color(point), border)
            if self.playable is not None and point[0] == self.playable:
                ringed = centre, PLAYABLE_RADIUS + (grown if point is hovered else 0)
        if ringed is not None:
            self._ring(surface, ringed[0], ringed[1], PLAYABLE_COLOR)
        surface.set_clip(clip)
        self._draw_key(surface)
        if hovered is not None:
            anchor = pygame.Rect(0, 0, 2 * HIT_RADIUS, 2 * HIT_RADIUS)
            anchor.center = (round(x_at(hovered[0])), round(y_at(hovered[1])))
            ui.draw_tooltip(surface, self.small, self.point_text(hovered), mouse, anchor)

    def _draw_key(self, surface):
        """The selected pilot's ring, named, left of Close."""

        if self.playable is None or not any(point[0] == self.playable for point in self.points):
            return
        middle = self.close_button.rect.centery
        left = self.rect.x + PAD + PLAYABLE_RADIUS
        self._ring(surface, (left, middle), PLAYABLE_RADIUS, PLAYABLE_COLOR)
        self._text(surface, self.small, PLAYABLE_LABEL, ui.LIGHT_GREY, midleft=(left + PLAYABLE_RADIUS + 8, middle))

    def point_text(self, point) -> str:
        text = f"Iteration {point[0]}: {point[1]:+.2f}"
        if len(point) > 2:
            text += f" ±{point[2]:.2f}"
        if self.playable is not None and point[0] == self.playable:
            text += "\n" + PLAYABLE_LABEL
        return text
