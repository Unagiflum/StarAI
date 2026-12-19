"""A popup chart of a pilot's results over its training, drawn over a screen
that keeps running beneath it, like ``ConfirmDialog``.

Each result is a dot at its iteration, with its margin as an error bar when
it has one, each coloured by the screen's rule for its own result (the
``color`` given), and a line joins the dots in order. The iterations run
from 0 to the ship's current one; the value axis runs between major lines,
always reaching zero, the line between doing better and worse, and far
enough that no dot crosses the border. The selected (playable) pilot's dot
sits on a yellow disc, drawn over the other dots. Hovering a dot shows its
numbers. Escape, Close or a click outside the chart closes it.

The chart opens showing every result. The zoom slider stretches the
iterations, and the scroll bar under them (or the mouse wheel over the
chart) moves along them; scrolled to the newest results, the view follows
them as training adds more.

The dashed coded reference sits behind the joining line, error bars and
dots. The selected pilot's disc and dot sit on top. Crowded dots shrink
to fit their spacing (``dot_size``), no smaller than ``MIN_DOT_RADIUS``, and
the bars with them; the line is left out until they are well apart
(``lined``). Zooming in spreads them out again.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import functools
import math
import statistics

import pygame

from src.UI import menu_keys, ui, ui_button, ui_slider
from src.UI.window_focus import WindowFocus

SCRIM_ALPHA = 170
# The popup dark grey; the plot itself, inside its axes, black.
PANEL_COLOR = (38, 38, 42)
PLOT_COLOR = (0, 0, 0)
PANEL_BORDER_COLOR = (225, 225, 235)
SHADOW = (0, 0, 0, 120)
SHADOW_OFFSET = 8
# The value lines see-through white: the major ones half seen, and fainter
# ones between them (``minor_step``).
MAJOR_COLOR = (255, 255, 255, round(0.50 * 255))
MINOR_COLOR = (255, 255, 255, round(0.20 * 255))
# Fainter lines only while they are at least this far apart, in pixels.
MINOR_SPACING = 6
AXIS_COLOR = (215, 215, 225)
GUIDE_COLOR = (170, 170, 180)
# The zero line, between doing better and worse, under the line and dots.
ZERO_COLOR = (255, 0, 0)
ZERO_WIDTH = 3
REFERENCE_COLOR = (255, 175, 80)
REFERENCE_DASH = 12
REFERENCE_GAP = 7
REFERENCE_WIDTH = 2
BORDER_COLOR = (0, 0, 0)
# The line joining the dots: straight pieces from centre to centre, this
# share of a dot's width, edged in black; left out while the dots are
# crowded, closer than ``LINE_SPACING`` dot widths apart.
LINE_COLOR = (150, 200, 255)
LINE_SHARE = 0.3
MIN_LINE_WIDTH = 1
LINE_BORDER = 1
LINE_SPACING = 2
# Error bars: in their dot's colour, edged in black, this share of a dot's
# radius, an odd number of pixels so they sit square on their dot's middle.
BAR_SHARE = 0.6
MIN_BAR_WIDTH = 1
BAR_BORDER = 1
DOT_COLOR = ui.WHITE
# Dots: their radius inside a black edge, which keeps overlapping dots apart.
DOT_RADIUS = 5
DOT_BORDER = 1
# Dots closer than they are wide shrink to fit their spacing, with a thinner
# black edge, down to this radius; past that they overlap.
MIN_DOT_RADIUS = 3
THIN_BORDER = 1
# The hovered dot grows by this much.
HOVER_GROWTH = 2
# The selected pilot's disc, under its dot: half as wide again as the dot,
# and always showing at least ``SELECTED_RIM`` pixels of yellow past the
# dot's black edge, edged in black itself.
SELECTED_COLOR = (255, 255, 0)
SELECTED_SCALE = 1.5
SELECTED_RIM = 2
# The line and bars are drawn this many times larger, then shrunk smoothly;
# dots and discs likewise, as sprites.
SUPERSAMPLE = 3
DOT_SUPERSAMPLE = 4
# A dot answers the mouse this far away, in pixels.
HIT_RADIUS = 14
TICKS = 6
PAD = 28
# Room under the title and summary for this many lines of notes.
NOTE_LINES = 2
PLAYABLE_LABEL = "Pilot Selected"
# How far the zoom slider goes: up to the first of these at which the dots
# are, as usual, ``ZOOM_SPACING`` pixels apart.
ZOOM_LEVELS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
ZOOM_SPACING = 4 * (DOT_RADIUS + DOT_BORDER)
ZOOM_LABEL = "Zoom"
# The scroll bar under the iterations; greyed while the whole chart shows.
SCROLL_HEIGHT = 14
SCROLL_TRACK_COLOR = (58, 58, 64)
SCROLL_THUMB_COLOR = (130, 130, 140)
SCROLL_THUMB_HI = (185, 185, 195)
SCROLL_IDLE_COLOR = (75, 75, 82)
MIN_THUMB = 24
# A notch of the mouse wheel over the chart moves it this share of its view.
WHEEL_SHARE = 0.1


def _reference_line(surface, left, right, y):
    """Use the same dash pattern on the plot and in the legend."""

    for x in range(left, right, REFERENCE_DASH + REFERENCE_GAP):
        end = min(x + REFERENCE_DASH, right) - 1
        pygame.draw.line(surface, REFERENCE_COLOR, (x, y), (end, y), REFERENCE_WIDTH)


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


def _margin(point) -> float:
    return point[2] if len(point) > 2 and point[2] > 0 else 0.0


def value_range(points: Sequence[tuple]) -> tuple[float, float, float]:
    """The value axis for ``points`` ((iteration, value[, margin])): from a
    major line to a major line, taking in every value, its margin, and zero;
    and the major lines' step."""

    lows = [0.0] + [point[1] - _margin(point) for point in points]
    highs = [0.0] + [point[1] + _margin(point) for point in points]
    low, high = min(lows), max(highs)
    if high - low < 1e-6:
        low, high = low - 0.5, high + 0.5
    step = nice_step(high - low)
    low = round(math.floor(low / step + 1e-9) * step, 10) + 0.0
    high = round(math.ceil(high / step - 1e-9) * step, 10) + 0.0
    return low, high, step


def fitted_value_range(
    points: Sequence[tuple], height: float, reach: Callable[[tuple], float]
) -> tuple[float, float, float]:
    """``value_range``, with a major step added at the top or bottom until,
    in a plot ``height`` pixels high, no dot (``reach(point)`` pixels from
    its centre) and no error bar's black edge crosses the border."""

    low, high, step = value_range(points)
    for _ in range(100):
        scale = height / (high - low)
        over = under = False
        for point in points:
            dot = reach(point) / scale
            bar = (BAR_BORDER + 1) / scale if _margin(point) else 0.0
            over |= point[1] + max(dot, _margin(point) + bar) > high + 1e-9
            under |= point[1] - max(dot, _margin(point) + bar) < low - 1e-9
        if not (over or under):
            break
        high = round(high + step, 10) if over else high
        low = round(low - step, 10) if under else low
    return low, high, step


def iteration_end(points: Sequence[tuple], iteration: int | None = None) -> float:
    """The iteration axis's end: the ship's current iteration, or its latest
    result if that is later; the axis starts at 0."""

    return float(max([1, iteration or 0] + [point[0] for point in points]))


def _format_value(value: float) -> str:
    return f"{value:+.2f}" if value else "0"


@functools.lru_cache(maxsize=1024)
def circle_sprite(radius: int, color: tuple, *, border: int = 0) -> pygame.Surface:
    """A smoothed disc of ``color`` centred on the sprite's middle pixel,
    edged by ``border`` pixels of black outside its ``radius``. Drawn
    ``DOT_SUPERSAMPLE`` times larger and shrunk smoothly; its clear pixels
    carry the colour of the edge they fade from, so the edges don't
    darken."""

    scale = DOT_SUPERSAMPLE
    outer = radius + border
    size = 2 * outer + 3
    large = pygame.Surface((size * scale, size * scale), pygame.SRCALPHA)
    large.fill((0, 0, 0, 0) if border else (*color, 0))
    centre = (size * scale // 2, size * scale // 2)
    if border:
        pygame.draw.circle(large, (*BORDER_COLOR, 255), centre, outer * scale)
    pygame.draw.circle(large, (*color, 255), centre, radius * scale)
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


def line_width(radius: int) -> int:
    """The joining line's width beside dots of ``radius``."""

    return max(MIN_LINE_WIDTH, round(LINE_SHARE * 2 * radius))


def bar_width(radius: int) -> int:
    """An error bar's width under a dot of ``radius``: ``BAR_SHARE`` of the
    radius, rounded down to an odd number of pixels."""

    width = max(MIN_BAR_WIDTH, round(BAR_SHARE * radius))
    return width if width % 2 else width - 1


def lined(spacing: float, radius: int, border: int) -> bool:
    """Whether dots ``spacing`` pixels apart, of ``radius`` and ``border``,
    are far enough apart for the joining line between them."""

    return spacing >= LINE_SPACING * 2 * (radius + border)


def selected_size(radius: int, border: int) -> tuple[int, int]:
    """The selected pilot's disc's (radius, black edge) under a dot of
    ``radius`` with a ``border`` edge: half as wide again as the dot, and
    at least ``SELECTED_RIM`` pixels of yellow past the dot's edge."""

    return max(round(SELECTED_SCALE * radius), radius + border + SELECTED_RIM), max(1, border)


def dot_reach(selected: bool = False) -> int:
    """How far from its centre a dot can reach at its largest (full size and
    hovered), its disc too if it is the selected pilot's: the room kept
    clear inside the border. One pixel more for the smoothing."""

    radius = DOT_RADIUS + HOVER_GROWTH
    if selected:
        return sum(selected_size(radius, DOT_BORDER)) + 1
    return radius + DOT_BORDER + 1


# The room at either end of the iterations, so the first and latest dots
# don't cross the border.
X_PAD = dot_reach(True)


def zoom_levels(spacing: float) -> tuple[int, ...]:
    """The zoom slider's levels for dots usually ``spacing`` pixels apart
    showing the whole chart: up to the first that spreads them
    ``ZOOM_SPACING`` apart."""

    if not math.isfinite(spacing):
        return (1,)
    needed = ZOOM_SPACING / max(spacing, 1e-6)
    levels = []
    for level in ZOOM_LEVELS:
        levels.append(level)
        if level >= needed:
            break
    return tuple(levels)


def _rectangle(surface, color, start, end, half, extend=0.0) -> None:
    """A rectangle ``2 * half`` wide from ``start`` to ``end``, reaching
    ``extend`` past each."""

    (x1, y1), (x2, y2) = start, end
    length = math.hypot(x2 - x1, y2 - y1)
    if length <= 0:
        return
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    nx, ny = -uy * half, ux * half
    x1, y1, x2, y2 = x1 - ux * extend, y1 - uy * extend, x2 + ux * extend, y2 + uy * extend
    pygame.draw.polygon(surface, color, [(x1 + nx, y1 + ny), (x2 + nx, y2 + ny), (x2 - nx, y2 - ny), (x1 - nx, y1 - ny)])


def _clip_piece(start, end, left, right):
    """The piece of the line from ``start`` to ``end`` between x ``left``
    and ``right``, or None if it lies wholly outside."""

    (x1, y1), (x2, y2) = start, end
    if max(x1, x2) < left or min(x1, x2) > right:
        return None
    if x2 == x1:
        return start, end

    def at(x):
        return x, y1 + (y2 - y1) * (x - x1) / (x2 - x1)

    if x1 < left:
        start = at(left)
    if x2 > right:
        end = at(right)
    return start, end


def marks_layer(size, pieces, bars, line_px: int, bar_px: int) -> pygame.Surface:
    """The joining line's ``pieces`` ((start, end) in the layer's pixels)
    and then the error ``bars`` ((x, top, bottom, colour)), on a clear layer
    of ``size``: the line ``line_px`` wide and the bars ``bar_px``, each
    edged in black. Drawn ``SUPERSAMPLE`` times larger, then shrunk
    smoothly."""

    scale = SUPERSAMPLE
    large = pygame.Surface((size[0] * scale, size[1] * scale), pygame.SRCALPHA)
    large.fill((0, 0, 0, 0))
    scaled = [tuple((x * scale, y * scale) for x, y in piece) for piece in pieces]
    half, edge = line_px * scale / 2, LINE_BORDER * scale
    for start, end in scaled:
        _rectangle(large, (*BORDER_COLOR, 255), start, end, half + edge, edge)
    for start, end in scaled:
        _rectangle(large, (*LINE_COLOR, 255), start, end, half)
    edge = BAR_BORDER * scale
    for x, top, bottom, color in bars:
        left, right = round((x - bar_px / 2) * scale), round((x + bar_px / 2) * scale)
        bar = pygame.Rect(left, round(top * scale), right - left, max(1, round((bottom - top) * scale)))
        pygame.draw.rect(large, (*BORDER_COLOR, 255), bar.inflate(2 * edge, 2 * edge))
        pygame.draw.rect(large, (*color[:3], 255), bar)
    return pygame.transform.smoothscale(large, size)


class HistoryChart:
    """A chart of ``points``, each (iteration, value) or (iteration, value,
    margin). ``set_data`` replaces them, so the chart follows training while
    it is open."""

    def __init__(
        self, screen_rect: pygame.Rect, title: str, font, small, *, value_label: str,
        color: Callable[[tuple], tuple] = lambda _point: DOT_COLOR, signed: bool = True,
        unit_note: str = "",
    ):
        self.title = title
        self.color = color
        self.signed = signed
        self.reference: float | None = None
        self.font = font
        self.small = small
        self.title_font = pygame.font.SysFont(None, round(screen_rect.height * 0.036), bold=True)
        self.value_label = value_label
        self.unit_note = unit_note
        self.closed = False
        self.points: tuple = ()
        self.note = ""
        self.playable: int | None = None
        self.iteration: int | None = None
        # The view: how many times the whole chart's width it is stretched,
        # the iteration at its left, and whether it follows the newest
        # results (scrolled to the end).
        self.zoom = 1
        self.start = 0.0
        self.follow = True
        # Where on the scroll bar's thumb the mouse took hold of it, while
        # dragging it.
        self._grab: int | None = None
        # The line, bars and dots but the selected pilot's, drawn once into
        # a layer kept until they or the view move: (key, layer).
        self._marks = None
        # The fitted value axis, kept until the results move: (key, range).
        self._values = None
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
        slider_height = max(button_height, round(2.4 * small_line))
        slider_width = max(220, int(width * 0.26))
        self.zoom_slider = ui_slider.Slider(
            self.close_button.rect.x - 30 - slider_width, self.close_button.rect.centery - slider_height // 2,
            slider_width, 1, 2, 1, ZOOM_LABEL, is_int=True, values=(1, 2), height=slider_height, value_suffix="×",
        )
        self.zoom_slider.enabled = False
        self.focus = WindowFocus()
        self.summary_top = self.rect.y + 22 + self.title_font.get_linesize()
        self.note_top = self.summary_top + line + 2
        top = self.note_top + NOTE_LINES * small_line + 22
        controls_top = min(self.close_button.rect.y, self.zoom_slider.rect.y)
        bottom = controls_top - 14 - SCROLL_HEIGHT - 12 - 2 * small_line - 8
        label_room = small.size("+9.99")[0] + small_line + 24
        self.plot = pygame.Rect(self.rect.x + PAD + label_room, top, 0, 0)
        self.plot.width = self.rect.right - PAD - self.plot.x
        self.plot.height = max(40, bottom - top)
        self.scroll_rect = pygame.Rect(
            self.plot.x, self.plot.bottom + 12 + 2 * small_line + 8, self.plot.width, SCROLL_HEIGHT,
        )
        self.scrim = pygame.Surface(screen_rect.size, pygame.SRCALPHA)
        self.scrim.fill((0, 0, 0, SCRIM_ALPHA))
        self.shadow = pygame.Surface(self.rect.size, pygame.SRCALPHA)
        pygame.draw.rect(self.shadow, SHADOW, self.shadow.get_rect(), border_radius=12)

    def set_data(
        self, points: Sequence[tuple], *, note: str = "", playable: int | None = None, iteration: int | None = None,
        reference: float | None = None,
    ) -> None:
        """The results, their notes, the selected pilot's iteration and the
        ship's current iteration, where the iterations end."""

        self.points = tuple(points)
        self.note = note
        self.playable = playable
        self.iteration = iteration
        self.reference = reference
        self._update_zoom_levels()

    def close(self) -> None:
        self.closed = True

    # ----- the view -------------------------------------------------------

    def _end(self) -> float:
        return iteration_end(self.points, self.iteration)

    def _inner(self) -> int:
        return max(1, self.plot.width - 2 * X_PAD)

    def _latest_start(self) -> float:
        """The view's furthest start: showing the newest results."""

        end = self._end()
        return end - end / self.zoom

    def _span(self) -> float:
        """The iterations the view shows, between its end rooms."""

        return self._end() / self.zoom

    def set_start(self, start: float) -> None:
        """Scroll the view to start at iteration ``start``, as far as it
        goes; scrolled to the end, it follows the newest results."""

        latest = self._latest_start()
        self.start = min(max(0.0, start), latest)
        self.follow = self.start >= latest - 1e-6 * max(1.0, latest)

    def set_zoom(self, zoom: int) -> None:
        """Stretch the iterations ``zoom`` times the whole chart's width,
        keeping the middle of the view, or its end while it follows the
        newest results."""

        if zoom == self.zoom:
            return
        middle = self.start + self._span() / 2
        self.zoom = zoom
        if self.follow:
            self.start = self._latest_start()
        else:
            self.set_start(middle - self._span() / 2)
        self._grab = None

    def _base_spacing(self) -> float:
        """The dots' usual spacing showing the whole chart, in pixels."""

        scale = self._inner() / self._end()
        return dot_spacing([point[0] * scale for point in self.points])

    def _update_zoom_levels(self) -> None:
        """The zoom slider's levels for the results as they stand
        (``zoom_levels``); with only one, the slider is greyed out."""

        levels = zoom_levels(self._base_spacing())
        slider = self.zoom_slider
        usable = len(levels) > 1
        values = levels if usable else (1, 2)
        if slider.values != values:
            slider.values = values
            slider.min_val, slider.max_val = values[0], values[-1]
        slider.enabled = usable
        value = max((level for level in levels if level <= self.zoom), default=1)
        if slider.value != value or slider.handle_x != slider.value_to_position(value):
            slider.value = value
            slider.handle_x = slider.value_to_position(value)
        self.set_zoom(value)

    def _thumb(self) -> pygame.Rect:
        """The scroll bar's thumb: as wide as the view's share of the whole."""

        track = self.scroll_rect
        width = max(MIN_THUMB, round(track.width / self.zoom))
        latest = self._latest_start()
        share = self.start / latest if latest > 0 else 0.0
        return pygame.Rect(track.x + round(share * (track.width - width)), track.y, width, track.height)

    def _scroll_to_thumb(self, left: float) -> None:
        track, thumb = self.scroll_rect, self._thumb()
        room = track.width - thumb.width
        share = (left - track.x) / room if room > 0 else 0.0
        self.set_start(min(1.0, max(0.0, share)) * self._latest_start())

    # ----- events ---------------------------------------------------------

    def _controls(self):
        rects = {}
        if self.zoom > 1:
            rects["scroll"] = self.scroll_rect
        if self.zoom_slider.enabled:
            rects[self.zoom_slider] = self.zoom_slider.rect
        rects["close"] = self.close_button.rect
        return rects

    def handle_event(self, event, sounds=None) -> None:
        key = event.key if event.type == pygame.KEYDOWN else None
        if menu_keys.back_click(event) or key == pygame.K_ESCAPE:
            self.close()
            return
        before = self.zoom_slider.value
        target = self.focus.handle(event, self._controls(), sounds)
        if target == "close" or key in (pygame.K_RETURN, pygame.K_KP_ENTER) and self.focus.target is None:
            self.close()
            return
        if self.focus.target == "scroll" and key in (pygame.K_LEFT, pygame.K_RIGHT):
            self.set_start(self.start + (-1 if key == pygame.K_LEFT else 1) * WHEEL_SHARE * self._span())
            return
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if not self.rect.collidepoint(event.pos):
                self.close()
                return
            if self.zoom > 1 and self.scroll_rect.collidepoint(event.pos):
                thumb = self._thumb()
                if thumb.collidepoint(event.pos):
                    self._grab = event.pos[0] - thumb.x
                else:
                    # A click beside the thumb moves the view a page that way.
                    page = self._span() if event.pos[0] > thumb.centerx else -self._span()
                    self.set_start(self.start + page)
        elif event.type == pygame.WINDOWFOCUSLOST or event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self._grab = None
        elif event.type == pygame.MOUSEMOTION and self._grab is not None:
            self._scroll_to_thumb(event.pos[0] - self._grab)
        elif event.type == pygame.MOUSEWHEEL and self.zoom > 1:
            mouse = event.pos if hasattr(event, "pos") else pygame.mouse.get_pos()
            if self.plot.collidepoint(mouse) or self.scroll_rect.collidepoint(mouse):
                notches = getattr(event, "x", 0) - event.y
                self.set_start(self.start + notches * WHEEL_SHARE * self._span())
        self.zoom_slider.handle_event(event, sounds)
        if self.zoom_slider.value != before:
            self.set_zoom(self.zoom_slider.value)

    # ----- geometry -------------------------------------------------------

    def _scales(self):
        """The view's iterations (first, last, x of an iteration) and values
        (low, high, y of a value)."""

        if self.follow:
            self.start = self._latest_start()
        plot = self.plot
        scale = self._inner() * self.zoom / self._end()
        left = plot.x + X_PAD - self.start * scale

        def x_at(iteration):
            return left + iteration * scale

        key = (self.points, plot.height, self.playable, self.reference)
        if self._values is None or self._values[0] != key:
            reach = lambda point: dot_reach(point[0] == self.playable)  # noqa: E731
            values = self.points
            if self.reference is not None:
                values += ((None, self.reference),)
            self._values = key, fitted_value_range(values, plot.height, reach)
        y_low, y_high, self.value_step = self._values[1]

        def y_at(value):
            return plot.bottom - (value - y_low) / (y_high - y_low) * plot.height

        x_low, x_high = (plot.x - left) / scale, (plot.right - left) / scale
        return (x_low, x_high, x_at), (y_low, y_high, y_at)

    def point_at(self, mouse) -> tuple | None:
        """The result whose dot is nearest ``mouse``, within ``HIT_RADIUS``,
        among those in view."""

        if not self.points or not self.plot.collidepoint(mouse):
            return None
        (_xl, _xh, x_at), (_yl, _yh, y_at) = self._scales()
        best, nearest = None, HIT_RADIUS ** 2
        for point in self.points:
            x = x_at(point[0])
            if not self.plot.left <= x < self.plot.right:
                continue
            distance = (x - mouse[0]) ** 2 + (y_at(point[1]) - mouse[1]) ** 2
            if distance <= nearest:
                best, nearest = point, distance
        return best

    def _value(self, value: float) -> str:
        return f"{value:+.2f}" if self.signed else f"{value:.2f}"

    def summary(self) -> str:
        """The latest result, and the pilot the game flies."""

        if not self.points:
            return ""
        latest = self.points[-1]
        text = f"Latest {self._value(latest[1])}"
        if len(latest) > 2:
            text += f" ±{latest[2]:.2f}"
        text += f" at iteration {latest[0]}"
        selected = self._selected()
        if selected is not None:
            text += f"   ·   {PLAYABLE_LABEL}: iteration {self.playable}"
            if not self.signed:
                text += f" ({self._value(selected[1])})"
        return text

    def _selected(self) -> tuple | None:
        """The selected pilot's result, if it is charted."""

        if self.playable is None:
            return None
        return next((point for point in self.points if point[0] == self.playable), None)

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

    def _selected_dot(self, surface, centre, radius, border, color):
        """The selected pilot's yellow disc, and its dot over it."""

        disc, edge = selected_size(radius, border)
        self._dot(surface, centre, disc, SELECTED_COLOR, edge)
        self._dot(surface, centre, radius, color, border)

    def _draw_marks(self, surface, x_at, y_at, radius, border, line):
        """The joining line (if ``line``), the error bars and every dot but
        the selected pilot's, in that order, clipped to the plot: drawn once
        into a layer kept until they or the view move. Each result sits on a
        whole pixel, its dot, bar and line ends sharing that pixel's
        middle."""

        plot = self.plot
        key = (tuple(plot), self.points, self.playable, self.reference, self.zoom, self.start, self._end(), radius, border, line)
        if self._marks is None or self._marks[0] != key:
            reach = X_PAD + 2
            left, right = -reach, plot.width + reach
            pixels = [(round(x_at(point[0])) - plot.x, round(y_at(point[1])) - plot.y) for point in self.points]
            middles = [(x + 0.5, y + 0.5) for x, y in pixels]
            pieces = [
                piece for piece in (
                    _clip_piece(a, b, left, right) for a, b in zip(middles, middles[1:])
                ) if piece is not None
            ] if line else []
            shown = [(point, pixel) for point, pixel in zip(self.points, pixels) if left <= pixel[0] <= right]
            bars = [
                (
                    x + 0.5, round(y_at(point[1] + _margin(point))) - plot.y,
                    round(y_at(point[1] - _margin(point))) - plot.y + 1, self.color(point),
                )
                for point, (x, _y) in shown if _margin(point)
            ]
            # Only the band the marks take up is drawn: the smoothing costs
            # by the pixel.
            ys = [y for piece in pieces for _x, y in piece] + [y for _point, (_x, y) in shown]
            ys += [y for _x, top, bottom, _color in bars for y in (top, bottom)]
            top = max(0, math.floor(min(ys, default=0) - reach))
            bottom = min(plot.height, math.ceil(max(ys, default=0) + reach))
            band = pygame.Rect(0, top, plot.width, max(1, bottom - top))
            pieces = [tuple((x, y - top) for x, y in piece) for piece in pieces]
            bars = [(x, high - top, low - top, color) for x, high, low, color in bars]
            layer = marks_layer(band.size, pieces, bars, line_width(radius), bar_width(radius))
            for point, (x, y) in shown:
                if point[0] != self.playable:
                    self._dot(layer, (x, y - top), radius, self.color(point), border)
            self._marks = key, layer, band.move(plot.topleft)
        surface.blit(self._marks[1], self._marks[2], area=self._marks[1].get_rect(height=plot.height))

    def _draw_panel(self, surface):
        surface.blit(self.scrim, (0, 0))
        surface.blit(self.shadow, self.rect.move(SHADOW_OFFSET, SHADOW_OFFSET).topleft)
        pygame.draw.rect(surface, PANEL_COLOR, self.rect, border_radius=12)
        pygame.draw.rect(surface, PANEL_BORDER_COLOR, self.rect, 1, border_radius=12)
        left = self.rect.x + PAD
        self._text(surface, self.title_font, self.title, ui.WHITE, topleft=(left, self.rect.y + 18))
        self._text(surface, self.font, self.summary(), ui.WHITE, topleft=(left, self.summary_top))
        y = self.note_top
        for line in self.note.splitlines()[:NOTE_LINES]:
            self._text(surface, self.small, line, ui.LIGHT_GREY, topleft=(left, y))
            y += self.small.get_linesize()

    def _draw_value_lines(self, surface, y_low, y_high, y_at):
        """Value lines, see-through: fainter ones between the major ones,
        which have their values."""

        plot = self.plot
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
            label = _format_value(value) if self.signed else self._value(value)
            self._text(surface, self.small, label, ui.LIGHT_GREY, midright=(plot.x - 10, y))
        surface.blit(lines, plot.topleft)

    def _draw_iterations(self, surface, x_low, x_high, x_at):
        """The iterations ticked under the plot: those in view."""

        plot = self.plot
        low, high = max(0.0, x_low), min(self._end(), x_high)
        for iteration in nice_ticks(low, high, whole=True):
            x = round(x_at(iteration))
            if not plot.left <= x < plot.right:
                continue
            pygame.draw.line(surface, AXIS_COLOR, (x, plot.bottom), (x, plot.bottom + 5), 1)
            self._text(surface, self.small, f"{iteration:.0f}", ui.LIGHT_GREY, midtop=(x, plot.bottom + 8))
        self._text(
            surface, self.small, "Iteration", ui.LIGHT_GREY,
            midtop=(plot.centerx, plot.bottom + 10 + self.small.get_linesize()),
        )

    def _draw_scroll_bar(self, surface, mouse):
        """The scroll bar: its thumb as wide as the view's share, lit under
        the mouse or while dragged; greyed while the whole chart shows."""

        track = self.scroll_rect
        pygame.draw.rect(surface, SCROLL_TRACK_COLOR, track, border_radius=SCROLL_HEIGHT // 2)
        if self.zoom <= 1:
            pygame.draw.rect(surface, SCROLL_IDLE_COLOR, track, 1, border_radius=SCROLL_HEIGHT // 2)
            return
        thumb = self._thumb()
        lit = self._grab is not None or thumb.collidepoint(mouse)
        color = SCROLL_THUMB_HI if lit else SCROLL_THUMB_COLOR
        pygame.draw.rect(surface, color, thumb, border_radius=SCROLL_HEIGHT // 2)

    def draw(self, surface, mouse=None) -> None:
        mouse = pygame.mouse.get_pos() if mouse is None else mouse
        self._draw_panel(surface)
        self.close_button.draw(surface, self.font, mouse)
        self.zoom_slider.draw(surface, self.small, mouse)
        self._draw_scroll_bar(surface, mouse)
        self.focus.draw(surface, self._controls(), mouse)
        if not self.points:
            self._text(surface, self.font, "No results yet.", ui.LIGHT_GREY, center=self.plot.center)
            return
        (x_low, x_high, x_at), (y_low, y_high, y_at) = self._scales()
        plot = self.plot
        pygame.draw.rect(surface, PLOT_COLOR, plot)
        self._draw_value_lines(surface, y_low, y_high, y_at)
        if self.reference is not None:
            _reference_line(surface, plot.left, plot.right, round(y_at(self.reference)))
        elif self.signed:
            y = round(y_at(0.0))
            pygame.draw.line(surface, ZERO_COLOR, (plot.x, y), (plot.right - 1, y), ZERO_WIDTH)
        self._draw_iterations(surface, x_low, x_high, x_at)
        label = pygame.transform.rotate(self.small.render(self.value_label, True, ui.LIGHT_GREY), 90)
        surface.blit(label, label.get_rect(midleft=(self.rect.x + PAD - 6, plot.centery)))
        hovered = self.point_at(mouse) if self.rect.collidepoint(mouse) else None
        if hovered is not None:
            x = round(x_at(hovered[0]))
            pygame.draw.line(surface, GUIDE_COLOR, (x, plot.y), (x, plot.bottom), 1)
        # Crowded dots shrink to fit, the bars with them, and lose the line.
        spacing = dot_spacing([x_at(point[0]) for point in self.points])
        radius, border = dot_size(spacing)
        self._draw_marks(surface, x_at, y_at, radius, border, lined(spacing, radius, border))
        # The hovered dot, grown, over its neighbours; the selected pilot's
        # disc and dot over all.
        clip = surface.get_clip()
        surface.set_clip(plot)
        selected = self._selected()
        if hovered is not None and hovered is not selected:
            centre = (x_at(hovered[0]), y_at(hovered[1]))
            self._dot(surface, centre, radius + HOVER_GROWTH, self.color(hovered), border)
        if selected is not None:
            grown = HOVER_GROWTH if hovered is selected else 0
            centre = (x_at(selected[0]), y_at(selected[1]))
            self._selected_dot(surface, centre, radius + grown, border, self.color(selected))
        surface.set_clip(clip)
        pygame.draw.rect(surface, AXIS_COLOR, plot, 1)
        self._draw_key(surface)
        if hovered is not None:
            anchor = pygame.Rect(0, 0, 2 * HIT_RADIUS, 2 * HIT_RADIUS)
            anchor.center = (round(x_at(hovered[0])), round(y_at(hovered[1])))
            ui.draw_tooltip(surface, self.small, self.point_text(hovered), mouse, anchor)

    def _draw_key(self, surface):
        """Show each available legend entry independently of the other."""

        middle = self.close_button.rect.centery
        left = self.rect.x + PAD
        if self._selected() is not None:
            disc = sum(selected_size(DOT_RADIUS, DOT_BORDER))
            self._selected_dot(surface, (left + disc, middle), DOT_RADIUS, DOT_BORDER, DOT_COLOR)
            left += 2 * disc + 8
            self._text(surface, self.small, PLAYABLE_LABEL, ui.LIGHT_GREY, midleft=(left, middle))
            left += self.small.size(PLAYABLE_LABEL)[0] + PAD
        if self.reference is not None:
            end = left + 2 * REFERENCE_DASH + REFERENCE_GAP
            _reference_line(surface, left, end, middle)
            label = f"Coded Pilot ({self.reference:.2f})"
            self._text(surface, self.small, label, ui.LIGHT_GREY, midleft=(end + 8, middle))

    def point_text(self, point) -> str:
        text = f"Iteration {point[0]}: {self._value(point[1])}"
        if len(point) > 2:
            text += f" ±{point[2]:.2f}"
        if self.playable is not None and point[0] == self.playable:
            text += "\n" + PLAYABLE_LABEL
        if self.unit_note:
            text += "\n" + self.unit_note
        return text
