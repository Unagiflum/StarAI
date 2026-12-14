import math
from functools import lru_cache

import pygame
import pygame.gfxdraw

import src.const as const


SPECIAL_INDICATOR_BORDER_COLOR = (0, 0, 0)
SPECIAL_INDICATOR_NEGATIVE_COLOR = (0, 0, 0)
SPECIAL_INDICATOR_SEGMENTS = 128
INDICATOR_SCALE = 4
SPECIAL_INDICATOR_RING_WIDTH = 5
SPECIAL_INDICATOR_HEART_COLOR = (255, 0, 0)
SPECIAL_INDICATOR_BATTERY_COLOR = const.HUD_ENERGY_COLOR


def _draw_indicator_fraction(surface, center, radius, fraction, color):
    """Draw a clockwise pie slice starting at twelve o'clock."""
    fraction = max(0.0, min(1.0, fraction))
    if fraction <= 0.0:
        return
    if fraction >= 1.0:
        pygame.gfxdraw.filled_circle(surface, center, center, radius, color)
        pygame.gfxdraw.aacircle(surface, center, center, radius, color)
        return

    points = _sector_points(center, radius, fraction)
    if len(points) >= 3:
        pygame.gfxdraw.filled_polygon(surface, points, color)
        pygame.gfxdraw.aapolygon(surface, points, color)


def _sector_points(center, radius, fraction):
    """Keep completed arc vertices fixed as the endpoint advances."""
    step_position = SPECIAL_INDICATOR_SEGMENTS * fraction
    whole_steps = math.floor(step_position)
    points = [(center, center)]
    for index in range(whole_steps + 1):
        angle = -math.pi / 2 + math.tau * index / SPECIAL_INDICATOR_SEGMENTS
        point = (
            round(center + radius * math.cos(angle)),
            round(center + radius * math.sin(angle)),
        )
        if point != points[-1]:
            points.append(point)

    if not math.isclose(step_position, whole_steps, abs_tol=1e-12):
        end_angle = -math.pi / 2 + math.tau * fraction
        end_point = (
            round(center + radius * math.cos(end_angle)),
            round(center + radius * math.sin(end_angle)),
        )
        if end_point != points[-1]:
            points.append(end_point)

    return points


def _draw_indicator_x(surface, center, inner_radius, color):
    # A diagonal pygame line's width is measured horizontally. Leave a
    # little black between the tips of the X and the inside of the ring.
    extent = round(inner_radius * 0.55)
    width = round(2 * INDICATOR_SCALE * math.sqrt(2))
    low, high = center - extent, center + extent - 1
    pygame.draw.line(surface, color, (low, low), (high, high), width)
    pygame.draw.line(surface, color, (low, high), (high, low), width)


def _draw_indicator_heart(surface, center, inner_radius):
    scale = inner_radius / 24
    points = []
    for index in range(SPECIAL_INDICATOR_SEGMENTS):
        angle = math.tau * index / SPECIAL_INDICATOR_SEGMENTS
        x = 16 * math.sin(angle) ** 3
        y = (
            13 * math.cos(angle)
            - 5 * math.cos(2 * angle)
            - 2 * math.cos(3 * angle)
            - math.cos(4 * angle)
        )
        points.append(
            (
                round(center - 0.5 + x * scale),
                round(center - 0.5 - y * scale),
            )
        )
    pygame.draw.polygon(surface, SPECIAL_INDICATOR_HEART_COLOR, points)


def _draw_indicator_battery(surface, center, inner_radius):
    dash_width = max(3, round(inner_radius * 0.55))
    dash_height = max(2, round(dash_width * 0.5))
    gap = max(1, round(inner_radius * 0.18))
    total_width = dash_width * 2 + gap
    total_height = dash_height * 2 + gap
    left = center - total_width // 2
    top = center - total_height // 2
    for row in range(2):
        for column in range(2):
            pygame.draw.rect(
                surface,
                SPECIAL_INDICATOR_BATTERY_COLOR,
                pygame.Rect(
                    left + column * (dash_width + gap),
                    top + row * (dash_height + gap),
                    dash_width,
                    dash_height,
                ),
            )


@lru_cache(maxsize=256)
def _ring_indicator(size, style, color, negative_color, fraction):
    """Cache final-size lights, including the Umgah's changing charge."""
    side = size * INDICATOR_SCALE
    center = side // 2
    origin = (center, center)
    light = pygame.Surface((side, side), pygame.SRCALPHA)
    border = INDICATOR_SCALE
    ring_width = SPECIAL_INDICATOR_RING_WIDTH * INDICATOR_SCALE
    inner_radius = max(INDICATOR_SCALE, center - border - ring_width)

    pygame.draw.circle(light, color if fraction >= 1 else negative_color, origin, center)
    if 0 < fraction < 1:
        # On the even-sized surface the disk is centred between pixels.
        # Extend the opaque sector under the outline, then let the
        # downscale blend its edge with the rest of the ring.
        points = _sector_points(center - 0.5, center - border // 2, fraction)
        if len(points) >= 3:
            pygame.draw.polygon(light, color, points)
    pygame.draw.circle(light, SPECIAL_INDICATOR_BORDER_COLOR, origin, center, border)
    pygame.draw.circle(light, SPECIAL_INDICATOR_NEGATIVE_COLOR, origin, inner_radius)
    if style == "x":
        _draw_indicator_x(light, center, inner_radius, color)
    elif style == "heart":
        _draw_indicator_heart(light, center, inner_radius)

    icon = pygame.transform.smoothscale(light, (size, size))
    if style == "battery":
        # Keep the four rectangular dashes aligned to the pixel grid.
        _draw_indicator_battery(icon, size // 2, inner_radius // INDICATOR_SCALE)
    return icon


def draw_special_indicator(screen, ship):
    """Draw a ship-provided anti-aliased HUD status light, when present."""
    color = getattr(ship, "hud_indicator_color", None)
    size = getattr(ship, "hud_indicator_size", None)
    gap = getattr(ship, "hud_indicator_gap", None)
    if color is None or size is None or gap is None:
        return

    style = getattr(ship, "hud_indicator_style", None)
    if style in {"x", "heart", "battery"}:
        negative = getattr(
            ship, "hud_indicator_negative_color", SPECIAL_INDICATOR_NEGATIVE_COLOR
        )
        # The Shofixti changes colour, with a full ring at every stage.
        fraction = 1.0 if style == "x" else getattr(ship, "hud_indicator_fraction", 1.0)
        icon = _ring_indicator(size, style, tuple(color), tuple(negative), fraction)
        screen.blit(icon, (gap, gap))
        return

    radius = size // 2
    center = gap + radius
    pygame.gfxdraw.filled_circle(
        screen,
        center,
        center,
        radius,
        SPECIAL_INDICATOR_BORDER_COLOR,
    )
    pygame.gfxdraw.aacircle(
        screen,
        center,
        center,
        radius,
        SPECIAL_INDICATOR_BORDER_COLOR,
    )
    inner_radius = radius - 1
    fraction = getattr(ship, "hud_indicator_fraction", None)
    if fraction is None:
        pygame.gfxdraw.filled_circle(screen, center, center, inner_radius, color)
        pygame.gfxdraw.aacircle(screen, center, center, inner_radius, color)
    else:
        negative_color = getattr(
            ship,
            "hud_indicator_negative_color",
            SPECIAL_INDICATOR_NEGATIVE_COLOR,
        )
        pygame.gfxdraw.filled_circle(
            screen,
            center,
            center,
            inner_radius,
            negative_color,
        )
        pygame.gfxdraw.aacircle(
            screen,
            center,
            center,
            inner_radius,
            negative_color,
        )
        _draw_indicator_fraction(screen, center, inner_radius, fraction, color)


class StatusBar:
    @staticmethod
    def calculate_height(
        max_value, dash_height=6, dash_gap=2, columns=2, border_thickness=2
    ):
        row_count = (max_value + columns - 1) // columns
        inset = border_thickness + dash_gap
        if row_count == 0:
            return inset * 2
        return inset * 2 + row_count * dash_height + (row_count - 1) * dash_gap

    def __init__(
        self, width, max_value, dash_height=6, dash_gap=2, columns=2, border_thickness=2
    ):
        self.width = width
        self.max_value = max_value
        self.dash_height = dash_height
        self.dash_gap = dash_gap
        self.columns = columns
        self.border_thickness = border_thickness

        self.inset = self.border_thickness + self.dash_gap

        self.dash_width = (
            width - 2 * self.inset - (self.columns - 1) * self.dash_gap
        ) // self.columns
        self.height = self.calculate_height(
            max_value, dash_height, dash_gap, columns, border_thickness
        )

    def draw(self, screen, x, y, current_value, color, border_color, bg_color):
        border_rect = pygame.Rect(x, y, self.width, self.height)
        # Draw background
        pygame.draw.rect(screen, bg_color, border_rect)
        # Draw border
        pygame.draw.rect(screen, border_color, border_rect, self.border_thickness)

        # Calculate dash positions
        dashes_to_draw = current_value
        for i in range(min(self.max_value, dashes_to_draw)):
            column = i % self.columns
            row = i // self.columns

            # Calculate position for each dash
            dash_x = x + self.inset + column * (self.dash_width + self.dash_gap)
            dash_y = (
                (y + self.height)
                - self.inset
                - (row + 1) * self.dash_height
                - row * self.dash_gap
            )

            dash_rect = pygame.Rect(dash_x, dash_y, self.dash_width, self.dash_height)
            pygame.draw.rect(screen, color, dash_rect)


_status_bar_cache = {}


def _get_status_bar(width, max_value):
    """Return a cached StatusBar, creating one if needed."""
    key = (width, max_value)
    bar = _status_bar_cache.get(key)
    if bar is None:
        bar = StatusBar(width, max_value)
        _status_bar_cache[key] = bar
    return bar


def draw_player_status(
    screen, ship, base_x, base_y, bar_width, bar_spacing, viewport_size=0
):

    hp_bar = _get_status_bar(bar_width, ship.max_hp)
    energy_bar = _get_status_bar(bar_width, ship.max_energy)

    # Set positions and align bottoms at base_y
    hp_x = base_x
    energy_x = base_x + bar_width + bar_spacing

    hp_y = base_y - hp_bar.height
    energy_y = base_y - energy_bar.height

    border_color = const.P1_COLOR if ship.player == 1 else const.P2_COLOR

    hp_bar.draw(
        screen,
        hp_x,
        hp_y,
        ship.current_hp,
        getattr(ship, "crew_bar_color", const.HUD_HP_COLOR),
        const.HUD_BAR_BORDER,
        const.HUD_BAR_BG,
    )
    energy_bar.draw(
        screen,
        energy_x,
        energy_y,
        ship.current_energy,
        const.HUD_ENERGY_COLOR,
        const.HUD_BAR_BORDER,
        const.HUD_BAR_BG,
    )
    highest_point = hp_y if hp_y < energy_y else energy_y
    if viewport_size > 0:
        viewport_top = base_y - viewport_size
        if viewport_top < highest_point:
            highest_point = viewport_top


_scaled_icon_cache = {}
_outlined_icon_cache = {}
_outlined_text_cache = {}
_limpet_counter_font = None

# The status row under the viewport: limpets against its right edge, boarded
# marines from its left. Icons are cropped to what they paint, scaled to
# STATUS_ICON_HEIGHT and edged in black so they show on either player's tint.
STATUS_ICON_HEIGHT = 16
STATUS_OUTLINE_WIDTH = 1
STATUS_OUTLINE_COLOR = (0, 0, 0)
STATUS_ICON_GAP = 2
LIMPET_COUNTER_FONT_SIZE = 18
LIMPET_COUNTER_GAP = 2
LIMPET_COUNTER_COLOR = (255, 255, 255)
# The limpet count keeps room for three digits; more show as 999.
LIMPET_COUNT_MAX = 999
# Under the marine that stands for the rest, once they would pass the
# viewport's middle.
MARINE_OVERFLOW_COLOR = (255, 210, 0)
MARINE_OVERFLOW_MARGIN = 2


def _get_scaled_icon(icon, new_width, new_height):
    """Return a cached smoothscale result, scaling only on first call per size."""
    key = (id(icon), new_width, new_height)
    result = _scaled_icon_cache.get(key)
    if result is None:
        result = pygame.transform.smoothscale(icon, (new_width, new_height))
        _scaled_icon_cache[key] = result
    return result


def _get_limpet_counter_font():
    global _limpet_counter_font
    if _limpet_counter_font is None:
        _limpet_counter_font = pygame.font.Font(None, LIMPET_COUNTER_FONT_SIZE)
    return _limpet_counter_font


def _outlined(surface):
    """``surface`` over a black copy of its shape stamped one outline width
    in every direction: STATUS_OUTLINE_WIDTH larger on each side."""
    width = STATUS_OUTLINE_WIDTH
    shape = pygame.mask.from_surface(surface).to_surface(
        setcolor=(*STATUS_OUTLINE_COLOR, 255), unsetcolor=(0, 0, 0, 0)
    )
    result = pygame.Surface(
        (surface.get_width() + 2 * width, surface.get_height() + 2 * width),
        pygame.SRCALPHA,
    )
    for dx in range(-width, width + 1):
        for dy in range(-width, width + 1):
            if dx or dy:
                result.blit(shape, (width + dx, width + dy))
    result.blit(surface, (width, width))
    return result


def status_icon(icon):
    """``icon`` cropped to what it paints, scaled to the row's height and
    edged in black; cached."""
    cached = _outlined_icon_cache.get(id(icon))
    if cached is not None and cached[0] is icon:
        return cached[1]
    bounds = icon.get_bounding_rect()
    cropped = icon.subsurface(bounds) if bounds.width and bounds.height else icon
    if cropped.get_height() != STATUS_ICON_HEIGHT:
        cropped = pygame.transform.smoothscale(
            cropped,
            (
                max(1, round(cropped.get_width() * STATUS_ICON_HEIGHT / cropped.get_height())),
                STATUS_ICON_HEIGHT,
            ),
        )
    result = _outlined(cropped)
    _outlined_icon_cache[id(icon)] = (icon, result)
    return result


def count_text(count):
    """"x``count``" in the counter font, edged in black; cached."""
    text = f"x{count}"
    cached = _outlined_text_cache.get(text)
    if cached is None:
        cached = _outlined(
            _get_limpet_counter_font().render(text, True, LIMPET_COUNTER_COLOR)
        )
        _outlined_text_cache[text] = cached
    return cached


def limpet_count_width():
    """The room the limpet count keeps: its widest three-digit count."""
    return max(count_text(LIMPET_COUNT_MAX).get_width(), count_text(888).get_width())


def _blit_centred(screen, surface, x, top_y, region_height):
    screen.blit(surface, (x, top_y + (region_height - surface.get_height()) // 2))


def draw_limpet_count(screen, ship, base_x, top_y, total_width, region_height=20):
    """The active ship form's limpets against the region's right edge: an
    icon, then its count in room kept for three digits, so the icon stays
    put as the count grows."""
    count = getattr(ship, "limpets_attached", 0)
    if count <= 0:
        return

    limpet_sprites = ship.resources.ability("VuxA2").sprites
    if not limpet_sprites:
        return

    icon = status_icon(limpet_sprites[0])
    text = count_text(min(count, LIMPET_COUNT_MAX))
    text_x = base_x + total_width - limpet_count_width()
    icon_x = text_x - LIMPET_COUNTER_GAP - icon.get_width()
    _blit_centred(screen, icon, icon_x, top_y, region_height)
    _blit_centred(screen, text, text_x, top_y, region_height)


def marine_row(widths, row_width):
    """How many marines to show one by one when their icons are ``widths``
    wide: all of them if they fit ``row_width``, otherwise as many as fit,
    the last standing for itself and the rest. Returns ``(shown,
    counted)``: the icons drawn, and the count by the last, or 0."""
    count = len(widths)
    used = 0
    fitting = 0
    for width in widths:
        needed = width if fitting == 0 else used + STATUS_ICON_GAP + width
        if fitting and needed > row_width:
            break
        used = needed
        fitting += 1
    if fitting >= count:
        return count, 0
    return fitting, count - fitting + 1


def draw_boarded_marine_icons(screen, ship, base_x, top_y, row_width, region_height=20):
    """One icon per boarded marine, from ``base_x`` rightwards, while they
    fit ``row_width``. When more board, the last icon that fits stands for
    the rest: it is set on a yellow mark, with their count beside it, which
    may run past ``row_width``."""
    status_marines = tuple(getattr(ship, "boarded_marines", ()))
    marines = [
        marine
        for marine in status_marines
        if (marine.currently_alive and getattr(marine, "is_boarded", False))
    ]
    if not marines:
        return

    icons = [status_icon(marine.hud_sprite) for marine in marines]
    shown, counted = marine_row([icon.get_width() for icon in icons], row_width)

    x = base_x
    for index, icon in enumerate(icons[:shown]):
        if counted and index == shown - 1:
            mark = pygame.Rect(
                x, top_y + (region_height - icon.get_height()) // 2, icon.get_width(), icon.get_height()
            ).inflate(2 * MARINE_OVERFLOW_MARGIN, 2 * MARINE_OVERFLOW_MARGIN)
            pygame.draw.rect(screen, MARINE_OVERFLOW_COLOR, mark, border_radius=3)
        _blit_centred(screen, icon, x, top_y, region_height)
        x += icon.get_width() + STATUS_ICON_GAP
    if counted:
        _blit_centred(
            screen,
            count_text(counted),
            x - STATUS_ICON_GAP + MARINE_OVERFLOW_MARGIN + LIMPET_COUNTER_GAP,
            top_y,
            region_height,
        )
