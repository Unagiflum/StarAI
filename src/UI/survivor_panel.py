"""The surviving ship's state, on the ship screen in place of its player's
Pick Random, so the player choosing can see what they will face: the ship,
its name and captain, its crew and battery as battle's bars on their side,
its limpets, and the state that lasts from bout to bout of the Chmmr's
satellites, the Shofixti's Glory Device arming and the Pkunk's rebirth
chance. (The Umgah's charge is left out: it changes too soon to matter.)

The panel runs from Pick Random's top down to the top of the fleet's first
row of ships, so it hides none of them. Room is kept for the longest bars
any ship has, so what follows them stands in the same place for every ship.
"""

from functools import lru_cache

import pygame

import src.const as const
from src.Battle import status_bar
from src.Objects.Ships.Chmmr.A3.ChmmrSatellite import (
    HP_BAR_BACK_COLOR,
    hp_bar_appearance,
)
from src.Objects.Ships.catalog import SHIP_DEFINITIONS
from src.UI import ui

PADDING = 6
SPRITE_GAP = 8
LINE_GAP = 3
# Battle's bars on their side: two rows of dashes filling from the left,
# each dash DASH_LENGTH along the bar and DASH_THICKNESS across it.
DASH_LENGTH = 6
DASH_THICKNESS = 5
DASH_GAP = 2
BAR_BORDER = 2
BAR_ROWS = 2
BAR_GAP = 3
STATUS_GAP = 10
# The satellites in a stack at the panel's right, each under its health
# bar as in battle.
SATELLITE_SIZE = 22
SATELLITE_GAP = 2
SATELLITE_BAR_HEIGHT = 3
SATELLITE_BAR_GAP = 2
LIMPET_ROW_HEIGHT = 20
# The column at the panel's right kept for the satellites or a ring
# indicator (35 across, and 3 round it), as wide as the wider of them.
SPECIAL_COLUMN_WIDTH = 41
# The ring indicators that last between bouts.
LASTING_INDICATOR_STYLES = frozenset({"x", "heart"})
CAPTAIN_COLOR = ui.LIGHT_GREY
BACKGROUND_COLOR = (0, 0, 0)
BORDER_WIDTH = 3


def panel_rect(pick_random_rect, first_row_top):
    """Pick Random's place, down to just above the fleet's first row."""

    rect = pygame.Rect(pick_random_rect)
    rect.height = first_row_top - 2 - rect.top
    return rect


def bar_length(max_value):
    """How long a sideways bar for ``max_value`` is, its border included."""

    columns = (max_value + BAR_ROWS - 1) // BAR_ROWS
    inset = BAR_BORDER + DASH_GAP
    if columns == 0:
        return 2 * inset
    return 2 * inset + columns * DASH_LENGTH + (columns - 1) * DASH_GAP


def bar_thickness():
    inset = BAR_BORDER + DASH_GAP
    return 2 * inset + BAR_ROWS * DASH_THICKNESS + (BAR_ROWS - 1) * DASH_GAP


@lru_cache(maxsize=None)
def reserved_bar_length():
    """The room the longest crew or battery bar of any ship takes."""

    longest = max(
        max(definition.max_hp, definition.max_energy)
        for definition in SHIP_DEFINITIONS.values()
    )
    return bar_length(longest)


def draw_bar(surface, left, top, value, max_value, color):
    """A battle status bar turned on its side: as long as ``max_value``
    needs, its first dash at the left of the bottom row, then the top
    row's, as battle's fill from the bottom, left column first."""

    rect = pygame.Rect(left, top, bar_length(max_value), bar_thickness())
    pygame.draw.rect(surface, const.HUD_BAR_BG, rect)
    pygame.draw.rect(surface, const.HUD_BAR_BORDER, rect, BAR_BORDER)
    inset = BAR_BORDER + DASH_GAP
    for index in range(max(0, min(int(value), max_value))):
        column, row = divmod(index, BAR_ROWS)
        dash = pygame.Rect(
            rect.left + inset + column * (DASH_LENGTH + DASH_GAP),
            rect.bottom - inset - (row + 1) * DASH_THICKNESS - row * DASH_GAP,
            DASH_LENGTH,
            DASH_THICKNESS,
        )
        pygame.draw.rect(surface, color, dash)
    return rect


def live_satellites(ship):
    """The Chmmr's satellites still up, in their orbit's order."""

    satellites = [
        satellite
        for satellite in getattr(ship, "satellites", ())
        if satellite.is_alive() and satellite.current_hp > 0
    ]
    return sorted(satellites, key=lambda satellite: satellite.orbit_index)


def satellite_stack_height(count):
    if count <= 0:
        return 0
    slot = SATELLITE_BAR_HEIGHT + SATELLITE_BAR_GAP + SATELLITE_SIZE
    return count * slot + (count - 1) * SATELLITE_GAP


def draw_satellites(surface, column, satellites):
    """Each satellite under its health bar, stacked in the middle of
    ``column``. Returns the stack's rect."""

    left = column.centerx - SATELLITE_SIZE // 2
    top = column.centery - satellite_stack_height(len(satellites)) // 2
    y = top
    for satellite in satellites:
        fraction, color = hp_bar_appearance(satellite.current_hp, satellite.start_hp)
        bar = pygame.Rect(left, y, SATELLITE_SIZE, SATELLITE_BAR_HEIGHT)
        pygame.draw.rect(surface, HP_BAR_BACK_COLOR, bar)
        filled = round(bar.width * fraction)
        if filled > 0:
            pygame.draw.rect(surface, color, (bar.left, bar.top, filled, bar.height))
        box = pygame.Rect(
            left, bar.bottom + SATELLITE_BAR_GAP, SATELLITE_SIZE, SATELLITE_SIZE
        )
        sprite = _fitted(satellite.still_frame, SATELLITE_SIZE)
        surface.blit(sprite, sprite.get_rect(center=box.center))
        y = box.bottom + SATELLITE_GAP
    return pygame.Rect(left, top, SATELLITE_SIZE, satellite_stack_height(len(satellites)))


def has_lasting_indicator(ship):
    return (
        getattr(ship, "hud_indicator_color", None) is not None
        and getattr(ship, "hud_indicator_style", None) in LASTING_INDICATOR_STYLES
    )


def indicator_box_size(ship):
    return ship.hud_indicator_size + 2 * ship.hud_indicator_gap


def draw_indicator(surface, column, ship):
    """The ship's ring indicator as battle draws it, in the middle of
    ``column``. Returns its rect."""

    side = indicator_box_size(ship)
    box = pygame.Rect(0, 0, side, side)
    box.center = column.center
    box = box.clip(surface.get_rect())
    status_bar.draw_special_indicator(surface.subsurface(box), ship)
    return box


def _fitted(sprite, side):
    """``sprite`` scaled to fit a square of ``side``, never enlarged."""

    width, height = sprite.get_size()
    scale = min(1.0, side / max(1, width), side / max(1, height))
    if scale >= 1.0:
        return sprite
    return pygame.transform.smoothscale(
        sprite, (max(1, round(width * scale)), max(1, round(height * scale)))
    )


def draw_survivor_panel(surface, rect, ship, sprite, font, color):
    """The survivor's state in ``rect``, edged in ``color``.
    ``sprite`` is the ship's picture; ``font`` writes its names. Returns
    the parts' rects by name, for tests."""

    rect = pygame.Rect(rect)
    parts = {}
    pygame.draw.rect(surface, BACKGROUND_COLOR, rect)
    pygame.draw.rect(surface, color, rect, BORDER_WIDTH)
    inner = rect.inflate(-2 * PADDING, -2 * PADDING)

    side = inner.height
    sprite_box = pygame.Rect(inner.left, inner.top, side, side)
    picture = _fitted(sprite, side)
    surface.blit(picture, picture.get_rect(center=sprite_box.center))
    parts["sprite"] = sprite_box

    left = sprite_box.right + SPRITE_GAP
    special = pygame.Rect(
        inner.right - SPECIAL_COLUMN_WIDTH, inner.top, SPECIAL_COLUMN_WIDTH, inner.height
    )
    parts["special"] = special
    previous_clip = surface.get_clip()
    surface.set_clip(
        pygame.Rect(left, inner.top, special.left - STATUS_GAP - left, inner.height)
    )
    definition = SHIP_DEFINITIONS.get(ship.name)
    name = ui.format_ship_tooltip(
        ship.name, getattr(definition, "ship_type", ""), include_cost=False
    )
    y = inner.top
    for key, text, text_color in (
        ("name", name, ui.WHITE),
        ("captain", getattr(ship, "captain_name", "") or "", CAPTAIN_COLOR),
    ):
        rendered = font.render(text, True, text_color)
        surface.blit(rendered, (left, y))
        parts[key] = pygame.Rect(left, y, rendered.get_width(), rendered.get_height())
        y += font.get_linesize()
    surface.set_clip(previous_clip)

    bars_top = y + LINE_GAP
    parts["crew"] = draw_bar(
        surface,
        left,
        bars_top,
        ship.current_hp,
        ship.max_hp,
        getattr(ship, "crew_bar_color", const.HUD_HP_COLOR),
    )
    parts["battery"] = draw_bar(
        surface,
        left,
        parts["crew"].bottom + BAR_GAP,
        ship.current_energy,
        ship.max_energy,
        const.HUD_ENERGY_COLOR,
    )

    # The limpets after the room kept for the longest bars, against the
    # satellites' column, so they stand in one place whatever the ship.
    limpets = pygame.Rect(left + reserved_bar_length() + STATUS_GAP, 0, 0, LIMPET_ROW_HEIGHT)
    limpets.width = special.left - STATUS_GAP - limpets.left
    limpets.centery = (bars_top + parts["battery"].bottom) // 2
    if getattr(ship, "limpets_attached", 0) > 0:
        status_bar.draw_limpet_count(
            surface, ship, limpets.left, limpets.top, limpets.width, LIMPET_ROW_HEIGHT
        )
        parts["limpets"] = limpets

    satellites = live_satellites(ship)
    if satellites:
        parts["satellites"] = draw_satellites(surface, special, satellites)
    elif has_lasting_indicator(ship):
        parts["indicator"] = draw_indicator(surface, special, ship)
    return parts
