"""Each player's fleet in battle, on a plate under the captain's name.

The plate fills the sidebar under the captain's name, edge to edge and down
to the screen's foot, and always holds the fleet screen's whole 7 by 7 grid, each ship in
the slot it has there and empty slots dark, whatever the fleet's size.
Defeated ships have dark grey outlines, as on the ship screen, and
the ship flying is ringed in the menus' yellow focus colour: the player's
own colour would vanish against their plate. Over the grid, the fleet's tally: ships and
points still alive, against what it started with. A battle that knows no
fleet shows the ship flying as a fleet of one. The grid takes all the room
inside the plate's edge and under the tally that a square grid can, and the
plate's colour fills what is left at its sides.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pygame

import src.const as const
from src.resources import TINY_FONT, default_assets
from src.UI import ui
from src.UI import defeated_ship
from src.UI.menu_keys import FOCUS_COLOR

CAPACITY = const.SHIP_COLS * const.SHIP_ROWS
# Keep the raised edge as wide as on the other HUD plates. The battle
# grid has narrower separators and a thinner highlight than the menus.
PLATE_BEVEL = 4
TALLY_HEIGHT = 20
TALLY_SCALE = 1.5
SLOT_SPACING = 1
SLOT_COLOR = const.SHIP_PANEL_BACKGROUND_COLOR
RING_WIDTH = 2
RING_MARGIN = 1
SHIP_INSET = RING_WIDTH + RING_MARGIN
TEXT_OUTLINE = (0, 0, 0)


def fleet_slot_indices(ships):
    """Each ship's slot in the fleet grid: the one it was given on the fleet
    screen, or, for a ship without one or whose slot another took, the
    first slot left free."""
    occupied = set()
    slot_indices = []
    next_open_slot = 0
    for ship in ships:
        slot_index = getattr(ship, "fleet_slot_index", None)
        if (
            not isinstance(slot_index, int)
            or not 0 <= slot_index < CAPACITY
            or slot_index in occupied
        ):
            while next_open_slot < CAPACITY and next_open_slot in occupied:
                next_open_slot += 1
            if next_open_slot >= CAPACITY:
                break
            slot_index = next_open_slot
        occupied.add(slot_index)
        slot_indices.append(slot_index)
    return tuple(slot_indices)


@dataclass(frozen=True)
class FleetDisplay:
    ships: tuple = ()
    infinite: bool = False
    draw_formation: Callable[[pygame.Surface, pygame.Rect], None] | None = None


@dataclass(frozen=True)
class FleetTally:
    ships_alive: int
    ships: int
    points_alive: int
    points: int

    def text(self):
        return (
            f"Ships {self.ships_alive}/{self.ships}"
            f"  Points {self.points_alive}/{self.points}"
        )


def _alive(ship):
    return bool(getattr(ship, "currently_alive", True))


def _cost(ship):
    try:
        return int(getattr(ship, "cost", 0) or 0)
    except (TypeError, ValueError):
        return 0


def fleet_tally(ships):
    """Ships and points alive in the fleet, and in all."""
    ships = list(ships)
    alive = [ship for ship in ships if _alive(ship)]
    return FleetTally(
        len(alive), len(ships), sum(map(_cost, alive)), sum(map(_cost, ships))
    )


def plate_rect(hud_rect, above_bottom):
    """The plate under the HUD panel, whose foot is at ``above_bottom``:
    the sidebar's whole width, down to its foot; None if no room is
    left."""
    hud_rect = pygame.Rect(hud_rect)
    height = hud_rect.bottom - above_bottom
    if height <= 2 * PLATE_BEVEL + TALLY_HEIGHT:
        return None
    return pygame.Rect(hud_rect.left, above_bottom, hud_rect.width, height)


def _inside(plate):
    return pygame.Rect(plate).inflate(-2 * PLATE_BEVEL, -2 * PLATE_BEVEL)


def tally_rect(plate):
    inner = _inside(plate)
    return pygame.Rect(inner.left, inner.top, inner.width, TALLY_HEIGHT)


def slot_rects(plate):
    """The grid's slots, row by row: square, as large as fit inside the
    plate's edge under the tally, and centred there."""
    inner = _inside(plate)
    room = pygame.Rect(
        inner.left, inner.top + TALLY_HEIGHT, inner.width, inner.height - TALLY_HEIGHT
    )
    slot = max(
        1,
        min(
            (room.width - (const.SHIP_COLS - 1) * SLOT_SPACING) // const.SHIP_COLS,
            (room.height - (const.SHIP_ROWS - 1) * SLOT_SPACING) // const.SHIP_ROWS,
        ),
    )
    pitch = slot + SLOT_SPACING
    grid_width = const.SHIP_COLS * pitch - SLOT_SPACING
    grid_height = const.SHIP_ROWS * pitch - SLOT_SPACING
    left = room.left + (room.width - grid_width) // 2
    top = room.top + (room.height - grid_height) // 2
    return tuple(
        pygame.Rect(left + column * pitch, top + row * pitch, slot, slot)
        for row in range(const.SHIP_ROWS)
        for column in range(const.SHIP_COLS)
    )


_sprites = {}


def ship_sprite(name, size, defeated=False):
    """The ship's menu sprite scaled so its longer side is ``size`` pixels,
    greyed out if ``defeated``; None without art. Each ship fills its slot:
    at the fleet screen's one scale for all, small ships would be specks."""
    key = (name, size, defeated)
    if key in _sprites:
        return _sprites[key]
    resources = default_assets()
    try:
        source = resources.menu_ship_sprite(name)
    except (OSError, pygame.error, KeyError):
        sprite = None
    else:
        scale = size / max(1, *source.get_size())
        sprite = pygame.transform.smoothscale(
            source,
            tuple(max(1, round(side * scale)) for side in source.get_size()),
        )
        if defeated:
            sprite = defeated_ship.outlined(sprite)
    _sprites[key] = sprite
    return sprite


def _draw_tally(surface, rect, tally):
    font = default_assets().bitmap_font(TINY_FONT)
    text = tally.text()
    width = font.width(text)
    scale = TALLY_SCALE
    if width and font.height:
        scale = min(
            scale,
            (rect.width - 2) / width,
            (rect.height - 2) / font.height,
        )
    rendered = font.render(text, ui.WHITE, scale, TEXT_OUTLINE)
    capitals = font.capitals(scale, outline=True)
    surface.blit(
        rendered,
        (
            rect.centerx - rendered.get_bounding_rect().centerx,
            rect.centery - capitals.centery,
        ),
    )


def draw_fleet_plate(surface, plate, fleet, current, fill):
    """The player's fleet on its plate in ``fill``: ``fleet`` its ships in
    their order, ``current`` the ship it flies, ringed while it lives."""
    ui.draw_embossed(surface, plate, fill, PLATE_BEVEL)
    infinite = False
    if isinstance(fleet, FleetDisplay):
        if fleet.draw_formation:
            fleet.draw_formation(surface, _inside(plate))
            return
        infinite = fleet.infinite
        fleet = fleet.ships
    ships = list(fleet or ())
    if not ships and current is not None:
        ships = [current]
    tally = tally_rect(plate)
    if infinite:
        # The tiny bitmap alphabet has no infinity sign.
        text = "Ships: ∞  Points: ∞"
        size = min(tally.h - 2, int((tally.w - 4) / (len(text) * .61)))
        title = ui.monospace_font(max(1, size), bold=True).render(text, True, ui.WHITE)
        surface.blit(title, title.get_rect(center=tally.center))
        if ships:
            ships = [ships[i % len(ships)] for i in range(CAPACITY)]
    else:
        _draw_tally(surface, tally, fleet_tally(ships))
    slots = slot_rects(plate)
    for slot in slots:
        surface.fill(SLOT_COLOR, slot)
    ring = None
    for ship, index in zip(ships, fleet_slot_indices(ships)):
        slot = slots[index]
        ship_room = slot.inflate(-2 * SHIP_INSET, -2 * SHIP_INSET)
        alive = infinite or _alive(ship)
        if not alive:
            surface.fill(defeated_ship.BACKGROUND, slot)
        sprite = ship_sprite(
            getattr(ship, "name", None),
            max(1, ship_room.width),
            defeated=not alive,
        )
        # The campaign flagship supplies its art outside the melee catalogue.
        if sprite is None and getattr(ship, "fleet_icon", None) is not None:
            icon = ship.fleet_icon
            sprite = pygame.transform.smoothscale(icon, icon.get_rect().fit(ship_room).size)
            if not alive:
                sprite = defeated_ship.outlined(sprite)
        if sprite is not None:
            surface.blit(sprite, sprite.get_rect(center=slot.center))
        if alive and ship is current and ring is None:
            ring = slot.inflate(-2 * RING_MARGIN, -2 * RING_MARGIN)
    if ring is not None:
        pygame.draw.rect(surface, FOCUS_COLOR, ring, RING_WIDTH)
