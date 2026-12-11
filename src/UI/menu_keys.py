"""Keyboard control of the Play Game screens, a focus for each player.

Each player moves their own focus with their direction keys (Forward is
up), uses what it is on with Action 1, and backs out with Action 2: it
closes an overlay, or takes a ship out of a fleet slot. A control with a
player's focus is bordered in yellow.

Focus moves to the nearest control the way the key points: up and down to
any control above or below, preferring one in line; left and right only to
a control in line, so a row's last control keeps the focus.
"""

from collections.abc import Mapping

import pygame

import src.const as const
from src.configuration import GameSettingsRepository
from src.UI import ui

UP = "up"
DOWN = "down"
LEFT = "left"
RIGHT = "right"
SELECT = "select"
BACK = "back"
DIRECTIONS = (UP, DOWN, LEFT, RIGHT)

# Each player's control, as named in the key settings, and its menu command.
MENU_CONTROLS = {
    "Forward": UP,
    "Down": DOWN,
    "Left": LEFT,
    "Right": RIGHT,
    "Action 1": SELECT,
    "Action 2": BACK,
}

FOCUS_COLOR = (255, 220, 0)
FOCUS_WIDTH = 3
# Up and down weigh a control's distance out of line this much more than its
# distance in the key's direction.
OUT_OF_LINE_WEIGHT = 2

KEYBOARD = "keyboard"
MOUSE = "mouse"


def load_bindings():
    """The players' key codes, from the saved key settings."""

    return GameSettingsRepository(
        const.GAME_JSON_PATH, const.DEFAULT_KEYS, const.DEFAULT_GAMEPLAY
    ).load().key_codes()


def menu_key_map(bindings=None) -> dict[int, tuple[int, str]]:
    """Each bound key's player and menu command. A key bound twice keeps
    its first meaning: player 1's before player 2's."""

    if bindings is None:
        bindings = load_bindings()
    keys = {}
    for player in (1, 2):
        for control, command in MENU_CONTROLS.items():
            code = bindings.get(f"Player {player}: {control}")
            if code is not None:
                keys.setdefault(code, (player, command))
    return keys


def menu_command(event, key_map):
    """The ``(player, command)`` a key press makes, or None."""

    if event.type != pygame.KEYDOWN:
        return None
    return key_map.get(event.key)


def _span_gap(low_a, high_a, low_b, high_b) -> int:
    """How far apart two spans lie, 0 when they overlap."""

    return max(0, low_b - high_a, low_a - high_b)


def next_focus(rects: Mapping, current, direction):
    """The control the focus moves to from ``current`` the way
    ``direction`` points, among ``rects`` (control: rect); ``current``
    if none lies that way."""

    here = rects.get(current)
    if here is None:
        return current
    here = pygame.Rect(here)
    best = None
    best_score = None
    for key, rect in rects.items():
        if key == current:
            continue
        rect = pygame.Rect(rect)
        dx = rect.centerx - here.centerx
        dy = rect.centery - here.centery
        if direction in (LEFT, RIGHT):
            along = dx if direction == RIGHT else -dx
            out_of_line = _span_gap(here.top, here.bottom, rect.top, rect.bottom)
            if along <= 0 or out_of_line > 0:
                continue
            score = (along, abs(dy))
        else:
            along = dy if direction == DOWN else -dy
            if along <= 0:
                continue
            out_of_line = _span_gap(here.left, here.right, rect.left, rect.right)
            score = (along + OUT_OF_LINE_WEIGHT * out_of_line, abs(dx))
        if best_score is None or score < best_score:
            best, best_score = key, score
    return current if best is None else best


def focus_ring(rect) -> pygame.Rect:
    """The outside of the yellow border round a focused control."""

    return pygame.Rect(rect).inflate(2 * FOCUS_WIDTH, 2 * FOCUS_WIDTH)


def draw_focus(surface, rect, border_radius=0) -> None:
    """The yellow border of a control with a player's focus, just outside
    the control."""

    ring = focus_ring(rect)
    radius = border_radius + FOCUS_WIDTH if border_radius else 0
    pygame.draw.rect(surface, FOCUS_COLOR, ring, FOCUS_WIDTH, border_radius=radius)


def last_input(event, previous):
    """Whether the keyboard or the mouse was used last, after ``event``:
    ship names show under the focus while the keyboard is in use, and
    under the pointer while the mouse is."""

    if event.type == pygame.KEYDOWN:
        return KEYBOARD
    if event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN):
        return MOUSE
    return previous


def draw_focused_ship_tooltip(surface, label, rect, focused_rects=()):
    """A focused ship's name, hung just below its ring, or above it, so
    it hides neither the ship nor its ring, nor another of the
    ``focused_rects`` (the other player's focus) where it can help it."""

    ring = focus_ring(rect)
    others = [focus_ring(other) for other in focused_rects if pygame.Rect(other) != pygame.Rect(rect)]
    return ui.draw_ship_tooltip(
        surface, label, ring.center, rect, clear_of=ring, avoid=others
    )
