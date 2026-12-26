"""Keyboard control of the Play Game screens, a focus for each player.

Each player moves their own focus with their direction keys (Forward is
up), uses what it is on with Action 1, and backs out with Action 2: it
closes an overlay, or takes a ship out of a fleet slot. A control with a
player's focus is bordered in their colour, edged in black; one with both
players' focus, as Confirm or Cancel can be, is split between their
colours, player 1's on the left. A focus either player's keys move, as a
menu's, is bordered in yellow.

Focus moves to the nearest control the way the key points: up and down to
any control above or below, preferring one in line; left and right only to
a control in line, so a row's last control keeps the focus.
"""

from collections.abc import Mapping

import pygame

import src.const as const
from src.configuration import GameSettingsRepository
from src.UI import menu_pointer, ui

UP = "up"
DOWN = "down"
LEFT = "left"
RIGHT = "right"
SELECT = "select"
BACK = "back"
DIRECTIONS = (UP, DOWN, LEFT, RIGHT)
RESERVED_KEYS = {pygame.K_ESCAPE: "Esc", pygame.K_F1: "F1", pygame.K_F10: "F10"}

# Each player's control, as named in the key settings, and its menu command.
MENU_CONTROLS = {
    "Forward": UP,
    "Down": DOWN,
    "Left": LEFT,
    "Right": RIGHT,
    "Action 1": SELECT,
    "Action 2": BACK,
}

# A focus either player's keys move.
FOCUS_COLOR = (255, 220, 0)
FOCUS_WIDTH = 3
# A player's own focus, edged by a black line on each side, so it stands
# apart from the frames and fills in their colour that it can touch.
PLAYER_FOCUS_COLORS = {1: const.P1_COLOR, 2: const.P2_COLOR}
FOCUS_EDGE_COLOR = (0, 0, 0)
FOCUS_EDGE_WIDTH = 1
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
            if code is not None and code not in RESERVED_KEYS:
                keys.setdefault(code, (player, command))
    # An assigned Enter key always wins over the menu shortcut.
    keys.setdefault(pygame.K_RETURN, (1, SELECT))
    return keys


def menu_command(event, key_map):
    """The ``(player, command)`` a key press makes, or None."""

    if event.type != pygame.KEYDOWN:
        return None
    return key_map.get(event.key)


def back_click(event):
    """Menus opt in so right-drag and player-specific actions stay independent."""
    return event.type == pygame.MOUSEBUTTONDOWN and event.button == 3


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
    """The outside of the coloured border round a focused control."""

    return pygame.Rect(rect).inflate(2 * FOCUS_WIDTH, 2 * FOCUS_WIDTH)


def focus_bounds(rect) -> pygame.Rect:
    """The outside of all a player's focus draws round a control: its
    border and the black line round that."""

    return focus_ring(rect).inflate(2 * FOCUS_EDGE_WIDTH, 2 * FOCUS_EDGE_WIDTH)


def draw_focus(surface, rect, border_radius=0, players=()) -> None:
    """The border of a focused control, just outside it: yellow for a
    focus either player's keys move; for ``players``' own focus, in their
    colour, split down the middle when both are on it, player 1's colour
    on the left, with a black line just outside the border and another
    just inside it, on the control's edge."""

    rect = pygame.Rect(rect)
    ring = focus_ring(rect)
    radius = border_radius + FOCUS_WIDTH if border_radius else 0
    if not players:
        pygame.draw.rect(surface, FOCUS_COLOR, ring, FOCUS_WIDTH, border_radius=radius)
        return

    edge = FOCUS_EDGE_WIDTH
    pygame.draw.rect(
        surface,
        FOCUS_EDGE_COLOR,
        focus_bounds(rect),
        edge,
        border_radius=radius + edge if radius else 0,
    )
    pygame.draw.rect(surface, FOCUS_EDGE_COLOR, rect, edge, border_radius=border_radius)
    players = sorted(set(players))
    clip = surface.get_clip()
    for index, player in enumerate(players):
        left = ring.left + ring.width * index // len(players)
        right = ring.left + ring.width * (index + 1) // len(players)
        surface.set_clip(pygame.Rect(left, ring.top, right - left, ring.height).clip(clip))
        pygame.draw.rect(
            surface, PLAYER_FOCUS_COLORS[player], ring, FOCUS_WIDTH, border_radius=radius
        )
    surface.set_clip(clip)


def draw_player_focuses(surface, focuses) -> None:
    """Each player's focus, ``focuses`` mapping a player to the rect their
    focus is on and its corner radius: a control both are on, as Confirm,
    gets one border split between them."""

    controls = {}
    for player, (rect, border_radius) in sorted(focuses.items()):
        rect = pygame.Rect(rect)
        controls.setdefault(tuple(rect), (rect, border_radius, []))[2].append(player)
    for rect, border_radius, players in controls.values():
        draw_focus(surface, rect, border_radius, players)


def target_at(rects, pos):
    return next((name for name, rect in rects.items() if rect.collidepoint(pos)), None)


def draw_hover(surface, rect, radius=0):
    """Inset the hover outline so it leaves player rings intact."""
    pygame.draw.rect(surface, ui.WHITE, rect.inflate(-2, -2), 1, border_radius=radius)


class SharedButtons:
    """Mouse focus on the common actions, independent of either player."""

    def __init__(self, **buttons):
        self.rects = {name: button.rect for name, button in buttons.items()}
        self.focus = None

    def click(self, event, sounds=None):
        """Return whether the click belongs to this row and any action it activated."""
        target = target_at(self.rects, event.pos)
        if event.button != 1 or target is None:
            self.focus = None
            return target is not None, None
        if target == self.focus:
            self.focus = None
            return True, target
        self.focus = target
        if sounds:
            sounds.play_sound(ui.MOVE_SOUND)
        return True, None

    def draw(self, surface):
        mouse = pygame.mouse.get_pos()
        for name, rect in self.rects.items():
            if self.focus == name:
                # The outer border still belongs to the players, even when split.
                pygame.draw.rect(surface, FOCUS_COLOR, rect.inflate(-2, -2), 3, border_radius=4)
            elif rect.collidepoint(mouse):
                draw_hover(surface, rect, 4)


def last_input(event, previous):
    """Whether the keyboard or the mouse was used last, after ``event``:
    ship names show under the focus while the keyboard is in use, and
    under the pointer while the mouse is."""

    if event.type == pygame.KEYDOWN:
        return KEYBOARD
    if event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN):
        return MOUSE
    return previous


def draw_focused_ship_tooltip(surface, label, rect, focused_rects=(), bounds=None):
    """A focused ship's name, hung just below its ring, or above it, so
    it hides neither the ship nor its ring and the ring's black line, nor
    another of the ``focused_rects`` (the other player's focus) where it
    can help it; inside ``bounds``, the screen by default."""

    ring = focus_bounds(rect)
    others = [focus_bounds(other) for other in focused_rects if pygame.Rect(other) != pygame.Rect(rect)]
    return ui.draw_ship_tooltip(
        surface, label, ring.center, rect, clear_of=ring, avoid=others, bounds=bounds
    )


# Left or Right held on a slider steps it again after this long, then this
# often, until let go.
STEP = "step"
STEP_REPEAT_DELAY_SECONDS = 0.4
STEP_REPEAT_INTERVAL_SECONDS = 0.08


def draw_menu_focus(surface, rects, selected, border_radius=5):
    """Keep the selection visible while pointing at another control."""
    mouse = menu_pointer.position(surface)
    for name, rect in rects.items():
        if name == selected:
            draw_focus(surface, rect, border_radius)
        elif rect.collidepoint(mouse):
            pygame.draw.rect(surface, ui.WHITE, rect, 2, border_radius=border_radius)


class MenuFocus:
    """One focus that either player's keys move over a menu's controls,
    for the menus outside Play Game, which have no sides: Forward, Down,
    Left and Right move it, Action 1 uses what it is on and Action 2 goes
    back, as Escape does. On a slider (one of ``steppers``) Left and Right
    step its value instead, again and again while held. A visible click
    moves this same focus or activates the selected control.

    ``rects`` maps each control's name to its rect; ``first`` is where the
    focus starts."""

    def __init__(self, rects, first, *, steppers=(), key_map=None, screen=None, fixed_pointer=False):
        self.rects = dict(rects)
        self.focus = first
        self.steppers = frozenset(steppers)
        self.key_map = menu_key_map() if key_map is None else key_map
        self.pointer = menu_pointer.MenuPointer(screen)
        self.fixed_pointer = fixed_pointer
        self.input_mode = MOUSE
        # The held key stepping a slider: (key, name, delta, seconds left
        # until its next step).
        self._held = None

    def handle(self, event, sounds=None, *, wheel=False):
        """Move the focus for a direction, sounding a move unless the edge
        keeps it, and return what else ``event`` asks of the menu:
        ``(SELECT, name)``, ``(BACK, name)``, ``(STEP, name, delta)`` with
        delta 1 or -1, or None."""

        if not self.pointer.wheel_focus:
            self.pointer.anchor = self.rects[self.focus].center
        command = menu_command(event, self.key_map)
        keyboard = command is not None or event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
        consumed = not self.fixed_pointer and self.pointer.consume(event, keyboard=keyboard, wheel=wheel)
        if not consumed or pygame.mouse.get_visible():
            self.input_mode = last_input(event, self.input_mode)
        if consumed:
            return None
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self._held = None
            target = target_at(self.rects, event.pos)
            if target == self.focus:
                return (SELECT, target)
            if target is not None:
                self.focus = target
                if sounds:
                    sounds.play_sound(ui.MOVE_SOUND)
            return None
        if event.type == pygame.WINDOWFOCUSLOST:
            self._held = None
        if back_click(event):
            self._held = None
            return (BACK, self.focus)
        if event.type == pygame.KEYUP:
            if self._held is not None and self._held[0] == event.key:
                self._held = None
            return None
        if event.type != pygame.KEYDOWN:
            return None
        if event.key == pygame.K_ESCAPE:
            return (BACK, self.focus)
        if command is None:
            return None
        command = command[1]
        if command in (LEFT, RIGHT) and self.focus in self.steppers:
            delta = 1 if command == RIGHT else -1
            self._held = (event.key, self.focus, delta, STEP_REPEAT_DELAY_SECONDS)
            return (STEP, self.focus, delta)
        if command in DIRECTIONS:
            self._held = None
            was = self.focus
            self.focus = next_focus(self.rects, was, command)
            if self.focus != was and sounds:
                sounds.play_sound(ui.MOVE_SOUND)
            return None
        return (command, self.focus)

    def update(self, elapsed_seconds):
        """The steps a held key makes over ``elapsed_seconds``."""

        if self._held is None:
            return []
        key, name, delta, left = self._held
        if name != self.focus:
            self._held = None
            return []
        steps = []
        left -= elapsed_seconds
        while left <= 0:
            steps.append((STEP, name, delta))
            left += STEP_REPEAT_INTERVAL_SECONDS
        self._held = (key, name, delta, left)
        return steps

    def reload_keys(self, bindings=None):
        """Take up changed key settings, such as after Input Keys."""

        self.key_map = menu_key_map(bindings)

    def draw(self, surface, border_radius=5):
        self.pointer.anchor = self.rects[self.focus].center
        draw_menu_focus(surface, self.rects, self.focus, border_radius)


def step_slider(slider, delta, sounds=None):
    """Step a slider a notch, sounding a move unless it is at its end."""
    was = slider.value
    slider.adjust_value(delta > 0)
    if slider.value != was and sounds:
        sounds.play_sound(ui.MOVE_SOUND)


def use_menu_command(command, sliders, buttons, back, sounds=None):
    """Do what a ``MenuFocus`` command asks of a menu: step one of
    ``sliders``, press one of ``buttons`` (a success), or go ``back`` (a
    move). Action 1 on a slider does nothing."""
    kind, target = command[0], command[1]
    if kind == STEP:
        step_slider(sliders[target], command[2], sounds)
    elif kind == BACK:
        if sounds:
            sounds.play_sound(ui.MOVE_SOUND)
        back()
    elif target in buttons:
        if sounds:
            sounds.play_sound(ui.SUCCESS_SOUND)
        buttons[target].callback()
