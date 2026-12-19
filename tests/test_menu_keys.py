import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

pygame.init()
pygame.display.set_mode((1, 1))

import src.const as const
from src.configuration import GameSettingsRepository
from src.Menus import pick_fleet, pick_ship
from src.Objects.Ships.catalog import SHIP_DEFINITIONS
from src.UI import defeated_ship, menu_keys, ui, ui_box, ui_button
from src.UI.match_dialog import EndMatchDialog, confirm_end_match
from src.UI.menu_keys import (
    BACK,
    DOWN,
    FOCUS_COLOR,
    FOCUS_WIDTH,
    KEYBOARD,
    LEFT,
    MOUSE,
    RIGHT,
    SELECT,
    UP,
    draw_focus,
    last_input,
    menu_command,
    menu_key_map,
    next_focus,
)
from src.UI.player_type import PlayerTypePicker


def _key(code):
    return pygame.event.Event(pygame.KEYDOWN, key=code, mod=0, unicode="")


def _ring_halves(surface, rect):
    """The colours of the focus ring round ``rect``: its left half's, on
    its side and its top, and its right half's."""
    rect = pygame.Rect(rect)
    return (
        {
            tuple(surface.get_at((rect.left - 2, rect.centery))[:3]),
            tuple(surface.get_at((rect.centerx - 2, rect.top - 2))[:3]),
        },
        {
            tuple(surface.get_at((rect.centerx + 2, rect.top - 2))[:3]),
            tuple(surface.get_at((rect.right + 1, rect.centery))[:3]),
        },
    )


P1_RING = ({const.P1_COLOR}, {const.P1_COLOR})
P2_RING = ({const.P2_COLOR}, {const.P2_COLOR})
SPLIT_RING = ({const.P1_COLOR}, {const.P2_COLOR})


P1 = {
    UP: pygame.K_w,
    DOWN: pygame.K_s,
    LEFT: pygame.K_a,
    RIGHT: pygame.K_d,
    SELECT: pygame.K_TAB,
    BACK: pygame.K_BACKQUOTE,
}
P2 = {
    UP: pygame.K_UP,
    DOWN: pygame.K_DOWN,
    LEFT: pygame.K_LEFT,
    RIGHT: pygame.K_RIGHT,
    SELECT: pygame.K_RCTRL,
    BACK: pygame.K_RSHIFT,
}


class ButtonInputTests(unittest.TestCase):
    def test_only_left_click_can_activate_buttons_and_checkboxes(self):
        callback = mock.Mock()
        button = ui_button.Button(10, 10, 120, 40, "Start", callback)
        toggle = ui_button.ToggleButton(10, 10, 120, 40, "Toggle")
        check = ui_button.Checkbox(10, 10, 120, 40, "Check")
        for mouse_button in (2, 3, 4, 5, 1):
            for control in (button, toggle, check):
                control.handle_event(pygame.event.Event(
                    pygame.MOUSEBUTTONDOWN, button=mouse_button, pos=control.rect.center,
                ))
            self.assertEqual(toggle.value, mouse_button == 1)
            self.assertEqual(check.is_checked, mouse_button == 1)
            self.assertEqual(callback.called, mouse_button == 1)
        callback.assert_called_once()


class MenuKeyTests(unittest.TestCase):
    def test_each_player_has_a_down_key(self):
        self.assertEqual(const.DEFAULT_KEYS["Player 1: Down"], pygame.K_s)
        self.assertEqual(const.DEFAULT_KEYS["Player 2: Down"], pygame.K_DOWN)

    def test_settings_saved_before_down_existed_get_its_default(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "game.json"
            saved = {
                label: code
                for label, code in const.DEFAULT_KEYS.items()
                if not label.endswith("Down")
            }
            saved["Player 1: Left"] = pygame.K_j
            path.write_text(json.dumps(saved), encoding="utf-8")
            keys = GameSettingsRepository(path, const.DEFAULT_KEYS).load().key_codes()
        self.assertEqual(keys["Player 1: Down"], pygame.K_s)
        self.assertEqual(keys["Player 2: Down"], pygame.K_DOWN)
        self.assertEqual(keys["Player 1: Left"], pygame.K_j)

    def test_each_players_keys_move_and_use_their_focus(self):
        keys = menu_key_map(const.DEFAULT_KEYS)
        for player, commands in ((1, P1), (2, P2)):
            for command, code in commands.items():
                with self.subTest(player=player, command=command):
                    self.assertEqual(menu_command(_key(code), keys), (player, command))
        self.assertIsNone(menu_command(_key(pygame.K_ESCAPE), keys))
        self.assertIsNone(
            menu_command(pygame.event.Event(pygame.KEYUP, key=pygame.K_TAB), keys)
        )

    def test_enter_is_only_a_fallback_and_old_system_bindings_are_ignored(self):
        self.assertEqual(menu_key_map({})[pygame.K_RETURN], (1, SELECT))
        keys = menu_key_map({"Player 1: Action 1": pygame.K_F10, "Player 1: Action 2": pygame.K_ESCAPE,
                             "Player 2: Right": pygame.K_RETURN, "Player 2: Forward": pygame.K_F1})
        self.assertEqual(keys, {pygame.K_RETURN: (2, RIGHT)})

    def test_a_key_bound_twice_is_player_ones(self):
        bindings = dict(const.DEFAULT_KEYS)
        bindings["Player 2: Action 1"] = pygame.K_TAB
        self.assertEqual(menu_key_map(bindings)[pygame.K_TAB], (1, SELECT))

    def test_the_input_in_use_follows_the_last_event(self):
        self.assertEqual(last_input(_key(pygame.K_s), MOUSE), KEYBOARD)
        motion = pygame.event.Event(pygame.MOUSEMOTION, pos=(1, 1), rel=(1, 1), buttons=(0, 0, 0))
        self.assertEqual(last_input(motion, KEYBOARD), MOUSE)
        self.assertEqual(last_input(pygame.event.Event(pygame.WINDOWFOCUSLOST), KEYBOARD), KEYBOARD)


class NextFocusTests(unittest.TestCase):
    def setUp(self):
        # A wide control and a narrow one over a 3 by 2 grid, and a button
        # under the grid's right.
        self.rects = {
            "wide": pygame.Rect(0, 0, 60, 20),
            "narrow": pygame.Rect(70, 0, 20, 20),
            "button": pygame.Rect(80, 120, 40, 20),
        }
        for row in range(2):
            for col in range(3):
                self.rects[row * 3 + col] = pygame.Rect(col * 30, 30 + row * 30, 25, 25)

    def test_moves_along_rows_and_columns(self):
        self.assertEqual(next_focus(self.rects, 0, RIGHT), 1)
        self.assertEqual(next_focus(self.rects, 1, LEFT), 0)
        self.assertEqual(next_focus(self.rects, 1, DOWN), 4)
        self.assertEqual(next_focus(self.rects, 4, UP), 1)

    def test_a_rows_last_control_keeps_the_focus_sideways(self):
        self.assertEqual(next_focus(self.rects, 2, RIGHT), 2)
        self.assertEqual(next_focus(self.rects, 3, LEFT), 3)
        self.assertEqual(next_focus(self.rects, "button", LEFT), "button")

    def test_up_and_down_prefer_a_control_in_line(self):
        # Of the two cells under the wide control, the one nearer its middle.
        self.assertEqual(next_focus(self.rects, "wide", DOWN), 1)
        self.assertEqual(next_focus(self.rects, 2, UP), "narrow")
        self.assertEqual(next_focus(self.rects, 0, UP), "wide")
        # Down from the grid's bottom row reaches the button out of line.
        self.assertEqual(next_focus(self.rects, 3, DOWN), "button")
        self.assertEqual(next_focus(self.rects, "button", UP), 5)

    def test_the_edge_keeps_the_focus(self):
        self.assertEqual(next_focus(self.rects, "wide", UP), "wide")
        self.assertEqual(next_focus(self.rects, "button", DOWN), "button")


class FocusRingTests(unittest.TestCase):
    BACKGROUND = (90, 90, 90)

    def _surface(self, size=(80, 60)):
        surface = pygame.Surface(size)
        surface.fill(self.BACKGROUND)
        return surface

    def test_a_focus_either_player_moves_is_ringed_in_yellow_just_outside_the_control(self):
        surface = self._surface()
        rect = pygame.Rect(20, 20, 20, 20)
        draw_focus(surface, rect)
        self.assertEqual(surface.get_at((rect.left - 1, rect.centery))[:3], FOCUS_COLOR)
        self.assertEqual(surface.get_at((rect.left - FOCUS_WIDTH, rect.centery))[:3], FOCUS_COLOR)
        # No black lines: the control and what is round it are untouched.
        self.assertEqual(surface.get_at((rect.left, rect.centery))[:3], self.BACKGROUND)
        self.assertEqual(
            surface.get_at((rect.left - FOCUS_WIDTH - 1, rect.centery))[:3], self.BACKGROUND
        )

    def test_a_players_focus_is_ringed_in_their_colour_between_black_lines(self):
        rect = pygame.Rect(30, 20, 20, 20)
        left, y = rect.left, rect.centery
        for player, colour in ((1, const.P1_COLOR), (2, const.P2_COLOR)):
            with self.subTest(player=player):
                surface = self._surface()
                draw_focus(surface, rect, players=(player,))
                self.assertEqual(surface.get_at((left + 1, y))[:3], self.BACKGROUND)
                self.assertEqual(surface.get_at((left, y))[:3], (0, 0, 0))
                self.assertEqual(surface.get_at((left - 1, y))[:3], colour)
                self.assertEqual(surface.get_at((left - FOCUS_WIDTH, y))[:3], colour)
                self.assertEqual(surface.get_at((left - FOCUS_WIDTH - 1, y))[:3], (0, 0, 0))
                self.assertEqual(
                    surface.get_at((left - FOCUS_WIDTH - 2, y))[:3], self.BACKGROUND
                )
        self.assertEqual(menu_keys.focus_bounds(rect).left, left - FOCUS_WIDTH - 1)

    def test_a_control_both_players_are_on_is_split_player_one_on_the_left(self):
        surface = self._surface()
        rect = pygame.Rect(20, 20, 40, 20)
        draw_focus(surface, rect, 5, players=(2, 1))
        self.assertEqual(_ring_halves(surface, rect), SPLIT_RING)

    def test_each_players_focus_is_drawn_and_one_control_both_are_on_split(self):
        shared = pygame.Rect(20, 20, 40, 20)
        own = pygame.Rect(20, 60, 40, 20)
        surface = self._surface((80, 100))
        menu_keys.draw_player_focuses(surface, {1: (shared, 5), 2: (shared.copy(), 5)})
        self.assertEqual(_ring_halves(surface, shared), SPLIT_RING)
        self.assertEqual(surface.get_at((own.left - 2, own.centery))[:3], self.BACKGROUND)

        surface = self._surface((80, 100))
        menu_keys.draw_player_focuses(surface, {1: (shared, 5), 2: (own, 0)})
        self.assertEqual(_ring_halves(surface, shared), P1_RING)
        self.assertEqual(_ring_halves(surface, own), P2_RING)


class EndMatchKeyboardTests(unittest.TestCase):
    def setUp(self):
        self.dialog = EndMatchDialog(pygame.Surface((800, 600)), menu_key_map(const.DEFAULT_KEYS))

    def test_the_focus_starts_on_cancel(self):
        self.assertEqual(self.dialog.focus, "cancel")
        self.assertIs(self.dialog.handle_event(_key(P1[SELECT])), False)

    def test_either_player_moves_to_confirm_and_presses_it(self):
        self.assertIsNone(self.dialog.handle_event(_key(P2[LEFT])))
        self.assertEqual(self.dialog.focus, "confirm")
        self.assertIs(self.dialog.handle_event(_key(P1[SELECT])), True)

    def test_action_2_continues_the_match(self):
        self.dialog.handle_event(_key(P1[LEFT]))
        self.assertIs(self.dialog.handle_event(_key(P2[BACK])), False)

    def test_right_click_cancels_even_over_focused_yes(self):
        self.dialog.handle_event(_key(P1[LEFT]))
        right = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=self.dialog.confirm_button.rect.center)
        self.assertIs(self.dialog.handle_event(right), False)

    def test_a_move_sounds_but_not_one_the_edge_stops(self):
        sounds = mock.Mock()
        self.dialog.handle_event(_key(P1[RIGHT]), sounds)
        sounds.play_sound.assert_not_called()
        self.dialog.handle_event(_key(P2[LEFT]), sounds)
        self.dialog.handle_event(_key(P1[LEFT]), sounds)
        self.assertEqual(sounds.play_sound.call_args_list, [mock.call("move")])
        self.assertIs(self.dialog.handle_event(_key(P2[SELECT]), sounds), True)
        self.assertEqual(
            sounds.play_sound.call_args_list, [mock.call("move"), mock.call("success")]
        )

    def test_the_prompt_sounds_as_it_opens_and_as_it_is_answered(self):
        sounds = mock.Mock()
        get = _scripted_events(self, _presses(P1[RIGHT], P1[BACK]))
        with mock.patch.object(
            menu_keys, "load_bindings", lambda: dict(const.DEFAULT_KEYS)
        ), mock.patch("pygame.event.get", get):
            self.assertIs(confirm_end_match(pygame.Surface((800, 600)), sounds), False)
        # Opened, then closed with the match going on.
        self.assertEqual(
            sounds.play_sound.call_args_list, [mock.call("success"), mock.call("move")]
        )

    def test_the_focused_button_is_ringed(self):
        screen = pygame.Surface((800, 600))
        self.dialog.draw(screen, pygame.Surface((800, 600)))
        rect = self.dialog.cancel_button.rect
        self.assertEqual(screen.get_at((rect.centerx, rect.top - 2))[:3], FOCUS_COLOR)
        rect = self.dialog.confirm_button.rect
        self.assertNotEqual(screen.get_at((rect.centerx, rect.top - 2))[:3], FOCUS_COLOR)


class OverlayFocusTests(unittest.TestCase):
    def test_the_player_type_overlay_starts_on_the_type_shown(self):
        anchor = pygame.Rect(50, 100, 500, 400)
        picker = PlayerTypePicker(1, anchor, "coded", ("coded", "human"))
        self.assertEqual(picker.focus, "coded")
        self.assertEqual(set(picker.focus_rects()), {"coded", "human", "cancel"})
        self.assertEqual(next_focus(picker.focus_rects(), "coded", DOWN), "human")
        self.assertEqual(next_focus(picker.focus_rects(), "coded", UP), "cancel")

    def test_the_ship_picker_moves_over_its_ships_and_cancel(self):
        names = list(SHIP_DEFINITIONS)[:7]
        catalog = {name: SHIP_DEFINITIONS[name] for name in names}
        sprites = {name: pygame.Surface((20, 10), pygame.SRCALPHA) for name in names}
        picker = pick_fleet.ShipPickerModal(1, 0, catalog, sprites)
        self.assertEqual(picker.focus, 0)
        self.assertEqual(set(picker.focus_rects()), {*range(7), "cancel"})
        self.assertEqual(next_focus(picker.focus_rects(), 0, DOWN), 5)
        self.assertEqual(next_focus(picker.focus_rects(), 5, RIGHT), 6)
        self.assertEqual(next_focus(picker.focus_rects(), 6, RIGHT), 6)
        self.assertEqual(next_focus(picker.focus_rects(), 4, UP), "cancel")
        self.assertEqual(picker.index_of(names[3]), 3)
        picker.focus = 3
        self.assertEqual(picker.focused_ship()[0], names[3])
        picker.focus = "cancel"
        self.assertIsNone(picker.focused_ship())

    def test_the_ship_picker_names_the_focused_ship_while_keys_are_in_use(self):
        names = list(SHIP_DEFINITIONS)[:3]
        catalog = {name: SHIP_DEFINITIONS[name] for name in names}
        sprites = {name: pygame.Surface((20, 10), pygame.SRCALPHA) for name in names}
        picker = pick_fleet.ShipPickerModal(1, 0, catalog, sprites)
        picker.focus = 2
        font = pygame.font.SysFont(None, 30)
        with mock.patch("src.UI.ui.draw_ship_tooltip") as tooltip, mock.patch(
            "pygame.mouse.get_pos", return_value=(-1, -1)
        ):
            screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
            picker.draw(screen, font, keyboard=True)
            tooltip.assert_called_once()
            self.assertIn(names[2], tooltip.call_args.args[1])
            # It hangs clear of the focused ship's ring and the ring's black
            # line, not from its middle.
            self.assertEqual(
                tooltip.call_args.kwargs["clear_of"],
                menu_keys.focus_bounds(picker.cell_rects[2]),
            )
            tooltip.reset_mock()
            picker.draw(screen, font)
            tooltip.assert_not_called()
        # The picker's player's focus, in their colour.
        rect = picker.cell_rects[2]
        self.assertEqual(screen.get_at((rect.centerx, rect.top - 2))[:3], const.P1_COLOR)

    def test_an_overlays_focus_is_in_its_players_colour(self):
        names = list(SHIP_DEFINITIONS)[:3]
        catalog = {name: SHIP_DEFINITIONS[name] for name in names}
        sprites = {name: pygame.Surface((20, 10), pygame.SRCALPHA) for name in names}
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        font = pygame.font.SysFont(None, 30)
        with mock.patch("pygame.mouse.get_pos", return_value=(-1, -1)):
            ships = pick_fleet.ShipPickerModal(2, 0, catalog, sprites)
            ships.draw(screen, font)
            rect = ships.cell_rects[0]
            self.assertEqual(screen.get_at((rect.centerx, rect.top - 2))[:3], const.P2_COLOR)
            types = PlayerTypePicker(
                2, pygame.Rect(50, 100, 500, 400), "human", ("coded", "human")
            )
            types.draw(screen)
            rect = types.focus_rects()["human"]
            self.assertEqual(screen.get_at((rect.centerx, rect.top - 2))[:3], const.P2_COLOR)

    def test_a_focused_ships_name_hides_neither_the_ship_nor_its_ring(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        label = "Androsynth Guardian: 15"
        ring = menu_keys.focus_bounds

        # Below the ring, with nothing in the way.
        ship = pygame.Rect(200, 200, 150, 150)
        drawn = menu_keys.draw_focused_ship_tooltip(screen, label, ship)
        self.assertFalse(drawn.colliderect(ring(ship)))
        self.assertGreater(drawn.top, ring(ship).bottom)
        # Above it, at the bottom of the screen.
        low = pygame.Rect(200, const.SCREEN_HEIGHT - 160, 150, 150)
        drawn = menu_keys.draw_focused_ship_tooltip(screen, label, low)
        self.assertFalse(drawn.colliderect(ring(low)))
        self.assertLess(drawn.bottom, ring(low).top)
        # Above it, where below would cover the other player's focus.
        other = pygame.Rect(240, 360, 80, 80)
        drawn = menu_keys.draw_focused_ship_tooltip(screen, label, ship, [ship, other])
        self.assertFalse(drawn.colliderect(ring(ship)))
        self.assertFalse(drawn.colliderect(ring(other)))
        # At the screen's side it moves sideways only.
        edge = pygame.Rect(0, 200, 40, 40)
        drawn = menu_keys.draw_focused_ship_tooltip(screen, label, edge)
        self.assertEqual(drawn.left, 0)
        self.assertGreater(drawn.top, ring(edge).bottom)


class _ScreenLeft(Exception):
    """Leaves a screen once its scripted events are spent."""


def _scripted_events(test, events, stop=False):
    """pygame.event.get returning one event a frame, failing the test if
    the screen outlasts them, or with ``stop`` leaving it by raising
    ``_ScreenLeft``. ``get.delivered`` counts the events given."""

    queue = list(events)

    def get(*_args, **_kwargs):
        if not queue:
            if stop:
                raise _ScreenLeft
            test.fail("The screen was still open after the last key")
        get.delivered += 1
        return [queue.pop(0)]

    get.delivered = 0
    return get


def _sound_recorder(get, heard):
    """A sound manager adding to ``heard``, for each sound, the index of
    the event among ``get``'s it came from and the sound's name."""

    sounds = mock.Mock()
    sounds.play_sound.side_effect = lambda name: heard.append((get.delivered - 1, name))
    return sounds


def _expected_sounds(presses):
    """The ``heard`` that ``presses``, ``(key, sound or None)``, make."""

    return [(index, sound) for index, (_, sound) in enumerate(presses) if sound]


MOVE, SUCCESS, FAILURE = "move", "success", "failure"


ESCAPE = pygame.K_ESCAPE


def _presses(*codes):
    return [_key(code) for code in codes]


def _slot_click(player, index, button=1):
    panels = ui_box.create_player_fleet_panels(
        pick_fleet.FLEET_COLUMNS, pick_fleet.FLEET_TOP, ui.SELECTION_WIDTH,
        ui.FLEET_HEIGHT, pick_fleet.FLEET_ICON_SIZE,
    )
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=button, pos=panels[player].slot_rect(index).center)


def _shared_click(left=True, button=1):
    x = ui.ok_button_left if left else ui.can_button_left
    rect = pygame.Rect(x, ui.ok_button_top, ui.ok_button_width, ui.ok_button_height)
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=button, pos=rect.center)


class FleetScreenKeyboardTests(unittest.TestCase):
    # Both players build their fleets at once, each with their own
    # overlays on their own half; and so on.
    def _events(self):
        return _presses(
            # Player 1 opens the player types and, while they are open,
            # player 2 a ship picker for their first slot.
            P1[SELECT], P2[DOWN], P2[SELECT],
            # Player 1 passes Original to choose Coded, player 2 the first ship.
            P1[UP], P1[UP], P1[SELECT], P2[SELECT],
            # Player 1 puts the catalog's second ship in a slot.
            P1[DOWN], P1[SELECT], P1[RIGHT], P1[SELECT],
            # Player 2 puts another in the next slot, and takes it out.
            P2[RIGHT], P2[SELECT], P2[SELECT], P2[BACK],
            # Player 2 opens a picker: player 1's Confirm waits until
            # Action 2 closes it unchanged.
            P2[SELECT], *([P1[DOWN]] * 9), P1[SELECT], P2[BACK], P1[SELECT],
            # Then right to Cancel.
            P1[RIGHT], P1[SELECT],
        )

    def _run(self, events, heard=None, screen=None):
        """The fleet screen run on ``events``: the save's and the ship
        screen's mocks. With ``heard``, a list, it is left once the events
        are spent, and each sound adds the index of its event; with
        ``screen`` too, which then holds the last frame drawn."""
        get = _scripted_events(
            self, events, stop=heard is not None or screen is not None
        )
        sounds = None if heard is None else _sound_recorder(get, heard)
        if screen is None:
            screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            const, "FLEETS_JSON_PATH", Path(directory) / "fleets.json"
        ), mock.patch.object(
            pick_fleet,
            "load_ship_pilot_sources",
            lambda ships: {name: frozenset() for name in ships},
        ), mock.patch.object(
            menu_keys, "load_bindings", lambda: dict(const.DEFAULT_KEYS)
        ), mock.patch.object(pick_fleet, "save_fleets", wraps=pick_fleet.save_fleets) as save, mock.patch.object(
            pick_fleet.pick_ship, "run"
        ) as ship_screen, mock.patch(
            "pygame.event.get", get
        ):
            try:
                pick_fleet.run(screen, sounds)
            except _ScreenLeft:
                pass
        return save, ship_screen

    def test_failed_save_starts_the_confirmed_fleets_without_reloading(self):
        with mock.patch.object(pick_fleet.FleetsRepository, "save", side_effect=OSError("read-only")):
            _, picker = self._run(self._events())
        options = picker.call_args.kwargs
        self.assertTrue(options["save_failed"])
        with mock.patch.object(pick_ship.FleetsRepository, "load", side_effect=AssertionError):
            _, first, second = pick_ship.load_fleet_data(fleets=options["confirmed_fleets"])
        names = list(SHIP_DEFINITIONS)
        self.assertEqual([ship.name for ship in first], [names[1]])
        self.assertEqual([ship.name for ship in second], [names[0]])

    def test_both_players_build_fleets_and_confirm_without_a_mouse(self):
        names = list(SHIP_DEFINITIONS)
        save, ship_screen = self._run(self._events())
        save.assert_called_once()
        left, right, left_ai, right_ai = save.call_args.args
        self.assertEqual((left_ai, right_ai), ("coded", "human"))
        self.assertEqual(ship_screen.call_args.kwargs["player1_ai"], "coded")
        left_ships = [(index, ship[1]) for index, ship in enumerate(left.ships) if ship]
        right_ships = [(index, ship[1]) for index, ship in enumerate(right.ships) if ship]
        self.assertEqual(len(left_ships), 1)
        self.assertEqual(left_ships[0][1], names[1])
        self.assertEqual(len(right_ships), 1)
        self.assertEqual(right_ships[0][1], names[0])
        # Each went in the top row, under the player selector.
        self.assertLess(left_ships[0][0], const.SHIP_COLS)
        self.assertLess(right_ships[0][0], const.SHIP_COLS)

    def test_each_press_makes_uqms_sound_for_what_it_does(self):
        presses = [
            # Player 1's focus starts on their player selector, at the
            # control row's left end: left, up and Action 2 do nothing.
            (P1[LEFT], None), (P1[UP], None), (P1[BACK], None),
            # Along the row to Clear, which an empty fleet refuses.
            *[(P1[RIGHT], MOVE)] * 5, (P1[SELECT], FAILURE),
            # Fill the fleet with the picker's first ship...
            (P1[LEFT], MOVE), (P1[SELECT], SUCCESS), (P1[SELECT], SUCCESS),
            # ...which leaves 4x no room: it refuses to open a picker.
            (P1[LEFT], MOVE), (P1[SELECT], FAILURE),
            # Clear empties it.
            (P1[RIGHT], MOVE), (P1[RIGHT], MOVE), (P1[SELECT], SUCCESS),
            # Player 2's overlay leaves player 1's keys working their own
            # side: player 1 opens a picker beside it. Action 2 closes
            # player 2's...
            (P2[SELECT], SUCCESS), (P1[LEFT], MOVE), (P1[SELECT], SUCCESS),
            (P2[BACK], MOVE),
            # ...and Escape both at once, so Action 2 on Fill does nothing;
            # Escape with none open returns to the main menu.
            (P2[SELECT], SUCCESS), (ESCAPE, MOVE), (P1[BACK], None), (ESCAPE, MOVE),
        ]
        heard = []
        save, _ = self._run(_presses(*(code for code, _ in presses)), heard)
        save.assert_not_called()
        self.assertEqual(heard, _expected_sounds(presses))

    def test_click_focused_occupied_slot_replaces_and_right_click_only_removes_focused_slot(self):
        # Make two ships on the left and one on the right, then replace the first.
        events = [_slot_click(1, 0), *_presses(P1[SELECT], P1[SELECT], P1[RIGHT], P1[SELECT], P1[SELECT]),
                  _slot_click(2, 0), *_presses(P2[SELECT], P2[SELECT])]
        protected_click = len(events)
        events += [
            _slot_click(1, 0, 3),  # Slot 1 still has focus, so slot 0 is protected.
            _slot_click(1, 0), _slot_click(1, 0), _key(P1[RIGHT]), _key(P1[SELECT]),
            _slot_click(1, 1), _slot_click(1, 1, 3),
            _shared_click(), _shared_click(),
        ]
        heard = []
        with mock.patch("pygame.mouse.set_pos") as warp, mock.patch("pygame.mouse.set_visible") as visible:
            save, _ = self._run(events, heard=heard)
        self.assertNotIn(protected_click, [index for index, _ in heard])
        warp.assert_not_called()
        visible.assert_not_called()
        save.assert_called_once()
        left, right = save.call_args.args[:2]
        self.assertEqual([ship[1] for ship in left.ships if ship], [list(SHIP_DEFINITIONS)[1]])
        self.assertEqual(len([ship for ship in right.ships if ship]), 1)

    def test_right_click_only_closes_its_players_overlay(self):
        events = [_slot_click(1, 0), _key(P1[SELECT]), _slot_click(2, 0), _key(P2[SELECT]),
                  _slot_click(1, 0, 3), _key(P2[RIGHT]), _key(P2[SELECT]),
                  _key(P1[SELECT]), _key(P1[SELECT]), _shared_click(), _shared_click()]
        save, _ = self._run(events, heard=[])
        save.assert_called_once()
        left, right = save.call_args.args[:2]
        self.assertEqual((left.ships[0][1], right.ships[0][1]), tuple(list(SHIP_DEFINITIONS)[:2]))

    def test_shared_mouse_focus_does_not_move_either_player_or_accept_nonleft_buttons(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        events = [_slot_click(1, 0), _slot_click(2, 0)]
        events += [_shared_click(False, 3), _shared_click(False, 4), _shared_click(False)]
        save, _ = self._run(events, screen=screen)
        save.assert_not_called()
        cancel = pygame.Rect(ui.can_button_left, ui.ok_button_top, ui.ok_button_width, ui.ok_button_height)
        self.assertEqual(screen.get_at((cancel.left + 2, cancel.centery))[:3], FOCUS_COLOR)
        panels = ui_box.create_player_fleet_panels(
            pick_fleet.FLEET_COLUMNS, pick_fleet.FLEET_TOP, ui.SELECTION_WIDTH,
            ui.FLEET_HEIGHT, pick_fleet.FLEET_ICON_SIZE,
        )
        for player, ring in ((1, P1_RING), (2, P2_RING)):
            self.assertEqual(_ring_halves(screen, panels[player].slot_rect(0)), ring)

    def test_returning_from_quit_requires_fresh_mouse_focus_on_shared_buttons(self):
        heard = []
        with mock.patch("src.UI.match_dialog.quit_game") as quit_game:
            self._run([_shared_click(False), _key(pygame.K_F10), _shared_click(False)], heard=heard)
        self.assertTrue(quit_game.call_args.kwargs["fixed_pointer"])
        self.assertEqual(heard, [(0, MOVE), (2, MOVE)])

    def test_a_click_the_screen_refuses_sounds_a_failure_as_a_key_does(self):
        def click(rect):
            return pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, button=1, pos=pygame.Rect(rect).center
            )

        controls = pick_fleet.player_control_rects(int(0.033 * const.SCREEN_WIDTH))
        confirm = pygame.Rect(
            ui.ok_button_left, ui.ok_button_top, ui.ok_button_width, ui.ok_button_height
        )
        clicks = [
            # Clear and Confirm with the fleets empty; then 1 of Each.
            (click(controls["clear"]), MOVE),
            (click(controls["clear"]), FAILURE),
            (click(confirm), MOVE),
            (click(confirm), FAILURE),
            (click(controls["one_of_each"]), MOVE),
            (click(controls["one_of_each"]), SUCCESS),
        ]
        heard = []
        save, _ = self._run([event for event, _ in clicks], heard)
        save.assert_not_called()
        self.assertEqual(heard, _expected_sounds(clicks))

    def test_each_players_focus_is_in_their_colour_split_on_a_button_both_are_on(self):
        confirm = pygame.Rect(
            ui.ok_button_left, ui.ok_button_top, ui.ok_button_width, ui.ok_button_height
        )
        cancel = confirm.move(ui.can_button_left - ui.ok_button_left, 0)
        # Each player down to the bottom row and left to Confirm.
        both_on_confirm = _presses(
            *([P1[DOWN]] * 12), P1[LEFT], P1[LEFT], *([P2[DOWN]] * 12), P2[LEFT], P2[LEFT]
        )
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        self._run(both_on_confirm, screen=screen)
        self.assertEqual(_ring_halves(screen, confirm), SPLIT_RING)

        # Player 2 moves on to Cancel: Confirm is player 1's alone.
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        self._run(both_on_confirm + _presses(P2[RIGHT]), screen=screen)
        self.assertEqual(_ring_halves(screen, confirm), P1_RING)
        self.assertEqual(_ring_halves(screen, cancel), P2_RING)


class FleetScreenHalvesTests(unittest.TestCase):
    """Each player's clicks are on their own half: a picker each, both
    open at once, while Confirm, the players' both, waits for both."""

    def test_both_players_pick_at_once_by_mouse(self):
        def click(pos):
            return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=tuple(pos))

        panels = ui_box.create_player_fleet_panels(
            pick_fleet.FLEET_COLUMNS,
            pick_fleet.FLEET_TOP,
            ui.SELECTION_WIDTH,
            ui.FLEET_HEIGHT,
            pick_fleet.FLEET_ICON_SIZE,
        )
        catalog = dict(SHIP_DEFINITIONS)
        sprites = {name: pygame.Surface((10, 10)) for name in catalog}
        # As the screen has them: every ship with its Coded pilot.
        sources = pick_fleet.with_coded_pilots({name: frozenset() for name in catalog})
        pickers = {
            player: pick_fleet.ShipPickerModal(
                player, 0, catalog, sprites, pilot_sources=sources
            )
            for player in (1, 2)
        }

        def slot(player, index):
            return panels[player].slot_rect(index).center

        def cell(player, index):
            return pickers[player].cell_rects[index].center

        confirm = pygame.Rect(
            ui.ok_button_left, ui.ok_button_top, ui.ok_button_width, ui.ok_button_height
        ).center
        clicks = [
            # Player 2 opens a picker; player 1 too, beside it, and picks.
            (click(slot(2, 0)), MOVE),
            (click(slot(2, 0)), SUCCESS),
            (click(slot(1, 0)), MOVE),
            (click(slot(1, 0)), SUCCESS),
            (click(cell(1, 0)), SUCCESS),
            # Player 2 picks from theirs, which stayed open, then opens
            # another.
            (click(cell(2, 1)), MOVE),
            (click(cell(2, 1)), SUCCESS),
            (click(slot(2, 1)), MOVE),
            (click(slot(2, 1)), SUCCESS),
            # Both fleets have a ship, but Confirm waits for the picker.
            (click(confirm), MOVE),
            (click(confirm), FAILURE),
            # A click on player 2's half off their picker closes it.
            (click((const.SCREEN_WIDTH - 5, const.SCREEN_HEIGHT // 2)), MOVE),
            (click(confirm), MOVE),
            (click(confirm), SUCCESS),
        ]
        heard = []
        get = _scripted_events(self, [event for event, _ in clicks], stop=True)
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            const, "FLEETS_JSON_PATH", Path(directory) / "fleets.json"
        ), mock.patch.object(
            pick_fleet,
            "load_ship_pilot_sources",
            lambda ships: {name: frozenset() for name in ships},
        ), mock.patch.object(
            menu_keys, "load_bindings", lambda: dict(const.DEFAULT_KEYS)
        ), mock.patch.object(pick_fleet, "save_fleets", wraps=pick_fleet.save_fleets) as save, mock.patch.object(
            pick_fleet.pick_ship, "run"
        ) as ship_screen, mock.patch("pygame.event.get", get):
            try:
                pick_fleet.run(screen, _sound_recorder(get, heard))
            except _ScreenLeft:
                pass
        self.assertEqual(heard, _expected_sounds(clicks))
        ship_screen.assert_called_once()
        left, right = save.call_args.args[:2]
        names = list(catalog)
        self.assertEqual([ship[1] for ship in left.ships if ship], [names[0]])
        self.assertEqual([ship[1] for ship in right.ships if ship], [names[1]])

    def test_nothing_past_a_picker_is_darkened(self):
        panels = ui_box.create_player_fleet_panels(
            pick_fleet.FLEET_COLUMNS,
            pick_fleet.FLEET_TOP,
            ui.SELECTION_WIDTH,
            ui.FLEET_HEIGHT,
            pick_fleet.FLEET_ICON_SIZE,
        )
        events = [
            pygame.event.Event(pygame.USEREVENT),
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, button=1, pos=panels[1].slot_rect(0).center
            ),
            pygame.event.Event(pygame.USEREVENT),
        ]
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        events.insert(1, events[1])  # Focus the slot before opening its picker.
        frames = []
        get = _scripted_events(self, events, stop=True)

        def get_and_keep(*args, **kwargs):
            frames.append(screen.copy())
            return get(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            const, "FLEETS_JSON_PATH", Path(directory) / "fleets.json"
        ), mock.patch.object(
            pick_fleet,
            "load_ship_pilot_sources",
            lambda ships: {name: frozenset() for name in ships},
        ), mock.patch.object(
            menu_keys, "load_bindings", lambda: dict(const.DEFAULT_KEYS)
        ), mock.patch("pygame.mouse.get_pos", return_value=(-1, -1)), mock.patch(
            "pygame.event.get", get_and_keep
        ):
            try:
                pick_fleet.run(screen)
            except _ScreenLeft:
                pass
        before, after = frames[1], frames[4]
        picker = pick_fleet.ShipPickerModal(
            1,
            0,
            dict(SHIP_DEFINITIONS),
            {name: pygame.Surface((1, 1)) for name in SHIP_DEFINITIONS},
            pilot_sources=pick_fleet.with_coded_pilots(
                {name: frozenset() for name in SHIP_DEFINITIONS}
            ),
        ).rect
        # The picker was drawn...
        self.assertNotEqual(before.get_at(picker.center), after.get_at(picker.center))
        # ...and beside it and below it the screen is as it was.
        for point in (
            (picker.left - 3, picker.centery),
            (picker.right + 1, picker.centery),
            (picker.centerx, picker.bottom + 2),
            (picker.left - 3, picker.bottom + 2),
        ):
            self.assertEqual(before.get_at(point), after.get_at(point), point)


class ShipScreenKeyboardTests(unittest.TestCase):
    def _ship(self, name, slot):
        return SimpleNamespace(
            name=name,
            cost=SHIP_DEFINITIONS[name].cost,
            currently_alive=True,
            current_hp=10,
            fleet_slot_index=slot,
        )

    def _run(self, events, player1_ai="human", heard=None, spathi_alive=True, screen=None):
        """The ship screen run on ``events``, player 1's Earthling and
        Spathi against player 2's Orz: its result, the ships and the
        end-match prompt's mock. With ``heard`` or ``screen``, as the fleet
        screen's."""
        get = _scripted_events(self, events, stop=heard is not None or screen is not None)
        if screen is None:
            screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        earthling, spathi = self._ship("Earthling", 0), self._ship("Spathi", 1)
        spathi.currently_alive = spathi_alive
        orz = self._ship("Orz", 0)
        sounds = None if heard is None else _sound_recorder(get, heard)
        result = None
        with mock.patch.object(
            menu_keys, "load_bindings", lambda: dict(const.DEFAULT_KEYS)
        ), mock.patch("pygame.event.get", get), mock.patch.object(
            pick_ship, "confirm_end_match", return_value=True
        ) as end_match:
            try:
                result = pick_ship.run(
                    screen,
                    [earthling, spathi],
                    [orz],
                    start_battle=False,
                    player1_ai=player1_ai,
                    player2_ai="human",
                    menu_sound_manager=sounds,
                )
            except _ScreenLeft:
                pass
        return result, (earthling, spathi, orz), end_match

    def test_both_players_choose_and_continue_without_a_mouse(self):
        events = _presses(
            # Each goes down from Pick Random to the nearest ship.
            P1[DOWN], P1[SELECT],
            P2[DOWN], P2[SELECT], P2[BACK], P2[SELECT],
            *([P1[DOWN]] * 9), P1[SELECT],
        )
        result, (_earthling, spathi, orz), _ = self._run(events)
        self.assertEqual(result, (spathi, orz))

    def test_each_press_makes_uqms_sound_for_what_it_does(self):
        presses = [
            # Pick Random is at the top; nothing is picked to take back.
            (P1[UP], None), (P1[BACK], None),
            # Down to the dead Spathi, which can't be chosen.
            (P1[DOWN], MOVE), (P1[SELECT], FAILURE),
            # Left to the Earthling, chosen and taken back.
            (P1[LEFT], MOVE), (P1[SELECT], SUCCESS), (P1[BACK], SUCCESS),
            # Pick Random picks.
            (P1[UP], MOVE), (P1[SELECT], SUCCESS),
            # Continue before player 2 has chosen is refused.
            *[(P1[DOWN], MOVE)] * 2, (P1[SELECT], FAILURE),
        ]
        heard = []
        self._run(_presses(*(code for code, _ in presses)), heard=heard, spathi_alive=False)
        self.assertEqual(heard, _expected_sounds(presses))

    def test_mixed_picks_and_withdrawal_preserve_the_other_players_choice(self):
        events = [_slot_click(1, 0), _key(P1[SELECT]), _slot_click(2, 0), _slot_click(2, 0),
                  _slot_click(1, 1, 3), _shared_click(), _shared_click(),
                  _slot_click(1, 1), _slot_click(1, 1), _shared_click(), _shared_click()]
        heard = []
        with mock.patch("pygame.mouse.set_pos") as warp, mock.patch("pygame.mouse.set_visible") as visible:
            result, (_, spathi, orz), _ = self._run(events, heard=heard)
        warp.assert_not_called()
        visible.assert_not_called()
        self.assertIn((6, FAILURE), heard)
        self.assertEqual(result, (spathi, orz))

    def test_keyboard_focus_on_continue_does_not_prime_a_mouse_click(self):
        events = _presses(P1[DOWN], P1[SELECT], P2[DOWN], P2[SELECT], *([P1[DOWN]] * 9))
        heard = []
        result, _, _ = self._run([*events, _shared_click()], heard=heard)
        self.assertIsNone(result)
        self.assertEqual(heard[-1], (len(events), MOVE))

    def test_mouse_cannot_choose_for_an_ai_during_its_delay(self):
        panels = ui_box.create_player_fleet_panels(
            pick_fleet.FLEET_COLUMNS, pick_fleet.FLEET_TOP, ui.SELECTION_WIDTH,
            ui.FLEET_HEIGHT, pick_fleet.FLEET_ICON_SIZE, fleet_factory=ui_box.ShipSelectionFleet,
        )
        confirm = pygame.Rect(ui.ok_button_left, ui.ok_button_top, ui.ok_button_width, ui.ok_button_height)
        clicks = [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos)
                  for pos in (panels[2].slot_rect(0).center, panels[1].slot_rect(0).center, confirm.center)
                  for _ in range(2)]
        heard = []
        with mock.patch.object(const, "AI_SHIP_SELECTION_DELAY_SECONDS", 60):
            result, _, _ = self._run(clicks, player1_ai="coded", heard=heard)
        self.assertIsNone(result)
        self.assertEqual(heard, [(0, ui.MOVE_SOUND), (1, ui.SUCCESS_SOUND), (4, ui.MOVE_SOUND), (5, ui.FAILURE_SOUND)])

    def test_an_ai_players_keys_make_no_sound(self):
        heard = []
        with mock.patch.object(const, "AI_SHIP_SELECTION_DELAY_SECONDS", 60):
            self._run(_presses(P1[DOWN], P1[SELECT], P1[UP]), player1_ai="coded", heard=heard)
        self.assertEqual(heard, [])

    def test_pick_random_is_where_the_focus_starts(self):
        # Player 2's ship is over Cancel, left of which is Continue.
        events = _presses(
            P1[SELECT], P2[SELECT], *([P2[DOWN]] * 9), P2[LEFT], P2[SELECT]
        )
        result, (earthling, spathi, orz), end_match = self._run(events)
        end_match.assert_not_called()
        self.assertIn(result[0], (earthling, spathi))
        self.assertIs(result[1], orz)

    def test_a_survivors_player_starts_on_continue_and_has_no_pick_random(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        earthling, spathi = self._ship("Earthling", 0), self._ship("Spathi", 1)
        earthling.max_hp, earthling.current_energy, earthling.max_energy = 18, 6, 18
        earthling.captain_name = "Decker"
        orz = self._ship("Orz", 0)
        presses = [
            # Up from Continue as far as it goes: one move to the
            # survivor's ships, not on to Pick Random, whose place its
            # panel takes; then back down to Continue.
            (P1[UP], MOVE), *[(P1[UP], None)] * 9,
            (P1[DOWN], MOVE), *[(P1[DOWN], None)] * 9,
            # Continue is refused until player 2 has chosen.
            (P1[SELECT], FAILURE),
            (P2[DOWN], MOVE), (P2[SELECT], SUCCESS), (P1[SELECT], SUCCESS),
        ]
        events = _presses(*(code for code, _ in presses))
        heard = []
        get = _scripted_events(self, events)
        panel = pick_ship.survivor_panel.draw_survivor_panel
        with mock.patch.object(
            menu_keys, "load_bindings", lambda: dict(const.DEFAULT_KEYS)
        ), mock.patch("pygame.event.get", get), mock.patch.object(
            pick_ship.survivor_panel, "draw_survivor_panel", wraps=panel
        ) as drawn:
            result = pick_ship.run(
                screen,
                [earthling, spathi],
                [orz],
                start_battle=False,
                preselect_player1=earthling,
                player1_ai="human",
                player2_ai="human",
                menu_sound_manager=_sound_recorder(get, heard),
            )
        self.assertEqual(result, (earthling, orz))
        self.assertIs(drawn.call_args.args[2], earthling)
        self.assertEqual(heard, _expected_sounds(presses))

    def test_each_players_focus_is_in_their_colour_split_on_a_button_both_are_on(self):
        continue_ = pygame.Rect(
            ui.ok_button_left, ui.ok_button_top, ui.ok_button_width, ui.ok_button_height
        )
        cancel = continue_.move(ui.can_button_left - ui.ok_button_left, 0)
        both_on_continue = _presses(
            *([P1[DOWN]] * 12), P1[LEFT], P1[LEFT], *([P2[DOWN]] * 12), P2[LEFT], P2[LEFT]
        )
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        self._run(both_on_continue, screen=screen)
        self.assertEqual(_ring_halves(screen, continue_), SPLIT_RING)

        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        self._run(both_on_continue + _presses(P2[RIGHT]), screen=screen)
        self.assertEqual(_ring_halves(screen, continue_), P1_RING)
        self.assertEqual(_ring_halves(screen, cancel), P2_RING)

    def test_cancel_asks_to_end_the_match(self):
        events = _presses(*([P2[DOWN]] * 9), P2[SELECT])
        result, _ships, end_match = self._run(events)
        end_match.assert_called_once()
        self.assertEqual(result, (None, None))

    def _run_finished_match(self, events, delay=0.0):
        """The ship screen once player 2's fleet is gone, player 1's
        Earthling and Spathi left: its result, the buttons' texts, the
        end-match prompt's mock and the screen."""
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        earthling, spathi = self._ship("Earthling", 0), self._ship("Spathi", 1)
        orz = self._ship("Orz", 0)
        orz.currently_alive = False
        with mock.patch.object(
            menu_keys, "load_bindings", lambda: dict(const.DEFAULT_KEYS)
        ), mock.patch("pygame.event.get", _scripted_events(self, events)), mock.patch.object(
            pick_ship, "OUTCOME_KEY_DELAY_SECONDS", delay
        ), mock.patch.object(
            pick_ship, "confirm_end_match", return_value=True
        ) as end_match, mock.patch.object(
            pick_ship.ui_button, "Button", wraps=pick_ship.ui_button.Button
        ) as buttons:
            result = pick_ship.run(
                screen,
                [earthling, spathi],
                [orz],
                start_battle=False,
                player1_ai="human",
                player2_ai="human",
            )
        texts = [call.args[4] for call in buttons.call_args_list]
        return result, texts, end_match, screen

    def test_a_match_won_ends_on_its_outcome_and_either_player_dismisses_it(self):
        points = SHIP_DEFINITIONS["Earthling"].cost + SHIP_DEFINITIONS["Spathi"].cost
        for key in (P1[SELECT], P1[BACK], P2[SELECT], P2[BACK]):
            # Moving does nothing: the outcome is all there is.
            events = _presses(P1[DOWN], P2[LEFT], P1[UP], key)
            result, texts, end_match, _screen = self._run_finished_match(events)
            self.assertEqual(result, (None, None))
            end_match.assert_not_called()
            self.assertIn(f"Player 1 Wins with {points} Points remaining!", texts)

    def test_the_outcome_waits_a_moment_for_keys_but_not_for_a_click(self):
        # A fire key hammered as the battle ended doesn't dismiss it.
        click = pygame.event.Event(
            pygame.MOUSEBUTTONDOWN,
            button=1,
            pos=(const.SCREEN_WIDTH // 2, ui.ok_button_top + ui.ok_button_height // 2),
        )
        result, _texts, _end, screen = self._run_finished_match(
            [*_presses(P1[SELECT], P2[SELECT], P2[BACK]), click], delay=60
        )
        self.assertEqual(result, (None, None))
        # Its focus is drawn round it.
        outcome = pygame.Rect(
            ui.ok_button_left,
            ui.ok_button_top,
            ui.can_button_left + ui.ok_button_width - ui.ok_button_left,
            ui.ok_button_height,
        )
        self.assertEqual(screen.get_at((outcome.centerx, outcome.top - 2))[:3], FOCUS_COLOR)

    def test_the_outcome_names_the_winner_and_its_points_or_a_tie(self):
        def ship(cost, alive=True):
            return SimpleNamespace(cost=cost, currently_alive=alive, current_hp=1)

        def outcome(fleet1, fleet2):
            fleets = {1: fleet1, 2: fleet2}
            state = pick_ship.ShipSelectionState(
                fleets, {player: ["x"] * len(ships) for player, ships in fleets.items()}
            )
            return pick_ship.match_outcome(state, fleets)

        self.assertIsNone(outcome([ship(5)], [ship(7)]))
        self.assertEqual(
            outcome([ship(5, False), ship(3, False)], [ship(7), ship(5), ship(9, False)]),
            (2, "Player 2 Wins with 12 Points remaining!"),
        )
        self.assertEqual(
            outcome([ship(1)], [ship(7, False)]), (1, "Player 1 Wins with 1 Point remaining!")
        )
        self.assertEqual(
            outcome([ship(5, False)], [ship(7, False)]), (None, "The match ends in a tie!")
        )

    def test_a_defeated_ship_has_a_one_pixel_dark_grey_outline(self):
        sprite = pygame.Surface((5, 5), pygame.SRCALPHA)
        sprite.fill((0, 200, 255, 255), (0, 2, 5, 1))
        grey = defeated_ship.outlined(sprite)
        red, green, blue, alpha = grey.get_at((3, 3))
        self.assertEqual(red, green)
        self.assertEqual(green, blue)
        original_grey = pygame.transform.grayscale(sprite).get_at((2, 2)).r
        self.assertAlmostEqual(red, original_grey / 2, delta=1)
        self.assertEqual(alpha, 255)
        shade = defeated_ship.OUTLINE[0]
        self.assertGreater(shade, 0)
        self.assertLess(shade, min(defeated_ship.BACKGROUND))
        for point in ((0, 3), (6, 3), (3, 2), (3, 4)):
            self.assertEqual(grey.get_at(point), (shade, shade, shade, 255))
        self.assertEqual(grey.get_at((3, 1))[3], 0)

    def test_defeated_outline_preserves_partial_alpha_and_softens_corners(self):
        sprite = pygame.Surface((2, 1), pygame.SRCALPHA)
        sprite.set_at((0, 0), (255, 0, 0, 255))
        sprite.set_at((1, 0), (255, 0, 0, 90))
        grey = defeated_ship.outlined(sprite)
        self.assertEqual(grey.get_at((3, 1)), (*defeated_ship.OUTLINE, 90))
        corner = grey.get_at((0, 0))
        self.assertEqual(corner[:3], defeated_ship.OUTLINE)
        self.assertTrue(0 < corner.a < 255)

    def test_only_the_defeated_ship_gets_a_dark_red_square(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        self._run(_presses(P1[UP]), spathi_alive=False, screen=screen)
        panel = ui_box.ShipSelectionFleet(
            pick_fleet.FLEET_COLUMNS[1], pick_fleet.FLEET_TOP, ui.SELECTION_WIDTH,
            ui.FLEET_HEIGHT, "", pick_fleet.FLEET_ICON_SIZE,
        )
        self.assertEqual(screen.get_at(panel.slot_rect(0).topleft)[:3], ui.BLACK)
        slot = panel.slot_rect(1)
        self.assertEqual(screen.get_at(slot.topleft)[:3], (128, 32, 32))
        before = pygame.image.tobytes(screen.subsurface(slot), "RGB")
        self.assertIn(bytes(defeated_ship.OUTLINE), before)
        self.assertNotIn(bytes(ui.WHITE), before)
        with mock.patch.object(const, "AI_SHIP_SELECTION_DELAY_SECONDS", 0):
            self._run(_presses(P2[UP]), player1_ai="coded", spathi_alive=False, screen=screen)
        self.assertEqual(pygame.image.tobytes(screen.subsurface(slot), "RGB"), before)

    def test_computer_picks_and_human_random_picks_have_distinct_badges(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        font = ui.uqm_font(int(const.SCREEN_HEIGHT * 0.025))
        with mock.patch.object(const, "AI_SHIP_SELECTION_DELAY_SECONDS", 0), mock.patch.object(
            font, "render", wraps=font.render
        ) as render:
            self._run(_presses(P2[SELECT]), player1_ai="coded", screen=screen)
        badges = [call.args[0] for call in render.call_args_list]
        self.assertIn("AI SELECTED", badges)
        self.assertIn("RANDOM SELECTED", badges)

    def test_an_ai_players_keys_do_nothing(self):
        # Player 1's Pick Random would choose, were player 1 not an AI; the
        # AI's own choice is too slow to come in these few frames.
        events = _presses(P1[SELECT], *([P2[DOWN]] * 9), P2[SELECT])
        with mock.patch.object(const, "AI_SHIP_SELECTION_DELAY_SECONDS", 60):
            result, _ships, end_match = self._run(events, player1_ai="coded")
        end_match.assert_called_once()
        self.assertEqual(result, (None, None))


if __name__ == "__main__":
    unittest.main()
