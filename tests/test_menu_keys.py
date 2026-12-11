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
from src.UI import menu_keys, ui
from src.UI.match_dialog import EndMatchDialog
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

    def test_the_focus_is_ringed_in_yellow_just_outside_the_control(self):
        surface = pygame.Surface((60, 60))
        rect = pygame.Rect(20, 20, 20, 20)
        draw_focus(surface, rect)
        self.assertEqual(surface.get_at((rect.left - 1, rect.centery))[:3], FOCUS_COLOR)
        self.assertEqual(surface.get_at((rect.left - FOCUS_WIDTH, rect.centery))[:3], FOCUS_COLOR)
        self.assertEqual(surface.get_at((rect.left, rect.centery))[:3], (0, 0, 0))
        self.assertEqual(surface.get_at((rect.left - FOCUS_WIDTH - 1, rect.centery))[:3], (0, 0, 0))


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

    def test_every_press_sounds_once_a_focus_move_as_much_as_a_choice(self):
        sounds = mock.Mock()
        # Right at the edge keeps the focus but still sounds.
        for code in (P1[RIGHT], P2[LEFT], P1[RIGHT], P2[SELECT]):
            self.dialog.handle_event(_key(code), sounds)
        self.assertEqual(sounds.play_sound.call_args_list, [mock.call("menu")] * 4)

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
            # It hangs clear of the focused ship's ring, not from its middle.
            self.assertEqual(
                tooltip.call_args.kwargs["clear_of"],
                menu_keys.focus_ring(picker.cell_rects[2]),
            )
            tooltip.reset_mock()
            picker.draw(screen, font)
            tooltip.assert_not_called()
        rect = picker.cell_rects[2]
        self.assertEqual(screen.get_at((rect.centerx, rect.top - 2))[:3], FOCUS_COLOR)

    def test_a_focused_ships_name_hides_neither_the_ship_nor_its_ring(self):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        label = "Androsynth Guardian: 15"
        ring = menu_keys.focus_ring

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


def _scripted_events(test, events):
    """pygame.event.get returning one event a frame, failing the test if
    the screen outlasts them."""

    queue = list(events)

    def get(*_args, **_kwargs):
        if not queue:
            test.fail("The screen was still open after the last key")
        return [queue.pop(0)]

    return get


def _presses(*codes):
    return [_key(code) for code in codes]


class FleetScreenKeyboardTests(unittest.TestCase):
    # Player 1 chooses Coded from the player type overlay, which player 2's
    # keys can't touch while it is open; and so on.
    def _events(self):
        return _presses(
            # Player 1 chooses Coded from the player type overlay, which
            # player 2's keys can't touch while it is open.
            P1[SELECT], P2[DOWN], P2[SELECT], P1[UP], P1[SELECT],
            # Player 1 puts the catalog's second ship in a slot.
            P1[DOWN], P1[SELECT], P1[RIGHT], P1[SELECT],
            # Player 2 puts the first ship in a slot, another in the next
            # slot, and takes that one out again.
            P2[DOWN], P2[SELECT], P2[SELECT],
            P2[RIGHT], P2[SELECT], P2[SELECT], P2[BACK],
            # Action 2 closes a picker unchanged.
            P2[SELECT], P2[BACK],
            # Player 1 goes down to Confirm, then right to Cancel.
            *([P1[DOWN]] * 9), P1[SELECT], P1[RIGHT], P1[SELECT],
        )

    def _run(self, events, sounds=None):
        """The fleet screen run on ``events``: the save's and the ship
        screen's mocks."""
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            const, "FLEETS_JSON_PATH", Path(directory) / "fleets.json"
        ), mock.patch.object(
            pick_fleet,
            "load_ship_pilot_sources",
            lambda ships: {name: frozenset() for name in ships},
        ), mock.patch.object(
            menu_keys, "load_bindings", lambda: dict(const.DEFAULT_KEYS)
        ), mock.patch.object(pick_fleet, "save_fleets") as save, mock.patch.object(
            pick_fleet.pick_ship, "run"
        ) as ship_screen, mock.patch(
            "pygame.event.get", _scripted_events(self, events)
        ):
            pick_fleet.run(screen, sounds)
        return save, ship_screen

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

    def test_every_press_the_screen_takes_sounds_once(self):
        events = self._events()
        sounds = mock.Mock()
        self._run(events, sounds)
        menu_sounds = [
            call for call in sounds.play_sound.call_args_list if call == mock.call("menu")
        ]
        # All but player 2's two presses while player 1's overlay is open,
        # those 9 Downs included that end at the bottom on Confirm.
        self.assertEqual(len(menu_sounds), len(events) - 2)


class ShipScreenKeyboardTests(unittest.TestCase):
    def _ship(self, name, slot):
        return SimpleNamespace(
            name=name,
            cost=SHIP_DEFINITIONS[name].cost,
            currently_alive=True,
            current_hp=10,
            fleet_slot_index=slot,
        )

    def _run(self, events, player1_ai="human", sounds=None):
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        earthling, spathi = self._ship("Earthling", 0), self._ship("Spathi", 1)
        orz = self._ship("Orz", 0)
        with mock.patch.object(
            menu_keys, "load_bindings", lambda: dict(const.DEFAULT_KEYS)
        ), mock.patch("pygame.event.get", _scripted_events(self, events)), mock.patch.object(
            pick_ship, "confirm_end_match", return_value=True
        ) as end_match:
            result = pick_ship.run(
                screen,
                [earthling, spathi],
                [orz],
                start_battle=False,
                player1_ai=player1_ai,
                player2_ai="human",
                menu_sound_manager=sounds,
            )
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

    def test_every_press_sounds_once_and_an_ai_players_none(self):
        # Player 2 takes back a pick it hasn't made, and goes on pressing
        # Down at the bottom; player 1's keys are an AI's.
        events = _presses(
            P1[DOWN], P1[SELECT], P2[BACK], *([P2[DOWN]] * 12), P2[SELECT]
        )
        sounds = mock.Mock()
        with mock.patch.object(const, "AI_SHIP_SELECTION_DELAY_SECONDS", 60):
            self._run(events, player1_ai="coded", sounds=sounds)
        self.assertEqual(sounds.play_sound.call_args_list, [mock.call("menu")] * 14)

    def test_pick_random_is_where_the_focus_starts(self):
        # Player 2's ship is over Cancel, left of which is Continue.
        events = _presses(
            P1[SELECT], P2[SELECT], *([P2[DOWN]] * 9), P2[LEFT], P2[SELECT]
        )
        result, (earthling, spathi, orz), end_match = self._run(events)
        end_match.assert_not_called()
        self.assertIn(result[0], (earthling, spathi))
        self.assertIs(result[1], orz)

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

    def test_a_defeated_ship_is_greyed_out_under_a_stronger_red_x(self):
        self.assertEqual(pick_ship.X_COLOR[3], 178)
        sprite = pygame.Surface((4, 4), pygame.SRCALPHA)
        sprite.fill((0, 200, 255, 255))
        sprite.set_at((0, 0), (0, 0, 0, 0))
        grey = pick_ship.greyed_out(sprite)
        red, green, blue, alpha = grey.get_at((1, 1))
        self.assertEqual(red, green)
        self.assertEqual(green, blue)
        self.assertLess(red, 200)
        self.assertEqual(alpha, 255)
        self.assertEqual(grey.get_at((0, 0))[3], 0)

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
