"""Either player's keys on the menus outside Play Game: the main menu, Game
Settings, Input Keys, Game Play, Display Settings and the quit prompt."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

pygame.init()
if pygame.display.get_surface() is None:
    pygame.display.set_mode((1, 1))

import src.const as const
from src.Menus import display_settings, game_settings
from src.UI import menu_keys
from src.UI.confirm_dialog import ConfirmDialog
from src.UI.menu_keys import (
    BACK,
    DOWN,
    KEYBOARD,
    LEFT,
    MOUSE,
    RIGHT,
    SELECT,
    STEP,
    STEP_REPEAT_DELAY_SECONDS,
    STEP_REPEAT_INTERVAL_SECONDS,
    UP,
    MenuFocus,
)
from tests.test_menu_keys import P1, P2, _key

KEY_MAP = menu_keys.menu_key_map(dict(const.DEFAULT_KEYS))


def _key_up(code):
    return pygame.event.Event(pygame.KEYUP, key=code, mod=0)


class MenuFocusTests(unittest.TestCase):
    def setUp(self):
        # A slider over two buttons side by side.
        self.focus = MenuFocus(
            {
                "slider": pygame.Rect(20, 20, 200, 40),
                "save": pygame.Rect(20, 120, 90, 40),
                "cancel": pygame.Rect(130, 120, 90, 40),
            },
            "slider",
            steppers=("slider",),
            key_map=KEY_MAP,
        )

    def test_either_players_keys_move_one_focus(self):
        sounds = mock.Mock()
        self.assertIsNone(self.focus.handle(_key(P1[DOWN]), sounds))
        self.assertEqual(self.focus.focus, "save")
        self.focus.handle(_key(P2[RIGHT]), sounds)
        self.assertEqual(self.focus.focus, "cancel")
        # The edge keeps it, silently.
        self.focus.handle(_key(P1[RIGHT]), sounds)
        self.assertEqual(self.focus.focus, "cancel")
        self.assertEqual(sounds.play_sound.call_args_list, [mock.call("move")] * 2)
        self.assertEqual(self.focus.input_mode, KEYBOARD)

    def test_action_keys_and_escape_are_returned_with_the_focus(self):
        self.assertEqual(self.focus.handle(_key(P2[SELECT])), (SELECT, "slider"))
        self.assertEqual(self.focus.handle(_key(P1[BACK])), (BACK, "slider"))
        self.assertEqual(self.focus.handle(_key(pygame.K_ESCAPE)), (BACK, "slider"))
        self.assertIsNone(self.focus.handle(_key(pygame.K_j)))

    def test_right_click_backs_out_without_selecting_the_pointed_button(self):
        self.focus.handle(_key(P1[RIGHT]))
        pos = self.focus.rects["save"].center
        right = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=pos, button=3)
        self.assertEqual(self.focus.handle(right), (BACK, "slider"))
        self.assertEqual(self.focus.update(1.0), [])
        self.assertIsNone(self.focus.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, pos=pos, button=3)))

    def test_left_and_right_step_a_slider_again_while_held(self):
        self.assertEqual(self.focus.handle(_key(P1[RIGHT])), (STEP, "slider", 1))
        self.assertEqual(self.focus.focus, "slider")
        self.assertEqual(self.focus.update(STEP_REPEAT_DELAY_SECONDS - 0.01), [])
        steps = self.focus.update(0.01 + 2 * STEP_REPEAT_INTERVAL_SECONDS)
        self.assertEqual(steps, [(STEP, "slider", 1)] * 3)
        self.focus.handle(_key_up(P1[RIGHT]))
        self.assertEqual(self.focus.update(1.0), [])
        self.assertEqual(self.focus.handle(_key(P2[LEFT])), (STEP, "slider", -1))

    def test_hidden_left_click_reveals_focus_without_selecting_or_activating(self):
        self.addCleanup(pygame.mouse.set_visible, True)
        save = self.focus.rects["save"].center
        cancel = self.focus.rects["cancel"].center
        left = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=cancel, button=1)
        up = pygame.event.Event(pygame.MOUSEBUTTONUP, pos=cancel, button=1)
        with mock.patch.object(pygame.mouse, "set_pos") as warp:
            self.focus.handle(_key(P1[DOWN]))
            self.assertFalse(pygame.mouse.get_visible())
            self.assertIsNone(self.focus.handle(left))
            self.assertIsNone(self.focus.handle(up))
            self.assertTrue(pygame.mouse.get_visible())
            warp.assert_called_once_with(save)
            self.assertEqual(self.focus.focus, "save")
            self.assertIsNone(self.focus.handle(left))
            self.assertEqual(self.focus.focus, "cancel")
            self.assertEqual(self.focus.handle(left), (SELECT, "cancel"))
            self.assertEqual(self.focus.handle(_key(pygame.K_RETURN)), (SELECT, "cancel"))
            self.assertFalse(pygame.mouse.get_visible())
            self.assertIsNone(self.focus.handle(left))
            self.assertEqual(self.focus.handle(left), (SELECT, "cancel"))

    def test_deliberate_motion_reveals_then_the_very_next_click_acts(self):
        self.addCleanup(pygame.mouse.set_visible, True)
        self.focus.handle(_key(P1[DOWN]))
        save = self.focus.rects["save"].center
        motion = pygame.event.Event(pygame.MOUSEMOTION, pos=(5, 5), rel=(2, 0), buttons=(0, 0, 0))
        with mock.patch.object(pygame.mouse, "set_pos") as warp:
            self.focus.handle(motion)
            warp.assert_not_called()
            self.assertFalse(pygame.mouse.get_visible())
            self.focus.handle(motion)
            self.assertTrue(pygame.mouse.get_visible())
            warp.assert_called_once_with(save)
            self.focus.handle(motion)
            self.assertEqual(warp.call_count, 1)
            click = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=save, button=1)
            self.assertEqual(self.focus.handle(click), (SELECT, "save"))

    def test_wheel_click_uses_the_displayed_focus_once_unless_moved_or_cancelled(self):
        self.addCleanup(pygame.mouse.set_visible, True)
        screen = pygame.display.get_surface()
        wheel = pygame.event.Event(pygame.MOUSEWHEEL, y=-1)
        cancel = self.focus.rects["cancel"].center
        save = self.focus.rects["save"].center

        def click():
            return self.focus.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=cancel, button=1))

        def scroll():
            self.focus.handle(wheel, wheel=True)
            self.focus.focus = "save"
            self.assertFalse(pygame.mouse.get_visible())

        with mock.patch.object(pygame.mouse, "set_pos") as warp:
            with mock.patch.object(pygame.mouse, "get_pressed", return_value=(1, 0, 0)):
                scroll()
            self.assertIsNone(click())  # The new control has not been drawn yet.
            self.focus.draw(screen)
            self.focus.handle(pygame.event.Event(pygame.MOUSEMOTION, rel=(2, 0)))
            self.assertEqual(click(), (SELECT, "save"))
            warp.assert_called_once_with(save)
            self.assertTrue(pygame.mouse.get_visible())
            self.assertIsNone(click())
            self.assertEqual(self.focus.focus, "cancel")
            for event in (pygame.event.Event(pygame.MOUSEMOTION, rel=(4, 0)),
                          pygame.event.Event(pygame.WINDOWFOCUSLOST)):
                scroll()
                self.focus.draw(screen)
                self.focus.handle(event)
                self.assertTrue(pygame.mouse.get_visible())
                self.assertIsNone(click())
                self.assertEqual(self.focus.focus, "cancel")
            scroll()
            self.focus.draw(screen)
            self.focus.handle(_key(P1[RIGHT]))
            self.assertIsNone(click())  # Keyboard focus keeps its reveal-only click.
            self.assertEqual(click(), (SELECT, "cancel"))
            scroll()
            right = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=cancel, button=3)
            self.assertEqual(self.focus.handle(right), (BACK, "save"))
            self.focus.draw(screen)
            self.assertIsNone(click())

    def test_reveal_without_a_target_or_during_a_drag_keeps_the_native_position(self):
        self.addCleanup(pygame.mouse.set_visible, True)
        pointer = self.focus.pointer
        with mock.patch.object(pygame.mouse, "set_pos") as warp:
            for anchor, pressed in ((None, 0), ((90, 60), 1)):
                pointer.anchor = anchor
                pointer.consume(_key(P1[DOWN]), keyboard=True)
                motion = pygame.event.Event(pygame.MOUSEMOTION, pos=(50, 50), rel=(6, 0), buttons=(pressed, 0, 0))
                self.assertTrue(pointer.consume(motion))
                self.assertTrue(pygame.mouse.get_visible())
            warp.assert_not_called()
            with mock.patch.object(pygame.mouse, "get_focused", return_value=False):
                pointer.consume(_key(P1[DOWN]), keyboard=True)
                self.assertTrue(pygame.mouse.get_visible())

    def test_right_click_backs_out_while_hidden_without_warping(self):
        self.addCleanup(pygame.mouse.set_visible, True)
        self.focus.handle(_key(P1[DOWN]))
        with mock.patch.object(pygame.mouse, "set_pos") as warp:
            right = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(1, 1), button=3)
            self.assertEqual(self.focus.handle(right), (BACK, "save"))
            warp.assert_not_called()
            self.assertFalse(pygame.mouse.get_visible())
            self.focus.handle(pygame.event.Event(pygame.WINDOWFOCUSLOST))
            self.assertTrue(pygame.mouse.get_visible())

    def test_selection_stays_visible_and_hover_does_not_move_it(self):
        screen = pygame.Surface((300, 200))
        self.focus.draw(screen)
        self.assertNotEqual(screen.get_at((0, 0))[:3], menu_keys.FOCUS_COLOR)
        self.focus.handle(_key(P1[UP]))
        self.focus.draw(screen)
        ring = menu_keys.focus_ring(self.focus.rects["slider"])
        self.assertEqual(screen.get_at((ring.centerx, ring.top))[:3], menu_keys.FOCUS_COLOR)
        self.focus.handle(
            pygame.event.Event(pygame.MOUSEMOTION, pos=(5, 5), rel=(6, 1), buttons=(0, 0, 0))
        )
        self.assertEqual(self.focus.input_mode, MOUSE)
        screen.fill("black")
        self.focus.draw(screen)
        self.assertEqual(screen.get_at((ring.centerx, ring.top))[:3], menu_keys.FOCUS_COLOR)


class _Screen:
    """A settings screen run on scripted events, one a frame, with its
    settings files in a temporary folder."""

    def __init__(self, test, events):
        self.queue = list(events)
        self.test = test

    def get(self, *_args, **_kwargs):
        if not self.queue:
            self.test.fail("The screen was still open after the last event")
        return [self.queue.pop(0)]

    def run(self, target, game=None):
        sounds = mock.Mock()
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        with tempfile.TemporaryDirectory() as directory:
            game_path = Path(directory) / "game_settings.json"
            display_path = Path(directory) / "display_settings.json"
            if game is not None:
                game_path.write_text(json.dumps(game), encoding="utf-8")
            with mock.patch.object(game_settings, "SETTINGS_FILE", game_path), mock.patch.object(
                display_settings, "SETTINGS_FILE", display_path
            ), mock.patch.object(
                menu_keys, "load_bindings", lambda: dict(const.DEFAULT_KEYS)
            ), mock.patch(
                "pygame.event.get", self.get
            ), mock.patch.object(
                const, "VIDEO_FPS", 120
            ), mock.patch.object(
                display_settings, "preload_assets"
            ), mock.patch(
                "src.const.apply_display_settings"
            ):
                target(screen, sounds)
            files = {}
            for name, path in (("game", game_path), ("display", display_path)):
                if path.exists():
                    files[name] = json.loads(path.read_text(encoding="utf-8"))
        return files, [call.args[0] for call in sounds.play_sound.call_args_list]


class SettingsMenusByKeyTests(unittest.TestCase):
    def test_game_play_sliders_step_with_left_and_right_and_save(self):
        events = [
            _key(P1[RIGHT]), _key(P2[RIGHT]),
            _key(P1[DOWN]), _key(P2[LEFT]),
            # Down past the last slider to Save, and save.
            _key(P1[DOWN]), _key(P1[DOWN]), _key(P2[SELECT]),
        ]
        with mock.patch("src.const.apply_game_settings"):
            files, sounds = _Screen(self, events).run(game_settings.run_game_play)

        self.assertEqual(files["game"]["asteroid_count"], 7)
        self.assertEqual(files["game"]["repeat_key_delay"], 2)
        self.assertEqual(sounds, ["move"] * 6 + ["success"])

    def test_action_2_leaves_a_menu_unsaved(self):
        files, sounds = _Screen(self, [_key(P1[RIGHT]), _key(P2[BACK])]).run(
            game_settings.run_game_play
        )
        self.assertNotIn("game", files)
        self.assertEqual(sounds, ["move", "move"])

    def test_input_keys_rebinds_by_key_and_follows_the_new_keys(self):
        events = [
            # Action 1 on Player 1's Left waits; J becomes Left.
            _key(P1[SELECT]), _key(pygame.K_j),
            # J now moves Player 1's focus... nowhere left of Left; D moves
            # it right, to Player 2's Left, and A no longer does anything.
            _key(pygame.K_j), _key(P1[RIGHT]), _key(pygame.K_a),
            # Escape, which isn't anyone's key, leaves without saving.
            _key(pygame.K_ESCAPE),
        ]
        files, sounds = _Screen(self, events).run(game_settings.run_input_keys)

        self.assertNotIn("game", files)
        self.assertEqual(sounds, ["success", "success", "move", "move"])

    def test_input_keys_waits_on_the_focused_key_and_saves(self):
        events = [
            _key(P2[DOWN]), _key(P2[SELECT]), _key(pygame.K_k),
            # Down to Save past the last key; the edge keeps it on Save.
            *[_key(P1[DOWN])] * 6, _key(P1[SELECT]),
        ]
        files, _ = _Screen(self, events).run(game_settings.run_input_keys)

        self.assertEqual(files["game"]["Player 1: Right"], pygame.K_k)

    def test_display_settings_by_key(self):
        events = [
            # The frame rate down a notch, then Never chosen, the box
            # unticked, and Save.
            _key(P1[LEFT]), _key(P1[DOWN]), _key(P2[LEFT]), _key(P2[LEFT]), _key(P1[SELECT]),
            _key(P1[DOWN]), _key(P1[SELECT]), _key(P1[DOWN]), _key(P1[SELECT]),
        ]
        files, _ = _Screen(self, events).run(display_settings.run)

        self.assertEqual(
            files["display"],
            {
                "video_frame_rate": 96,
                "ship_crosshairs": "never",
                "show_planet_gravity_marker": False,
            },
        )

    def test_game_settings_opens_its_pages_by_key(self):
        events = [_key(P2[DOWN]), _key(P1[SELECT]), _key(P1[UP]), _key(P1[BACK])]
        with mock.patch.object(game_settings, "run_game_play") as game_play:
            _Screen(self, events).run(game_settings.run)
        game_play.assert_called_once()


class QuitPromptKeyTests(unittest.TestCase):
    def _dialog(self, typed=None):
        confirmed = []
        with mock.patch.object(menu_keys, "load_bindings", lambda: dict(const.DEFAULT_KEYS)):
            dialog = ConfirmDialog(
                pygame.Rect(0, 0, 1536, 960),
                "Quit?",
                "Quit",
                lambda: confirmed.append(True),
                pygame.font.SysFont(None, 24),
                typed=typed,
                player_keys=True,
            )
        return dialog, confirmed

    def test_either_players_keys_answer_it_starting_on_cancel(self):
        dialog, confirmed = self._dialog()
        dialog.handle_event(_key(P1[SELECT]))
        self.assertTrue(dialog.closed)
        self.assertEqual(confirmed, [])

        dialog, confirmed = self._dialog()
        dialog.handle_event(_key(P2[LEFT]))
        dialog.handle_event(_key(P1[SELECT]))
        self.assertEqual(confirmed, [True])

    def test_editing_the_confirmation_word_disarms_an_already_focused_action(self):
        dialog, confirmed = self._dialog(typed="DELETE")
        click = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=dialog.confirm_button.rect.center)
        dialog.handle_event(pygame.event.Event(pygame.TEXTINPUT, text="DELETE"))
        dialog.handle_event(click)
        self.assertEqual(dialog.focus.focus, "confirm")
        dialog.handle_event(_key(pygame.K_BACKSPACE))
        dialog.handle_event(click)
        self.assertEqual(dialog.focus.focus, "cancel")
        dialog.handle_event(pygame.event.Event(pygame.TEXTINPUT, text="E"))
        dialog.handle_event(click)
        self.assertEqual(dialog.focus.focus, "confirm")
        self.assertFalse(dialog.closed)
        self.assertEqual(confirmed, [])

    def test_a_typed_prompt_takes_no_player_keys(self):
        dialog, _ = self._dialog(typed="DELETE")
        self.assertFalse(dialog.player_keys)
        self.assertEqual(dialog.focus.focus, "cancel")
        dialog.handle_event(_key(P1[SELECT]))
        self.assertFalse(dialog.closed)


if __name__ == "__main__":
    unittest.main()
