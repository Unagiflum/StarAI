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
from src.Menus import game_settings
from src.Menus.game_settings import (
    BOUND,
    CANCELLED,
    CONFLICT_MESSAGE,
    REFUSED,
    KeyEditor,
)

P1_LEFT = "Player 1: Left"
P1_RIGHT = "Player 1: Right"
P2_LEFT = "Player 2: Left"


class KeyEditorTests(unittest.TestCase):
    def setUp(self):
        self.editor = KeyEditor(const.DEFAULT_KEYS)

    def test_only_the_last_control_chosen_waits_for_a_key(self):
        self.editor.wait_for(P1_LEFT)
        self.editor.wait_for(P1_RIGHT)

        self.assertEqual(self.editor.press(pygame.K_j), BOUND)

        self.assertEqual(self.editor.codes[P1_RIGHT], pygame.K_j)
        self.assertEqual(self.editor.codes[P1_LEFT], const.DEFAULT_KEYS[P1_LEFT])
        self.assertIsNone(self.editor.waiting)
        self.assertIsNone(self.editor.press(pygame.K_k))

    def test_escape_gives_up_waiting_and_system_keys_are_refused(self):
        self.editor.wait_for(P1_LEFT)

        self.assertEqual(self.editor.press(pygame.K_F1), REFUSED)
        self.assertEqual(self.editor.press(pygame.K_F10), REFUSED)
        self.assertEqual(self.editor.waiting, P1_LEFT)
        self.assertEqual(self.editor.press(pygame.K_ESCAPE), CANCELLED)

        self.assertIsNone(self.editor.waiting)
        self.assertEqual(self.editor.codes, dict(const.DEFAULT_KEYS))

    def test_legacy_f10_is_flagged_and_reassignable_to_enter(self):
        editor = KeyEditor({**const.DEFAULT_KEYS, P2_LEFT: pygame.K_F10})
        self.assertEqual(editor.conflicts(), {P2_LEFT})
        editor.wait_for(P2_LEFT)
        self.assertEqual(editor.press(pygame.K_RETURN), BOUND)
        self.assertEqual(editor.conflicts(), frozenset())

    def test_a_key_another_control_has_is_swapped(self):
        self.editor.wait_for(P2_LEFT)

        self.assertEqual(self.editor.press(const.DEFAULT_KEYS[P1_LEFT]), BOUND)

        self.assertEqual(self.editor.codes[P2_LEFT], const.DEFAULT_KEYS[P1_LEFT])
        self.assertEqual(self.editor.codes[P1_LEFT], const.DEFAULT_KEYS[P2_LEFT])
        self.assertEqual(self.editor.swapped, P1_LEFT)
        self.assertEqual(self.editor.conflicts(), frozenset())

    def test_pressing_a_controls_own_key_keeps_it(self):
        self.editor.wait_for(P1_LEFT)

        self.assertEqual(self.editor.press(const.DEFAULT_KEYS[P1_LEFT]), BOUND)

        self.assertIsNone(self.editor.swapped)
        self.assertEqual(self.editor.codes, dict(const.DEFAULT_KEYS))

    def test_a_shared_or_kept_key_from_a_saved_file_is_a_conflict(self):
        codes = dict(const.DEFAULT_KEYS)
        codes[P1_RIGHT] = codes[P1_LEFT]
        codes[P2_LEFT] = pygame.K_ESCAPE
        editor = KeyEditor(codes)

        self.assertEqual(editor.conflicts(), {P1_LEFT, P1_RIGHT, P2_LEFT})

        # Changing one of the pair clears both.
        editor.wait_for(P1_RIGHT)
        editor.press(pygame.K_j)
        self.assertEqual(editor.conflicts(), {P2_LEFT})


def _binding_rect(player, index):
    left = int((0.25 if player == 1 else 0.65) * const.SCREEN_WIDTH)
    top = int(0.22 * const.SCREEN_HEIGHT) + index * int(0.075 * const.SCREEN_HEIGHT)
    return pygame.Rect(
        left, top, int(0.2 * const.SCREEN_WIDTH), int(0.05 * const.SCREEN_HEIGHT)
    )


def _click(rect):
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pygame.Rect(rect).center)


def _key(code):
    return pygame.event.Event(pygame.KEYDOWN, key=code, mod=0, unicode="", scancode=0)


SAVE = pygame.Rect(
    game_settings.ui.ok_button_left,
    game_settings.ui.ok_button_top,
    game_settings.ui.ok_button_width,
    game_settings.ui.ok_button_height,
)
CANCEL = pygame.Rect(
    game_settings.ui.can_button_left,
    game_settings.ui.ok_button_top,
    game_settings.ui.ok_button_width,
    game_settings.ui.ok_button_height,
)


class InputKeysPageTests(unittest.TestCase):
    def _run(self, events, saved=None):
        """The page run on ``events``, one a frame, from ``saved`` key
        settings: the settings file afterwards, the sounds made and the
        last frame drawn."""
        queue = list(events)

        def get(*_args, **_kwargs):
            if not queue:
                self.fail("The page was still open after the last event")
            return [queue.pop(0)]

        sounds = mock.Mock()
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "game_settings.json"
            if saved is not None:
                path.write_text(json.dumps(saved), encoding="utf-8")
            with mock.patch.object(game_settings, "SETTINGS_FILE", path), mock.patch(
                "pygame.event.get", get
            ), mock.patch.object(game_settings, "draw_training_cue"):
                game_settings.run_input_keys(screen, sounds)
            written = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        return written, [call.args[0] for call in sounds.play_sound.call_args_list]

    def test_one_press_binds_only_the_last_binding_clicked(self):
        written, sounds = self._run(
            [
                _click(_binding_rect(1, 0)),
                _click(_binding_rect(1, 1)), _click(_binding_rect(1, 1)),
                _key(pygame.K_j),
                _click(SAVE), _click(SAVE),
            ]
        )

        self.assertEqual(written[P1_RIGHT], pygame.K_j)
        self.assertEqual(written[P1_LEFT], const.DEFAULT_KEYS[P1_LEFT])
        self.assertEqual(sounds, ["success", "move", "success", "success", "move", "success"])

    def test_escape_gives_up_and_f1_is_refused_while_waiting(self):
        written, sounds = self._run(
            [
                _click(_binding_rect(1, 0)),
                _key(pygame.K_F1),
                _key(pygame.K_ESCAPE),
                _click(SAVE), _click(SAVE),
            ]
        )

        self.assertEqual(written[P1_LEFT], const.DEFAULT_KEYS[P1_LEFT])
        self.assertEqual(sounds, ["success", "failure", "move", "move", "success"])

    def test_save_waits_until_no_key_is_shared(self):
        saved = dict(const.DEFAULT_KEYS)
        saved[P1_RIGHT] = saved[P1_LEFT]
        written, sounds = self._run(
            [
                _click(SAVE), _click(SAVE),
                # Player 1's Right gets a key of its own.
                _click(_binding_rect(1, 1)), _click(_binding_rect(1, 1)),
                _key(pygame.K_j),
                _click(SAVE), _click(SAVE),
            ],
            saved=saved,
        )

        self.assertEqual(sounds, ["move", "failure", "move", "success", "success", "move", "success"])
        self.assertEqual(written[P1_RIGHT], pygame.K_j)
        self.assertEqual(written[P1_LEFT], const.DEFAULT_KEYS[P1_LEFT])

    def test_a_failed_save_keeps_the_page_open(self):
        with mock.patch.object(game_settings, "save_key_codes", return_value="disk full"):
            _written, sounds = self._run([_click(SAVE), _click(SAVE), _click(CANCEL), _click(CANCEL)])

        self.assertEqual(sounds, ["move", "failure", "move", "success"])

    def test_the_page_says_why_save_waits(self):
        saved = dict(const.DEFAULT_KEYS)
        saved[P2_LEFT] = pygame.K_ESCAPE
        rendered = []
        real_font = game_settings.ui.uqm_font

        def recording_font(size, *args):
            font = real_font(size, *args)
            recorder = mock.Mock(wraps=font)
            recorder.font = font.font
            recorder.render.side_effect = lambda text, *a: rendered.append(text) or font.render(text, *a)
            return recorder

        with mock.patch.object(game_settings.ui, "uqm_font", recording_font):
            self._run([_click(CANCEL), _click(CANCEL)], saved=saved)

        self.assertIn(CONFLICT_MESSAGE, rendered)
        self.assertIn("Player 1", rendered)
        self.assertIn("Action 1 (Select)", rendered)
        self.assertIn("Action 2 (Cancel)", rendered)
        self.assertNotIn("Player 1: Left", rendered)


if __name__ == "__main__":
    unittest.main()
