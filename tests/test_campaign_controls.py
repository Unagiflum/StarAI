"""Campaign system keys and the compact HD margin controls."""

import unittest
from unittest.mock import Mock, patch

import pygame

from src import const
from src.campaign import controls
from src.UI import battle_buttons, match_dialog, menu_keys, training_cue


def key(code):
    return pygame.event.Event(pygame.KEYDOWN, key=code)


def click(rect):
    return [pygame.event.Event(event, button=1, pos=rect.center)
            for event in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP)]


class CampaignControlsTests(unittest.TestCase):
    def setUp(self):
        self.screen = pygame.Surface((800, 500))
        self.controls = controls.CampaignControls(self.screen)
        self.pause, self.exit = self.controls.buttons.rects.values()
        self.enterContext(patch.object(menu_keys, "load_bindings", return_value=const.DEFAULT_KEYS))
        self.enterContext(patch.object(pygame.mouse, "get_pos", return_value=(0, 0)))
        self.enterContext(patch.object(pygame.display, "flip"))
        self.draw_cue = self.enterContext(patch.object(controls, "draw_training_cue"))

    def test_battle_and_campaign_share_the_top_left_margin_at_both_scales(self):
        for size in ((800, 500), (1536, 960)):
            screen = pygame.Surface(size)
            frame = pygame.Rect(0, 0, 4, 3).fit(screen.get_rect())
            buttons = controls.CampaignControls(screen).buttons
            self.assertEqual(list(buttons.rects), [pygame.K_F1, pygame.K_F10])
            self.assertEqual(buttons.rects, battle_buttons.button_rects(size[0]))
            pause, exit_rect = buttons.rects.values()
            self.assertEqual(pause.size, exit_rect.size)
            self.assertEqual(pause.left, exit_rect.left)
            self.assertLess(pause.bottom, exit_rect.top)
            self.assertLess(exit_rect.bottom, size[1] // 5)
            for rect in (pause, exit_rect):
                self.assertTrue(screen.get_rect().contains(rect))
                self.assertLess(rect.right, frame.left)

    def test_campaign_corner_shortcuts_have_a_separate_colour_at_the_right(self):
        def render(text, smooth, color):
            image = pygame.Surface((len(text) * 5, 8))
            image.fill(color)
            return image

        with patch.object(battle_buttons.ui, "uqm_font") as font:
            font.return_value.size.return_value = (45, 8)
            font.return_value.render.side_effect = render
            for paused in (False, True):
                font.return_value.render.reset_mock()
                self.controls.buttons.draw(self.screen, paused)
                calls = font.return_value.render.call_args_list
                self.assertEqual([call.args[0] for call in calls],
                                 ["Resume" if paused else "Pause", "F1", "Exit", "F10"])
                for i, rect in enumerate((self.pause, self.exit)):
                    action, shortcut = (call.args[2] for call in calls[i*2:i*2+2])
                    self.assertNotEqual(action, shortcut)
                    self.assertEqual(self.screen.get_at((rect.left + 4, rect.centery))[:3], action)
                    self.assertEqual(self.screen.get_at((rect.right - 5, rect.centery))[:3], shortcut)

    def test_cinematic_pause_and_exit_use_keys_without_corner_overlays(self):
        cinematic = controls.CampaignControls(self.screen, cinematic=True)
        self.screen.fill("black")
        with (
            patch.object(controls.training_session, "current") as session,
            patch.object(pygame.event, "get", side_effect=[
                [key(pygame.K_F1)], [key(pygame.K_F10)], [key(pygame.K_RETURN)], [key(pygame.K_F1)],
            ]),
        ):
            list(cinematic.events(None))
        self.draw_cue.assert_not_called()
        self.assertEqual(session.return_value.poll.call_count, 2)
        for rect in (self.pause, self.exit):
            self.assertEqual(self.screen.get_at(rect.center)[:3], (0, 0, 0))

    def test_pause_stays_paused_after_declined_exit_and_excludes_time_from_speech(self):
        with (
            patch.object(pygame.time, "get_ticks", side_effect=[100, 120, 3120, 3130]),
            patch.object(pygame, "mixer") as mixer,
            patch.object(pygame.event, "get", side_effect=[
                click(self.pause), [key(pygame.K_F10)], [key(pygame.K_RETURN)], click(self.pause)
            ]) as polls,
        ):
            self.assertEqual(self.controls.ticks(), 100)
            events = list(self.controls.events(None))
            self.assertEqual(self.controls.ticks(), 130)
        self.assertEqual(polls.call_count, 4)
        self.assertEqual([event.type for event in events], [pygame.WINDOWFOCUSLOST])
        for device in (mixer, mixer.music):
            device.pause.assert_called_once()
            device.unpause.assert_called_once()

    def test_wheel_reveals_the_pointer_in_place_and_reaches_the_scene(self):
        self.controls.pointer.anchor = (400, 250)
        wheel = pygame.event.Event(pygame.MOUSEWHEEL, y=-1)
        with (
            patch.object(pygame.display, "get_surface", return_value=self.screen),
            patch.object(pygame.mouse, "get_visible", return_value=False),
            patch.object(pygame.mouse, "set_visible") as visible,
            patch.object(pygame.mouse, "set_pos") as warp,
            patch.object(pygame.event, "get", return_value=[wheel]),
        ):
            self.assertEqual(list(self.controls.events(None)), [wheel])
        visible.assert_called_once_with(True)
        warp.assert_not_called()

    def test_hidden_click_cannot_trigger_a_margin_shortcut_or_reach_the_scene(self):
        self.controls.pointer.anchor = (400, 250)
        right = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=self.exit.center, button=3)
        with (
            patch.object(pygame.display, "get_surface", return_value=self.screen),
            patch.object(pygame.mouse, "get_visible", return_value=False),
            patch.object(pygame.mouse, "get_focused", return_value=True),
            patch.object(pygame.key, "get_focused", return_value=True),
            patch.object(pygame.mouse, "set_visible") as visible,
            patch.object(pygame.mouse, "set_pos") as warp,
            patch.object(pygame.event, "get", return_value=[*click(self.exit), right]),
            patch.object(self.controls, "suspend") as suspend,
        ):
            self.assertEqual(list(self.controls.events(None)), [right])
        visible.assert_called_once_with(True)
        warp.assert_called_once_with((400, 250))
        suspend.assert_not_called()
        self.assertIsNone(self.controls.buttons.pressed)

    def test_button_press_does_not_reach_scene_and_drag_out_does_not_activate(self):
        down, up = click(self.exit)
        up.pos = (400, 250)
        with patch.object(pygame.event, "get", return_value=[down, up]):
            self.assertEqual(list(self.controls.events(None)), [up])
        self.assertIsNone(self.controls.buttons.pressed)

    def test_exit_defaults_to_no_and_either_horizontal_key_toggles(self):
        with patch.object(pygame.event, "get", side_effect=[
            click(self.exit), [key(pygame.K_RETURN)],
            [key(pygame.K_F10)], [key(pygame.K_LEFT), key(pygame.K_RSHIFT)],
            [key(pygame.K_F10)], [key(pygame.K_LEFT), key(pygame.K_ESCAPE)],
            click(self.exit), [key(pygame.K_RIGHT), key(pygame.K_RCTRL)],
        ]):
            for _ in range(3):
                list(self.controls.events(None))
            with self.assertRaises(controls.CampaignExit):
                list(self.controls.events(None))

    def test_rebound_enter_moves_focus_instead_of_answering(self):
        bindings = {**const.DEFAULT_KEYS, "Player 1: Left": pygame.K_RETURN}
        with (
            patch.object(menu_keys, "load_bindings", return_value=bindings),
            patch.object(pygame.event, "get", return_value=[key(pygame.K_RETURN), key(pygame.K_TAB)]),
            self.assertRaises(controls.CampaignExit),
        ):
            controls.request_exit(self.screen, None)

    def test_menu_exit_requires_confirmation_and_uses_existing_quit_path(self):
        session = Mock(running=False)
        with (
            patch.object(training_cue.training_session, "current", return_value=session),
            patch.object(pygame, "quit") as quit_app,
            patch.object(match_dialog, "confirm_exit", side_effect=[False, True]) as ask,
            patch.object(training_cue, "_confirm_quit", return_value=False) as ask_busy,
        ):
            self.assertFalse(match_dialog.exit_menu(key(pygame.K_ESCAPE), self.screen))
            self.assertTrue(match_dialog.exit_menu(key(pygame.K_F10), self.screen))
            session.running = True
            self.assertTrue(match_dialog.exit_menu(key(pygame.K_F10), self.screen))
            ask_busy.assert_called_once()
            ask.assert_called_once()
            session.pause.assert_not_called()
            quit_app.assert_not_called()
            session.running = False
            with self.assertRaises(SystemExit):
                match_dialog.exit_menu(key(pygame.K_F10), self.screen)
            quit_app.assert_called_once()
