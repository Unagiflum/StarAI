import os
import unittest
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

pygame.init()
pygame.display.set_mode((1, 1))

import src.const as const
from src.Menus.pick_fleet import FLEET_TOP, cost_FONT_SIZE, player_control_rects
from src.UI import ui
from src.UI.player_type import (
    PLAYER_TYPE_CONTROLLERS,
    PlayerTypeButton,
    PlayerTypePicker,
    controller_icon,
    player_type_label,
)


def _click(pos):
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=pos, button=1)


class PlayerTypeButtonTests(unittest.TestCase):
    def test_labels_name_every_player_type(self):
        self.assertEqual(
            [player_type_label(controller) for controller in PLAYER_TYPE_CONTROLLERS],
            [
                "Player: AI, Default",
                "Player: AI, User",
                "Player: AI, Coded",
                "Player: Human",
            ],
        )

    def test_a_click_opens_the_overlay_and_changes_nothing(self):
        opened = mock.Mock()
        button = PlayerTypeButton(0, 0, 280, 54, callback=opened, initial_state="coded")
        sounds = mock.Mock()

        button.handle_event(_click((10, 10)), sounds)
        button.handle_event(_click((400, 10)), sounds)

        opened.assert_called_once_with()
        sounds.play_sound.assert_called_once_with("success")
        self.assertEqual(button.value, "coded")

    def test_a_disabled_button_does_not_open(self):
        opened = mock.Mock()
        button = PlayerTypeButton(0, 0, 280, 54, callback=opened)
        button.enabled = False

        button.handle_event(_click((10, 10)))

        opened.assert_not_called()

    def test_saved_settings_load(self):
        button = PlayerTypeButton(0, 0, 280, 54)
        for setting, value, text in (
            ("default", "default", "Player: AI, Default"),
            ("user", "user", "Player: AI, User"),
            ("coded", "coded", "Player: AI, Coded"),
            ("human", "human", "Player: Human"),
            (True, "user", "Player: AI, User"),
            ("baseline", "coded", "Player: AI, Coded"),
            (False, "human", "Player: Human"),
        ):
            with self.subTest(setting=setting):
                button.set_setting(setting)
                self.assertEqual((button.value, button.text), (value, text))

    def test_a_saved_choice_without_pilots_shows_what_flies_and_is_kept(self):
        button = PlayerTypeButton(0, 0, 280, 54, initial_state="user", available={"default"})
        self.assertEqual((button.value, button.shown), ("user", "default"))
        self.assertEqual(button.text, "Player: AI, Default")

        button.set_available(())
        self.assertEqual((button.value, button.shown), ("user", "coded"))

        button.set_available({"default", "user"})
        self.assertEqual((button.value, button.shown), ("user", "user"))

    def test_every_label_fits_beside_its_pictogram_on_the_fleet_screen(self):
        font = ui.uqm_font(cost_FONT_SIZE)
        rect = player_control_rects(0)["ai"]
        button = PlayerTypeButton(*rect, available={"default", "user"})
        for controller in PLAYER_TYPE_CONTROLLERS:
            with self.subTest(controller=controller):
                button.set_setting(controller)
                self.assertIs(button.label_font(font), font)
                self.assertLessEqual(button.icon_rect().bottom, rect.bottom)

    def test_a_label_too_wide_is_set_smaller(self):
        font = ui.uqm_font(cost_FONT_SIZE)
        button = PlayerTypeButton(0, 0, 150, 54, initial_state="user", available={"user"})

        smaller = button.label_font(font)

        self.assertIsNot(smaller, font)
        self.assertLess(smaller.point_size, font.point_size)
        self.assertIs(smaller.font, font.font)
        self.assertLessEqual(smaller.size(button.text)[0], button.text_room().width)


class PlayerTypePickerTests(unittest.TestCase):
    def _picker(self, available=("default", "coded", "human")):
        anchor = pygame.Rect(50, FLEET_TOP, ui.SELECTION_WIDTH, ui.FLEET_HEIGHT)
        return anchor, PlayerTypePicker(1, anchor, "default", available)

    def test_it_lists_the_four_types_centred_over_the_fleet(self):
        anchor, picker = self._picker()

        self.assertEqual(tuple(picker.row_rects), PLAYER_TYPE_CONTROLLERS)
        self.assertEqual(picker.rect.center, anchor.center)
        self.assertTrue(anchor.contains(picker.rect))
        rows = list(picker.row_rects.values())
        for upper, lower in zip(rows, rows[1:]):
            self.assertLess(upper.bottom, lower.top)

    def test_a_click_on_a_type_picks_it_and_a_greyed_one_is_ignored(self):
        _, picker = self._picker()

        for controller, rect in picker.row_rects.items():
            with self.subTest(controller=controller):
                picked = picker.controller_at(rect.center)
                expected = None if controller == "user" else controller
                self.assertEqual(picked, expected)
                self.assertFalse(picker.closes_at(rect.center))

    def test_cancel_and_a_click_outside_close_it(self):
        _, picker = self._picker()

        self.assertTrue(picker.closes_at(picker.cancel_rect.center))
        self.assertTrue(picker.closes_at((picker.rect.left - 5, picker.rect.top)))
        self.assertIsNone(picker.controller_at(picker.cancel_rect.center))

    def test_it_draws_with_a_greyed_row(self):
        _, picker = self._picker()
        screen = pygame.Surface((const.SCREEN_WIDTH, const.SCREEN_HEIGHT))

        picker.draw(screen, mouse_pos=picker.row_rects["coded"].center)

        self.assertEqual(screen.get_at(picker.rect.topleft)[:3], const.P1_COLOR)


class ControllerIconTests(unittest.TestCase):
    def test_icons_are_square_and_each_type_has_its_own(self):
        icons = [controller_icon(controller, 40) for controller in PLAYER_TYPE_CONTROLLERS]

        for icon in icons:
            self.assertEqual(icon.get_size(), (40, 40))
        pixels = [pygame.image.tobytes(icon, "RGBA") for icon in icons]
        self.assertEqual(len(set(pixels)), len(pixels))

    def test_the_letter_is_cut_out_of_the_robots_body(self):
        size = 80
        icon = controller_icon("coded", size)
        body = pygame.Rect(int(0.12 * size), int(0.55 * size), int(0.76 * size), int(0.4 * size))
        clear = sum(
            icon.get_at((x, y)).a < 128
            for x in range(body.left, body.right)
            for y in range(body.top, body.bottom)
        )
        self.assertGreater(clear, 0)
        # Outside the letter the body is solid.
        self.assertEqual(icon.get_at((int(0.1 * size), int(0.9 * size))).a, 255)

    def test_the_person_has_a_neck_and_stands_flat_like_the_robot(self):
        size = 100
        person = controller_icon("human", size)
        robot = controller_icon("default", size)

        def width(icon, y):
            return sum(icon.get_at((x, y)).a >= 128 for x in range(size))

        head, neck, chest = width(person, 22), width(person, 46), width(person, 80)
        self.assertLess(neck, head)
        self.assertGreater(neck, 0.15 * size)
        self.assertLess(neck, 0.25 * size)
        self.assertGreater(chest, 0.8 * size)
        # A flat bottom as wide as the robot's, its corners a little round.
        bottom = size - 1
        self.assertGreater(width(person, bottom), 0.75 * size)
        self.assertLessEqual(abs(width(person, bottom) - width(robot, bottom)), 1)
        self.assertLess(person.get_at((int(0.07 * size), bottom)).a, 128)
        self.assertEqual(person.get_at((int(0.15 * size), bottom)).a, 255)

    def test_icons_take_the_ink_colour(self):
        icon = controller_icon("human", 40, ui.GREY)

        self.assertEqual(icon.get_at((20, 30))[:3], ui.GREY)


if __name__ == "__main__":
    unittest.main()
