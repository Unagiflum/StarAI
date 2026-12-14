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
                "Player: AI, Original",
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
            ("original", "original", "Player: AI, Original"),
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
    def _picker(self, available=("default", "coded", "original", "human")):
        anchor = pygame.Rect(50, FLEET_TOP, ui.SELECTION_WIDTH, ui.FLEET_HEIGHT)
        return anchor, PlayerTypePicker(1, anchor, "default", available)

    def test_it_lists_the_five_types_centred_over_the_fleet(self):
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

    def test_only_the_chest_letter_changes_between_ais(self):
        for size in (34, 42, 54):  # HUD, selector button and picker
            with self.subTest(size=size):
                robots = [controller_icon(c, size).copy() for c in ("default", "user", "coded", "original")]
                letters = pygame.Rect(0, 0, round(0.32 * size), round(0.36 * size))
                letters.center = (size // 2, round(0.78 * size))
                self.assertEqual(
                    len({pygame.image.tobytes(r.subsurface(letters), "RGBA") for r in robots}),
                    4,
                )
                for robot in robots:
                    robot.fill((0, 0, 0, 0), letters)
                self.assertEqual(len({pygame.image.tobytes(r, "RGBA") for r in robots}), 1)

    def test_original_has_a_closed_o_on_its_chest(self):
        robot = controller_icon("original", 100)
        self.assertGreater(robot.get_at((50, 78)).a, 240)
        for point in ((39, 78), (60, 78), (50, 65), (50, 90)):
            self.assertLess(robot.get_at(point).a, 10)

    def test_robot_has_sloping_eyes_and_a_letter_cut_out_of_its_chest(self):
        robot = controller_icon("coded", 100)
        for outer, inner in ((36, 44), (63, 55)):
            self.assertGreater(robot.get_at((outer, 26)).a, 128)
            self.assertLess(robot.get_at((inner, 26)).a, 128)
            self.assertEqual(robot.get_at((inner, 31)).a, 255)
        # The left stroke of C is clear, with solid chest on both sides.
        self.assertEqual(robot.get_at((32, 78)).a, 255)
        self.assertEqual(robot.get_at((41, 78)).a, 0)
        self.assertEqual(robot.get_at((50, 78)).a, 255)

    def test_human_has_ears_and_a_filled_neck_separated_from_the_suit(self):
        person = controller_icon("human", 100)

        def width(y):
            return sum(person.get_at((x, y)).a >= 128 for x in range(100))

        head, ears, neck = width(22), width(30), width(52)
        self.assertGreater(ears, head)
        self.assertLess(neck, head)
        self.assertTrue(15 < neck < 25)
        for x in (26, 73):
            self.assertEqual(person.get_at((x, 30)).a, 255)
            self.assertEqual(person.get_at((x, 42)).a, 0)
        self.assertTrue(all(person.get_at((50, y)).a == 255 for y in range(40, 70)))
        self.assertEqual(person.get_at((50, 74)).a, 0)
        self.assertEqual(person.get_at((50, 81)).a, 255)
        self.assertGreater(width(97), 80)

    def test_icons_take_the_ink_colour(self):
        for size in (34, 42, 54):
            icon = controller_icon("human", size, ui.GREY)
            self.assertEqual(icon.get_at((size // 2, size // 4)), (*ui.GREY, 255))


if __name__ == "__main__":
    unittest.main()
