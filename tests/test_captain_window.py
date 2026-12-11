import os
import unittest
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

pygame.init()
pygame.display.set_mode((1, 1))

from src.Battle import captain_window
from src.Battle.captain_window import (
    DEATH_STEPS,
    SOURCE_HEIGHT,
    SOURCE_WIDTH,
    STATIC_DARKEST,
    STATIC_FRAMES,
    STATIC_GRAIN,
    STATIC_LIGHTEST,
    CaptainWindow,
    death_shape,
    draw_captain_window,
    draw_static,
    static_frames,
    frame_between,
    held_frames,
    window_height,
)
from src.Objects.Ships.catalog import SHIP_DEFINITIONS
from src.Objects.Ships.Shofixti.Shofixti import Shofixti
from src.Objects.Ships.space_ship import SpaceShip
from src.resources import AssetManager, CaptainAssets


def _ship(**held):
    controls = dict(
        turn_left_active=False,
        turn_right_active=False,
        thrust_active=False,
        action1_active=False,
        action2_active=False,
    )
    controls.update(held)
    ship = SimpleNamespace(name="Test", **controls)
    ship.captain_special_frames = lambda: SpaceShip.captain_special_frames(ship)
    return ship


class HeldFrameTests(unittest.TestCase):
    def test_rest(self):
        self.assertEqual(held_frames(_ship()), (3, 6, 9, 12))

    def test_every_control_held(self):
        ship = _ship(
            turn_right_active=True,
            thrust_active=True,
            action1_active=True,
            action2_active=True,
        )
        self.assertEqual(held_frames(ship), (1, 8, 11, 14))

    def test_left_wins_when_both_turns_are_held(self):
        ship = _ship(turn_left_active=True, turn_right_active=True)
        self.assertEqual(held_frames(ship)[0], 5)

    def test_frame_between_comes_from_the_previous_side(self):
        self.assertEqual(frame_between(3, 5), 4)
        self.assertEqual(frame_between(5, 3), 4)
        self.assertEqual(frame_between(3, 1), 2)
        self.assertEqual(frame_between(6, 8), 7)
        self.assertEqual(frame_between(8, 6), 7)
        self.assertEqual(frame_between(9, 9), 9)


class ShofixtiCaptainTests(unittest.TestCase):
    def _frames(self, stage, fired=False):
        ship = SimpleNamespace(shofixti_arming_stage=stage, shofixti_self_destruct=fired)
        return Shofixti.captain_special_frames(ship)

    def test_each_arming_stage_has_its_own_panel(self):
        self.assertEqual(self._frames(Shofixti.SAFE), (12, 13))
        self.assertEqual(self._frames(Shofixti.CAUTION), (14, 15))
        self.assertEqual(self._frames(Shofixti.ARMED), (16, 17))

    def test_glory_device_going_off_shows_the_last_frame(self):
        self.assertEqual(self._frames(Shofixti.ARMED, fired=True)[1], 19)


class CaptainWindowTests(unittest.TestCase):
    def test_a_change_shows_the_frame_between_for_one_game_frame(self):
        ship = _ship()
        window = CaptainWindow(ship)
        self.assertEqual(window.frames(10), (3, 6, 9, 12))
        ship.thrust_active = True
        ship.turn_left_active = True
        self.assertEqual(window.frames(11), (4, 7, 9, 12))
        self.assertEqual(window.frames(11), (4, 7, 9, 12))
        self.assertEqual(window.frames(12), (5, 8, 9, 12))
        ship.thrust_active = False
        self.assertEqual(window.frames(13), (5, 7, 9, 12))
        self.assertEqual(window.frames(14), (5, 6, 9, 12))

    def test_death_counts_from_the_first_frame_seen_dead(self):
        window = CaptainWindow(_ship())
        self.assertIsNone(window.death_step(True, 5))
        self.assertEqual(window.death_step(False, 7), 0)
        self.assertEqual(window.death_step(False, 9), 2)
        self.assertIsNone(window.death_step(True, 20))
        self.assertEqual(window.death_step(False, 30), 0)

    def test_a_new_ship_gets_a_new_window(self):
        first, second = _ship(), _ship()
        window = captain_window.captain_window(1, first)
        self.assertIs(captain_window.captain_window(1, first), window)
        self.assertIsNot(captain_window.captain_window(1, second), window)


class DeathEffectTests(unittest.TestCase):
    def test_flashes_then_closes_to_a_line_and_a_dot_then_goes_dark(self):
        self.assertEqual(death_shape(0)[1], (0, 0, SOURCE_WIDTH, SOURCE_HEIGHT))
        self.assertEqual(death_shape(5)[1], (1, 1, SOURCE_WIDTH - 2, SOURCE_HEIGHT - 2))
        self.assertEqual(death_shape(19)[1], (15, 15, 25, 1))
        self.assertEqual(death_shape(20)[1], (16, 15, 23, 1))
        self.assertEqual(death_shape(24)[1], (27, 15, 1, 1))
        self.assertEqual(death_shape(DEATH_STEPS - 1)[1], (27, 15, 1, 1))
        self.assertIsNone(death_shape(DEATH_STEPS))

    def test_shapes_shrink_inside_the_window(self):
        previous = None
        for step in range(DEATH_STEPS):
            left, top, width, height = death_shape(step)[1]
            self.assertGreaterEqual(left, 0)
            self.assertGreaterEqual(top, 0)
            self.assertLessEqual(left + width, SOURCE_WIDTH)
            self.assertLessEqual(top + height, SOURCE_HEIGHT)
            if previous is not None:
                self.assertLessEqual(width * height, previous)
            previous = width * height


class DrawCaptainWindowTests(unittest.TestCase):
    def setUp(self):
        background = pygame.Surface((11, 6))
        background.fill((0, 0, 200))
        overlay = pygame.Surface((2, 2))
        overlay.fill((200, 0, 0))
        frames = (background,) + (overlay,) * 14
        offsets = ((0, 0),) + ((1, 1),) * 14
        self.assets = CaptainAssets(frames, offsets)
        self.resources = mock.Mock()
        self.resources.captain.return_value = self.assets
        captain_window._windows.clear()
        captain_window._pictures.clear()

    def _draw(self, ship, alive=True, frame_id=0):
        surface = pygame.Surface((40, 30))
        surface.fill((50, 50, 50))
        rect = pygame.Rect(5, 5, 22, 12)
        draw_captain_window(surface, rect, 1, ship, alive, frame_id, (255, 255, 255))
        return surface

    def test_draws_the_captain_scaled_into_the_window(self):
        ship = _ship()
        ship.resources = self.resources
        surface = self._draw(ship)
        self.resources.captain.assert_called_with("Test")
        self.assertEqual(surface.get_at((5, 5))[:3], (255, 255, 255))
        self.assertEqual(surface.get_at((24, 14))[:3], (0, 0, 200))
        self.assertEqual(surface.get_at((30, 20))[:3], (50, 50, 50))

    def _assert_static(self, surface, frame_id):
        window = surface.subsurface((5, 5, 22, 12))
        expected = static_frames((22, 12))[frame_id % STATIC_FRAMES]
        # Inside the 2-pixel border.
        for x in range(2, 20):
            for y in range(2, 10):
                self.assertEqual(window.get_at((x, y)), expected.get_at((x, y)))
        self.assertEqual(surface.get_at((30, 20))[:3], (50, 50, 50))

    def test_without_art_the_window_shows_static(self):
        self.resources.captain.return_value = None
        ship = _ship()
        ship.resources = self.resources
        self._assert_static(self._draw(ship, frame_id=3), 3)

    def test_without_a_ship_the_window_shows_static(self):
        self._assert_static(self._draw(None, frame_id=6), 6)

    def test_static_follows_the_death_once_it_has_played_out(self):
        ship = _ship()
        ship.resources = self.resources
        self._draw(ship, alive=False, frame_id=0)
        last_step = self._draw(ship, alive=False, frame_id=DEATH_STEPS - 1)
        colour, (left, top, _w, _h) = death_shape(DEATH_STEPS - 1)
        dot = (5 + round(left * 22 / SOURCE_WIDTH), 5 + round(top * 12 / SOURCE_HEIGHT))
        self.assertEqual(last_step.get_at(dot)[:3], colour)
        self._assert_static(self._draw(ship, alive=False, frame_id=DEATH_STEPS), DEATH_STEPS)
        self._assert_static(
            self._draw(ship, alive=False, frame_id=DEATH_STEPS + 5), DEATH_STEPS + 5
        )


class StaticTests(unittest.TestCase):
    def test_a_short_loop_of_grey_grains(self):
        frames = static_frames((41, 23))
        self.assertEqual(len(frames), STATIC_FRAMES)
        self.assertIs(static_frames((41, 23)), frames)
        for frame in frames:
            self.assertEqual(frame.get_size(), (41, 23))
            greys = set()
            for x in range(0, 40, STATIC_GRAIN):
                for y in range(0, 22, STATIC_GRAIN):
                    red, green, blue = frame.get_at((x, y))[:3]
                    self.assertEqual(red, green)
                    self.assertEqual(green, blue)
                    self.assertTrue(STATIC_DARKEST <= red <= STATIC_LIGHTEST)
                    greys.add(red)
                    # Each grain is STATIC_GRAIN pixels a side.
                    self.assertEqual(frame.get_at((x + 1, y + 1)), frame.get_at((x, y)))
            self.assertGreater(len(greys), 50)
        self.assertNotEqual(
            pygame.image.tobytes(frames[0], "RGB"), pygame.image.tobytes(frames[1], "RGB")
        )

    def test_the_loop_moves_on_a_frame_every_game_frame(self):
        surface = pygame.Surface((20, 10))
        shown = []
        for frame_id in range(STATIC_FRAMES + 1):
            draw_static(surface, surface.get_rect(), frame_id)
            shown.append(pygame.image.tobytes(surface, "RGB"))
        self.assertEqual(len(set(shown[:STATIC_FRAMES])), STATIC_FRAMES)
        self.assertEqual(shown[STATIC_FRAMES], shown[0])

    def test_window_keeps_uqms_shape(self):
        self.assertEqual(window_height(SOURCE_WIDTH), SOURCE_HEIGHT)
        self.assertEqual(window_height(200), 109)


class CaptainArtTests(unittest.TestCase):
    """Every ship has captain art whose overlays sit inside its picture."""

    def test_every_ship_has_captain_art(self):
        assets = AssetManager()
        for ship_name in SHIP_DEFINITIONS:
            with self.subTest(ship=ship_name):
                captain = assets.captain(ship_name)
                self.assertIsNotNone(captain)
                special_frames = 20 if ship_name == "Shofixti" else 15
                self.assertEqual(len(captain.frames), special_frames)
                self.assertEqual(len(captain.offsets), special_frames)
                width, height = captain.frames[0].get_size()
                self.assertEqual(width * SOURCE_HEIGHT, height * SOURCE_WIDTH)
                for frame, (x, y) in zip(captain.frames[1:], captain.offsets[1:]):
                    self.assertLessEqual(x + frame.get_width(), width)
                    self.assertLessEqual(y + frame.get_height(), height)


if __name__ == "__main__":
    unittest.main()
