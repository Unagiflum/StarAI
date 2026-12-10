import os
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

import src.resources as resources_module
from src.UI.loading_screen import (
    BLACK,
    GREEN,
    WHITE,
    draw_loading_screen,
    preload_assets,
    wait_with_progress,
)
from src.resources import AssetManager


class LoadingScreenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pygame.init()
        pygame.display.set_mode((200, 100))

    def test_loading_bar_has_white_border_green_progress_and_black_remainder(self):
        surface = pygame.Surface((200, 100))

        outer, inner = draw_loading_screen(surface, 1, 2)

        self.assertEqual(surface.get_at((0, 0))[:3], BLACK)
        self.assertEqual(surface.get_at((outer.left, outer.centery))[:3], WHITE)
        self.assertEqual(surface.get_at((inner.left, inner.centery))[:3], GREEN)
        self.assertEqual(surface.get_at((inner.right - 1, inner.centery))[:3], BLACK)
        self.assertEqual(GREEN, (0, 128, 0))

    def test_loading_bar_has_rounded_corners(self):
        surface = pygame.Surface((400, 200))

        outer, _ = draw_loading_screen(surface, 1, 2)

        self.assertEqual(surface.get_at(outer.topleft)[:3], BLACK)
        self.assertEqual(surface.get_at((outer.left, outer.centery))[:3], WHITE)

    def test_preload_redraws_for_each_reported_work_update(self):
        class FakeResources:
            def preload_all(self, progress_callback):
                progress_callback(0, 2)
                progress_callback(1, 2)
                progress_callback(2, 2)
                return ["error"]

        screen = pygame.display.get_surface()
        with (
            mock.patch("pygame.event.pump") as pump,
            mock.patch("pygame.display.flip") as flip,
        ):
            errors = preload_assets(screen, FakeResources())

        self.assertEqual(errors, ["error"])
        self.assertEqual(pump.call_count, 3)
        self.assertEqual(flip.call_count, 3)

    def test_preload_can_fill_only_the_first_part_of_the_bar(self):
        class FakeResources:
            def preload_all(self, progress_callback):
                progress_callback(1, 2)
                progress_callback(2, 2)
                return []

        screen = pygame.display.get_surface()
        with (
            mock.patch("src.UI.loading_screen.draw_loading_screen") as draw,
            mock.patch("pygame.display.flip"),
        ):
            preload_assets(screen, FakeResources(), until=0.6)

        self.assertEqual(
            [call.args[1:] for call in draw.call_args_list],
            [(0.3, 1.0), (0.6, 1.0)],
        )

    def test_waiting_creeps_the_bar_and_returns_what_the_work_returns(self):
        screen = pygame.display.get_surface()
        released = threading.Event()

        def work():
            released.wait(5)
            return "torch"

        draw_calls = []

        def draw(_screen, fraction, _total):
            draw_calls.append(fraction)
            if len(draw_calls) >= 3:
                released.set()

        with (
            mock.patch("src.UI.loading_screen.draw_loading_screen", side_effect=draw),
            mock.patch("pygame.display.flip"),
        ):
            result = wait_with_progress(screen, work, 0.5, 0.9, 0.01)

        self.assertEqual(result, "torch")
        self.assertEqual(draw_calls[-1], 0.9)
        self.assertTrue(all(0.5 <= fraction < 0.9 for fraction in draw_calls[:-1]))
        self.assertEqual(draw_calls, sorted(draw_calls))

    def test_waiting_raises_what_the_work_raises(self):
        def work():
            raise ValueError("no torch")

        with (
            mock.patch("src.UI.loading_screen.draw_loading_screen"),
            mock.patch("pygame.display.flip"),
        ):
            with self.assertRaisesRegex(ValueError, "no torch"):
                wait_with_progress(pygame.display.get_surface(), work, 0.5, 0.9, 1.0)

    def test_asset_manager_reports_weighted_progress_through_all_phases(self):
        manager = AssetManager()
        definitions = {
            "First": SimpleNamespace(forms={}),
            "Second": SimpleNamespace(forms={}),
        }
        loaded_asset = SimpleNamespace(ditty_path=Path(__file__))
        progress = []

        with (
            mock.patch.object(resources_module, "SHIP_DEFINITIONS", definitions),
            mock.patch.object(resources_module, "ABILITY_DEFINITIONS", {}),
            mock.patch.object(manager, "ship", return_value=loaded_asset),
            mock.patch.object(manager, "menu_ship_sprite"),
            mock.patch.object(manager, "captain"),
            mock.patch.object(manager, "asteroid"),
            mock.patch.object(manager, "image"),
            mock.patch.object(manager, "animation"),
            mock.patch.object(manager, "sound"),
            mock.patch.object(manager, "background"),
        ):
            manager.preload_all(
                progress_callback=lambda completed, total: progress.append(
                    (completed, total)
                )
            )

        completed = [value for value, _ in progress]
        totals = {total for _, total in progress}
        self.assertEqual(completed[0], 0)
        self.assertEqual(len(totals), 1)
        self.assertEqual(completed, sorted(completed))
        self.assertLess(completed[2], progress[2][1])
        self.assertEqual(completed[-1], progress[-1][1])


if __name__ == "__main__":
    unittest.main()
