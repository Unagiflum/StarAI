"""Tooltips drawn by the shared UI helpers."""

import os
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

import src.const as const
from src.UI import ui

pygame.init()


class TooltipTests(unittest.TestCase):
    def test_tooltips_are_fully_opaque(self):
        self.assertEqual(const.SHIP_TOOLTIP_ALPHA, 255)

    def test_wrapped_control_tooltip_is_clamped_to_the_screen(self):
        screen = pygame.Surface((240, 120), pygame.SRCALPHA)
        font = pygame.font.SysFont(None, 18)

        rect = ui.draw_tooltip(
            screen,
            font,
            "This deliberately long tooltip should wrap across several concise lines.",
            (235, 115),
            pygame.Rect(220, 100, 15, 15),
            max_width=130,
        )

        self.assertTrue(screen.get_rect().contains(rect))
        self.assertLessEqual(rect.width, 130)
        self.assertGreater(rect.height, font.get_linesize())

    def test_control_tooltip_warning_uses_red_text(self):
        class CapturingFont:
            def __init__(self):
                self.colors = []

            @staticmethod
            def size(text):
                return (max(1, len(text) * 6), 12)

            @staticmethod
            def get_linesize():
                return 12

            def render(self, text, _antialias, color):
                self.colors.append((text, color))
                return pygame.Surface((max(1, len(text) * 6), 12), pygame.SRCALPHA)

        font = CapturingFont()
        screen = pygame.Surface((360, 180), pygame.SRCALPHA)

        ui.draw_tooltip(
            screen,
            font,
            "Normal guidance.",
            (180, 60),
            pygame.Rect(150, 40, 60, 30),
            warning="Warning guidance.",
        )

        self.assertIn(
            ("Normal guidance.", const.SHIP_TOOLTIP_TEXT_COLOR),
            font.colors,
        )
        self.assertIn(
            ("Warning guidance.", const.SHIP_TOOLTIP_WARNING_TEXT_COLOR),
            font.colors,
        )


if __name__ == "__main__":
    unittest.main()
