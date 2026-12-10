import os
import random
import unittest
from types import SimpleNamespace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

pygame.init()
pygame.display.set_mode((1, 1))

from src.Battle.battle_draw import (
    HUD_CAPTAIN_NAME_GAP,
    HUD_CAPTAIN_NAME_HEIGHT,
    HUD_CAPTAIN_NAME_SCALE,
    HUD_TEXT_OUTLINE,
    VIEWPORT_SIZE,
    _draw_captain_name,
)
from src.Objects.Ships.captain_names import CAPTAIN_NAMES, pick_captain_name
from src.Objects.Ships.catalog import SHIP_DEFINITIONS
from src.resources import BITMAP_FONT_NAMES, TINY_FONT, AssetManager, default_assets
from src.UI.bitmap_font import BitmapFont


def _glyph(width, height=10):
    glyph = pygame.Surface((width, height), pygame.SRCALPHA)
    glyph.fill((0, 0, 0, 255), pygame.Rect(0, 0, width - 1, height - 2))
    return glyph


class BitmapFontTests(unittest.TestCase):
    def setUp(self):
        self.font = BitmapFont({"H": _glyph(6), "i": _glyph(3), "?": _glyph(5), "%": _glyph(4, 20)})

    def test_advances_by_each_glyph_and_stands_in_for_unknown_ones(self):
        self.assertEqual(self.font.width("Hi"), 9)
        self.assertEqual(self.font.width("H#"), 11)

    def test_paints_the_black_glyphs_in_the_colour_asked(self):
        text = self.font.render("Hi", (255, 255, 255))
        self.assertEqual(text.get_size(), (9, 10))
        self.assertEqual(tuple(text.get_at((1, 1))), (255, 255, 255, 255))
        self.assertEqual(text.get_at((5, 1)).a, 0)

    def test_outline_edges_the_text_one_pixel_all_round(self):
        text = self.font.render("H", (255, 255, 255), outline_colour=(0, 0, 0))
        self.assertEqual(text.get_size(), (8, 12))
        self.assertEqual(tuple(text.get_at((0, 1))), (0, 0, 0, 255))
        self.assertEqual(tuple(text.get_at((2, 2))), (255, 255, 255, 255))

    def test_scales_and_measures_letters_by_a_capital(self):
        self.assertEqual(self.font.height, 10)
        self.assertEqual(self.font.render("H", (255, 255, 255), 2.0).get_size(), (12, 20))
        self.assertEqual(self.font.capitals(), pygame.Rect(0, 0, 5, 8))
        # A taller symbol makes its own text taller, not the font's letters.
        self.assertEqual(self.font.render("H%", (255, 255, 255)).get_height(), 20)


class BattleFontAssetTests(unittest.TestCase):
    def test_battle_fonts_have_every_printable_ascii_character(self):
        assets = AssetManager()
        for font_name in BITMAP_FONT_NAMES:
            with self.subTest(font=font_name):
                font = assets.bitmap_font(font_name)
                missing = [chr(code) for code in range(0x20, 0x7F) if chr(code) not in font.glyphs]
                self.assertEqual(missing, [])
        self.assertEqual(assets._asset_errors, [])


class CaptainNameTests(unittest.TestCase):
    def test_every_ship_has_uqms_sixteen_captains(self):
        self.assertEqual(set(CAPTAIN_NAMES), set(SHIP_DEFINITIONS))
        for ship_name, names in CAPTAIN_NAMES.items():
            with self.subTest(ship=ship_name):
                self.assertEqual(len(names), 16)
        self.assertIn("Decker", CAPTAIN_NAMES["Earthling"])
        self.assertEqual(CAPTAIN_NAMES["Earthling"][0], "Decker")
        self.assertNotIn("Tanaka", CAPTAIN_NAMES["Shofixti"])

    def test_every_name_can_be_written_and_fits_under_the_captain(self):
        font = default_assets().bitmap_font(TINY_FONT)
        for names in CAPTAIN_NAMES.values():
            for name in names:
                self.assertTrue(all(char in font.glyphs for char in name), name)
                text = font.render(name, (255, 255, 255), HUD_CAPTAIN_NAME_SCALE, HUD_TEXT_OUTLINE)
                self.assertLessEqual(text.get_width(), VIEWPORT_SIZE)
                self.assertLessEqual(text.get_height(), HUD_CAPTAIN_NAME_HEIGHT)

    def test_picks_one_of_the_ships_names(self):
        self.assertIn(pick_captain_name("Orz", random.Random(3)), CAPTAIN_NAMES["Orz"])
        self.assertIsNone(pick_captain_name("Nobody"))

    def test_naming_a_captain_leaves_the_shared_random_draws_alone(self):
        random.seed(11)
        expected = random.random()
        random.seed(11)
        pick_captain_name("Orz")
        self.assertEqual(random.random(), expected)


class CaptainNameDrawingTests(unittest.TestCase):
    def test_name_is_centred_under_the_captain_in_white(self):
        panel = pygame.Surface((300, 200))
        captain_rect = pygame.Rect(50, 20, VIEWPORT_SIZE, 100)
        _draw_captain_name(panel, SimpleNamespace(captain_name="Decker"), captain_rect)
        white = [
            (x, y)
            for x in range(panel.get_width())
            for y in range(panel.get_height())
            if panel.get_at((x, y))[:3] == (255, 255, 255)
        ]
        self.assertTrue(white)
        xs = [x for x, _ in white]
        ys = [y for _, y in white]
        self.assertLessEqual(abs((min(xs) + max(xs)) / 2 - captain_rect.centerx), 2)
        self.assertGreaterEqual(min(ys), captain_rect.bottom + HUD_CAPTAIN_NAME_GAP)
        self.assertLess(
            max(ys), captain_rect.bottom + HUD_CAPTAIN_NAME_GAP + HUD_CAPTAIN_NAME_HEIGHT
        )

    def test_no_name_draws_nothing(self):
        panel = pygame.Surface((300, 200))
        _draw_captain_name(panel, SimpleNamespace(), pygame.Rect(50, 20, 200, 100))
        _draw_captain_name(panel, None, pygame.Rect(50, 20, 200, 100))
        self.assertEqual(pygame.transform.average_color(panel)[:3], (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
