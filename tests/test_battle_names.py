import os
import random
import unittest
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame

import src.const as const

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
from src.Objects.Ships.captain_names import (
    MAX_USER_NAMES,
    STARAI_CAPTAIN_NAMES,
    UQM_CAPTAIN_NAMES,
    USER_CAPTAIN_NAMES,
    assign_captain_names,
    pick_captain_name,
    tidy_name_lists,
    roman_numeral,
)
from src.Objects.Ships.catalog import SHIP_DEFINITIONS
from src.resources import BITMAP_FONT_NAMES, TINY_FONT, AssetManager, default_assets
from src.UI.bitmap_font import LETTER_SPACING, BitmapFont


def _glyph(width, height=10):
    glyph = pygame.Surface((width, height), pygame.SRCALPHA)
    glyph.fill((0, 0, 0, 255), pygame.Rect(0, 0, width - 1, height - 2))
    return glyph


class BitmapFontTests(unittest.TestCase):
    def setUp(self):
        self.font = BitmapFont({"H": _glyph(6), "i": _glyph(3), "?": _glyph(5), "%": _glyph(4, 20)})

    def test_advances_by_each_glyph_and_stands_in_for_unknown_ones(self):
        # UQM's gap between characters, none after the last.
        self.assertEqual(self.font.width("H"), 6)
        self.assertEqual(self.font.width("Hi"), 6 + LETTER_SPACING + 3)
        self.assertEqual(self.font.width("H#"), 6 + LETTER_SPACING + 5)
        self.assertEqual(BitmapFont(self.font.glyphs, spacing=0).width("Hi"), 9)

    def test_paints_the_black_glyphs_in_the_colour_asked(self):
        text = self.font.render("Hi", (255, 255, 255))
        self.assertEqual(text.get_size(), (6 + LETTER_SPACING + 3, 10))
        self.assertEqual(tuple(text.get_at((1, 1))), (255, 255, 255, 255))
        # The gap between the letters stays clear; the i starts after it.
        for x in range(5, 6 + LETTER_SPACING):
            self.assertEqual(text.get_at((x, 1)).a, 0)
        self.assertEqual(text.get_at((6 + LETTER_SPACING, 1)).a, 255)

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

    def test_scaling_keeps_hard_edges_hard(self):
        # Stretching would blur the 5 by 8 block's edges over two pixels;
        # redrawn from its outline it is twice as big with hard edges, only
        # its four corner pixels a little rounded.
        text = self.font.render("H", (255, 255, 255), 2.0)
        alpha = pygame.surfarray.array_alpha(text)
        corners = [(0, 0), (9, 0), (0, 15), (9, 15)]
        partial = {tuple(int(i) for i in point) for point in np.argwhere((alpha > 0) & (alpha < 255))}
        self.assertEqual(partial, set(corners))
        self.assertEqual(int((alpha == 255).sum()), 10 * 16 - len(corners))
        self.assertEqual(tuple(text.get_at((1, 1))), (255, 255, 255, 255))
        self.assertEqual(text.get_at((10, 1)).a, 0)

    def test_scaled_uqm_text_keeps_its_weight_and_sharp_edges(self):
        assets = AssetManager()
        for font_name in BITMAP_FONT_NAMES:
            font = assets.bitmap_font(font_name)
            source = pygame.surfarray.array_alpha(font.render("Fwiffo 2418-B", (255, 255, 255)))
            for scale in (1.5, 2.4):
                with self.subTest(font=font_name, scale=scale):
                    scaled = pygame.surfarray.array_alpha(
                        font.render("Fwiffo 2418-B", (255, 255, 255), scale)
                    )
                    ink = scaled.sum(dtype=np.int64) / (source.sum(dtype=np.int64) * scale**2)
                    self.assertGreater(ink, 0.95)
                    self.assertLess(ink, 1.08)
                    # Only the edge pixels are part covered, far fewer
                    # than stretching the text smears.
                    stretched = pygame.surfarray.array_alpha(
                        pygame.transform.smoothscale(
                            font.render("Fwiffo 2418-B", (255, 255, 255)),
                            (scaled.shape[0], scaled.shape[1]),
                        )
                    )
                    partial = int(((scaled > 0) & (scaled < 255)).sum())
                    smeared = int(((stretched > 0) & (stretched < 255)).sum())
                    self.assertLess(partial, 0.4 * smeared)


    def test_only_text_scaled_far_up_is_smoothed_and_it_keeps_its_weight(self):
        # The countdown's digits, 11 by 17 pictures drawn about 12 times
        # larger, have their outlines smoothed; menu text is left alone.
        from src.UI import bitmap_font

        font = default_assets().bitmap_font("StarCon")

        def alpha(text, scale, smoothing):
            font._texts.clear()
            limit = bitmap_font.SMOOTH_FROM_SCALE if smoothing else 1000
            with mock.patch.object(bitmap_font, "SMOOTH_FROM_SCALE", limit):
                rendered = font.render(text, (255, 255, 255), scale)
            font._texts.clear()
            return pygame.surfarray.array_alpha(rendered), rendered.get_bounding_rect()

        for digit in "0123456789":
            with self.subTest(digit=digit):
                smooth, smooth_ink = alpha(digit, 12, True)
                linear, linear_ink = alpha(digit, 12, False)
                self.assertFalse(np.array_equal(smooth, linear))
                weight = (smooth >= 128).sum() / (linear >= 128).sum()
                self.assertGreater(weight, 0.95)
                self.assertLess(weight, 1.05)
                for side in ("left", "top", "right", "bottom"):
                    self.assertLessEqual(
                        abs(getattr(smooth_ink, side) - getattr(linear_ink, side)), 3
                    )
        for scale in (1.5, 2.4, bitmap_font.SMOOTH_FROM_SCALE - 0.5):
            with self.subTest(scale=scale):
                self.assertTrue(
                    np.array_equal(alpha("Fwiffo 2418-B", scale, True)[0], alpha("Fwiffo 2418-B", scale, False)[0])
                )


class SizedFontTests(unittest.TestCase):
    def test_stands_in_for_pygames_default_font_at_the_same_capital_height(self):
        from src.UI import ui

        for size in (23, 28, 40, 76):
            with self.subTest(size=size):
                uqm = ui.uqm_font(size)
                default = pygame.font.SysFont(None, size)
                capital = lambda font: font.render("H", True, (255, 255, 255)).get_bounding_rect().height
                self.assertLessEqual(abs(capital(uqm) - capital(default)), 1)
                self.assertIs(ui.uqm_font(size), uqm)
                self.assertEqual(uqm.point_size, size)

    def test_measures_what_it_renders(self):
        from src.UI import ui

        font = ui.uqm_font(30)
        for text in ("Cancel", "Player 1: 21 Ships, Cost: 354", "x"):
            with self.subTest(text=text):
                self.assertEqual(font.render(text, True, (255, 255, 255)).get_size(), font.size(text))
        self.assertEqual(font.get_height(), font.size("H")[1])
        self.assertGreater(font.get_linesize(), font.get_height())
        on_grey = font.render("Cancel", True, (255, 255, 255), (60, 60, 60))
        self.assertEqual(tuple(on_grey.get_at((0, on_grey.get_height() - 1))), (60, 60, 60, 255))


class BattleFontAssetTests(unittest.TestCase):
    def test_starcon_sets_its_full_stop_and_comma_on_the_line(self):
        # The HD pictures draw them halfway up the letters; UQM's StarCon
        # sets them on the line the capitals stand on.
        font = AssetManager().bitmap_font("StarCon")
        line = font.glyphs["H"].get_bounding_rect().bottom
        self.assertEqual(font.glyphs["."].get_bounding_rect().bottom, line)
        self.assertEqual(font.glyphs[","].get_bounding_rect().bottom, line + 1)
        self.assertGreater(font.glyphs[","].get_bounding_rect().top, font.glyphs["H"].get_bounding_rect().centery)

    def test_battle_fonts_have_every_printable_ascii_character(self):
        assets = AssetManager()
        for font_name in BITMAP_FONT_NAMES:
            with self.subTest(font=font_name):
                font = assets.bitmap_font(font_name)
                missing = [chr(code) for code in range(0x20, 0x7F) if chr(code) not in font.glyphs]
                self.assertEqual(missing, [])
        self.assertEqual(assets._asset_errors, [])


class CaptainNameTests(unittest.TestCase):
    def test_every_ship_has_uqms_captains_and_enough_for_two_full_fleets(self):
        fleet_size = const.SHIP_COLS * const.SHIP_ROWS
        self.assertEqual(set(UQM_CAPTAIN_NAMES), set(SHIP_DEFINITIONS))
        for ship_name in SHIP_DEFINITIONS:
            with self.subTest(ship=ship_name):
                uqm = UQM_CAPTAIN_NAMES[ship_name]
                user = USER_CAPTAIN_NAMES[ship_name]
                starai = STARAI_CAPTAIN_NAMES[ship_name]
                self.assertGreaterEqual(len(uqm), 16)
                self.assertEqual(len(set(uqm + user) & set(starai)), 0)
                if ship_name != "Slylandro":
                    self.assertGreaterEqual(len(set(uqm + user + starai)), 2 * fleet_size)
        self.assertEqual(UQM_CAPTAIN_NAMES["Earthling"][0], "Decker")
        self.assertIn("Tanaka", UQM_CAPTAIN_NAMES["Shofixti"])
        self.assertIn("Katana", UQM_CAPTAIN_NAMES["Shofixti"])
        self.assertIn("Fwiffo", UQM_CAPTAIN_NAMES["Spathi"])
        self.assertEqual(set(UQM_CAPTAIN_NAMES["Slylandro"]), {"2418-B"})

    def test_druuge_names_always_double_a_vowel(self):
        for name in UQM_CAPTAIN_NAMES["Druuge"] + STARAI_CAPTAIN_NAMES["Druuge"]:
            self.assertTrue(any(v * 2 in name.lower() for v in "aeiou"), name)

    def test_every_name_can_be_written_and_fits_under_the_captain(self):
        font = default_assets().bitmap_font(TINY_FONT)
        for ship_name in SHIP_DEFINITIONS:
            # The user's too, so a name added that can't be drawn or is too
            # wide shows up here.
            names = (
                UQM_CAPTAIN_NAMES[ship_name]
                + USER_CAPTAIN_NAMES[ship_name]
                + STARAI_CAPTAIN_NAMES[ship_name]
            )
            for name in names:
                self.assertTrue(all(char in font.glyphs for char in name), name)
                text = font.render(name, (255, 255, 255), HUD_CAPTAIN_NAME_SCALE, HUD_TEXT_OUTLINE)
                self.assertLessEqual(text.get_width(), const.SCREEN_LEFT, name)
                self.assertLessEqual(text.get_height(), HUD_CAPTAIN_NAME_HEIGHT)

    def test_uqms_names_come_first_then_starais(self):
        rng = random.Random(3)
        uqm = set(UQM_CAPTAIN_NAMES["Orz"])
        with mock.patch.dict(USER_CAPTAIN_NAMES, {"Orz": ()}):
            self.assertIn(pick_captain_name("Orz", rng), uqm)
            self.assertIn(pick_captain_name("Orz", rng, taken=uqm), STARAI_CAPTAIN_NAMES["Orz"])
        self.assertIsNone(pick_captain_name("Nobody"))

    def test_the_users_names_are_drawn_with_uqms_in_any_match(self):
        uqm = set(UQM_CAPTAIN_NAMES["Orz"])
        with mock.patch.dict(USER_CAPTAIN_NAMES, {"Orz": ("Mine",)}):
            # Before StarAI's, even once all UQM's are taken...
            self.assertEqual(pick_captain_name("Orz", random.Random(1), taken=uqm), "Mine")
            # ...and as likely as any of UQM's for a match's first ship.
            picks = {pick_captain_name("Orz", random.Random(seed)) for seed in range(200)}
        self.assertIn("Mine", picks)
        self.assertTrue(picks <= uqm | {"Mine"})

    def test_a_slylandro_probe_can_carry_a_users_name(self):
        with mock.patch.dict(USER_CAPTAIN_NAMES, {"Slylandro": ("2418-C",)}):
            ships = [SimpleNamespace(name="Slylandro") for _ in range(3)]
            assign_captain_names(ships, random.Random(1))
        names = [ship.captain_name for ship in ships]
        self.assertEqual(set(names[:2]), {"2418-B", "2418-C"})
        self.assertIn(names[2], ("2418-B II", "2418-C II"))

    def test_name_lists_are_tidied_as_they_load(self):
        uqm, user, starai = tidy_name_lists(
            {
                "uqm": ["Decker", "Trent"],
                "user": [" Ada ", "", "  ", "decker", "Ada", "ADA", "Kim", "Lee"],
                "StarAI": ["kim", "Moss", " Lee"],
            }
        )
        self.assertEqual(uqm, ("Decker", "Trent"))
        # Ends stripped, empties dropped, a repeat of itself or of UQM's dropped.
        self.assertEqual(user, ("Ada", "Kim", "Lee"))
        # A StarAI name the user listed is drawn with the user's instead.
        self.assertEqual(starai, ("Moss",))
        # No user list at all is none.
        self.assertEqual(tidy_name_lists({"uqm": ["A"], "StarAI": ["B"]}), (("A",), (), ("B",)))

    def test_the_users_names_are_capped(self):
        names = [f"N{index}" for index in range(MAX_USER_NAMES + 5)]
        _uqm, user, _starai = tidy_name_lists({"uqm": [], "user": names})
        self.assertEqual(user, tuple(names[:MAX_USER_NAMES]))

    def test_a_match_never_names_two_captains_alike(self):
        fleet_size = const.SHIP_COLS * const.SHIP_ROWS
        ships = [SimpleNamespace(name="Earthling") for _ in range(2 * fleet_size + 3)]
        assign_captain_names(ships, random.Random(5))
        names = [ship.captain_name for ship in ships]
        self.assertEqual(len(set(names)), len(names))
        self.assertTrue(set(UQM_CAPTAIN_NAMES["Earthling"]) <= set(names[:16]))
        numbered = names[2 * fleet_size:]
        self.assertTrue(all(name.endswith((" II", " III", " IV")) for name in numbered))

    def test_every_slylandro_probe_is_2418_b(self):
        ships = [SimpleNamespace(name="Slylandro") for _ in range(5)]
        assign_captain_names(ships, random.Random(1))
        self.assertEqual({ship.captain_name for ship in ships}, {"2418-B"})

    def test_roman_numerals(self):
        self.assertEqual(
            [roman_numeral(n) for n in (2, 4, 9, 14, 40, 99)],
            ["II", "IV", "IX", "XIV", "XL", "XCIX"],
        )

    def test_naming_a_captain_leaves_the_shared_random_draws_alone(self):
        random.seed(11)
        expected = random.random()
        random.seed(11)
        pick_captain_name("Orz")
        self.assertEqual(random.random(), expected)


class FleetLoadingNamesTests(unittest.TestCase):
    def test_loading_the_fleets_names_every_captain_once(self):
        from unittest import mock

        from src.Menus import pick_ship

        fleets = SimpleNamespace(
            player1=SimpleNamespace(ships=["Orz", "Orz", None, "Spathi"]),
            player2=SimpleNamespace(ships=["Orz", "Spathi"]),
            to_json_dict=lambda: {},
        )
        with (
            mock.patch.object(pick_ship, "FleetsRepository") as repository,
            mock.patch.object(pick_ship, "preload_ship_ability_resources"),
            mock.patch.object(
                pick_ship,
                "create_ship",
                side_effect=lambda name, player, **_: SimpleNamespace(name=name, player=player),
            ),
        ):
            repository.return_value.load.return_value = fleets
            _, player1, player2 = pick_ship.load_fleet_data()

        names = [ship.captain_name for ship in player1 + player2]
        self.assertEqual(len(names), 5)
        self.assertEqual(len(set(names)), 5)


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
