import os
import unittest
from types import SimpleNamespace
from unittest import mock


os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

pygame.init()
pygame.display.set_mode((1, 1))

from src.Battle.status_bar import (
    _draw_indicator_fraction,
    draw_boarded_marine_icons,
    draw_limpet_count,
    draw_special_indicator,
)


class LimpetStatusTests(unittest.TestCase):
    def setUp(self):
        self.icon = pygame.Surface((12, 12), pygame.SRCALPHA)
        ability_assets = SimpleNamespace(sprites=(self.icon,))
        self.resources = mock.Mock()
        self.resources.ability.return_value = ability_assets

    def test_draws_sprite_and_count_centered_in_bottom_region(self):
        screen = mock.Mock()
        ship = SimpleNamespace(limpets_attached=13, resources=self.resources)
        text = pygame.Surface((20, 14), pygame.SRCALPHA)

        with mock.patch(
            "src.Battle.status_bar._get_limpet_counter_font"
        ) as get_font:
            get_font.return_value.render.return_value = text
            draw_limpet_count(screen, ship, 10, 100, 65, 20)

        self.assertEqual(screen.blit.call_count, 2)
        icon_call, text_call = screen.blit.call_args_list
        get_font.return_value.render.assert_called_once_with(
            "x13", True, (255, 255, 255)
        )
        self.assertIs(icon_call.args[0], self.icon)
        self.assertIs(text_call.args[0], text)
        self.assertEqual(icon_call.args[1][1], 104)
        self.assertEqual(text_call.args[1][1], 103)

        left = icon_call.args[1][0]
        right = text_call.args[1][0] + text_call.args[0].get_width()
        self.assertLessEqual(abs((left + right) - (2 * 10 + 65)), 1)

    def test_omits_counter_when_active_form_has_no_limpets(self):
        screen = mock.Mock()
        ship = SimpleNamespace(limpets_attached=0, resources=self.resources)

        draw_limpet_count(screen, ship, 10, 100, 65, 20)

        screen.blit.assert_not_called()
        self.resources.ability.assert_not_called()


class AlignedStatusTests(unittest.TestCase):
    def _marines(self, count, icon):
        return SimpleNamespace(
            boarded_marines=tuple(
                SimpleNamespace(currently_alive=True, is_boarded=True, hud_sprite=icon)
                for _ in range(count)
            )
        )

    def test_limpets_sit_against_the_left_edge(self):
        icon = pygame.Surface((12, 12), pygame.SRCALPHA)
        resources = mock.Mock()
        resources.ability.return_value = SimpleNamespace(sprites=(icon,))
        ship = SimpleNamespace(limpets_attached=2, resources=resources)
        screen = mock.Mock()

        draw_limpet_count(screen, ship, 40, 100, 200, 20, align="left")

        self.assertEqual(screen.blit.call_args_list[0].args[1][0], 40)

    def test_marines_sit_against_the_right_edge(self):
        icon = pygame.Surface((10, 10), pygame.SRCALPHA)
        screen = mock.Mock()

        draw_boarded_marine_icons(
            screen, self._marines(3, icon), 40, 100, 200, 20, align="right", count_over=100
        )

        xs = [call.args[1][0] for call in screen.blit.call_args_list]
        self.assertEqual(len(xs), 3)
        self.assertEqual(xs[-1] + 10, 240)

    def test_marines_past_the_middle_become_a_count(self):
        icon = pygame.Surface((10, 10), pygame.SRCALPHA)
        screen = mock.Mock()
        text = pygame.Surface((14, 10), pygame.SRCALPHA)

        with mock.patch(
            "src.Battle.status_bar._get_limpet_counter_font"
        ) as get_font:
            get_font.return_value.render.return_value = text
            draw_boarded_marine_icons(
                screen, self._marines(9, icon), 40, 100, 200, 20, align="right", count_over=100
            )

        get_font.return_value.render.assert_called_once_with("x9", True, (255, 255, 255))
        icon_call, text_call = screen.blit.call_args_list
        self.assertIs(icon_call.args[0], icon)
        self.assertEqual(text_call.args[1][0] + text.get_width(), 240)


class SpecialIndicatorTests(unittest.TestCase):
    def test_fraction_changes_keep_existing_arc_vertices_fixed(self):
        panel = pygame.Surface((40, 40))

        with mock.patch(
            "src.Battle.status_bar.pygame.gfxdraw.filled_polygon"
        ) as filled_polygon, mock.patch(
            "src.Battle.status_bar.pygame.gfxdraw.aapolygon"
        ):
            _draw_indicator_fraction(panel, 20, 16, 0.25, (0, 255, 0))
            quarter_points = filled_polygon.call_args.args[1]
            _draw_indicator_fraction(panel, 20, 16, 0.26, (0, 255, 0))
            later_points = filled_polygon.call_args.args[1]

        self.assertEqual(later_points[: len(quarter_points)], quarter_points)

    def test_subpixel_fraction_does_not_draw_a_degenerate_polygon(self):
        panel = pygame.Surface((40, 40))

        with mock.patch(
            "src.Battle.status_bar.pygame.gfxdraw.filled_polygon"
        ) as filled_polygon, mock.patch(
            "src.Battle.status_bar.pygame.gfxdraw.aapolygon"
        ) as aapolygon:
            _draw_indicator_fraction(panel, 20, 16, 0.0001, (0, 255, 0))

        filled_polygon.assert_not_called()
        aapolygon.assert_not_called()

    def test_draws_antialiased_light_with_one_pixel_panel_inset(self):
        panel = pygame.Surface((20, 20))
        panel.fill((12, 34, 56))
        ship = SimpleNamespace(
            hud_indicator_color=(255, 255, 0),
            hud_indicator_size=8,
            hud_indicator_gap=1,
        )

        with mock.patch(
            "src.Battle.status_bar.pygame.gfxdraw.aacircle",
            wraps=pygame.gfxdraw.aacircle,
        ) as aacircle:
            draw_special_indicator(panel, ship)

        self.assertEqual(aacircle.call_count, 2)
        self.assertEqual(panel.get_at((0, 5))[:3], (12, 34, 56))
        self.assertEqual(panel.get_at((1, 5))[:3], (0, 0, 0))
        self.assertEqual(panel.get_at((5, 5))[:3], (255, 255, 0))

    def test_size_and_gap_control_circle_placement(self):
        panel = pygame.Surface((24, 24))
        panel.fill((12, 34, 56))
        ship = SimpleNamespace(
            hud_indicator_color=(255, 0, 0),
            hud_indicator_size=12,
            hud_indicator_gap=3,
        )

        draw_special_indicator(panel, ship)

        self.assertEqual(panel.get_at((2, 9))[:3], (12, 34, 56))
        self.assertEqual(panel.get_at((3, 9))[:3], (0, 0, 0))
        self.assertEqual(panel.get_at((9, 9))[:3], (255, 0, 0))

    def test_draws_fraction_as_green_positive_and_black_negative_pie(self):
        panel = pygame.Surface((24, 24))
        panel.fill((12, 34, 56))
        ship = SimpleNamespace(
            hud_indicator_color=(0, 255, 0),
            hud_indicator_fraction=0.25,
            hud_indicator_size=14,
            hud_indicator_gap=2,
        )

        with mock.patch(
            "src.Battle.status_bar.pygame.gfxdraw.aapolygon",
            wraps=pygame.gfxdraw.aapolygon,
        ) as aapolygon:
            draw_special_indicator(panel, ship)

        aapolygon.assert_called_once()
        self.assertEqual(panel.get_at((9, 9))[:3], (0, 255, 0))
        self.assertEqual(panel.get_at((9, 14))[:3], (0, 0, 0))
        self.assertEqual(panel.get_at((2, 9))[:3], (0, 0, 0))
        self.assertEqual(panel.get_at((1, 9))[:3], (12, 34, 56))

    def test_draws_ship_specific_negative_pie_color_inside_black_border(self):
        panel = pygame.Surface((24, 24))
        panel.fill((12, 34, 56))
        ship = SimpleNamespace(
            hud_indicator_color=(255, 0, 0),
            hud_indicator_negative_color=(0, 255, 0),
            hud_indicator_fraction=0.25,
            hud_indicator_size=14,
            hud_indicator_gap=2,
        )

        draw_special_indicator(panel, ship)

        self.assertEqual(panel.get_at((9, 9))[:3], (255, 0, 0))
        self.assertEqual(panel.get_at((9, 14))[:3], (0, 255, 0))
        self.assertEqual(panel.get_at((2, 9))[:3], (0, 0, 0))

    def test_shofixti_style_draws_colored_ring_and_x_in_black_center(self):
        panel = pygame.Surface((44, 44))
        panel.fill((12, 34, 56))
        ship = SimpleNamespace(
            hud_indicator_color=(255, 255, 0),
            hud_indicator_style="x",
            hud_indicator_size=35,
            hud_indicator_gap=3,
        )

        draw_special_indicator(panel, ship)

        self.assertEqual(panel.get_at((20, 3))[:3], (0, 0, 0))
        self.assertEqual(panel.get_at((20, 4))[:3], (255, 255, 0))
        self.assertEqual(panel.get_at((20, 13))[:3], (0, 0, 0))
        self.assertEqual(panel.get_at((20, 20))[:3], (255, 255, 0))
        self.assertEqual(panel.get_at((2, 20))[:3], (12, 34, 56))

    def test_pkunk_style_draws_fractional_ring_around_red_heart(self):
        panel = pygame.Surface((44, 44))
        panel.fill((12, 34, 56))
        ship = SimpleNamespace(
            hud_indicator_color=(0, 255, 0),
            hud_indicator_fraction=0.25,
            hud_indicator_style="heart",
            hud_indicator_size=35,
            hud_indicator_gap=3,
        )

        draw_special_indicator(panel, ship)

        self.assertEqual(panel.get_at((20, 4))[:3], (0, 255, 0))
        self.assertEqual(panel.get_at((34, 20))[:3], (0, 255, 0))
        self.assertEqual(panel.get_at((20, 36))[:3], (0, 0, 0))
        self.assertEqual(panel.get_at((20, 20))[:3], (255, 0, 0))
        self.assertEqual(panel.get_at((20, 13))[:3], (0, 0, 0))

    def test_umgah_style_draws_two_color_ring_and_four_battery_dashes(self):
        panel = pygame.Surface((44, 44))
        panel.fill((12, 34, 56))
        ship = SimpleNamespace(
            hud_indicator_color=(255, 0, 0),
            hud_indicator_negative_color=(0, 255, 0),
            hud_indicator_fraction=0.5,
            hud_indicator_style="battery",
            hud_indicator_size=35,
            hud_indicator_gap=3,
        )

        draw_special_indicator(panel, ship)

        self.assertEqual(panel.get_at((20, 4))[:3], (255, 0, 0))
        self.assertEqual(panel.get_at((20, 36))[:3], (255, 0, 0))
        self.assertEqual(panel.get_at((6, 20))[:3], (0, 255, 0))
        self.assertEqual(panel.get_at((34, 20))[:3], (255, 0, 0))
        for point in ((15, 16), (22, 16), (15, 22), (22, 22)):
            self.assertEqual(panel.get_at(point)[:3], (255, 0, 0))
        self.assertEqual(panel.get_at((20, 20))[:3], (0, 0, 0))

    def test_omits_light_for_ships_without_an_indicator(self):
        screen = mock.Mock()

        draw_special_indicator(screen, SimpleNamespace())

        screen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
