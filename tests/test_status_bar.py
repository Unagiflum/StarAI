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
    MARINE_OVERFLOW_COLOR,
    STATUS_ICON_HEIGHT,
    _draw_indicator_fraction,
    count_text,
    draw_boarded_marine_icons,
    draw_limpet_count,
    draw_special_indicator,
    limpet_count_width,
    marine_row,
    status_icon,
)


class LimpetStatusTests(unittest.TestCase):
    def setUp(self):
        self.icon = pygame.Surface((12, 12), pygame.SRCALPHA)
        self.icon.fill((0, 200, 0, 255))
        ability_assets = SimpleNamespace(sprites=(self.icon,))
        self.resources = mock.Mock()
        self.resources.ability.return_value = ability_assets

    def _draw(self, count):
        screen = mock.Mock()
        ship = SimpleNamespace(limpets_attached=count, resources=self.resources)
        draw_limpet_count(screen, ship, 10, 100, 200, 20)
        return screen.blit.call_args_list

    def test_limpets_sit_against_the_right_edge_with_room_for_three_digits(self):
        icon_call, text_call = self._draw(13)

        self.assertIs(icon_call.args[0], status_icon(self.icon))
        self.assertIs(text_call.args[0], count_text(13))
        self.assertEqual(text_call.args[1][0], 10 + 200 - limpet_count_width())
        self.assertLessEqual(text_call.args[1][0] + count_text(999).get_width(), 210)
        for call in (icon_call, text_call):
            self.assertEqual(call.args[1][1], 100 + (20 - call.args[0].get_height()) // 2)

    def test_the_icon_stays_put_as_the_count_grows(self):
        positions = {self._draw(count)[0].args[1] for count in (1, 13, 999)}

        self.assertEqual(len(positions), 1)

    def test_counts_past_three_digits_show_999(self):
        _, text_call = self._draw(1500)

        self.assertIs(text_call.args[0], count_text(999))

    def test_omits_counter_when_active_form_has_no_limpets(self):
        screen = mock.Mock()
        ship = SimpleNamespace(limpets_attached=0, resources=self.resources)

        draw_limpet_count(screen, ship, 10, 100, 65, 20)

        screen.blit.assert_not_called()
        self.resources.ability.assert_not_called()


class StatusIconTests(unittest.TestCase):
    def test_icons_are_cropped_scaled_and_edged_in_black(self):
        icon = pygame.Surface((30, 30), pygame.SRCALPHA)
        icon.fill((255, 0, 0, 255), pygame.Rect(10, 5, 8, 20))

        edged = status_icon(icon)

        self.assertEqual(edged.get_height(), STATUS_ICON_HEIGHT + 2)
        self.assertEqual(edged.get_width(), round(8 * STATUS_ICON_HEIGHT / 20) + 2)
        self.assertEqual(edged.get_at((0, edged.get_height() // 2))[:3], (0, 0, 0))
        red, green, blue, _ = edged.get_at((edged.get_width() // 2, edged.get_height() // 2))
        self.assertGreater(red, 240)
        self.assertEqual((green, blue), (0, 0))
        self.assertIs(status_icon(icon), edged)


class MarineStatusTests(unittest.TestCase):
    def _marines(self, count, icon):
        return SimpleNamespace(
            boarded_marines=tuple(
                SimpleNamespace(currently_alive=True, is_boarded=True, hud_sprite=icon)
                for _ in range(count)
            )
        )

    def test_marines_shown_one_by_one_while_they_fit(self):
        self.assertEqual(marine_row([18] * 5, 100), (5, 0))
        # Six 14-pixel icons with their gaps take 94 of 100 pixels.
        self.assertEqual(marine_row([14] * 6, 100), (6, 0))
        self.assertEqual(marine_row([14] * 7, 100), (6, 2))
        self.assertEqual(marine_row([14] * 8, 100), (6, 3))
        self.assertEqual(marine_row([], 100), (0, 0))

    def test_marines_start_at_the_left_edge(self):
        icon = pygame.Surface((10, 16), pygame.SRCALPHA)
        icon.fill((255, 0, 0, 255))
        screen = mock.Mock()

        draw_boarded_marine_icons(screen, self._marines(3, icon), 40, 100, 100, 20)

        xs = [call.args[1][0] for call in screen.blit.call_args_list]
        width = status_icon(icon).get_width()
        self.assertEqual(xs, [40, 40 + width + 2, 40 + 2 * (width + 2)])

    def test_the_last_marine_that_fits_stands_for_the_rest_on_a_yellow_mark(self):
        icon = pygame.Surface((12, 16), pygame.SRCALPHA)
        icon.fill((255, 0, 0, 255))
        width = status_icon(icon).get_width()
        fitting, _ = marine_row([width] * 20, 100)
        calls = []

        class RecordingSurface(pygame.Surface):
            def blit(self, source, dest, *args, **kwargs):
                calls.append((source, dest))
                return super().blit(source, dest, *args, **kwargs)

        screen = RecordingSurface((400, 40))
        draw_boarded_marine_icons(screen, self._marines(fitting + 1, icon), 40, 10, 100, 24)

        icon_xs = [dest[0] for source, dest in calls if source is status_icon(icon)]
        self.assertEqual(icon_xs, [40 + index * (width + 2) for index in range(fitting)])
        last_x = icon_xs[-1]
        # The mark shows around the last icon without moving it.
        self.assertEqual(screen.get_at((last_x - 1, 22))[:3], MARINE_OVERFLOW_COLOR)
        self.assertNotEqual(screen.get_at((icon_xs[-2] - 1, 22))[:3], MARINE_OVERFLOW_COLOR)
        text, text_dest = calls[-1]
        self.assertIs(text, count_text(2))
        self.assertGreater(text_dest[0], last_x + width)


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

    def test_rings_blend_into_the_panel_but_keep_a_black_outline(self):
        for style in ("x", "battery", "heart"):
            with self.subTest(style=style):
                panel = pygame.Surface((41, 41), pygame.SRCALPHA)
                ship = SimpleNamespace(
                    hud_indicator_color=(0, 255, 0),
                    hud_indicator_style=style,
                    hud_indicator_size=35,
                    hud_indicator_gap=3,
                )
                draw_special_indicator(panel, ship)
                self.assertEqual(panel.get_bounding_rect(), pygame.Rect(3, 3, 35, 35))
                self.assertEqual(panel.get_at((20, 3)), (0, 0, 0, 255))
                self.assertTrue(any(0 < panel.get_at((x, 3)).a < 255 for x in range(20)))
                self.assertTrue(any(0 < panel.get_at((x, 4)).g < 255 for x in range(20)))

    def test_shofixti_style_draws_colored_ring_and_x_in_black_center(self):
        panel = pygame.Surface((44, 44))
        panel.fill((12, 34, 56))
        ship = SimpleNamespace(
            hud_indicator_style="x",
            hud_indicator_size=35,
            hud_indicator_gap=3,
        )

        for color in ((0, 255, 0), (255, 255, 0), (255, 0, 0)):
            ship.hud_indicator_color = color
            draw_special_indicator(panel, ship)
            for point in ((20, 4), (34, 20), (20, 36), (6, 20), (20, 20)):
                self.assertEqual(panel.get_at(point)[:3], color)
            self.assertEqual(panel.get_at((20, 13))[:3], (0, 0, 0))
            self.assertEqual(panel.get_at((2, 20))[:3], (12, 34, 56))
            diagonal = [panel.get_at((x, 16))[:3] for x in range(13, 20)]
            self.assertTrue(any(0 < max(pixel) < 255 for pixel in diagonal))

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

        # The start and end of the arc now cut through the middle of a pixel.
        self.assertTrue(0 < panel.get_at((20, 4)).g < 255)
        self.assertEqual(panel.get_at((21, 4))[:3], (0, 255, 0))
        self.assertEqual(panel.get_at((34, 19))[:3], (0, 255, 0))
        self.assertTrue(0 < panel.get_at((34, 20)).g < 255)
        self.assertEqual(panel.get_at((34, 21))[:3], (0, 0, 0))
        self.assertEqual(panel.get_at((20, 36))[:3], (0, 0, 0))
        self.assertEqual(panel.get_at((20, 20))[:3], (255, 0, 0))
        self.assertEqual(panel.get_at((20, 13))[:3], (0, 0, 0))
        self.assertTrue(any(0 < panel.get_at((x, 16)).r < 255 for x in range(12, 29)))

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

        for y in (4, 36):
            self.assertEqual(panel.get_at((19, y))[:3], (0, 255, 0))
            edge = panel.get_at((20, y))
            self.assertTrue(0 < edge.r < 255 and 0 < edge.g < 255)
            self.assertEqual(panel.get_at((21, y))[:3], (255, 0, 0))
        self.assertEqual(panel.get_at((6, 20))[:3], (0, 255, 0))
        self.assertEqual(panel.get_at((34, 20))[:3], (255, 0, 0))
        for point in ((15, 16), (22, 16), (15, 22), (22, 22)):
            self.assertEqual(panel.get_at(point)[:3], (255, 0, 0))
        self.assertEqual(panel.get_at((20, 20))[:3], (0, 0, 0))

    def test_moving_arc_never_exposes_the_panel_or_crosses_the_rim(self):
        ship = SimpleNamespace(
            hud_indicator_color=(255, 0, 0),
            hud_indicator_negative_color=(0, 255, 0),
            hud_indicator_style="battery",
            hud_indicator_size=35,
            hud_indicator_gap=3,
        )
        panel = pygame.Surface((41, 41), pygame.SRCALPHA)
        for fraction in (0, 0.1, 0.35, 0.61, 0.97, 1):
            panel.fill((0, 0, 0, 0))
            ship.hud_indicator_fraction = fraction
            draw_special_indicator(panel, ship)
            alpha = pygame.image.tobytes(panel, "RGBA")[3::4]
            if fraction == 0:
                silhouette = alpha
            else:
                self.assertEqual(alpha, silhouette, fraction)

    def test_omits_light_for_ships_without_an_indicator(self):
        screen = mock.Mock()

        draw_special_indicator(screen, SimpleNamespace())

        screen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
