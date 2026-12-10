"""The popup chart of a pilot's results over its training."""

import os
import unittest
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

from src.UI import history_chart
from src.UI.history_chart import HistoryChart, iteration_range, nice_ticks, value_range


class HistoryChartTests(unittest.TestCase):
    def setUp(self):
        pygame.init()
        self.surface = pygame.Surface((1600, 900))
        font = pygame.font.SysFont(None, 24)
        self.chart = HistoryChart(self.surface.get_rect(), "Yehat vs Baseline", font, font, value_label="Net harm")

    def test_ticks_are_round_and_cover_the_range(self):
        self.assertEqual(nice_ticks(0, 100, 5), [0, 20, 40, 60, 80, 100])
        self.assertEqual(nice_ticks(-0.3, 0.6, 6), [-0.2, 0.0, 0.2, 0.4, 0.6])
        self.assertTrue(all(float(tick).is_integer() for tick in nice_ticks(-3, 7.5, 6, whole=True)))

    def test_the_value_axis_runs_between_major_lines_taking_in_zero_and_the_margins(self):
        self.assertEqual(value_range([(10, 0.5, 0.2), (20, 0.8, 0.3)]), (0.0, 1.2, 0.2))
        self.assertEqual(value_range([(10, -0.4)]), (-0.4, 0.0, 0.1))
        # From -0.12 to 1.84 in steps of 0.5.
        self.assertEqual(value_range([(10, -0.02, 0.1), (20, 1.64, 0.2)]), (-0.5, 2.0, 0.5))
        # One result still has room on both sides.
        low, high = iteration_range([(40, 0.1)])
        self.assertLess(low, 40)
        self.assertGreater(high, 40)

    def test_fainter_lines_divide_the_major_step(self):
        for step, minor in ((0.5, 0.1), (0.2, 0.05), (0.1, 0.02), (0.25, 0.05), (1.0, 0.2), (2.0, 0.5)):
            self.assertAlmostEqual(history_chart.minor_step(step), minor)

    def test_the_joining_line_is_drawn_smooth_opaque_and_edged_in_black(self):
        grey = (128, 128, 128)
        surface = pygame.Surface((100, 60))
        surface.fill(grey)
        area = pygame.Rect(0, 0, 100, 60)
        surface.blit(history_chart.trail_layer(area, [(5.0, 30.0), (95.0, 30.0)]), (0, 0))
        middle = surface.get_at((50, 30))[:3]
        self.assertTrue(all(abs(a - b) <= 5 for a, b in zip(middle, history_chart.TRAIL_COLOR)), middle)
        self.assertEqual(surface.get_at((50, 40))[:3], grey)
        # A thin black edge either side.
        for y in (27, 32):
            self.assertLess(sum(surface.get_at((50, y))[:3]), sum(grey), y)
        # Even along its length, between its ends.
        row = [surface.get_at((x, 30))[:3] for x in range(10, 90)]
        self.assertTrue(all(abs(sum(pixel) - sum(middle)) <= 6 for pixel in row), row)

    def test_the_joining_line_stops_short_of_the_ring(self):
        plain, ringed = history_chart.dot_clearance(), history_chart.dot_clearance(True)
        # Under the other dots; clear of the ring at its hovered size.
        grown = history_chart.HOVER_RADIUS - history_chart.DOT_RADIUS
        self.assertEqual(plain, 0.0)
        self.assertGreater(ringed, history_chart.PLAYABLE_RADIUS + grown)
        pieces = history_chart.trail_pieces([(0.0, 0.0), (100.0, 0.0), (200.0, 0.0)], [plain, ringed, plain])
        self.assertEqual(pieces, [((plain, 0.0), (100.0 - ringed, 0.0)), ((100.0 + ringed, 0.0), (200.0 - plain, 0.0))])
        # No piece between dots too close for one.
        self.assertEqual(history_chart.trail_pieces([(0.0, 0.0), (ringed, 0.0)], [plain, ringed]), [])

    def test_the_smoothed_line_is_kept_until_the_dots_move(self):
        self.chart.set_data([(10, 0.1, 0.2), (20, 0.4, 0.2)])
        with mock.patch.object(history_chart, "trail_layer", wraps=history_chart.trail_layer) as made:
            self.chart.draw(self.surface, mouse=(0, 0))
            self.chart.draw(self.surface, mouse=self.chart.plot.center)
            self.assertEqual(made.call_count, 1)
            self.chart.set_data([(10, 0.1, 0.2), (20, 0.5, 0.2)])
            self.chart.draw(self.surface, mouse=(0, 0))
            self.assertEqual(made.call_count, 2)

    def test_checks_at_uneven_spacing_sit_at_their_iterations(self):
        # Every 10 to 300, then every 15.
        points = [(i, 0.1, 0.05) for i in range(10, 301, 10)] + [(i, 0.2, 0.05) for i in range(315, 601, 15)]
        self.chart.set_data(points, playable=300)
        (_low, _high, x_at), _values = self.chart._scales()
        self.assertAlmostEqual(x_at(315) - x_at(300), 1.5 * (x_at(300) - x_at(290)))
        self.chart.draw(self.surface, mouse=(round(x_at(300)), 0))

    def test_hovering_a_dot_finds_it_and_says_whether_it_plays(self):
        self.chart.set_data([(10, 0.1, 0.2), (20, 0.4, 0.2)], playable=20)
        (_xl, _xh, x_at), (_yl, _yh, y_at) = self.chart._scales()
        dot = (round(x_at(20)), round(y_at(0.4)))
        self.assertEqual(self.chart.point_at(dot), (20, 0.4, 0.2))
        self.assertIsNone(self.chart.point_at((dot[0] + 3 * history_chart.HIT_RADIUS, dot[1])))
        self.assertIn("Pilot Selected", self.chart.point_text((20, 0.4, 0.2)))
        self.assertEqual(self.chart.point_text((10, 0.1)), "Iteration 10: +0.10")
        self.chart.draw(self.surface, mouse=dot)

    def test_escape_close_or_a_click_outside_closes_it(self):
        self.chart.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=self.chart.plot.center))
        self.assertFalse(self.chart.closed)
        self.chart.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(1, 1)))
        self.assertTrue(self.chart.closed)
        for event in (
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE),
            pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=self.chart.close_button.rect.center),
        ):
            self.chart.closed = False
            self.chart.handle_event(event)
            self.assertTrue(self.chart.closed)

    def test_each_dot_and_bar_takes_the_colour_of_its_own_result(self):
        seen = []

        def color(point):
            seen.append(point)
            return (0, 255, 0) if point[1] > 0.2 else (255, 255, 255)

        font = pygame.font.SysFont(None, 24)
        chart = HistoryChart(self.surface.get_rect(), "Yehat", font, font, value_label="Net harm", color=color)
        chart.set_data([(10, 0.1, 0.2), (20, 0.4, 0.1)])
        chart.draw(self.surface, mouse=(0, 0))
        self.assertIn((10, 0.1, 0.2), seen)
        (_xl, _xh, x_at), (_yl, _yh, y_at) = chart._scales()
        self.assertEqual(self.surface.get_at((round(x_at(20)), round(y_at(0.4))))[:3], (0, 255, 0))
        self.assertEqual(self.surface.get_at((round(x_at(10)), round(y_at(0.1))))[:3], (255, 255, 255))
        # The bar is solid, edged in black, and stops short of its dot.
        x, dot = round(x_at(20)), y_at(0.4)
        gap = history_chart.DOT_RADIUS + history_chart.DOT_BORDER + history_chart.BAR_GAP
        self.assertEqual(self.surface.get_at((x, round(y_at(0.31))))[:3], (0, 255, 0))
        self.assertEqual(self.surface.get_at((x, round(dot + gap - 1)))[:3], (0, 0, 0))
        edge = round(x - history_chart.BAR_WIDTH / 2) - history_chart.BAR_BORDER
        self.assertEqual(self.surface.get_at((edge, round(y_at(0.31))))[:3], (0, 0, 0))

    def test_dots_are_smoothed_round_with_a_black_edge(self):
        sprite = history_chart.circle_sprite(7, (0, 255, 0), border=history_chart.DOT_BORDER)
        middle = sprite.get_width() // 2
        self.assertEqual(sprite.get_at((middle, middle)), (0, 255, 0, 255))
        # Black edge, then a soft fade to clear, never a dark coloured speck.
        self.assertEqual(sprite.get_at((middle + 8, middle))[:3], (0, 0, 0))
        alphas = [sprite.get_at((middle + offset, middle - offset)).a for offset in range(4, 9)]
        self.assertTrue(any(0 < alpha < 255 for alpha in alphas), alphas)
        self.assertEqual(sprite.get_at((0, 0)).a, 0)

    def test_the_summary_gives_the_latest_result_and_the_pilot_flown(self):
        self.chart.set_data([(10, 0.1, 0.2), (20, 0.4, 0.25)], playable=10)
        self.assertEqual(self.chart.summary(), "Latest +0.40 ±0.25 at iteration 20   ·   Pilot Selected: iteration 10")
        self.chart.set_data([(30, -0.05)])
        self.assertEqual(self.chart.summary(), "Latest -0.05 at iteration 30")

    def test_an_empty_history_draws(self):
        self.chart.set_data([])
        self.chart.draw(self.surface, mouse=(0, 0))


if __name__ == "__main__":
    unittest.main()
