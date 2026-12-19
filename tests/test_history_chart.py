"""The popup chart of a pilot's results over its training."""

import math
import os
import unittest
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame

from src.UI import history_chart
from src.UI.history_chart import HistoryChart, nice_ticks, value_range

GREEN = (0, 255, 0)
WHITE = (255, 255, 255)


def near(pixel, color, tolerance=6):
    return all(abs(a - b) <= tolerance for a, b in zip(pixel[:3], color[:3]))


class HistoryChartTests(unittest.TestCase):
    def setUp(self):
        pygame.init()
        self.surface = pygame.Surface((1600, 900))
        self.font = pygame.font.SysFont(None, 24)
        self.chart = self._chart()

    def _chart(self, color=None):
        extra = {} if color is None else {"color": color}
        return HistoryChart(self.surface.get_rect(), "Yehat vs Baseline", self.font, self.font, value_label="Net harm", **extra)

    def _crowded(self, count=600, *, flat=False, iteration=None):
        points = [(10 * (i + 1), 0.5 if flat else 0.5 + 0.3 * (i % 7 - 3) / 3, 0.2) for i in range(count)]
        self.chart.set_data(points, playable=points[count // 2][0], iteration=iteration)
        return points

    def _zoom(self, chart, zoom):
        """Move the zoom slider to ``zoom`` as a click on its line would."""

        slider = chart.zoom_slider
        x = slider.value_to_position(zoom)
        chart.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(x, slider.line_rect.centery)))
        self.assertEqual(chart.zoom, zoom)

    # ----- axes -----------------------------------------------------------

    def test_ticks_are_round_and_cover_the_range(self):
        self.assertEqual(nice_ticks(0, 100, 5), [0, 20, 40, 60, 80, 100])
        self.assertEqual(nice_ticks(-0.3, 0.6, 6), [-0.2, 0.0, 0.2, 0.4, 0.6])
        self.assertTrue(all(float(tick).is_integer() for tick in nice_ticks(-3, 7.5, 6, whole=True)))

    def test_the_value_axis_runs_between_major_lines_taking_in_zero_and_the_margins(self):
        self.assertEqual(value_range([(10, 0.5, 0.2), (20, 0.8, 0.3)]), (0.0, 1.2, 0.2))
        self.assertEqual(value_range([(10, -0.4)]), (-0.4, 0.0, 0.1))
        # From -0.12 to 1.84 in steps of 0.5.
        self.assertEqual(value_range([(10, -0.02, 0.1), (20, 1.64, 0.2)]), (-0.5, 2.0, 0.5))

    def test_the_value_axis_reaches_another_major_line_rather_than_cut_a_dot(self):
        # A dot just under a major line would cross it: the axis goes on a step.
        points = [(10, 0.1), (20, 0.99)]
        self.assertEqual(value_range(points), (0.0, 1.0, 0.2))
        low, high, step = history_chart.fitted_value_range(points, 400, lambda _point: 10)
        self.assertEqual((low, high, step), (0.0, 1.2, 0.2))
        # Below zero likewise; with room enough, it stays.
        self.assertEqual(history_chart.fitted_value_range([(10, -0.99)], 400, lambda _point: 10)[0], -1.2)
        self.assertEqual(history_chart.fitted_value_range([(10, 0.9)], 400, lambda _point: 10), (0.0, 1.0, 0.2))
        # An error bar's black edge counts too.
        self.assertEqual(history_chart.fitted_value_range([(10, 0.5, 0.5)], 400, lambda _point: 0)[1], 1.2)

    def test_no_dot_crosses_the_border(self):
        for points in ([(10, 0.99, 0.0), (20, -0.495)], [(10 * i, (i % 5) / 5 - 0.4) for i in range(1, 80)]):
            self.chart.set_data(points, playable=points[0][0])
            (_xl, _xh, x_at), (_yl, _yh, y_at) = self.chart._scales()
            plot = self.chart.plot
            for point in points:
                reach = history_chart.dot_reach(point[0] == self.chart.playable)
                x, y = x_at(point[0]), y_at(point[1])
                self.assertGreaterEqual(y - reach, plot.top - 1e-6, point)
                self.assertLessEqual(y + reach, plot.bottom + 1e-6, point)
                self.assertGreaterEqual(x - reach, plot.left - 1e-6, point)
                self.assertLessEqual(x + reach, plot.right + 1e-6, point)

    def test_fainter_lines_divide_the_major_step(self):
        for step, minor in ((0.5, 0.1), (0.2, 0.05), (0.1, 0.02), (0.25, 0.05), (1.0, 0.2), (2.0, 0.5)):
            self.assertAlmostEqual(history_chart.minor_step(step), minor)

    def test_the_iterations_run_from_zero_to_the_current_one(self):
        self.chart.set_data([(100, 0.1), (200, 0.2)], iteration=250)
        (low, high, x_at), _values = self.chart._scales()
        plot = self.chart.plot
        self.assertAlmostEqual(x_at(0), plot.x + history_chart.X_PAD)
        self.assertAlmostEqual(x_at(250), plot.right - history_chart.X_PAD)
        self.assertLess(low, 0)
        self.assertGreater(high, 250)
        # A result later than the iteration given ends the axis instead.
        self.chart.set_data([(100, 0.1), (300, 0.2)], iteration=250)
        (_low, _high, x_at), _values = self.chart._scales()
        self.assertAlmostEqual(x_at(300), plot.right - history_chart.X_PAD)

    def test_checks_at_uneven_spacing_sit_at_their_iterations(self):
        # Every 10 to 300, then every 15.
        points = [(i, 0.1, 0.05) for i in range(10, 301, 10)] + [(i, 0.2, 0.05) for i in range(315, 601, 15)]
        self.chart.set_data(points, playable=300)
        (_low, _high, x_at), _values = self.chart._scales()
        self.assertAlmostEqual(x_at(315) - x_at(300), 1.5 * (x_at(300) - x_at(290)))
        self.chart.draw(self.surface, mouse=(round(x_at(300)), 0))

    def test_the_zero_line_is_red(self):
        self.chart.set_data([(10, -0.4), (20, 0.4)])
        (_xl, _xh, _x_at), (_yl, _yh, y_at) = self.chart._scales()
        self.chart.draw(self.surface, mouse=(0, 0))
        self.assertEqual(self.surface.get_at((self.chart.plot.x + 5, round(y_at(0.0))))[:3], (255, 0, 0))

    def test_coded_reference_is_dashed_and_behind_the_trajectory(self):
        chart = self.chart
        chart.set_data([(20, 1.25), (40, 1.25)], reference=1.25, playable=20)
        chart.draw(self.surface, mouse=(0, 0))
        (_, _, x_at), (_, _, y_at) = chart._scales()
        y = round(y_at(chart.reference))
        dash = history_chart.REFERENCE_DASH
        step = dash + history_chart.REFERENCE_GAP

        def pixel(offset):
            return self.surface.get_at((chart.plot.x + offset, y))[:3]

        self.assertEqual(pixel(4), history_chart.REFERENCE_COLOR)
        self.assertNotEqual(pixel(dash + 1), history_chart.REFERENCE_COLOR)
        self.assertEqual(pixel(step + 4), history_chart.REFERENCE_COLOR)
        # Sample a dash directly beneath a segment connecting two equal scores.
        start = round((x_at(30) - chart.plot.x) / step) * step
        self.assertTrue(near(pixel(start + 4), history_chart.LINE_COLOR))

    def test_coded_legend_shows_the_mean_and_pattern_even_without_a_selected_pilot(self):
        chart = self.chart
        for playable, reference in ((None, 1.25), (10, 1.37), (10, None)):
            chart.set_data([(10, 1.1)], playable=playable, reference=reference)
            with mock.patch.object(chart, "_text", wraps=chart._text) as text:
                chart.draw(self.surface, mouse=(0, 0))
            labels = {call.args[2]: call.kwargs["midleft"] for call in text.call_args_list if "midleft" in call.kwargs}
            self.assertEqual(history_chart.PLAYABLE_LABEL in labels, playable is not None)
            if reference is None:
                self.assertFalse(any(label.startswith("Coded Pilot") for label in labels))
                continue
            label = f"Coded Pilot ({reference:.2f})"
            x, y = labels[label]
            self.assertLess(x + chart.small.size(label)[0], chart.zoom_slider.rect.left)
            end = x - 8
            self.assertEqual(self.surface.get_at((end - 2, y))[:3], history_chart.REFERENCE_COLOR)
            gap = end - history_chart.REFERENCE_DASH - 1
            self.assertNotEqual(self.surface.get_at((gap, y))[:3], history_chart.REFERENCE_COLOR)
            self.assertEqual(self.surface.get_at((gap - history_chart.REFERENCE_GAP, y))[:3],
                             history_chart.REFERENCE_COLOR)

    # ----- marks ----------------------------------------------------------

    def test_sizes_follow_the_dots_with_their_least(self):
        full = history_chart.DOT_RADIUS + history_chart.DOT_BORDER
        self.assertEqual(history_chart.dot_size(math.inf), (history_chart.DOT_RADIUS, history_chart.DOT_BORDER))
        self.assertEqual(history_chart.dot_size(2 * full), (history_chart.DOT_RADIUS, history_chart.DOT_BORDER))
        self.assertEqual((history_chart.DOT_RADIUS, history_chart.DOT_BORDER), (5, 1))
        # Touching no longer, down to the least: radius 3, black edge 1.
        self.assertEqual(history_chart.dot_size(10), (4, 1))
        self.assertEqual(history_chart.dot_size(0.5), (3, 1))
        # The line scales with the dot; the bars are narrower than half its
        # width, an odd number of pixels, at least one.
        self.assertEqual(history_chart.line_width(5), 3)
        self.assertEqual(history_chart.line_width(1), 1)
        self.assertEqual([history_chart.bar_width(radius) for radius in (3, 4, 5, 7, 10)], [1, 1, 3, 3, 5])
        # The selected pilot's disc: half as wide again, always showing yellow.
        self.assertEqual(history_chart.selected_size(10, 2), (15, 2))
        self.assertEqual(history_chart.selected_size(5, 1), (8, 1))
        self.assertEqual(history_chart.selected_size(3, 1), (6, 1))
        self.assertEqual(history_chart.dot_spacing([0, 1, 21, 41, 61]), 20)
        self.assertEqual(history_chart.dot_spacing([5]), math.inf)

    def test_the_line_and_bars_are_smoothed_and_edged_in_black(self):
        grey = (128, 128, 128)
        surface = pygame.Surface((100, 60))
        surface.fill(grey)
        layer = history_chart.marks_layer((100, 60), [((5.0, 30.0), (95.0, 30.0))], [(50.0, 5.0, 25.0, GREEN)], 4, 6)
        surface.blit(layer, (0, 0))
        self.assertTrue(near(surface.get_at((20, 30)), history_chart.LINE_COLOR), surface.get_at((20, 30)))
        for y in (27, 32):
            self.assertLess(sum(surface.get_at((20, y))[:3]), sum(grey), y)
        self.assertEqual(surface.get_at((20, 40))[:3], grey)
        # The bar, over the line, in its own colour with a black edge.
        self.assertTrue(near(surface.get_at((50, 15)), GREEN), surface.get_at((50, 15)))
        self.assertTrue(near(surface.get_at((46, 15)), (0, 0, 0), 3), surface.get_at((46, 15)))
        # Smoothed: the line's edge fades between black and the grey beneath.
        column = [surface.get_at((20, y))[:3] for y in range(24, 36)]
        self.assertTrue(any(0 < sum(pixel) < sum(grey) * 0.9 and pixel != (0, 0, 0) for pixel in column), column)

    def test_dots_are_smoothed_round_with_a_black_edge(self):
        sprite = history_chart.circle_sprite(7, GREEN, border=2)
        middle = sprite.get_width() // 2
        self.assertEqual(sprite.get_at((middle, middle)), (*GREEN, 255))
        # Black edge, then a soft fade to clear, never a dark coloured speck.
        self.assertEqual(sprite.get_at((middle + 8, middle))[:3], (0, 0, 0))
        alphas = [sprite.get_at((middle + offset, middle - offset)).a for offset in range(4, 9)]
        self.assertTrue(any(0 < alpha < 255 for alpha in alphas), alphas)
        self.assertEqual(sprite.get_at((0, 0)).a, 0)

    def test_each_dot_and_bar_takes_the_colour_of_its_own_result_bar_over_line_dot_over_bar(self):
        seen = []

        def color(point):
            seen.append(point)
            return GREEN if point[1] > 0.2 else WHITE

        chart = self._chart(color)
        chart.set_data([(10, 0.1, 0.2), (20, 0.4, 0.1), (30, 0.1, 0.2)])
        chart.draw(self.surface, mouse=(0, 0))
        self.assertIn((10, 0.1, 0.2), seen)
        (_xl, _xh, x_at), (_yl, _yh, y_at) = chart._scales()
        self.assertEqual(self.surface.get_at((round(x_at(20)), round(y_at(0.4))))[:3], GREEN)
        self.assertEqual(self.surface.get_at((round(x_at(10)), round(y_at(0.1))))[:3], WHITE)
        # The bar runs square through its dot's middle pixel, edged in black,
        # over the line.
        x, y = round(x_at(20)), round(y_at(0.48))
        half = history_chart.bar_width(history_chart.DOT_RADIUS) // 2
        for offset in range(-half, half + 1):
            self.assertTrue(near(self.surface.get_at((x + offset, y)), GREEN), offset)
        for offset in (-half - 1, half + 1):
            self.assertTrue(near(self.surface.get_at((x + offset, y)), (0, 0, 0)), offset)
        # The line between the dots, clear of the bars.
        middle = ((x_at(10) + x_at(20)) / 2, (y_at(0.1) + y_at(0.4)) / 2)
        self.assertTrue(near(self.surface.get_at(tuple(map(round, middle))), history_chart.LINE_COLOR, 12))

    def test_crowded_dots_lose_the_line(self):
        with mock.patch.object(history_chart, "marks_layer", wraps=history_chart.marks_layer) as made:
            self.chart.set_data([(10, 0.1, 0.2), (20, 0.4, 0.1), (30, 0.1, 0.2)])
            self.chart.draw(self.surface, mouse=(0, 0))
            self.assertEqual(len(made.call_args.args[1]), 2)
            self._crowded(120)
            self.chart.draw(self.surface, mouse=(0, 0))
            self.assertEqual(made.call_args.args[1], [])
        # Apart by two dot widths, the line comes back.
        width = 2 * (history_chart.DOT_RADIUS + history_chart.DOT_BORDER)
        self.assertFalse(history_chart.lined(2 * width - 1, history_chart.DOT_RADIUS, history_chart.DOT_BORDER))
        self.assertTrue(history_chart.lined(2 * width, history_chart.DOT_RADIUS, history_chart.DOT_BORDER))

    def test_the_selected_pilots_disc_is_under_its_dot_and_over_crowded_dots(self):
        # Level, so the later dots lie across the disc's right side.
        points = self._crowded(flat=True)
        (_xl, _xh, x_at), (_yl, _yh, y_at) = self.chart._scales()
        self.chart.draw(self.surface, mouse=(0, 0))
        radius, border = history_chart.dot_size(history_chart.dot_spacing([x_at(point[0]) for point in points]))
        disc, _edge = history_chart.selected_size(radius, border)
        selected = points[300]
        centre = (round(x_at(selected[0])), round(y_at(selected[1])))
        yellow = [self.surface.get_at((centre[0] + disc - 1, centre[1]))[:3], self.surface.get_at((centre[0], centre[1] - disc + 1))[:3]]
        self.assertTrue(all(r > 200 and g > 200 and b < 90 for r, g, b in yellow), yellow)
        # Its own dot over it.
        self.assertEqual(self.surface.get_at(centre)[:3], WHITE)

    def test_the_marks_are_drawn_once_until_they_or_the_view_move(self):
        self._crowded()
        with mock.patch.object(history_chart, "marks_layer", wraps=history_chart.marks_layer) as made:
            self.chart.draw(self.surface, mouse=(0, 0))
            self.chart.draw(self.surface, mouse=self.chart.plot.center)
            self.assertEqual(made.call_count, 1)
            self._zoom(self.chart, 4)
            self.chart.draw(self.surface, mouse=(0, 0))
            self.assertEqual(made.call_count, 2)
            self.chart.set_start(self.chart.start / 2)
            self.chart.draw(self.surface, mouse=(0, 0))
            self.assertEqual(made.call_count, 3)

    # ----- zoom and scroll ------------------------------------------------

    def test_the_zoom_goes_as_far_as_spreads_the_dots(self):
        self.assertEqual(history_chart.zoom_levels(math.inf), (1,))
        self.assertEqual(history_chart.zoom_levels(history_chart.ZOOM_SPACING), (1,))
        self.assertEqual(history_chart.zoom_levels(history_chart.ZOOM_SPACING / 5), (1, 2, 3, 4, 6))
        # Few results: the slider is greyed out; many, it zooms.
        self.chart.set_data([(10, 0.1), (20, 0.2)])
        self.assertFalse(self.chart.zoom_slider.enabled)
        self._crowded()
        self.assertTrue(self.chart.zoom_slider.enabled)
        self.assertGreater(self.chart.zoom_slider.values[-1], 8)

    def test_zooming_stretches_the_iterations_and_the_scroll_bar_moves_along_them(self):
        points = self._crowded(iteration=6005)
        self.chart.draw(self.surface, mouse=(0, 0))
        # The whole chart at first, its scroll bar idle.
        (low, high, _x_at), _values = self.chart._scales()
        self.assertLess(low, 0)
        self.assertGreater(high, 6005)
        self.chart.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=self.chart.scroll_rect.center))
        self.assertEqual(self.chart.start, 0)
        self._zoom(self.chart, 4)
        (low, high, x_at), _values = self.chart._scales()
        # A quarter of the iterations, the newest: the view follows them.
        self.assertAlmostEqual(high - low, self.chart.plot.width * 6005 / (self.chart._inner() * 4))
        self.assertAlmostEqual(x_at(6005), self.chart.plot.right - history_chart.X_PAD)
        self.assertTrue(self.chart.follow)
        thumb = self.chart._thumb()
        self.assertAlmostEqual(thumb.width, self.chart.scroll_rect.width / 4, delta=1)
        self.assertEqual(thumb.right, self.chart.scroll_rect.right)
        # Dragging the thumb to the start shows iteration 0.
        self.chart.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=thumb.center))
        self.chart.handle_event(pygame.event.Event(pygame.MOUSEMOTION, pos=(thumb.centerx - 5000, thumb.centery), rel=(0, 0), buttons=(1, 0, 0)))
        self.chart.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(0, 0)))
        self.assertEqual(self.chart.start, 0)
        self.assertFalse(self.chart.follow)
        (_low, _high, x_at), _values = self.chart._scales()
        self.assertAlmostEqual(x_at(0), self.chart.plot.x + history_chart.X_PAD)
        # Training on: the view stays where it was left.
        self.chart.set_data(points + [(6010, 0.5, 0.2)], playable=points[300][0], iteration=6012)
        self.assertEqual(self.chart.start, 0)
        # A click beside the thumb moves a page; the wheel a little.
        span = self.chart._span()
        self.chart.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(self.chart.scroll_rect.right - 2, self.chart.scroll_rect.centery)))
        self.assertAlmostEqual(self.chart.start, span)
        with mock.patch.object(pygame.mouse, "get_pos", return_value=self.chart.plot.center):
            self.chart.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=-1))
        self.assertAlmostEqual(self.chart.start, span * (1 + history_chart.WHEEL_SHARE))
        # Scrolled to the end, it follows the newest results again.
        self.chart.set_start(1e9)
        self.assertTrue(self.chart.follow)
        self.chart.set_data(points + [(6010, 0.5, 0.2), (6100, 0.5, 0.2)], playable=points[300][0], iteration=6100)
        (_low, _high, x_at), _values = self.chart._scales()
        self.assertAlmostEqual(x_at(6100), self.chart.plot.right - history_chart.X_PAD)
        # Back to 1x, the whole chart.
        self._zoom(self.chart, 1)
        self.assertEqual(self.chart.start, 0)
        self.chart.draw(self.surface, mouse=(0, 0))

    def test_zooming_keeps_the_middle_of_the_view_unless_it_follows(self):
        self._crowded(iteration=6000)
        self._zoom(self.chart, 2)
        self.chart.set_start(1000)
        middle = self.chart.start + self.chart._span() / 2
        self._zoom(self.chart, 4)
        self.assertAlmostEqual(self.chart.start + self.chart._span() / 2, middle)

    def test_hovering_finds_dots_in_view_only(self):
        self.chart.set_data([(10, 0.1, 0.2), (20, 0.4, 0.2)], playable=20)
        (_xl, _xh, x_at), (_yl, _yh, y_at) = self.chart._scales()
        dot = (round(x_at(20)), round(y_at(0.4)))
        self.assertEqual(self.chart.point_at(dot), (20, 0.4, 0.2))
        self.assertIsNone(self.chart.point_at((dot[0] + 3 * history_chart.HIT_RADIUS, dot[1])))
        self.assertIn("Pilot Selected", self.chart.point_text((20, 0.4, 0.2)))
        self.assertEqual(self.chart.point_text((10, 0.1)), "Iteration 10: +0.10")
        self.chart.draw(self.surface, mouse=dot)
        # Scrolled out of view, a dot doesn't answer the mouse.
        points = self._crowded()
        self._zoom(self.chart, 8)
        (_xl, _xh, x_at), (_yl, _yh, y_at) = self.chart._scales()
        self.chart.set_start(self.chart.start - 3.5)
        (_xl, _xh, x_at), (_yl, _yh, y_at) = self.chart._scales()
        plot = self.chart.plot
        hidden = next(point for point in points if plot.x - history_chart.HIT_RADIUS < x_at(point[0]) < plot.x)
        found = self.chart.point_at((plot.x, round(y_at(hidden[1]))))
        self.assertIsNot(found, hidden)
        self.assertTrue(found is None or x_at(found[0]) >= plot.x, found)

    # ----- the rest -------------------------------------------------------

    def test_tab_and_arrows_adjust_zoom_and_right_click_closes(self):
        self.chart.set_data([(i, float(i)) for i in range(500)])
        self.chart.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB))
        self.assertIs(self.chart.focus.target, self.chart.zoom_slider)
        self.chart.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT))
        self.assertGreater(self.chart.zoom, 1)
        self.chart.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=self.chart.plot.center))
        self.assertTrue(self.chart.closed)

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
