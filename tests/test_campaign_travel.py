"""Source-only travel, chart input, clock and campaign checkpoint regressions."""

from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pygame

from src import const
from src.campaign import hyperspace as hs, state
from src.campaign.adventure import Adventure
from src.campaign.starmap import FIELD
from src.campaign.stars import STARS, BY_NAME, BY_POINT
from src.campaign.systems import Planet, planets
from src.persistence import atomic_write_json, read_json


class TravelTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(const, "USER_DATA_ROOT", Path(folder)))
        self.s = state.new_game({k: v[0] for k, v in state.OPTIONS.items()})

    def enter_space(self):
        self.s.flight.y, self.s.flight.vy = 0, -2
        self.assertEqual(hs.tick(self.s), hs.SPACE)
        self.assertEqual(hs.origin(self.s), (1752, 1450))

    def test_catalog_and_default_orbits(self):
        self.assertEqual((len(STARS), len(BY_POINT), len(BY_NAME)), (502, 502, 502))
        self.assertEqual(BY_POINT[1752, 1450].name, "Sol")
        self.assertEqual(BY_NAME["Sirius"].point, (1806, 1507))
        self.assertEqual(planets("Sirius"), {"I": Planet(2612, 47, 3)})
        for star in STARS:
            self.assertEqual(hs.Travel(*hs.logical(star.point)).point, star.point)
            if star.name != "Sol":
                bodies = list(planets(star.name).values())
                self.assertTrue(1 <= len(bodies) <= 9)
                self.assertEqual(bodies, sorted(bodies))

    def test_clock_rate_change_midnight_and_scheduled_event(self):
        self.s.advance(28 * state.DAY_TICKS - 3)
        self.enter_space()
        self.assertEqual(self.s.ticks, 714)
        restored = state.load_game(state.save_game(self.s))
        for s in (self.s, restored):
            hs.tick(s)
            self.assertEqual((s.day, s.ticks, s.portal_open), ("2155-03-17", 0, True))
            for _ in range(120):
                hs.tick(s)
            self.assertEqual((s.day, s.ticks, s.fuel), ("2155-03-18", 0, 1000))
            self.assertEqual(sum(e["event"] == "ARILOU_EXIT_EVENT" for e in s.events), 1)
        self.assertEqual(self.s, restored)

    def test_manual_departure_braking_and_reentry(self):
        self.enter_space()
        s = self.s
        for _ in range(34):
            hs.tick(s, thrust=True)
        self.assertIsNone(s.travel.departed)
        self.assertLess(s.fuel, 1000)
        self.assertEqual(-s.travel.vy, s.equipment.max_thrust - 4)
        for _ in range(30):
            hs.tick(s)
        self.assertEqual(s.travel.vy, 0)
        for _ in range(140):
            if s.travel.heading == 32:
                break
            hs.tick(s, turn=1)
        self.assertEqual(s.travel.heading, 32)
        for _ in range(100):
            if hs.tick(s, thrust=True) == "Sol":
                break
        self.assertEqual(s.location, "Sol")
        self.assertEqual(s.flight.selected, "Earth")
        before = s.ticks
        hs.tick(s)
        self.assertEqual(s.ticks, before + 1)

    def test_meter_and_fuel_exhaustion(self):
        self.assertEqual(hs.estimate((1752, 1450), (1806, 1507)), .8)
        self.assertEqual(hs.estimate((10, 0), (10, 0)), 0)
        meter = hs.Travel()
        self.assertEqual(meter.fuel_used(16, 0), 0)
        self.assertEqual(meter.fuel_used(-16, 0), 1)
        self.assertEqual(meter.fuel_used(0, 192), 8)
        self.assertEqual(meter.fuel_used(4096, 0), 248)
        self.assertEqual((meter.charged, meter.dx, meter.dy), (0, 0, 0))
        self.enter_space()
        self.s.fuel = 5
        self.s.travel.course = [8000, 9999]
        for _ in range(200):
            hs.tick(self.s)
        t = self.s.travel
        self.assertEqual((self.s.fuel, hypot(t.vx, t.vy)), (0, 0))
        pos = t.point
        for _ in range(20):
            hs.tick(self.s, thrust=True)
        self.assertEqual(t.point, pos)
        self.assertIsNone(t.course)

    def test_autopilot_ignores_other_stars_and_manual_input_cancels(self):
        self.enter_space()
        s = self.s
        s.travel.course = [1752, 1650]
        for _ in range(50):
            hs.tick(s)
        hs.tick(s, turn=-1)
        self.assertIsNone(s.travel.course)
        s.travel.x, s.travel.y = hs.logical(BY_NAME["Sirius"].point)
        s.travel.course = [1806, 1550]
        for _ in range(200):
            hs.tick(s)
        self.assertEqual(s.location, hs.SPACE)
        self.assertIsNone(s.travel.course)
        self.assertLess(hs.distance(hs.origin(s), (1806, 1550)), 10)

    def test_departure_turns_for_the_near_edge_and_survives_reload(self):
        s, f = self.s, self.s.flight
        # At the start the bow points north, 23 units from the south edge.
        s.travel.course = list(BY_NAME["Sirius"].point)
        hs.tick(s)
        self.assertNotEqual(f.heading, 0)
        self.assertEqual((f.vx, f.vy, s.ticks), (0, 0, 1))
        restored = state.load_game(state.save_game(s))
        for _ in range(120):
            hs.tick(restored)
            if hs.tick(s) == hs.SPACE:
                break
        self.assertEqual(s, restored)
        self.assertEqual(s.location, hs.SPACE)
        self.assertGreater(f.y, 700)
        self.assertEqual((s.fuel, s.travel.course), (1000, [1806, 1507]))

    def test_departure_time_accounts_for_momentum_and_installed_jets(self):
        # East is closer, but a ship coasting north with no jets can
        # cross the north edge before turning far enough to go east.
        for jets in (0, 8):
            s = state.new_game({k: v[0] for k, v in state.OPTIONS.items()})
            f = s.flight
            f.x, f.y, f.vy = 980, 65, -7
            s.equipment.jets = list(range(jets))
            s.travel.course = [1806, 1507]
            for ticks in range(1, 44):
                if hs.tick(s) == hs.SPACE:
                    break
            self.assertEqual(s.location, hs.SPACE)
            if jets:
                self.assertGreater(f.x, 1000)
                self.assertLess(ticks, 30)
            else:
                self.assertLess(f.y, 0)
                self.assertEqual(ticks, 42)
                x, y = hs.logical(s.travel.course)
                self.assertEqual(s.travel.heading, hs.facing(x - s.travel.x, y - s.travel.y))

    def test_manual_steering_interrupts_departure_immediately(self):
        s = self.s
        s.travel.course = [1806, 1507]
        hs.tick(s, thrust=True)
        self.assertIsNone(s.travel.course)
        self.assertEqual((s.flight.heading, s.flight.vy), (0, -1))

    def test_long_course_checkpoint_keeps_motion_fuel_and_calendar(self):
        s = self.s
        s.flight.arrive("Earth")
        s.visited.append("Moon")
        s.scans["Moon"] = 7
        s.travel.course = list(BY_NAME["Deneb"].point)
        s.fuel = 6000
        for _ in range(2200):
            hs.tick(s)
            if s.location == hs.SPACE and s.fuel < 5700:
                break
        self.assertEqual(s.location, hs.SPACE)
        self.assertLess(s.fuel, 5700)
        restored = state.load_game(state.save_game(s))
        self.assertEqual(s, restored)
        for _ in range(3000):
            hs.tick(restored)
            if hs.tick(s) == "Deneb":
                break
        self.assertEqual(restored, s)
        self.assertEqual(s.location, "Deneb")
        self.assertIsNone(s.travel.course)
        s = state.load_game(state.save_game(s))
        s.travel.course = list(BY_NAME["Sol"].point)
        for _ in range(4000):
            if hs.tick(s) == "Sol":
                break
        self.assertEqual((s.location, s.scans, s.travel.visited), ("Sol", {"Moon": 7}, ["Sol", "Deneb"]))

    def test_legacy_sol_and_invalid_travel_records(self):
        self.s.flight.arrive("Mars")
        path = state.save_game(self.s)
        data = read_json(path)
        data["version"] = 4
        del data["campaign"]["travel"]
        atomic_write_json(path, data)
        self.assertEqual(state.load_game(path), self.s)
        data = read_json(state.save_game(self.s))
        for field, bad in (("x", -1), ("heading", 64), ("course", [0, 10000]),
                           ("visited", ["unknown"]), ("charged", 256), ("extra", 16)):
            updated = data["campaign"].copy()
            updated["travel"] = {**updated["travel"], field: bad}
            atomic_write_json(path, {**data, "campaign": updated})
            with self.subTest(field=field), self.assertRaises(state.SaveError):
                state.load_game(path)


class ChartTests(unittest.TestCase):
    def setUp(self):
        self.s = state.new_game({k: v[0] for k, v in state.OPTIONS.items()})
        with patch("src.campaign.adventure.SolView"), patch("src.UI.menu_keys.load_bindings", return_value={}):
            self.game = Adventure(Mock(), None, None, None, self.s)
        self.game.view.local = lambda pos: pos
        self.game.view.buttons = {}
        self.press(pygame.K_SPACE)
        self.press(pygame.K_KP_ENTER)
        self.chart = self.game.chart

    def press(self, key, unicode=""):
        for kind in (pygame.KEYDOWN, pygame.KEYUP):
            self.game.handle(pygame.event.Event(kind, key=key, unicode=unicode))

    def test_search_and_zoom_selection_from_orbit(self):
        self.s.flight.arrive("Mercury")
        self.press(pygame.K_F6)
        for letter in "sirius":
            self.press(ord(letter), letter)
        self.press(pygame.K_RETURN)
        self.assertEqual(self.chart.target, BY_NAME["Sirius"].point)
        self.assertEqual(self.chart.course, BY_NAME["Sirius"].point)
        for key in (pygame.K_PAGEUP, pygame.K_KP_PLUS, pygame.K_PAGEUP, pygame.K_PAGEUP, pygame.K_PAGEUP):
            self.press(key)
        self.assertEqual(self.chart.zoom, 16)
        self.press(pygame.K_KP_MINUS)
        self.press(pygame.K_PAGEDOWN)
        self.assertEqual(self.chart.zoom, 4)
        self.game.tick()
        self.assertEqual((self.s.ticks, self.s.travel.course, self.s.flight.orbit), (0, None, "Mercury"))
        self.assertEqual(self.chart.action, "fly")
        self.press(pygame.K_RETURN)
        self.assertIsNone(self.game.menu)
        self.assertIsNone(self.s.flight.orbit)
        self.assertEqual(self.s.travel.course, [1806, 1507])
        self.game.tick()
        self.assertEqual(self.s.fuel, 1000)

    def test_search_done_plots_but_cancel_and_no_match_preserve_course(self):
        self.chart.course = BY_NAME["Sol"].point
        self.game.view.buttons = {"search": pygame.Rect(0, 0, 10, 10)}
        done = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(5, 5), button=1)
        for query, cancel in (("sirius", True), ("no such star", False), ("sirius", False)):
            self.press(pygame.K_F6)
            for ch in query:
                self.press(ord(ch), ch)
            if cancel:
                self.press(pygame.K_ESCAPE)
            else:
                self.game.handle(done)
            expected = "Sirius" if query == "sirius" and not cancel else "Sol"
            self.assertEqual(self.chart.course, BY_NAME[expected].point)
            self.assertIsNone(self.s.travel.course)

    def test_button_shortcuts_work_from_the_map_cursor(self):
        self.press(pygame.K_EQUALS)
        self.assertEqual(self.chart.zoom, 2)
        self.press(pygame.K_MINUS)
        self.assertEqual(self.chart.zoom, 1)
        self.press(pygame.K_l)
        self.assertEqual(self.game.page, "Star Map")
        self.assertNotIn("local", self.chart.actions)
        self.s.travel.course = list(BY_NAME["Sirius"].point)
        self.game.open_chart()
        self.press(pygame.K_F7)
        self.assertIsNone(self.game.chart.course)
        self.assertIsNone(self.s.travel.course)
        self.assertEqual(self.game.chart.target, self.game.chart.ship)
        self.press(pygame.K_ESCAPE)
        self.assertEqual(self.game.menu, "Star Map")
        self.assertIsNone(self.s.travel.course)
        self.press(pygame.K_RETURN)
        self.press(pygame.K_F7)
        self.press(pygame.K_F8)
        self.assertIsNone(self.s.travel.course)
        self.assertIsNone(self.game.menu)
        self.assertIsNone(self.game.page)

    def test_chart_shortcuts_respect_assigned_movement_keys(self):
        from src.UI import menu_keys
        self.game.keys[pygame.K_F8] = (1, menu_keys.RIGHT)
        cursor = self.chart.cursor
        self.press(pygame.K_F8)
        self.assertNotEqual(self.chart.cursor, cursor)
        self.assertEqual(self.game.page, "Star Map")

    def test_navigate_resumes_immediately_and_clear_keeps_the_map_paused(self):
        self.chart.focus(BY_NAME["Sirius"].point)
        self.press(pygame.K_RETURN)
        self.press(pygame.K_F8)
        self.assertIsNone(self.game.menu)
        self.assertEqual(self.s.travel.course, [1806, 1507])
        self.game.tick()
        self.assertEqual(self.s.ticks, 1)
        self.game.open_chart()
        self.press(pygame.K_F7)
        self.game.tick()
        self.assertIsNone(self.s.travel.course)
        self.assertEqual((self.game.page, self.game.chart.action, self.s.ticks), ("Star Map", "fly", 1))

    def test_clear_requires_focus_before_removing_course_and_preview(self):
        self.s.location = hs.SPACE
        self.s.travel = hs.Travel(*hs.logical(BY_NAME["Sol"].point), vx=5, course=[2120, 1600])
        self.game.open_chart()
        chart = self.game.chart
        chart.focus(BY_NAME["Sirius"].point)
        chart.plot()
        self.game.view.buttons = {"clear": pygame.Rect(0, 0, 10, 10)}
        click = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(5, 5), button=1)
        self.game.handle(click)
        self.assertEqual(chart.action, "clear")
        self.assertEqual(chart.course, BY_NAME["Sirius"].point)
        self.assertEqual(self.s.travel.course, [2120, 1600])
        self.game.handle(click)
        self.assertIsNone(chart.course)
        self.assertIsNone(self.s.travel.course)
        self.assertIs(self.game.chart, chart)
        self.game.tick()
        self.assertEqual((self.s.ticks, self.s.travel.vx), (0, 5))
        self.press(pygame.K_ESCAPE)
        self.assertIsNone(self.s.travel.course)

    def test_left_drag_pans_zoomed_chart_and_right_click_backs_out(self):
        self.chart.magnify(1)
        for kind, pos in ((pygame.MOUSEBUTTONDOWN, FIELD.center), (pygame.MOUSEMOTION, (560, 456)),
                          (pygame.MOUSEBUTTONUP, (560, 456))):
            self.game.handle(pygame.event.Event(kind, pos=pos, button=1))
        self.assertEqual(self.game.page, "Star Map")
        self.assertNotEqual(self.chart.center, self.chart.ship)
        self.assertIsNone(self.chart.drag)
        self.assertIsNone(self.chart.course)

        self.game.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=FIELD.center, button=3))
        self.assertIsNone(self.game.page)
        self.assertEqual(self.game.menu, "Star Map")

    def test_unrelated_button_cannot_end_a_left_drag_or_plot_a_course(self):
        def button(event_type, code):
            self.game.handle(pygame.event.Event(event_type, pos=FIELD.center, button=code))

        button(pygame.MOUSEBUTTONDOWN, 1)
        for code in (2, 4, 5):
            button(pygame.MOUSEBUTTONDOWN, code)
            button(pygame.MOUSEBUTTONUP, code)
            self.assertIsNotNone(self.chart.drag)
            self.assertIsNone(self.chart.course)
        self.game.handle(pygame.event.Event(pygame.MOUSEMOTION, pos=(560, 456)))
        button(pygame.MOUSEBUTTONUP, 1)
        self.assertIsNone(self.chart.drag)
        self.assertIsNone(self.chart.course)
        button(pygame.MOUSEBUTTONDOWN, 1)
        button(pygame.MOUSEBUTTONUP, 3)
        self.assertIsNotNone(self.chart.drag)
        button(pygame.MOUSEBUTTONUP, 1)
        self.assertIsNotNone(self.chart.course)

    def test_search_interrupts_pan_and_cancelling_restores_chart_clicks(self):
        down = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=FIELD.center, button=1)
        up = pygame.event.Event(pygame.MOUSEBUTTONUP, pos=FIELD.center, button=1)
        right = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=FIELD.center, button=3)
        for cancel in (right, pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)):
            self.game.handle(down)
            self.press(pygame.K_F6)
            self.game.handle(up)
            self.assertIsNone(self.chart.drag)
            self.game.handle(cancel)
            self.assertIsNone(self.chart.search)
            self.assertEqual(self.game.page, "Star Map")
            self.assertIsNone(self.chart.course)
        for kind in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
            self.game.handle(pygame.event.Event(kind, button=1, pos=FIELD.center))
        self.assertIsNotNone(self.chart.course)

    def test_drag_wheel_hover_click_and_clear(self):
        def mouse(kind, pos):
            self.game.handle(pygame.event.Event(kind, pos=pos, button=1))
        self.game.handle(pygame.event.Event(pygame.MOUSEWHEEL, y=1))
        self.assertEqual(self.chart.zoom, 2)
        mouse(pygame.MOUSEBUTTONDOWN, FIELD.center)
        mouse(pygame.MOUSEMOTION, (560, 456))
        mouse(pygame.MOUSEBUTTONUP, (560, 456))
        self.assertNotEqual(self.chart.center, self.chart.ship)
        self.assertIsNone(self.chart.course)
        pos = self.chart.project(BY_NAME["Sirius"].point)
        mouse(pygame.MOUSEMOTION, pos)
        self.assertEqual(self.chart.target, (1806, 1507))
        self.assertIsNone(self.chart.course)
        mouse(pygame.MOUSEBUTTONDOWN, pos)
        mouse(pygame.MOUSEBUTTONUP, pos)
        self.assertEqual(self.chart.course, (1806, 1507))
        mouse(pygame.MOUSEMOTION, (1000, 515))
        mouse(pygame.MOUSEMOTION, (1060, 515))
        self.assertEqual(self.chart.target, (1806, 1507))
        self.press(pygame.K_KP_ENTER)
        self.assertEqual(self.s.travel.course, [1806, 1507])
        self.game.open_chart()
        self.game.chart.focus(self.game.chart.ship)
        self.press(pygame.K_RETURN)
        self.press(pygame.K_ESCAPE)
        self.assertEqual(self.s.travel.course, [1806, 1507])
        self.game.open_chart()
        self.game.chart.focus(self.game.chart.ship)
        self.press(pygame.K_RETURN)
        self.press(pygame.K_RETURN)
        self.assertIsNone(self.s.travel.course)

    def test_keyboard_pan_and_cancel_without_plotting(self):
        self.press(pygame.K_PAGEUP)
        for _ in range(140):
            self.press(pygame.K_KP6)
        self.assertGreater(self.chart.center[0], self.chart.ship[0])
        self.press(pygame.K_ESCAPE)
        self.assertEqual(self.game.menu, "Star Map")
        self.press(pygame.K_ESCAPE)
        self.assertIsNone(self.game.menu)
        self.assertIsNone(self.s.travel.course)
        self.assertEqual(self.s.ticks, 0)

    def test_back_cancels_a_plotted_course_and_preserves_orbit(self):
        self.s.flight.arrive("Mercury")
        self.chart.focus(BY_NAME["Sirius"].point)
        self.press(pygame.K_RETURN)
        self.press(pygame.K_DOWN)
        self.assertEqual(self.chart.action, "back")
        self.press(pygame.K_RETURN)
        self.game.tick()
        self.assertEqual((self.game.menu, self.game.page, self.game.chart), ("Star Map", None, None))
        self.assertEqual((self.s.flight.orbit, self.s.travel.course, self.s.ticks), ("Mercury", None, 0))

    def test_radar_back_preserves_course_and_pauses_in_commands(self):
        self.press(pygame.K_ESCAPE)
        self.press(pygame.K_ESCAPE)
        self.s.flight.y, self.s.flight.vy = 0, -2
        self.game.tick()
        self.s.travel.course = [2120, 1600]
        self.game.view.buttons = {"radar Sirius": pygame.Rect(0, 0, 10, 10)}
        self.game.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(5, 5), button=1))
        self.assertEqual(self.game.chart.course, BY_NAME["Sirius"].point)
        self.press(pygame.K_RSHIFT)
        self.assertIsNone(self.game.page)
        self.assertEqual(self.game.menu, "Star Map")
        self.assertEqual(self.s.travel.course, [2120, 1600])

    def test_hyperspace_action_key_menu_and_paused_route(self):
        self.press(pygame.K_ESCAPE)
        self.press(pygame.K_ESCAPE)
        self.s.flight.y, self.s.flight.vy = 0, -2
        self.game.tick()
        self.assertEqual(self.s.location, hs.SPACE)
        self.s.travel.course = [1806, 1507]
        for _ in range(40):
            self.game.tick()
        self.press(pygame.K_RCTRL)
        self.assertEqual(self.game.menu, "Star Map")
        self.press(pygame.K_RETURN)
        before = self.s.ticks, self.s.travel.point, self.s.fuel
        self.press(pygame.K_KP4)
        for _ in range(30):
            self.game.tick()
        self.press(pygame.K_SPACE)
        self.assertEqual(self.game.menu, "Star Map")
        self.press(pygame.K_SPACE)
        self.assertIsNone(self.game.menu)
        self.assertEqual(self.s.travel.course, [1806, 1507])
        self.assertEqual((self.s.ticks, self.s.travel.point, self.s.fuel), before)

    def test_hyperspace_navigation_can_resume_or_stop_the_course(self):
        self.press(pygame.K_ESCAPE)
        self.press(pygame.K_ESCAPE)
        self.s.flight.y, self.s.flight.vy = 0, -2
        self.game.tick()
        self.s.travel.course = [1806, 1507]
        self.press(pygame.K_DOWN)
        self.assertEqual(self.game.flight_focus, "resume")
        before = self.s.ticks, self.s.travel.point
        self.press(pygame.K_LEFT)
        self.assertEqual(self.game.flight_focus, "menu")
        self.game.tick()
        self.assertEqual((self.s.ticks, self.s.travel.point), before)
        self.press(pygame.K_RSHIFT)
        self.assertEqual(self.s.travel.course, [1806, 1507])
        self.press(pygame.K_DOWN)
        self.press(pygame.K_RCTRL)
        self.assertIsNone(self.game.flight_focus)
        self.assertEqual(self.s.travel.course, [1806, 1507])
        self.game.tick()
        self.assertGreater(self.s.ticks, before[0])
        self.press(pygame.K_DOWN)
        self.press(pygame.K_DOWN)
        self.assertEqual(self.game.flight_focus, "brake")
        self.press(pygame.K_RCTRL)
        self.assertIsNone(self.s.travel.course)
        self.assertIsNone(self.game.flight_focus)
        self.assertIsNone(self.game.menu)
