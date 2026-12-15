"""Source-only opening Sol regressions. No installation or audio device required."""

import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import Mock, patch

import pygame

from src import const
from src.campaign import commander, lander, navigation, sol, state
from src.campaign.adventure import Adventure
from src.campaign.content import ContentError
from src.campaign.planet_art import Art
from src.campaign.sol_view import MAP, SolView
from src.persistence import atomic_write_json, read_json


def fresh():
    return state.new_game({k: v[0] for k, v in state.OPTIONS.items()})


def talk(game, *answers):
    mock = Mock()
    answers = iter(answers)

    def exchange(phrase, choices, sound):
        if choices:
            response = next(answers)
            if response is not None and response not in choices:
                raise AssertionError((phrase, response, choices))
            return response

    mock.exchange.side_effect = exchange
    commander.converse(game, mock, False)
    return [call.args[0] for call in mock.exchange.call_args_list]


class Isolated(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(const, "USER_DATA_ROOT", Path(tmp)))
        self.game = fresh()

    def reload(self):
        restored = state.load_game(state.save_game(self.game))
        self.assertEqual(restored, self.game)
        self.game = restored
        return restored


class ClockTests(Isolated):
    def test_daily_check_and_portal(self):
        s = self.game
        s.advance(28 * state.DAY_TICKS - 1)
        self.assertEqual((s.day, s.ticks, s.portal_open), ("2155-03-16", 719, False))
        s = self.reload()
        s.advance()
        self.assertTrue(s.portal_open)
        self.assertEqual([e["day"] for e in s.events[:2]], ["2155-03-18", "2155-03-20"])
        s.advance(3 * state.DAY_TICKS)
        self.assertFalse(s.portal_open)
        self.assertIn({"event": "ARILOU_ENTRANCE_EVENT", "day": "2155-04-17"}, s.events)
        s.advance((date(2155, 12, 20) - date(2155, 3, 20)).days * state.DAY_TICKS)
        self.assertIn({"event": "ARILOU_ENTRANCE_EVENT", "day": "2156-01-17"}, s.events)
        self.assertEqual(len(s.events), 4)

    def test_ramp_deadlines_survive_reload_and_do_not_repeat(self):
        s = self.game
        s.advance(182 * state.DAY_TICKS - 1)
        restored = self.reload()
        for game in (s, restored):
            game.advance()
            self.assertEqual(game.slylandro_multiplier, 2)
            self.assertEqual(sum(e["event"] == "SLYLANDRO_RAMP_UP" for e in game.events), 1)
        self.assertEqual(restored, s)
        restored = self.reload()
        restored.advance(3 * 182 * state.DAY_TICKS)
        self.assertEqual(restored.slylandro_multiplier, 4)
        self.assertNotIn("SLYLANDRO_RAMP_UP", [e["event"] for e in restored.events])
        restored.advance((date(2159, 2, 17) - date.fromisoformat(restored.day)).days * state.DAY_TICKS)
        self.assertTrue(restored.kohr_ah_frenzy)
        self.assertEqual(len(restored.events), 2)

    def test_version_one_retains_visit_and_settings(self):
        path = state.save_game(self.game)
        old = read_json(path)["campaign"]
        keys = ("settings", "day", "events", "location", "ticks", "slylandro_multiplier",
                "crew", "fuel", "landers", "resource_units", "escorts")
        old = {k: old[k] for k in keys}
        old["settings"]["Enemy pilot"] = "Coded"
        for visit in (False, True):
            if visit:
                old["starbase_visited"] = True
            atomic_write_json(path, {"version": 1, "campaign": old})
            game = state.load_game(path)
            self.assertEqual(game.starbase_visited, visit)
            self.assertEqual(game.settings["Enemy pilot"], "Coded")
            self.assertEqual(game.flight, navigation.Flight())

    def test_damaged_state_rejected(self):
        path = state.save_game(self.game)
        data = read_json(path)
        for key, value in [("scans", {"Earth": -1}), ("retrieved", {"Moon": 2**32}),
                           ("cargo", [0] * 7), ("sorties", -1), ("probe_delivered", 1),
                           ("ticks", 720), ("flight", {}), ("flight", {**data["campaign"]["flight"],
                                                                       "target": "Starbase"})]:
            with self.subTest(key=key), self.assertRaises(state.SaveError):
                atomic_write_json(path, {**data, "campaign": {**data["campaign"], key: value}})
                state.load_game(path)


class FlightTests(Isolated):
    def test_globe_projects_and_rotates_a_local_texture(self):
        art = Art(None)
        texture = pygame.Surface((144, 48))
        texture.fill("red")
        texture.fill("green", (72, 0, 72, 48))
        with patch.object(art, "image", return_value=texture) as image:
            globe = art.globe("Moon", 48)
            self.assertEqual(globe.get_at((0, 0)).a, 0)
            self.assertEqual(globe.get_at((24, 24)).a, 255)
            self.assertGreater(globe.get_at((24, 24)).g, 100)
            rotated = art.globe("Moon", 48, 120)
            self.assertGreater(rotated.get_at((24, 24)).r, 100)
            image.assert_called_once_with("graphics.lunamask")

    def test_thrust_turn_coast_and_course_restore(self):
        f = self.game.flight
        f.tick(0, True)
        self.assertEqual((f.vx, f.vy), (0, -1))
        for _ in range(20):
            f.tick(0, True)
        self.assertEqual(f.vy, -7)
        f.tick(-1)
        f.tick(-1)
        self.assertEqual((f.heading, f.vy), (15, -7))
        f.target = "Earth"
        other = self.reload().flight
        for _ in range(200):
            self.assertEqual(f.tick(), other.tick())
            self.assertEqual(f, other)
            if f.system == "Earth":
                break
        self.assertEqual((f.system, f.selected), ("Earth", "Starbase"))
        self.assertEqual(self.game.fuel, 1000)

    def test_all_sol_orbits_can_be_reached_and_left(self):
        for name in sol.PLANETS:
            f = navigation.Flight(target=name)
            for _ in range(300):
                if f.tick():
                    break
            if name not in sol.MOONS:
                self.assertEqual(f.orbit, name)
                continue
            self.assertEqual(f.system, name)
            for target in f.destinations:
                f.target = target
                for _ in range(350):
                    if f.tick():
                        break
                self.assertEqual(f.orbit, None if target == "Starbase" else target)
                self.assertIsNone(f.target)
                f.orbit = None
            f.leave_system()
            self.assertEqual(f.system, "Sol")
            self.assertIsNone(f.tick())

    def test_scaled_pointer_mapping(self):
        view = object.__new__(SolView)
        view.canvas = pygame.Surface((1344, 880))
        for size in ((800, 500), (1280, 960), (1536, 960), (1920, 1080)):
            view.frame = view.canvas.get_rect().fit(pygame.Rect(0, 0, *size))
            for point in (MAP.center, (1180, 169), (1180, 686)):
                px = view.frame.x + round(point[0] * view.frame.width / 1344)
                py = view.frame.y + round(point[1] * view.frame.height / 880)
                self.assertLessEqual(max(abs(a-b) for a, b in zip(view.local((px, py)), point)), 1)


class LanderTests(Isolated):
    def test_fuel_site_and_landing_guards(self):
        s = self.game
        for name in (*sol.GIANTS, "Earth"):
            s.flight.orbit = name
            self.assertTrue(lander.landing_error(s))
        s.flight.orbit = "Mercury"
        for key, low in (("fuel", 73), ("landers", 0), ("crew", 0)):
            with patch.object(s, key, low), self.assertRaises(ValueError):
                lander.Sortie(s, (0, 0))
        self.assertEqual(s.sorties, 0)
        s.fuel = 74
        trip = lander.Sortie(s, (0, 0))
        self.assertEqual((s.fuel, s.crew, trip.crew), (0, 38, 12))
        self.assertTrue(0 <= trip.point[0] < sol.WIDTH and 0 <= trip.point[1] < sol.HEIGHT)
        trip.takeoff()
        trip.takeoff()
        self.assertEqual((s.crew, s.landers), (50, 1))

    def test_uranium_and_partial_hold_are_depleted_once(self):
        s = self.game
        s.flight.orbit = "Mercury"
        s.cargo[2] = 490
        nodes = [n for n in sol.deposits("Mercury") if n.category == 6]
        self.assertEqual([(n.amount, n.point) for n in nodes], [(13, (78, 22)), (19, (81, 23))])
        trip = lander.Sortie(s, nodes[0].point)
        trip.point = nodes[0].point
        trip.collect()
        self.assertEqual((trip.cargo[6], s.cargo[6]), (10, 0))
        trip.takeoff()
        s = self.reload()
        self.assertEqual(s.cargo[6], 10)
        self.assertNotIn(nodes[0], [n for _, n in lander.remaining(s, "Mercury")])
        self.assertIn(nodes[1], [n for _, n in lander.remaining(s, "Mercury")])

    def test_lost_lander_and_replacement(self):
        s = self.game
        s.flight.orbit = "Mercury"
        trip = lander.Sortie(s, (78, 22))
        trip.point = (78, 22)
        trip.collect()
        trip.crew = 1
        trip.hazards = [lander.Hazard("quake", trip.point, 3)]
        with patch.object(trip.rng, "randrange", return_value=0):
            trip.tick()
        self.assertTrue(trip.done)
        self.assertEqual((s.crew, s.landers, s.cargo[6]), (38, 0, 0))
        self.assertTrue(s.retrieved)
        s.fuel = 199
        talk(s, "what_slave_planet", "i_lost_my_lander", "need_fuel_mercury", "ok_i_will_get_radios")
        self.assertEqual((s.crew, s.landers, s.fuel), (42, 1, 699))
        s.landers, s.fuel = 0, 100
        talk(self.reload(), "need_fuel_again", "i_lost_another_lander", "well_go_get_them_now")
        self.assertEqual((self.game.crew, self.game.landers, self.game.fuel), (46, 1, 600))

    def test_early_moon_visit_and_first_contact_with_radioactives(self):
        s = self.game
        s.flight.arrive("Earth")
        s.flight.arrive("Moon")
        trip = lander.Sortie(s, sol.BASE)
        trip.point = sol.BASE
        trip.tick()
        self.assertTrue(trip.done and trip.report and s.moonbase_on_ship)
        self.assertEqual((s.fuel, s.crew), (970, 50))
        trip = lander.Sortie(s, sol.BASE)
        trip.point = sol.BASE
        trip.tick()
        self.assertFalse(trip.report)
        trip.takeoff()
        s.cargo[6] = 1
        lines = talk(s, "yes_this_is_supply_ship", "we_will_transfer_now", "we_are_vindicator",
                     "our_mission_was_secret", "we_are_here_to_help", "we_fought_them",
                     "i_lied_it_was_abandoned")
        self.assertEqual(lines[-2:], ["IT_WAS_ABANDONED", "HERE_COMES_ILWRATH"])
        self.assertTrue(s.ilwrath_pending)

    def test_all_information_and_supply_branches(self):
        s = self.game
        s.starbase_visited = True
        s.cargo[6] = 4
        lines = talk(s, "what_will_you_give_us", "before_radios_we_need_info", "we_will_transfer_now",
                     *commander.INFO, "it_went_away", *commander.IDENTITY, "tell_me_about_base",
                     "we_will_take_care_of_base")
        self.assertIn("DEEP_TROUBLE", lines)
        self.assertTrue(s.radioactives_provided and s.asked_about_base and s.will_destroy_base)
        self.assertEqual(s.cargo[6], 4)
        s.fuel = 180
        self.assertEqual(talk(self.reload(), "need_fuel_luna", "tell_me_again", "take_care_of_base_again"),
                         ["DEALT_WITH_BASE_YET", "GIVE_FUEL", "ABOUT_BASE_AGAIN", "GOOD_LUCK_AGAIN"])


class OpeningTests(Isolated):
    def test_missing_commander_pack_does_not_lose_flight(self):
        s = self.game
        s.flight.arrive("Earth")
        s.flight.arrive("Starbase")
        s.probe_delivered = True
        pause = Mock(return_value=True)
        with (
            patch("src.campaign.adventure.SolView"),
            patch("src.UI.menu_keys.load_bindings", return_value=const.DEFAULT_KEYS),
            patch.object(Adventure, "scene", side_effect=["hayes", "pause"]),
            patch.object(commander, "speak_to_commander", side_effect=ContentError("missing speech")),
        ):
            game = Adventure(Mock(), None, None, None, s, pause)
            game.run()
        pause.assert_called_once_with(s)
        self.assertFalse(s.starbase_visited)
        self.assertIn("missing speech", game.message)

    def test_keyboard_site_cancel_and_manual_lander_control(self):
        s = self.game
        s.flight.arrive("Mercury")
        with (
            patch("src.campaign.adventure.SolView"),
            patch("src.UI.menu_keys.load_bindings", return_value=const.DEFAULT_KEYS),
        ):
            game = Adventure(Mock(), None, None, None, s, None)
        def press(key):
            game.handle(pygame.event.Event(pygame.KEYDOWN, key=key))
            game.tick()
            game.handle(pygame.event.Event(pygame.KEYUP, key=key))

        press(pygame.K_RETURN)
        press(pygame.K_RETURN)
        start = game.site
        press(pygame.K_LEFT)
        self.assertLess(game.site[0], start[0])
        press(pygame.K_ESCAPE)
        self.assertFalse(game.choosing)
        self.assertEqual(s.fuel, 1000)
        press(pygame.K_RETURN)
        press(pygame.K_RETURN)
        press(pygame.K_RETURN)
        pos = game.sortie.point
        press(pygame.K_UP)
        self.assertNotEqual(game.sortie.point, pos)
        press(pygame.K_ESCAPE)
        self.assertEqual((s.ticks, s.fuel, s.crew), (0, 926, 50))

    def test_play_from_sol_to_ilwrath_handoff(self):
        self.enterContext(patch("src.campaign.adventure.SolView"))
        self.enterContext(patch("src.UI.menu_keys.load_bindings", return_value=const.DEFAULT_KEYS))
        content = Mock()
        content.text.return_value = "#(MOONBASE 1)\nSurface report"
        game = Adventure(content, None, None, None, self.game, None)
        game.view.local.side_effect = lambda point: point
        game.view.buttons = {}
        s = self.game

        def key(code):
            game.handle(pygame.event.Event(pygame.KEYDOWN, key=code))

        def click_map(x, y):
            game.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1,
                                          pos=(MAP.x + 4*x, MAP.y + 4*y)))

        def fly(target):
            for _ in s.flight.destinations:
                if s.flight.selected == target:
                    break
                key(pygame.K_DOWN)
            key(pygame.K_RETURN)
            for _ in range(300):
                event = game.tick()
                if event == "drone":
                    self.assertFalse(s.probe_delivered)
                    s.probe_delivered = True
                    s.flight.probe = None
                if not s.flight.target:
                    self.assertEqual(event, "hayes" if target == "Starbase" else None)
                    return
            self.fail(target)

        def land(site):
            ticks = s.ticks
            key(pygame.K_RETURN)
            self.assertEqual(s.scans[s.flight.orbit], lander.ALL)
            fuel = s.fuel
            click_map(*site)
            self.assertEqual(s.fuel, fuel)
            key(pygame.K_RETURN)
            click_map(*site)
            for _ in range(150):
                game.tick()
                if not game.sortie or game.sortie.cargo[6]:
                    break
            self.assertEqual(s.ticks, ticks)

        fly("Earth")
        s = game.state = self.reload()
        fly("Starbase")
        self.assertTrue(s.probe_delivered)
        talk(s, "no_but_well_help", "where_can_i_get_radios", "ok_i_will_get_radios")
        key(pygame.K_BACKSPACE)
        fly("Mercury")
        land((78, 22))
        key(pygame.K_ESCAPE)
        self.assertGreater(s.cargo[6], 0)
        key(pygame.K_BACKSPACE)
        fly("Earth")
        fly("Starbase")
        talk(s, "we_will_transfer_now", *commander.IDENTITY, "we_will_take_care_of_base")
        fly("Moon")
        land(sol.BASE)
        self.assertEqual(game.report, "Surface report")
        key(pygame.K_RETURN)
        key(pygame.K_BACKSPACE)
        fly("Starbase")
        self.assertEqual(talk(s, "base_was_abandoned")[-1], "HERE_COMES_ILWRATH")
        self.assertTrue(self.reload().ilwrath_pending)
        with patch.object(commander, "Transmission") as transmission:
            commander.speak_to_commander(content, None, None, None, self.game)
            transmission.assert_not_called()
        self.assertEqual(s.fuel, 896)
