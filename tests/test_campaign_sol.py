"""Source-only opening Sol regressions. No installation or audio device required."""

import tempfile
import unittest
from datetime import date
from math import cos, hypot, radians, sin
from pathlib import Path
from unittest.mock import Mock, patch

import pygame

from src import const
from src.campaign import commander, frame, hyperspace, lander, navigation, panel, sol, state
from src.campaign.adventure import Adventure
from src.campaign.content import ContentError
from src.campaign.controls import CampaignExit
from src.campaign.motion import Motion
from src.campaign.planet_art import Art, BAND_ANGLES, planet_texture, rotation_index
from src.campaign.report import SurfaceReport
from src.campaign.rings import SATURN, giant_rings, ring_overlay
from src.campaign.sol_view import MAP, SCAN_TICKS, SURFACE, SolView, map_point, planet_frame
from src.campaign.stars import STARS
from src.campaign.systems import TYPES, planets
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
    def test_exploration_steps_are_independent_of_video_rate(self):
        with (patch("src.campaign.adventure.SolView"), patch("src.UI.menu_keys.load_bindings", return_value={}),
              patch("src.campaign.adventure.PresentationClock") as clock, patch.object(pygame.display, "flip"),
              patch("src.campaign.adventure.draw_training_cue")):
            for mode, hz in (("Sol", 30), (hyperspace.SPACE, 24), ("Mercury", 35)):
                outcomes = []
                for fps in (24, 48, 72, 96, 120):
                    s = fresh()
                    if mode == "Mercury":
                        s.flight.arrive(mode)
                    elif mode == hyperspace.SPACE:
                        s.location = mode
                        s.travel.x, s.travel.y = hyperspace.logical((5000, 5000))
                    g = Adventure(Mock(), None, None, None, s)
                    g.view.controls.events.return_value = []
                    g.view.art.hazard_overlap.return_value = False
                    g.held.add(pygame.K_UP)
                    if mode == "Mercury":
                        g.sortie = lander.Sortie(s, (90, 30), overlap=g.view.art.hazard_overlap)
                    clock.return_value.tick.side_effect = [1 / fps] * fps + [CampaignExit]
                    with patch.object(const, "VIDEO_FPS_MULTIPLIER", fps // 24), self.assertRaises(CampaignExit):
                        g.scene()
                    clock.assert_called_with(24, fps // 24)
                    self.assertEqual(g.frame, hz)
                    outcomes.append((s, g.sortie and (g.sortie.point, g.sortie.hazards, g.sortie.rng.getstate())))
                self.assertTrue(all(result == outcomes[0] for result in outcomes))

    def test_motion_wraps_headings_and_surface_longitude_without_mutating_the_game(self):
        with patch("src.campaign.adventure.SolView"), patch("src.UI.menu_keys.load_bindings", return_value={}):
            g = Adventure(Mock(), None, None, None, self.game)
        f = self.game.flight
        f.heading = 63
        before = Motion(g)
        f.x += 10
        f.heading = 0
        drawn = before.render(g, .5).state.flight
        self.assertEqual((drawn.x, drawn.heading), (f.x - 5, 63.5))
        self.assertEqual((f.x, f.heading), (510, 0))
        f.zoom *= 2
        self.assertIs(before.render(g, .5), g)
        f.arrive("Earth")
        f.arrive("Moon")
        g.orbit_action("Launch")
        t = g.sortie
        t.point = sol.WIDTH - .25, 20
        t.tractors = {3: (sol.WIDTH - .5, 30, 4)}
        t.shots = [lander.StunBolt(t.point, 4, 1.5)]
        before = Motion(g)
        t.point = .25, 20
        t.tractors[3] = (.5, 30, 4)
        t.shots[0].advance()
        drawn = before.render(g, .5).sortie
        self.assertEqual((drawn.point, drawn.tractors[3], drawn.shots[0].point), ((0, 20), (0, 30, 4), (.5, 20)))
        self.assertEqual((t.point, t.shots[0].point), ((.25, 20), (1.25, 20)))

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

    def test_globe_surface_motion_in_navigation_and_survey(self):
        # Track an actual texture feature. A positive sampling offset moves
        # the feature left and a half turn alone cannot detect a reversal.
        art = Art(None)
        texture = pygame.Surface((360, 120))
        pygame.draw.circle(texture, "white", (180, 60), 6)
        art.texture = Mock(return_value=texture)

        def feature(name, size, frame):
            image = art.globe(name, size, frame)
            # The bright mark is the only green above the rim glow,
            # including through Earth's red shield.
            mask = pygame.mask.from_threshold(image, (128, 200, 128, 255), (255, 146, 255, 1))
            self.assertGreater(mask.count(), 0)
            return mask.centroid()

        portrait = pygame.Surface((75, 75))
        pygame.draw.circle(portrait, "white", (37, 37), 4)
        art.image = Mock(return_value=portrait)
        cases = [(name, 84) for name in sol.WORLDS]
        cases.extend([("Earth", 146), ("Moon", 36), ("Earth", 324), ("Moon", 324), ("water", 50)])
        for body, size in cases:
            with self.subTest(body=body, size=size):
                x, y = feature(body, size, 0)
                xx, yy = feature(body, size, 9)
                # Measure motion along the equator. High tilts can make
                # the same rotation look vertical or even leftward.
                tilt = radians(sol.WORLDS[body].tilt) if body in sol.WORLDS else 0
                self.assertGreater((xx - x) * cos(tilt) - (yy - y) * sin(tilt), 0)
                self.assertEqual(feature(body, size, 240), (x, y))

    def test_sun_sequences_reverse_within_each_size_and_colour(self):
        self.assertEqual([rotation_index(i, 32) for i in range(34)], [0, *range(31, -1, -1), 31])

    def test_small_moon_moves_each_tick_across_midnight_and_freezes_in_orbit(self):
        s = self.game
        s.flight.arrive("Earth")
        s.ticks = state.DAY_TICKS - 3
        art = Art(None)
        texture = pygame.Surface((108, 36))
        texture.fill("white", (0, 0, 54, 36))
        art.texture = Mock(return_value=texture)
        with patch("src.campaign.adventure.SolView"), patch("src.UI.menu_keys.load_bindings", return_value={}):
            game = Adventure(Mock(), None, None, None, s)
        frames = set()
        for _ in range(8):
            game.tick()
            globe = art.globe("Moon", 36, planet_frame(s))
            frames.add(pygame.image.tobytes(globe, "RGBA"))
        self.assertEqual(len(frames), 8)
        s.flight.arrive("Moon")
        game.scan("Autoscan")
        for _ in range(SCAN_TICKS):
            game.tick()
        self.assertIs(art.globe("Moon", 36, planet_frame(s)), globe)

    def test_original_chart_and_64_headings(self):
        f = self.game.flight
        for name, au in zip(sol.PLANETS, (.39, .72, 1, 1.52, 5, 7.5, 10, 12.5, 15.5)):
            self.assertAlmostEqual(navigation.RADII[name] / navigation.RADII["Earth"], au)
        seen = set()
        for _ in range(16 * (self.game.equipment.turn_wait + 1)):
            f.tick(turn=1)
            seen.add(f.heading)
        self.assertEqual(seen, set(range(64)))
        self.assertEqual(f.heading, 0)
        for heading in seen:
            self.assertEqual(navigation.facing(*sol.vector(heading)), heading)
        f.target = "Earth"
        levels = set()
        for _ in range(450):
            levels.add(f.zoom)
            if f.tick():
                break
        self.assertEqual(levels, {1, 2, 4, 8})
        self.assertEqual(f.system, "Earth")

    def test_autonav_counters_drift_without_leaving_and_allows_takeover(self):
        for drives, jets in ((0, 0), (2, 2), (11, 8), (11, 0)):
            e = self.game.equipment
            e.drives, e.jets = list(range(drives)), list(range(jets))
            top = 5 + drives
            f = navigation.Flight(system="Earth", x=999, y=100, vx=top, heading=16, target="Starbase")
            f.tick(equipment=e)
            self.assertEqual((f.vx, f.vy, f.target), (top, 0, "Starbase"))
            for _ in range(1300):
                before = f.vx, f.vy
                wait = f.thrust_wait
                arrival = f.tick(equipment=e)
                self.assertEqual(f.system, "Earth")
                if arrival:
                    self.assertEqual(arrival, "Starbase")
                    break
                delta = hypot(f.vx - before[0], f.vy - before[1])
                self.assertLessEqual(delta, 0 if wait else 1.000001)
                self.assertLessEqual(hypot(f.vx, f.vy), top + .000001)
                f.validate()
            else:
                self.fail((drives, jets))
        f.target = "Moon"
        f.tick(turn=1)
        self.assertIsNone(f.target)
        f.x, f.vx = 999, 7
        f.tick()
        self.assertEqual(f.system, "Sol")

    def test_braking_turns_then_applies_counterthrust_and_resumes(self):
        f = self.game.flight
        f.vy = -7
        f.braking = True
        f.tick()
        self.assertEqual((f.heading, f.vy), (63, -7))
        f = self.reload().flight
        for _ in range(150):
            speed = hypot(f.vx, f.vy)
            f.tick()
            self.assertLessEqual(abs(speed - hypot(f.vx, f.vy)), 1.000001)
            if not f.braking:
                break
        self.assertEqual((f.vx, f.vy), (0, 0))
        self.assertFalse(f.braking)

    def test_version_three_orbit_and_mid_course_migration(self):
        path = state.save_game(self.game)
        record = read_json(path)
        record["version"] = 3
        old = record["campaign"]["flight"]
        del old["zoom"], old["braking"]
        old.update(heading=15, target="Earth", vx=2, vy=-3)
        atomic_write_json(path, record)
        f = state.load_game(path).flight
        self.assertEqual((f.heading, f.vx, f.vy, f.target), (60, 2, -3, "Earth"))
        old.update(target=None, selected="Mercury", departed="Mercury", orbit="Mercury")
        atomic_write_json(path, record)
        self.game = state.load_game(path)
        f = self.game.flight
        self.assertEqual((f.x, f.y), navigation.position("Mercury", "Sol"))
        self.assertEqual(f.zoom, 8)
        f.heading = 59
        self.reload()

    def test_thrust_turn_coast_and_course_restore(self):
        f = self.game.flight
        f.tick(0, True)
        self.assertEqual((f.vx, f.vy), (0, -1))
        for _ in range(20):
            f.tick(0, True)
        self.assertEqual(f.vy, -7)
        f.tick(-1)
        f.tick(-1)
        self.assertEqual((f.heading, f.vy), (63, -7))
        f.target = "Earth"
        other = self.reload().flight
        for _ in range(450):
            self.assertEqual(f.tick(), other.tick())
            self.assertEqual(f, other)
            if f.system == "Earth":
                break
        self.assertEqual((f.system, f.selected), ("Earth", "Starbase"))
        self.assertEqual(self.game.fuel, 1000)

    def test_all_sol_orbits_can_be_reached_and_left(self):
        self.assertEqual(sol.PLANETS, ("Mercury", "Venus", "Earth", "Mars", "Jupiter",
                                       "Saturn", "Uranus", "Neptune", "Pluto"))
        self.assertEqual(sol.MOONS, {"Earth": ("Starbase", "Moon"),
                                    "Jupiter": ("Io", "Europa", "Ganymede", "Callisto"),
                                    "Saturn": ("Titan",), "Neptune": ("Triton",), "Pluto": ("Charon",)})
        self.assertEqual(set(sol.WORLDS), set(sol.ANGLES) - {"Starbase"})
        self.assertEqual(set(sol.WORLDS), set(sol.WORLD_TYPES))
        self.assertEqual([TYPES[sol.WORLD_TYPES[name]] for name in sol.GIANTS],
                         ["redgas", "orangegas", "greengas", "bluegas"])
        for name in sol.PLANETS:
            f = navigation.Flight(target=name)
            for _ in range(600):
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
        view.canvas = pygame.Surface((1344, 1008))
        for size in ((800, 500), (1280, 960), (1536, 960), (1920, 1080)):
            view.frame = view.canvas.get_rect().fit(pygame.Rect(0, 0, *size))
            for point in (MAP.center, (1180, 169), (1180, 686)):
                px = view.frame.x + round(point[0] * view.frame.width / 1344)
                py = view.frame.y + round(point[1] * view.frame.height / 1008)
                self.assertLessEqual(max(abs(a-b) for a, b in zip(view.local((px, py)), point)), 1)


class FrameTests(Isolated):
    def test_purple_giant_source_equator_is_level_before_ring_projection(self):
        # Project a single bright belt using the tilt and curvature of the
        # HD portrait. Its recovered texture must stay level as it rotates.
        portrait = pygame.Surface((300, 300))
        tilt, opening = radians(15), radians(12)
        points = []
        for degree in range(-80, 81):
            u, v = sin(radians(degree)), cos(radians(degree)) * sin(opening)
            points.append((150 + 147 * (u*cos(tilt) - v*sin(tilt)),
                           150 + 147 * (u*sin(tilt) + v*cos(tilt))))
        pygame.draw.lines(portrait, "white", False, points, 7)
        texture = planet_texture(portrait, 300, 150, BAND_ANGLES["purplegas"])
        belt = pygame.mask.from_threshold(texture, pygame.Color("white"), (1, 1, 1, 1))
        self.assertTrue(all(belt.get_at((x, 75)) for x in range(300)))
        self.assertLessEqual(belt.count(), 300 * 4)

    def test_ring_projection_matches_the_equator_and_hides_the_far_arc(self):
        image = ring_overlay(SATURN, 100)
        c = image.width // 2
        angle = radians(SATURN.tilt)
        opening = sin(radians(SATURN.opening))

        def alpha(u, v):
            x = 50 * (u * cos(angle) + v * opening * sin(angle))
            y = 50 * (-u * sin(angle) + v * opening * cos(angle))
            return image.get_at((round(c + x), round(c + y))).a

        self.assertEqual(SATURN.tilt, sol.WORLDS["Saturn"].tilt)
        self.assertGreater(alpha(0, 1.75), 200)
        self.assertEqual(alpha(0, -1.75), 0)
        self.assertGreater(alpha(1.75, 0), 200)
        self.assertLess(alpha(1.99, 0), 90)
        self.assertEqual(alpha(2.29, 0), 0)

    def test_outer_rings_are_stable_and_vary_across_colours(self):
        giants = [(s.name, p) for s in STARS if s.name != "Sol" for p in planets(s.name).values() if p.kind >= 50]
        rings = [giant_rings(name, p) for name, p in giants]
        giant_rings.cache_clear()
        self.assertEqual(rings, [giant_rings(name, p) for name, p in reversed(giants)][::-1])
        self.assertIn(None, rings)
        self.assertTrue(all(r for (_, p), r in zip(giants, rings) if TYPES[p.kind] == "redgas"))
        self.assertGreater(len({p.kind for (_, p), r in zip(giants, rings) if r}), 3)
        self.assertGreater(len({r.tilt for r in rings if r}), 2)

    def test_six_digit_balance_and_date_are_on_adjacent_panels(self):
        self.game.resource_units = 987654
        view = frame.CampaignFrame(Mock(), pygame.Surface((800, 500)))
        view.formation = Mock(return_value=pygame.Surface(frame.FORMATION.size))
        view.fit_stamp = Mock()
        with patch.object(frame, "label") as label:
            status = view.build_status(self.game)
        rows = {c.args[1]: c.args for c in label.call_args_list}
        self.assertEqual(rows["987654 RU"][2], (frame.FUNDS.right - 4, frame.FUNDS.centery))
        self.assertEqual(next(c.kwargs["align"] for c in label.call_args_list if c.args[1] == "987654 RU"), "right")
        self.assertEqual(rows["FEB 17 2155"][2], frame.DATE.center)
        self.assertEqual(rows["987654 RU"][3], rows["FEB 17 2155"][3])
        green, amber = (status.get_at(rect.center) for rect in (frame.DATE, frame.FUNDS))
        self.assertGreater(green.g, green.r)
        self.assertEqual(amber[:3], (53, 36, 0))

    def test_workshop_art_fills_one_dimension_and_excludes_plaque(self):
        view = frame.CampaignFrame(Mock(), pygame.Surface((800, 500)))
        area = pygame.Rect(20, 20, 100, 100)
        for w, h in ((30, 60), (60, 30)):
            source = pygame.Surface((w + 10, h + 20))
            source.fill("red")
            crop = pygame.Rect(5, 15, w, h)
            source.fill("green", crop)
            view.art.image = Mock(return_value=source)
            view.canvas.fill("blue")
            view.picture("icon", 0, area, crop)
            self.assertEqual(view.canvas.get_at(area.topleft), pygame.Color("black"))
            self.assertEqual(view.canvas.get_at((19, 19)), pygame.Color("blue"))
            self.assertEqual(view.canvas.get_at(area.center), pygame.Color("green"))
            self.assertEqual(view.canvas.get_at(area.midleft), pygame.Color("green" if w > h else "black"))
            self.assertEqual(view.canvas.get_at(area.midtop), pygame.Color("green" if h > w else "black"))
            if w > h:
                view.picture("icon", 0, area, crop, bottom=True)
                self.assertEqual(view.canvas.get_at((area.centerx, area.bottom - 1)), pygame.Color("green"))
                self.assertEqual(view.canvas.get_at((area.centerx, area.centery - 1)), pygame.Color("black"))

    def test_status_cache_tracks_the_bay_even_for_identical_ships(self):
        view = frame.CampaignFrame(Mock(), pygame.Surface((800, 500)))
        view.formation = Mock(return_value=pygame.Surface(frame.FORMATION.size))
        view.fit_stamp = Mock()
        with patch.object(frame, "label"):
            view.flagship_status(self.game, frame.STATUS.center)
            self.game.escorts[0]["bay"] = 9
            view.flagship_status(self.game, frame.STATUS.center)
        self.assertEqual([c.args[1] for c in view.formation.call_args_list],
                         [((0, "Earthling"),), ((9, "Earthling"),)])

    def test_storage_bays_show_installed_capacity_and_partial_load(self):
        panel = pygame.Surface(frame.STATUS.size)
        frame.storage_bays(panel, 1500, 501)
        # Full, one quarter, empty. A single unit must be visible.
        top = frame.SHIP_GRID.bottom - 22
        full = panel.get_at((113, top))
        empty = panel.get_at((139, top))
        self.assertGreater(full.r, empty.r)
        self.assertGreater(empty.r, 0)
        self.assertEqual(panel.get_at((126, top + 11)), empty)
        self.assertEqual(panel.get_at((126, top + 12)), full)
        panel.fill("black")
        frame.storage_bays(panel, 500, 250)
        self.assertEqual(panel.get_at((126, top + 7)), empty)
        self.assertEqual(panel.get_at((126, top + 8)), full)
        self.assertEqual(panel.get_at((113, top + 8)), pygame.Color("black"))

    def test_escorts_fit_the_grid_and_buttons_keep_clear_at_both_scales(self):
        self.game.escorts = [{"ship": "Earthling", "crew": 1, "bay": i} for i in range(12)]
        for size, hull in (((800, 500), (127, 282)), ((1536, 960), (191, 554))):
            view = frame.CampaignFrame(Mock(), pygame.Surface(size))

            def picture(key, index=0):
                if key == "graphics.flagshipstatus" and not index:
                    return pygame.Surface(hull)
                icon = pygame.Surface((30, 30))
                if key == "ship.earthling.icons":
                    icon.fill("white")
                return icon

            view.art.image = picture
            with patch.object(frame, "label") as label, patch.object(pygame.mouse, "get_pos", return_value=(0, 0)):
                view.begin(self.game)
                view.command_button("menu", "Menu", frame.PANEL.y, True)
                view.present()
            self.assertFalse(any(c.args[1].startswith("Minerals") for c in label.call_args_list))
            self.assertTrue(any(c.args[1] == "0 RU" and c.args[2] == (frame.FUNDS.right - 4, frame.FUNDS.centery)
                                for c in label.call_args_list))
            self.assertGreater(frame.MOTION.top, frame.DATE.bottom)
            self.assertEqual(frame.DATE.y, frame.FUNDS.y)
            self.assertEqual(frame.DATE.right, frame.FUNDS.x)
            self.assertEqual(frame.MOTION.width, frame.SHIP_GRID.width)
            self.assertFalse(frame.MOTION.colliderect(frame.FUNDS))
            for x in (0, 2, frame.STATUS.width - 2):
                border = view.status.get_at((x, frame.DATE.centery))
                self.assertNotEqual(border, pygame.Color("black"))
                self.assertEqual(view.status.get_at((x, frame.SHIP_GRID.bottom - 5)), border)
            marks = pygame.mask.from_threshold(view.status, "white", (1, 1, 1, 1)).get_bounding_rects()
            self.assertEqual(len(marks), 12)
            for rect in marks:
                self.assertTrue(0 < rect.x < rect.right < 70 or 182 < rect.x < rect.right < 252)
                self.assertTrue(140 < rect.y < rect.bottom < 495)
            self.assertLessEqual(abs(view.frame.width - 4 * view.frame.height / 3), 1)
            self.assertEqual(view.screen.get_at((0, 0)), pygame.Color("black"))
            rect = view.buttons["menu"]
            self.assertFalse(rect.colliderect(frame.STATUS))
            self.assertEqual(view.canvas.get_at(rect.topleft)[:3], view.highlight)
            center = (view.frame.x + round(rect.centerx * view.frame.w / view.canvas.width),
                      view.frame.y + round(rect.centery * view.frame.h / view.canvas.height))
            self.assertTrue(rect.collidepoint(view.local(center)))


class FlightMenuTests(Isolated):
    def setUp(self):
        super().setUp()
        self.enterContext(patch("src.UI.menu_keys.load_bindings", return_value=const.DEFAULT_KEYS))
        self.enterContext(patch.object(pygame.mouse, "get_pos", return_value=(0, 0)))
        self.enterContext(patch.object(pygame.display, "flip"))
        self.enterContext(patch.object(panel, "draw_training_cue"))
        self.enterContext(patch.object(frame, "font_for")).return_value.size.return_value = (48, 20)
        self.enterContext(patch("src.campaign.adventure.draw_training_cue"))
        screen = pygame.Surface((1344, 1008))
        with patch.object(SolView, "__init__", return_value=None):
            self.session = Adventure(Mock(), screen, None, None, self.game)
        view = self.session.view
        frame.CampaignFrame.__init__(view, Mock(), screen)
        view.sky = pygame.Surface(frame.FIELD.size)
        view.text = Mock()
        view.stamp = Mock()
        view.flagship_status = Mock()
        view.draw_system = Mock()
        view.galaxy = Mock()
        view.present = Mock()

    def press(self, key):
        return self.session.handle(pygame.event.Event(pygame.KEYDOWN, key=key))

    def click(self, name):
        view = self.session.view
        view.draw(self.session)
        point = view.buttons[name].center
        return self.session.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=point))

    def focus_and_activate(self, name):
        self.click(name)
        return self.click(name)

    def test_same_pixel_pauses_then_commits_without_moving_navigation_rows(self):
        g, v = self.session, self.session.view
        for size in ((800, 500), (1536, 960)):
            frame.CampaignFrame.__init__(v, Mock(), pygame.Surface(size))
            for system in ("Sol", "Jupiter", hyperspace.SPACE, "departing"):
                g.state = s = fresh()
                g.flight_focus = g.menu = None
                if system == "Jupiter":
                    s.flight.arrive(system)
                if system in ("departing", hyperspace.SPACE):
                    s.travel.course = [1806, 1507]
                    if system == hyperspace.SPACE:
                        s.location = system
                else:
                    s.flight.target = s.flight.selected
                v.draw(g)
                initial = v.buttons.copy()
                self.assertNotIn("resume", initial)
                brake = initial["brake"]
                point = (v.frame.x + round(brake.centerx * v.frame.w / v.canvas.width),
                         v.frame.y + round(brake.centery * v.frame.h / v.canvas.height))
                click = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=point, button=1)
                g.handle(click)
                self.assertEqual(g.flight_focus, "brake")
                v.draw(g)
                self.assertEqual(v.buttons["resume"].bottom, brake.top)
                for name, rect in initial.items():
                    self.assertEqual(v.buttons[name], rect)
                g.handle(click)
                self.assertIsNone(g.flight_focus)
                self.assertIsNone(s.flight.target)
                self.assertIsNone(s.travel.course)

    def test_two_clicks_opening_chart_in_one_frame_cannot_set_invalid_focus(self):
        g = self.session
        g.keys.pop(pygame.K_TAB, None)  # Only unassigned Tab cycles map controls.
        g.open_menu()
        g.view.draw(g)
        point = g.view.buttons["Star Map"].center
        clicks = [pygame.event.Event(kind, button=1, pos=point)
                  for kind in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP)] * 2
        with (patch.object(pygame.event, "get", side_effect=[
                clicks + [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UP),
                          pygame.event.Event(pygame.KEYUP, key=pygame.K_UP)],
                [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB)], CampaignExit]),
              patch.object(g, "chart_input", wraps=g.chart_input) as chart_input,
              self.assertRaises(CampaignExit)):
            g.scene()
        self.assertEqual(chart_input.call_count, 2)
        self.assertEqual(g.chart.action, "zoom out")
        self.assertFalse(g.held)
        g.view.buttons = {"radar Sirius": frame.PANEL}
        g.handle(clicks[0])
        self.assertEqual(g.chart.action, "zoom out")
        self.press(pygame.K_DOWN)
        self.assertEqual(g.chart.action, "zoom in")

    def test_roster_waits_for_transfer_controls_to_draw_before_accepting_wheel(self):
        g, s = self.session, self.game
        g.view.art.image = Mock(return_value=pygame.Surface((25, 25)))
        g.open_inventory("Roster")
        g.view.draw(g)
        click = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=g.view.buttons[0].center)
        select = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN)
        wheel = pygame.event.Event(pygame.MOUSEWHEEL, y=1)
        for activate in (click, select):
            g.open_inventory("Roster")
            s.crew, s.escorts[0]["crew"] = 40, 6
            with (patch.object(pygame.event, "get", side_effect=[
                    [activate, wheel, wheel], [wheel], [select, select, wheel], CampaignExit]),
                  self.assertRaises(CampaignExit)):
                g.scene()
            self.assertTrue(g.transferring)
            self.assertEqual((s.crew, s.escorts[0]["crew"]), (39, 7))

    def test_empty_inventory_keeps_back_selected_with_mouse_and_keys(self):
        g = self.session
        self.game.escorts.clear()
        for page in ("Devices", "Roster"):
            g.open_inventory(page)
            self.press(pygame.K_DOWN)
            g.handle(pygame.event.Event(pygame.MOUSEWHEEL, y=1))
            g.view.draw(g)
            self.assertEqual(g.inventory_button, "back")
            self.assertEqual(g.view.controls.pointer.anchor, g.view.buttons["back"].center)
            self.press(pygame.K_RETURN)
            self.assertIsNone(g.page)
            g.open_inventory(page)
            self.click("back")
            self.assertIsNone(g.page)

    def test_wheel_browses_flight_cargo_sparse_roster_and_scans_without_activating(self):
        g, s = self.session, self.game
        wheel = pygame.event.Event(pygame.MOUSEWHEEL, y=-1)
        g.handle(wheel)
        self.assertIsNotNone(g.flight_focus)
        self.assertIsNone(s.flight.target)
        self.press(pygame.K_ESCAPE)
        s.cargo[1] = 12
        g.open_inventory("Cargo")
        g.handle(wheel)
        self.assertEqual((g.item, s.cargo[1]), (1, 12))
        s.escorts = [dict(s.escorts[0], bay=bay, crew=8) for bay in (11, 5, 0)]
        g.open_inventory("Roster")
        g.handle(wheel)
        self.assertEqual((g.item, g.transferring), (2, False))
        self.press(pygame.K_RETURN)
        g.handle(pygame.event.Event(pygame.MOUSEWHEEL, y=3))
        self.assertEqual((s.crew, s.escorts[2]["crew"]), (47, 11))
        g.handle(pygame.event.Event(pygame.WINDOWFOCUSLOST))
        g.handle(wheel)
        self.assertEqual((s.crew, s.escorts[2]["crew"]), (47, 11))
        self.press(pygame.K_ESCAPE)
        self.press(pygame.K_ESCAPE)
        s.flight.arrive("Mercury")
        g.handle(wheel)
        self.assertEqual(g.actions()[g.focus], "Minerals")
        self.assertIsNone(g.scan_started)

    def test_navigation_and_commands_only_act_on_the_focused_control(self):
        g = self.session
        self.click("Mercury")
        self.assertEqual(g.flight_focus, "Mercury")
        self.assertIsNone(g.state.flight.target)
        self.press(pygame.K_RETURN)
        self.assertEqual(g.state.flight.target, "Mercury")
        self.click("menu")
        self.assertEqual(g.flight_focus, "menu")
        self.assertIsNone(g.menu)
        self.click("menu")
        self.click("Cargo")
        self.assertEqual((g.menu, g.page), ("Cargo", None))
        g.handle(pygame.event.Event(pygame.MOUSEWHEEL, y=-1))
        self.assertEqual((g.menu, g.page), ("Roster", None))
        g.handle(pygame.event.Event(pygame.MOUSEWHEEL, y=1))
        self.press(pygame.K_RETURN)
        self.assertEqual(g.page, "Cargo")

    def test_cargo_has_one_paused_page_and_returns_to_its_caller(self):
        g = self.session
        for location in ("Sol", hyperspace.SPACE):
            self.game.location = location
            self.press(pygame.K_UP)
            self.press(pygame.K_c)
            self.assertFalse(g.held)
            self.assertEqual(g.page, "Cargo")
            g.tick()
            self.focus_and_activate("back")
            self.assertIsNone(g.menu)
            self.assertIsNone(g.page)
            self.focus_and_activate("menu")
            self.assertNotIn("cargo", g.view.buttons)
            self.assertNotIn("chart", g.view.buttons)
            self.focus_and_activate("Cargo")
            self.assertNotIn("back", g.view.buttons)
            g.tick()
            self.press(pygame.K_ESCAPE)
            self.assertEqual((g.menu, g.page), ("Cargo", None))
            self.assertEqual(self.focus_and_activate("Game"), "game")
            self.assertEqual(g.menu, "Game")
            self.focus_and_activate("Navigate")
            self.assertEqual((g.menu, g.page), (None, None))
            self.assertEqual((g.frame, self.game.ticks), (0, 0))

    def test_right_click_backs_out_one_menu_at_a_time_without_jettison_or_flight_input(self):
        g = self.session
        self.game.cargo[0] = 10
        self.focus_and_activate("menu")
        self.focus_and_activate("Cargo")
        g.view.draw(g)
        right = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=g.view.buttons[0].center)
        g.handle(right)
        self.assertEqual((g.menu, g.page, self.game.cargo[0]), ("Cargo", None, 10))
        g.handle(right)
        self.assertIsNone(g.menu)
        g.handle(right)
        self.assertIsNone(g.menu)

    def test_right_click_cancels_save_edit_and_returns_from_settings(self):
        g = self.session
        right = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=(frame.PANEL.centerx, 725))
        settings = g.state.settings.copy()
        with patch.object(pygame.event, "get", side_effect=[
            [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(frame.PANEL.centerx, 770))] * 2,
            [right], [right], [right],
        ]) as polls:
            panel.game_menu(g)
            self.assertEqual(polls.call_count, 3)
            self.assertIsNone(panel.edit_save(g, g.view.canvas.copy(), 1, None))
        self.assertEqual(g.state.settings, settings)
        self.assertFalse(state.checkpoints())

    def test_both_players_can_steer_and_thrust_in_flight(self):
        g = self.session
        for turn, thrust in ((pygame.K_a, pygame.K_w), (pygame.K_LEFT, pygame.K_UP)):
            self.press(turn)
            self.press(thrust)
            with patch.object(hyperspace, "tick", return_value=None) as move:
                g.tick()
                move.assert_called_once_with(self.game, -1, True)
            g.handle(pygame.event.Event(pygame.WINDOWFOCUSLOST))

    def test_manifest_jettisons_only_the_chosen_stack_without_covering_space(self):
        g, s = self.session, self.game
        g.sounds = Mock()
        s.cargo[:3] = [24, 31, 40]
        self.press(pygame.K_c)
        self.press(pygame.K_DOWN)
        self.press(pygame.K_TAB)
        self.assertEqual(s.cargo[:3], [24, 0, 40])
        self.click(2)
        self.assertEqual((g.item, s.cargo[:3]), (2, [24, 0, 40]))
        self.press(pygame.K_RETURN)
        self.assertEqual((g.page, g.item, s.cargo[:3]), ("Cargo", 2, [24, 0, 0]))
        self.assertEqual([c.args[0] for c in g.sounds.play_sound.call_args_list], ["success", "success"])
        self.assertTrue(all(frame.STATUS.contains(g.view.buttons[i]) for i in range(8)))
        self.assertTrue(any(c.args[1] == frame.MOTION.move(frame.STATUS.topleft).center
                            for c in g.view.text.call_args_list))
        g.view.draw_system.assert_called_once()
        self.assertEqual(g.view.canvas.get_at(frame.FIELD.center), pygame.Color("black"))
        self.assertEqual(self.reload().cargo[:3], [24, 0, 0])

    def test_roster_follows_the_grid_and_conserves_crew_without_ru(self):
        g, s = self.session, self.game
        s.escorts = [{"ship": "Earthling", "crew": 17, "bay": i} for i in range(12)]
        s.escorts[3] = {"ship": "Spathi", "crew": 1, "captain": "Fwiffo", "bay": 3}
        g.view.art.image = Mock(return_value=pygame.Surface((25, 25)))
        self.focus_and_activate("menu")
        self.focus_and_activate("Roster")
        self.press(pygame.K_RIGHT)
        self.press(pygame.K_DOWN)
        self.assertEqual(g.item, 3)
        self.press(pygame.K_RCTRL)
        self.press(pygame.K_UP)
        self.assertEqual((s.crew, s.escorts[3]["crew"]), (49, 2))
        g.handle(pygame.event.Event(pygame.MOUSEWHEEL, y=-1))
        self.assertEqual((s.crew, s.escorts[3]["crew"]), (50, 1))
        self.press(pygame.K_DOWN)
        self.assertEqual((s.crew, s.escorts[3]["crew"]), (50, 1))
        self.press(pygame.K_ESCAPE)
        self.assertEqual((g.page, g.transferring), ("Roster", False))
        self.click(0)
        self.assertFalse(g.transferring)
        self.click(0)
        g.handle(pygame.event.Event(pygame.MOUSEWHEEL, y=2))
        self.assertEqual((s.crew, s.escorts[0]["crew"]), (49, 18))
        g.handle(pygame.event.Event(pygame.MOUSEWHEEL, y=-1))
        self.focus_and_activate("add")
        self.assertEqual((s.crew, s.escorts[0]["crew"]), (49, 18))
        self.press(pygame.K_s)
        self.press(pygame.K_DOWN)
        self.assertEqual((s.crew, s.escorts[0]["crew"], s.resource_units), (50, 17, 0))
        self.focus_and_activate("back")
        self.focus_and_activate("back")
        self.assertEqual((g.menu, g.page), ("Roster", None))

    def test_sparse_roster_navigates_by_bay_and_transfers_to_the_clicked_ship(self):
        g, s = self.session, self.game
        s.escorts = [{"ship": "Earthling", "crew": 10, "bay": i} for i in (11, 9, 0)]
        g.view.art.image = Mock(return_value=pygame.Surface((25, 25)))
        self.focus_and_activate("menu")
        self.focus_and_activate("Roster")
        self.press(pygame.K_UP)
        self.assertEqual(g.item, 1)
        self.press(pygame.K_LEFT)
        self.assertEqual(g.item, 2)
        self.press(pygame.K_RIGHT)
        self.assertEqual(g.item, 1)
        self.focus_and_activate(0)
        self.assertEqual(g.view.buttons[0], frame.escort_rect(11).move(frame.STATUS.topleft))
        self.press(pygame.K_UP)
        self.assertEqual([e["crew"] for e in s.escorts], [11, 10, 10])

    def test_transfer_repeat_stops_at_capacity_on_key_up_and_on_pause(self):
        g, s = self.session, self.game
        g.sounds = Mock()
        g.open_inventory("Roster")
        self.press(pygame.K_RETURN)
        s.escorts[0]["crew"] = 15
        with patch.object(g.view.controls, "ticks") as ticks:
            ticks.return_value = 0
            self.press(pygame.K_UP)
            for now, crew in ((399, 16), (400, 17), (479, 17), (480, 18), (560, 18), (640, 18)):
                ticks.return_value = now
                g.repeat_crew()
                self.assertEqual(s.escorts[0]["crew"], crew)
            self.assertEqual(g.sounds.play_sound.call_count, 3)
            self.assertIsNone(g.repeat_transfer)
            for event in (pygame.event.Event(pygame.KEYUP, key=pygame.K_DOWN),
                          pygame.event.Event(pygame.WINDOWFOCUSLOST), pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)):
                self.press(pygame.K_DOWN)
                self.assertIsNotNone(g.repeat_transfer)
                g.handle(event)
                self.assertIsNone(g.repeat_transfer)
            self.assertEqual((s.crew, s.escorts[0]["crew"]), (50, 15))

    def test_devices_show_lunar_base_in_status_panel(self):
        g = self.session
        self.focus_and_activate("menu")
        self.focus_and_activate("Devices")
        g.view.draw(g)
        self.assertNotIn("device", g.view.buttons)
        self.game.moonbase_on_ship = True
        self.click("device")
        self.assertTrue(frame.STATUS.contains(g.view.buttons["device"]))
        self.assertTrue(self.game.moonbase_on_ship)
        self.assertEqual(g.view.stamp.call_args.args[:2], ("graphics.miscdata", 104))

    def test_navigation_indicator_follows_time_even_when_stationary(self):
        g = self.session
        def status():
            g.view.text.reset_mock()
            g.view.draw(g)
            labels = [c.args[0] for c in g.view.text.call_args_list]
            self.assertNotIn("Paused", labels)
            self.assertIn("Navigation", labels)
            return ("Navigating" in labels, "Choose Target" in labels, "↓ for Autopilot" in labels)
        for location, ship in (("Sol", self.game.flight), (hyperspace.SPACE, self.game.travel)):
            self.game.location = location
            local = location == "Sol"
            self.assertEqual(status(), (True, False, local))
            ship.vx = 1
            self.assertEqual(status(), (True, False, local))
            self.press(pygame.K_DOWN)
            self.assertEqual(status(), (False, True, False))
            self.press(pygame.K_ESCAPE)
            self.assertEqual(status(), (True, False, local))

    def test_active_course_fades_twice_a_second_and_selection_stays_steady(self):
        g = self.session
        def indicator(tick):
            g.view.text.reset_mock()
            g.frame = tick
            g.view.draw(g)
            return next((c.args[0], c.args[3]) for c in g.view.text.call_args_list
                        if c.args[1] == frame.MOTION.move(frame.STATUS.topleft).center)
        for location, rate in (("Sol", navigation.FPS), (hyperspace.SPACE, hyperspace.FPS)):
            self.game.location = location
            g.flight_focus = None
            self.game.flight.target = "Earth" if location == "Sol" else None
            self.game.travel.course = None if location == "Sol" else [1806, 1507]
            self.assertEqual(indicator(0), ("Autopilot", frame.MINT))
            self.assertEqual(indicator(rate // 2), indicator(0))
            self.assertLess(sum(indicator(rate // 4)[1]), sum(frame.MINT))
            self.assertNotEqual(indicator(1), indicator(0))
            g.focus_navigation()
            self.assertEqual(indicator(rate // 4), ("Choose Target", frame.MINT))

    def test_autopilot_uses_one_size_for_destinations_and_actions(self):
        g, f = self.session, self.game.flight
        f.arrive("Jupiter")
        f.target = "Io"
        g.focus_navigation()
        frame.font_for.return_value.size.side_effect = lambda text: (175 if text == "Ganymede" else 60, 24)
        g.view.draw(g)
        labels = set(f.destinations) | {"Brake", "Leave", "Back", "Resume autopilot"}
        sizes = {c.args[0]: c.args[2] for c in g.view.text.call_args_list if c.args[0] in labels}
        self.assertEqual(set(sizes), labels)
        self.assertEqual(len(set(sizes.values())), 1)
        self.assertLess(sizes["Ganymede"], 39)
        self.assertEqual(g.view.canvas.get_at(g.view.buttons["brake"].center),
                         g.view.canvas.get_at(g.view.buttons["leave"].center))

    def test_destination_grid_and_keyboard_order_in_every_system(self):
        g = self.session
        view = g.view
        view.draw(g)
        pluto = view.buttons["Pluto"]
        self.assertEqual(pluto.width, frame.PANEL.w // 2)
        cancel = view.buttons["cancel"]
        self.assertEqual(cancel, pluto.move(pluto.w, 0))
        self.assertEqual(view.canvas.get_at(cancel.center), pygame.Color("#fff0ed"))
        self.assertEqual(view.canvas.get_at((cancel.centerx, cancel.centery - 10)), pygame.Color("#b83e46"))
        self.assertEqual(view.canvas.get_at((cancel.centerx, cancel.centery - 14)), view.canvas.get_at(pluto.center))
        self.assertEqual(view.canvas.get_at(cancel.move(20, 20).topleft), view.canvas.get_at(pluto.center))
        self.assertNotIn("Cancel", [c.args[0] for c in view.text.call_args_list])
        self.assertNotEqual(view.canvas.get_at(pluto.center), view.canvas.get_at(view.buttons["brake"].center))
        for star in STARS:
            self.game.location = self.game.flight.system = star.name
            names = self.game.flight.destinations
            self.game.flight.selected = names[0]
            view.buttons.clear()
            view.destinations(self.game.flight, None)
            self.assertEqual(tuple(view.buttons), (*names, "cancel"))
            for name, rect in view.buttons.items():
                self.assertEqual(rect.width, frame.PANEL.w // (2 if star.name == "Sol" else 3))
                self.assertTrue(frame.MENU_TOP <= rect.top < rect.bottom <= frame.PANEL.bottom - 88)
                self.assertEqual(rect.collidedictall(view.buttons, True), [(name, rect)])
            g.focus_navigation()
            for name in (*names, "cancel", "brake", "menu"):
                self.assertEqual(g.flight_focus, name)
                g.focus_navigation(1)
            g.flight_focus = None

    def test_starbase_course_ends_at_ring_and_only_appears_in_navigation(self):
        g, f = self.session, self.game.flight
        f.arrive("Earth")
        f.target = "Starbase"
        view = g.view
        del view.draw_system  # Exercise the renderer with synthetic sprites.
        view.orbit_paths = Mock()
        view.art.globe = Mock(return_value=pygame.Surface((1, 1)))
        view.ship = [pygame.Surface((1, 1))]
        with patch.object(pygame.draw, "aaline") as line, patch.object(pygame.draw, "aacircle") as ring:
            view.draw(g)
            self.assertEqual(view.buttons["brake"].bottom, view.buttons["leave"].top)
            self.assertEqual(view.buttons["leave"].bottom, view.buttons["menu"].top)
            center, radius = next(c.args[2:4] for c in ring.call_args_list if c.args[1] == frame.GOLD)
            self.assertEqual(center, view.buttons["go Starbase"].center)
            self.assertGreater(radius, 26)
            end = pygame.Vector2(line.call_args.args[3])
            self.assertAlmostEqual(end.distance_to(center), radius)
            line.reset_mock()
            ring.reset_mock()
            with patch.object(panel, "choose", return_value=None):
                panel.game_menu(g)
            g.open_menu()
            view.draw(g)
            line.assert_not_called()
            ring.assert_not_called()
            self.assertEqual(f.target, "Starbase")

    def test_course_remains_visible_across_an_intervening_planet(self):
        g, f = self.session, self.game.flight
        f.arrive("Earth")
        f.target = "Starbase"
        # Put the flagship directly opposite Starbase, across Earth's centre.
        x, y = navigation.position(f.target, f.system)
        f.x, f.y = 1000 - round(x), 700 - round(y)
        view = g.view
        del view.draw_system
        view.orbit_paths = Mock()
        view.art.globe = Mock(return_value=pygame.Surface((50, 50)))
        view.ship = [pygame.Surface((1, 1))]
        view.draw(g)
        # The antialiased line can blend a little with the black globe.
        pixel = view.canvas.get_at(frame.FIELD.center)
        for actual, expected in zip(pixel, frame.MINT):
            self.assertAlmostEqual(actual, expected, delta=2)

    def test_cancel_and_manual_flight_have_no_persistent_ring_or_action_one_course(self):
        g, f = self.session, self.game.flight
        view = g.view
        del view.draw_system
        view.orbit_paths = Mock()
        view.art.globe = Mock(return_value=pygame.Surface((1, 1)))
        view.ship = [pygame.Surface((1, 1))]
        f.target = "Earth"
        self.click("cancel")
        self.press(pygame.K_RETURN)
        self.assertIsNone(f.target)
        with patch.object(pygame.draw, "aacircle") as ring:
            def highlights():
                ring.reset_mock()
                view.draw(g)
                return [c.args[2] for c in ring.call_args_list if c.args[1] == frame.GOLD]
            self.assertEqual(highlights(), [])
            f.braking = True
            self.assertEqual(highlights(), [])
            f.braking = False
            with patch.object(pygame.mouse, "get_pos", return_value=view.buttons["go Jupiter"].center):
                self.assertEqual(highlights(), [view.buttons["go Jupiter"].center])
            self.press(pygame.K_DOWN)
            self.assertEqual(highlights(), [view.buttons["go Earth"].center])

    def test_departure_readings_fit_below_navigation_actions(self):
        g, view = self.session, self.session.view
        self.game.travel.course = [1806, 1507]
        for system in ("Sol", "Jupiter"):
            if system != "Sol":
                self.game.flight.arrive(system)
            for focus in (None, "resume"):
                g.flight_focus = focus
                view.text.reset_mock()
                view.draw(g)
                readings = {c.args[0]: c.args[1] for c in view.text.call_args_list}
                for label in ("Sirius", "Fuel required   0.8"):
                    self.assertTrue(frame.PANEL.collidepoint(readings[label]))
                    self.assertGreater(readings[label][1], view.buttons["menu"].bottom)
                if focus is None:
                    self.assertLess(readings["↓ for Autopilot"][1], view.buttons["brake"].top)

    def test_larger_numbered_grids_leave_room_for_the_heading_and_controls(self):
        view = self.session.view
        view.begin(self.game)
        names = "I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI XVII XVIII XIX XX".split()
        for count in (12, 15, 20):
            view.buttons.clear()
            view.destinations(Mock(system="Sirius", destinations=names[:count]), "I")
            self.assertEqual(len(view.buttons), count + 1)
            for key, rect in view.buttons.items():
                self.assertTrue(frame.PANEL.contains(rect))
                self.assertTrue(frame.MENU_TOP <= rect.top < rect.bottom <= frame.PANEL.bottom - 88)
                self.assertEqual(rect.collidedictall(view.buttons, True), [(key, rect)])

    def test_arrows_include_cancel_and_remember_the_column(self):
        g = self.session
        f = self.game.flight
        f.target, f.zoom = "Earth", 4
        for key, expected in (
            (pygame.K_DOWN, "Earth"), (pygame.K_LEFT, "Earth"), (pygame.K_UP, "Mercury"),
            (pygame.K_DOWN, "Earth"), (pygame.K_DOWN, "Jupiter"), (pygame.K_UP, "Earth"),
            (pygame.K_RIGHT, "Mars"), (pygame.K_RIGHT, "Mars"), (pygame.K_DOWN, "Saturn"),
            (pygame.K_DOWN, "Neptune"), (pygame.K_DOWN, "cancel"), (pygame.K_DOWN, "resume"),
            (pygame.K_DOWN, "brake"), (pygame.K_DOWN, "menu"), (pygame.K_UP, "brake"),
            (pygame.K_UP, "resume"), (pygame.K_UP, "cancel"), (pygame.K_UP, "Neptune"),
            (pygame.K_LEFT, "Uranus"), (pygame.K_DOWN, "Pluto"), (pygame.K_DOWN, "resume"),
            (pygame.K_UP, "Pluto"),
        ):
            self.press(key)
            g.tick()
            self.assertEqual(g.flight_focus, expected)
        g.view.draw(g)
        preview = g.view.draw_system.call_args.args[1]
        self.assertEqual((preview.zoom, preview.target), (1, "Pluto"))
        self.assertEqual((f.zoom, f.target, self.game.ticks), (4, "Earth", 0))
        self.press(pygame.K_ESCAPE)
        g.view.draw(g)
        self.assertIs(g.view.draw_system.call_args.args[1], f)

    def test_cancel_coasts_and_resume_keeps_the_paused_course(self):
        g, f = self.session, self.game.flight
        f.target, f.vx, f.turn_wait = "Pluto", 4, 3
        g.view.draw(g)
        self.assertNotIn("resume", g.view.buttons)
        self.press(pygame.K_DOWN)
        self.focus_and_activate("resume")
        self.assertTrue(frame.PANEL.contains(g.view.buttons["menu"]))
        self.assertIsNone(g.flight_focus)
        self.assertEqual((f.target, f.vx, f.turn_wait), ("Pluto", 4, 3))
        self.press(pygame.K_DOWN)
        self.press(pygame.K_RIGHT)
        self.press(pygame.K_RETURN)
        self.assertIsNone(g.flight_focus)
        self.assertIsNone(f.target)
        self.assertFalse(f.braking)
        g.tick()
        self.assertEqual((f.vx, f.vy), (4, 0))
        self.game.travel.course = [1806, 1507]
        self.press(pygame.K_DOWN)
        self.assertEqual(g.flight_focus, "resume")
        self.press(pygame.K_RETURN)
        self.assertEqual(self.game.travel.course, [1806, 1507])
        self.focus_and_activate("cancel")
        self.assertIsNone(self.game.travel.course)
        self.assertEqual((f.vx, f.vy), (4, 0))
        self.press(pygame.K_DOWN)
        self.assertNotIn("resume", g.navigation_options)

    def test_title_alignment_brake_and_navigation_back(self):
        g = self.session
        view = g.view
        view.draw(g)
        self.assertEqual(view.buttons["Mercury"].top, frame.MENU_TOP)
        self.assertEqual(view.canvas.get_at(view.buttons["brake"].center)[:3], frame.BLUE)
        self.assertEqual(view.canvas.get_at(view.buttons["menu"].center)[:3], frame.BACK)
        self.assertEqual(view.buttons["menu"].top, view.buttons["brake"].bottom)
        self.assertIn("Back", [c.args[0] for c in view.text.call_args_list])
        self.focus_and_activate("menu")
        g.tick()
        self.assertEqual((g.menu, self.game.ticks), ("Star Map", 0))
        view.draw(g)
        self.assertEqual(view.buttons["Star Map"].top, frame.MENU_TOP)
        self.assertEqual(view.buttons["Navigate"].bottom, view.buttons["Game"].top)
        self.assertLess(view.buttons["Game"].bottom, frame.PANEL.bottom)

    def test_load_wheel_changes_pages_without_moving_more_saves_or_back(self):
        g = self.session
        for slot in range(1, 6):
            state.save_game(g.state, slot=slot)
        state.save_game(g.state)
        pages = []

        def events():
            for event in (pygame.event.Event(pygame.MOUSEWHEEL, y=-1),
                          pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=(0, 0))):
                pages.append(list(g.view.buttons.values()))
                yield [event]

        with patch.object(pygame.event, "get", side_effect=events()):
            panel.load_menu(g, g.view.canvas.copy())
        self.assertEqual([len(page) for page in pages], [7, 3])
        self.assertEqual(pages[0][-2:], pages[1][-2:])
        self.assertTrue(all(frame.PANEL.contains(r) for r in pages[0]))
        self.assertTrue(all(a.bottom <= b.top for a, b in zip(pages[0], pages[0][1:])))

    def test_game_load_back_commit_and_failure(self):
        g = self.session
        other = fresh()
        other.advance(state.DAY_TICKS)
        path = state.save_game(other, slot=1)
        def keys(*codes):
            return [pygame.event.Event(pygame.KEYDOWN, key=k) for k in codes]
        enter, down, esc = pygame.K_RETURN, pygame.K_DOWN, pygame.K_ESCAPE
        choose_load = [keys(down, enter), keys(enter)]
        with patch.object(pygame.event, "get", side_effect=choose_load + [keys(esc), keys(esc), keys(esc)]):
            panel.game_menu(g)
        self.assertEqual(g.state.ticks, 0)
        self.assertNotEqual(g.state.day, other.day)
        with patch.object(pygame.event, "get", side_effect=choose_load + [keys(enter)]):
            with self.assertRaises(panel.LoadCampaign) as loaded:
                panel.game_menu(g)
        self.assertEqual(loaded.exception.state, other)
        path.write_text("broken")
        with patch.object(pygame.event, "get", side_effect=choose_load + [keys(enter), keys(esc)]):
            panel.game_menu(g)
        self.assertEqual(g.state, fresh())
        self.assertIn("damaged", " ".join(c.args[0] for c in g.view.text.call_args_list))

    def test_corner_save_and_load_alignment_and_direct_mouse_load(self):
        g, v = self.session, self.session.view
        for slot in range(1, 6):
            state.save_game(self.game, slot=slot, description=f"Day {slot}")
            self.game.advance(state.DAY_TICKS)
        frames = []

        def events():
            for target in (None, 4, 0):
                text = {c.args[0]: c.args[1] for c in v.text.call_args_list if c.kwargs.get("align") == "left"}
                frames.append((text, list(v.buttons.values()), v.controls.pointer.anchor))
                v.text.reset_mock()
                if target is None:
                    yield [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)]
                else:
                    click = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=v.buttons[target].center, button=1)
                    yield [click, click] if target == 4 else [click]

        with patch.object(pygame.event, "get", side_effect=events()):
            panel.save_menu(g, v.canvas.copy())
            with self.assertRaises(panel.LoadCampaign) as loaded:
                panel.load_menu(g, v.canvas.copy())
        self.assertEqual(loaded.exception.state, state.load_game(state.slot_path(5)))
        (saved, _, _), (listed, rows, _), (shown, actions, anchor) = frames
        for labels in (saved, listed):
            self.assertEqual(labels["1"][0], labels["5"][0])
            self.assertEqual(labels["Day 1"][0], labels["Day 5"][0])
            self.assertEqual(labels["5"][1], labels["Day 5"][1])
            self.assertLess(labels["5"][0], labels["Day 5"][0])
            self.assertEqual(labels["Day 5"][0], labels["Feb 21 2155"][0])
            self.assertLess(labels["Day 5"][1], labels["Feb 21 2155"][1])
        self.assertEqual(shown, {key: listed[key] for key in ("5", "Day 5", "Feb 21 2155")})
        load, delete, back = actions
        self.assertEqual(anchor, load.center)
        self.assertEqual(back, rows[-1])
        self.assertEqual(load.top, delete.top)
        self.assertLessEqual(load.right, delete.left)
        self.assertLessEqual(rows[4].bottom, load.top)
        self.assertLessEqual(load.bottom, back.top)

    def test_delete_last_slot_from_game_keeps_current_session(self):
        g = self.session
        path = state.save_game(self.game, slot=1)
        keys = (pygame.K_DOWN, pygame.K_RETURN, pygame.K_RETURN, pygame.K_RIGHT, pygame.K_RETURN,
                pygame.K_UP, pygame.K_RETURN, pygame.K_ESCAPE)
        events = [[pygame.event.Event(pygame.KEYDOWN, key=k)] for k in keys]
        with patch.object(pygame.event, "get", side_effect=events):
            panel.game_menu(g)
        self.assertFalse(path.exists())
        self.assertEqual(g.state, fresh())

    def test_edit_slot_description_and_cancel_replacement(self):
        g = self.session
        def key(code, char=""):
            return pygame.event.Event(pygame.KEYDOWN, key=code, unicode=char)
        def click(y):
            return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(frame.PANEL.centerx, y))
        with patch.object(pygame.event, "get", side_effect=[
            [click(793), click(793)],
            [key(ord(char), char) for char in "At Sol"],
            [click(735), click(735)],
        ]):
            self.assertEqual(panel.save_menu(g, g.view.canvas.copy()), "Campaign saved.")
        path = state.slot_path(3)
        self.assertEqual(state.save_summary(path), ("Feb 17 2155", "At Sol"))
        before = path.read_bytes()
        self.game.advance(state.DAY_TICKS)
        with patch.object(pygame.event, "get", side_effect=[
            [click(793), click(793)], [key(pygame.K_x, "x"), key(pygame.K_ESCAPE)], [key(pygame.K_ESCAPE)],
        ]):
            self.assertEqual(panel.save_menu(g, g.view.canvas.copy()), "")
        self.assertEqual(path.read_bytes(), before)

    def test_save_field_selects_the_suggestion_and_blinks_before_and_after_typing(self):
        g, frames = self.session, []
        field = pygame.Rect(frame.PANEL.x, frame.MENU_TOP, frame.PANEL.w, 53)
        def capture():
            frames.append(g.view.canvas.subsurface(field).copy())

        def events(_):
            if len(frames) == 1:
                now.return_value += 500
            elif len(frames) == 2:
                yield pygame.event.Event(pygame.KEYDOWN, key=pygame.K_x, unicode="x")
            elif len(frames) == 3:
                now.return_value += 500
            else:
                yield pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)

        with (patch.object(pygame.time, "get_ticks", return_value=750) as now,
              patch.object(g.view.controls, "events", events),
              patch.object(g.view, "present", capture)):
            self.assertIsNone(panel.edit_save(g, g.view.canvas.copy(), 1, None))
        for index, image in enumerate(frames):
            center = image.get_rect().center
            self.assertEqual(image.get_at((8, center[1])), pygame.Color("black"))
            self.assertEqual(image.get_at(center) == pygame.Color("black"), index >= 2)
            # The test font is 48 pixels wide. Only the caret blinks.
            caret = image.get_at((center[0] + 24, center[1]))
            self.assertEqual(caret[:3] == frame.GOLD, index % 2 == 0)
        self.assertIn("x", [call.args[0] for call in g.view.text.call_args_list])

    def test_corner_save_settings_and_back_keep_the_flight_scene(self):
        def keys(*codes):
            return [pygame.event.Event(pygame.KEYDOWN, key=code) for code in codes]

        g = self.session
        g.open_menu()
        g.menu = "Game"
        with (
            patch.object(pygame.event, "get", side_effect=[
                keys(pygame.K_RETURN),                       # Game
                keys(pygame.K_DOWN, pygame.K_DOWN, pygame.K_RETURN),  # Settings
                keys(pygame.K_RIGHT, pygame.K_ESCAPE),       # change pilot and return
                keys(pygame.K_UP, pygame.K_UP, pygame.K_RETURN),  # Save Game
                keys(pygame.K_RETURN),                       # first empty slot
                keys(pygame.K_RETURN, pygame.K_RETURN),      # accept name and save
                keys(pygame.K_UP, pygame.K_RETURN),          # wrap to Back
                CampaignExit,
            ]),
            patch.object(g.view.controls, "suspend") as suspend,
            self.assertRaises(CampaignExit),
        ):
            g.scene()
        suspend.assert_not_called()
        self.assertEqual(g.menu, "Game")
        self.assertIsNone(g.page)
        self.assertEqual(self.game.ticks, 0)
        self.assertEqual(self.game.settings["Escort pilot"], "Original")
        self.assertEqual(state.load_game(state.checkpoints()[0]), self.game)
        self.assertIn("Campaign saved.", [call.args[0] for call in g.view.text.call_args_list])

    def test_corner_settings_single_rows_and_value_click(self):
        g = self.session
        g.state.settings["Escort pilot"] = "User-Trained"
        def click(row):
            return [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1,
                                       pos=(frame.PANEL.right - 10, frame.MENU_TOP + row * 44 + 22))]

        with patch.object(pygame.event, "get", side_effect=[click(2) * 2, click(0), click(4) * 2, click(4) * 2]):
            panel.game_menu(g)
        self.assertEqual(g.state.settings["Escort pilot"], "Human")
        rows = {c.args[0]: c for c in g.view.text.call_args_list}
        for i, key in enumerate(("Escort", "Flagship", "Enemy", "Selection")):
            self.assertEqual(rows[key].args[1], (frame.PANEL.left + 9, frame.MENU_TOP + i * 44 + 22))
        self.assertEqual(rows["User-Trained"].args[1], (frame.PANEL.right - 9, frame.MENU_TOP + 22))
        self.assertEqual(rows["User-Trained"].args[3], frame.MINT)

    def test_away_team_blip_volume(self):
        g = self.session
        g.audio = Mock(enabled=True)
        g.effect = Mock()
        with patch.object(pygame.mixer, "get_init", return_value=True):
            g.report_sound()
        g.effect.assert_called_once_with("sounds.menu", 0)
        g.effect.return_value.set_volume.assert_called_once_with(.16)
        g.effect.return_value.play.assert_called_once()

    def test_exit_requires_confirmation_and_mouse_back_only_closes_game(self):
        g = self.session
        g.view.canvas.fill("green")
        def click(y):
            return [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(frame.PANEL.centerx, y))]
        with (
            patch.object(pygame.event, "get", side_effect=[click(812) * 2, click(855) * 2]),
            patch("src.campaign.controls.confirm_exit", return_value=False) as confirm,
        ):
            panel.game_menu(g)
        confirm.assert_called_once()
        self.assertEqual(g.view.canvas.get_at((300, 300)), pygame.Color("green"))
        with (
            patch.object(pygame.event, "get", side_effect=[click(812) * 2]),
            patch("src.campaign.controls.confirm_exit", return_value=True),
            self.assertRaises(CampaignExit),
        ):
            panel.game_menu(g)
        self.assertFalse(state.checkpoints())


class SurveyTests(Isolated):
    def test_navigation_pauses_and_all_jupiter_options_are_reachable(self):
        with patch("src.campaign.adventure.SolView"), patch("src.UI.menu_keys.load_bindings", return_value={
                "Player 1: Action 1": pygame.K_v, "Player 1: Action 2": pygame.K_b}):
            game = Adventure(Mock(), None, None, None, self.game)
        f = self.game.flight
        f.arrive("Jupiter")
        f.target, f.vy = "Io", -2
        def press(key):
            game.handle(pygame.event.Event(pygame.KEYDOWN, key=key))

        press(pygame.K_UP)
        press(pygame.K_DOWN)
        self.assertFalse(game.held)
        expected = (*sol.MOONS["Jupiter"], "Jupiter", "cancel", "resume", "brake", "leave", "menu")
        visited = [game.flight_focus]
        for key in (pygame.K_RIGHT, pygame.K_DOWN, pygame.K_LEFT, pygame.K_DOWN, pygame.K_RIGHT,
                    pygame.K_DOWN, pygame.K_DOWN, pygame.K_DOWN, pygame.K_DOWN):
            press(key)
            visited.append(game.flight_focus)
            game.tick()
        self.assertCountEqual(visited, expected)
        for option in expected:
            game.handle(pygame.event.Event(pygame.MOUSEWHEEL, y=-1))
            self.assertEqual(game.flight_focus, option)
        game.handle(pygame.event.Event(pygame.MOUSEWHEEL, y=1))
        self.assertEqual(game.flight_focus, "leave")
        press(pygame.K_b)
        self.assertIsNone(game.flight_focus)
        self.assertIsNone(game.menu)
        self.assertEqual((self.game.ticks, f.target, f.selected, f.vy, f.heading), (0, "Io", "Io", -2, 0))
        press(pygame.K_DOWN)
        press(pygame.K_UP)
        press(pygame.K_ESCAPE)
        self.assertEqual(f.target, "Io")
        press(pygame.K_DOWN)
        for _ in range(4):
            press(pygame.K_DOWN)
        press(pygame.K_RETURN)
        self.assertTrue(f.braking)
        self.assertIsNone(f.target)
        press(pygame.K_DOWN)
        press(pygame.K_DOWN)
        press(pygame.K_v)
        self.assertEqual((f.system, f.selected), ("Sol", "Jupiter"))
        self.assertIsNone(game.flight_focus)
        self.assertNotIn("leave", game.navigation_options)
        game.tick()
        self.assertEqual(self.game.ticks, 1)

    def test_flight_has_no_quest_prompts_and_site_retains_landing_cost(self):
        with patch("src.campaign.adventure.SolView"):
            game = Adventure(Mock(), None, None, None, self.game)
        self.assertEqual(game.message, "")
        self.game.starbase_visited = True
        for amount in (0, 13):
            self.game.cargo[6] = amount
            game.resume()
            self.assertEqual(game.message, "")
        self.game.flight.arrive("Mercury")
        game.choose_site()
        self.assertTrue(game.choosing)
        self.assertEqual(game.message, "")
        SolView.survey(game.view, game)
        self.assertEqual([c.args[0] for c in game.view.text.call_args_list], ["Landing fuel   0.74"])
        self.assertEqual([c.args[0] for c in game.view.command_button.call_args_list], ["Launch", "Cancel"])
        game.orbit_action("Launch")
        game.view.command_button.reset_mock()
        game.view.art.image.return_value = pygame.Surface((112, 100))
        SolView.lander_panel(game.view, game)
        self.assertEqual([c.args[0] for c in game.view.command_button.call_args_list], ["takeoff"])

    def test_map_filters_previous_discoveries_and_auto_restores_all(self):
        self.game.flight.arrive("Earth")
        self.game.flight.arrive("Moon")
        with patch("src.campaign.adventure.SolView"), patch("src.UI.menu_keys.load_bindings", return_value={}):
            game = Adventure(Mock(), None, None, None, self.game)
        view = object.__new__(SolView)
        view.canvas = pygame.Surface((1344, 1008))
        view.chart = "Moon", pygame.Surface(MAP.size)
        view.stamp = Mock()
        point = map_point(lander.tractors("Moon")[0][:2])
        signal = map_point(sol.BASE)
        for action, mask in (("Autoscan", 7), ("Energy", 2), ("Biological", 4), ("Minerals", 1), ("Autoscan", 7)):
            game.scan(action)
            self.assertEqual(game.message, "")
            view.stamp.reset_mock()
            for _ in range(SCAN_TICKS * mask.bit_count()):
                game.tick()
            self.assertIsNone(game.scan_started)
            self.assertEqual(game.actions()[game.focus], action)
            view.map(game)
            self.assertEqual(self.game.scans["Moon"], lander.ALL)
            self.assertEqual(game.scan_mask, mask)
            icons = [(call.args[1], call.args[2]) for call in view.stamp.call_args_list]
            self.assertEqual(any(index >= 8 for index, _ in icons), bool(mask & lander.MINERAL))
            self.assertEqual((7, point) in icons, bool(mask & lander.BIOLOGICAL))
            self.assertEqual((3, signal) in icons, bool(mask & lander.ENERGY))
        self.assertEqual(self.game.ticks, 0)
        game.orbit_action("Leave orbit")
        self.assertEqual(game.scan_mask, 0)

    def test_original_menu_keys_and_scan_skip(self):
        with patch("src.campaign.adventure.SolView"), patch("src.UI.menu_keys.load_bindings", return_value={}):
            game = Adventure(Mock(), None, None, None, self.game)
        def press(key):
            return game.handle(pygame.event.Event(pygame.KEYDOWN, key=key))

        press(pygame.K_SPACE)
        self.assertEqual(game.menu, "Star Map")
        press(pygame.K_UP)
        self.assertEqual(game.menu, "Game")
        self.assertEqual(press(pygame.K_RETURN), "game")
        self.assertEqual(game.menu, "Game")
        press(pygame.K_ESCAPE)
        self.game.flight.arrive("Mercury")
        self.assertEqual(game.actions(), ("Autoscan", "Minerals", "Energy", "Biological", "Dispatch", "Back"))
        press(pygame.K_KP6)
        self.assertEqual(game.actions()[game.focus], "Minerals")
        press(pygame.K_KP_ENTER)
        self.assertEqual(game.scan_mask, lander.MINERAL)
        self.assertIsNotNone(game.scan_started)
        press(pygame.K_SPACE)
        self.assertIsNone(game.scan_started)
        self.assertEqual(game.actions()[game.focus], "Minerals")
        press(pygame.K_LEFT)
        press(pygame.K_RCTRL)
        self.assertEqual(game.scan_mask, lander.ALL)

    def test_auto_sweep_retains_completed_layers_and_flashes_new_contacts(self):
        self.game.flight.arrive("Earth")
        self.game.flight.arrive("Moon")
        with patch("src.campaign.adventure.SolView"), patch("src.UI.menu_keys.load_bindings", return_value={}):
            game = Adventure(Mock(), None, None, None, self.game)
        view = object.__new__(SolView)
        view.canvas = pygame.Surface((1344, 1008))
        view.chart = "Moon", pygame.Surface(MAP.size)
        view.stamp = Mock()
        view.text = Mock()
        game.scan("Autoscan")
        signal = map_point(sol.BASE)
        for offset, visible in ((0, False), (12, True), (SCAN_TICKS - 1, True)):
            game.frame = SCAN_TICKS + offset
            view.map(game)
            self.assertEqual(view.canvas.get_at(signal).r > 100, visible and offset == 12)
        stamps = [c.args[1] for c in view.stamp.call_args_list]
        self.assertEqual(stamps.count(3), 1)
        self.assertEqual(sum(i >= 8 for i in stamps), 3 * len(sol.deposits("Moon")))
        game.frame = 3 * SCAN_TICKS - 1
        view.stamp.reset_mock()
        view.map(game)
        stamps = [c.args[1] for c in view.stamp.call_args_list]
        self.assertEqual(stamps.count(7), 10)
        self.assertIn(3, stamps)
        self.assertEqual(sum(i >= 8 for i in stamps), len(sol.deposits("Moon")))
        game.tick()
        self.assertIsNone(game.scan_started)
        self.assertEqual(game.scan_mask, lander.ALL)

    def test_auto_skip_advances_one_layer_and_locks_focus(self):
        self.game.flight.arrive("Mercury")
        with patch("src.campaign.adventure.SolView"), patch("src.UI.menu_keys.load_bindings", return_value={}):
            game = Adventure(Mock(), None, None, None, self.game)
        for arrow in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP, pygame.K_DOWN):
            self.game.scans.clear()
            game.scan("Autoscan")
            for i, key in enumerate((arrow, pygame.K_SPACE, arrow), 1):
                game.tick()
                game.handle(pygame.event.Event(pygame.MOUSEWHEEL, y=1))
                self.assertEqual(game.actions()[game.focus], "Autoscan")
                game.handle(pygame.event.Event(pygame.KEYDOWN, key=key))
                self.assertEqual(self.game.scans["Mercury"], (1 << i) - 1)
                self.assertEqual(game.scan_started is None, i == 3)
            self.assertEqual(game.actions()[game.focus], "Autoscan")
            self.assertEqual(game.actions()[-1], "Back")
            game.orbit_action("Back")
            self.assertEqual(game.menu, "Scan")
            game.menu = None

    def test_scan_dismissal_consumes_arrows_and_clicks_on_map_and_buttons(self):
        self.game.flight.arrive("Mercury")
        with patch("src.campaign.adventure.SolView"), patch("src.UI.menu_keys.load_bindings", return_value={}):
            game = Adventure(Mock(), None, None, None, self.game)
        game.view.local.side_effect = lambda pos: pos
        game.view.buttons = {"Dispatch": frame.PANEL}
        down = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_DOWN)
        for action in ("Autoscan", "Minerals", "Energy", "Biological"):
            for event in (down, pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=MAP.center),
                          pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=frame.PANEL.center)):
                game.scan(action)
                count = game.scan_mask.bit_count()
                for i in range(count):
                    game.handle(event)
                    self.assertEqual(game.scan_started is None, i == count - 1)
                    self.assertFalse(game.choosing)
                    self.assertEqual(game.actions()[game.focus], action)
                game.handle(down)
                self.assertEqual(game.focus, game.actions().index(action) + 1)

    def test_navigation_browsing_pauses_and_only_commits_on_selection(self):
        with patch("src.campaign.adventure.SolView"), patch("src.UI.menu_keys.load_bindings", return_value={}):
            game = Adventure(Mock(), None, None, None, self.game)
        f = self.game.flight
        f.target = f.selected = "Earth"
        def press(key):
            game.handle(pygame.event.Event(pygame.KEYDOWN, key=key))
        for key in (pygame.K_UP, pygame.K_DOWN, pygame.K_RIGHT):
            press(key)
        self.assertEqual(game.flight_focus, "Mars")
        game.tick()
        self.assertEqual((self.game.ticks, f.target, f.vy), (0, "Earth", 0))
        self.assertFalse(game.held)
        press(pygame.K_ESCAPE)
        press(pygame.K_DOWN)
        self.assertEqual(game.flight_focus, "Earth")
        press(pygame.K_RIGHT)
        press(pygame.K_RETURN)
        self.assertEqual(f.target, "Mars")
        self.assertIsNone(game.menu)
        f.arrive("Mars")
        press(pygame.K_SPACE)
        self.assertEqual(game.menu, "Scan")
        press(pygame.K_UP)
        press(pygame.K_UP)
        press(pygame.K_RETURN)
        self.assertIsNone(f.orbit)


class LanderTests(Isolated):
    def test_ground_hits_use_visible_pixels_and_frame_hotspots(self):
        art = Art(Mock(scale=4))
        def sprite(name, pixel):
            surf = pygame.Surface((12, 12), pygame.SRCALPHA)
            if pixel:
                surf.set_at(pixel, (255, 255, 255, 1))
            art.images[name] = surf
        sprite("hull", (5, 4))
        sprite("visible", (1, 2))
        sprite("empty", None)
        art.frames["graphics.lander"] = [("hull", ("5", "4"))]
        art.frames["graphics.quake"] = [("visible", ("5", "2"))] * 15 + [("empty", ("5", "2"))] * 8
        self.assertFalse(art.hazard_overlap(0, (0, 0), "quake", 14))
        self.assertTrue(art.hazard_overlap(0, (.25, 0), "quake", 14))
        self.game.flight.arrive("Mercury")
        trip = lander.Sortie(self.game, (80, 30), overlap=art.hazard_overlap)
        trip.point = (sol.WIDTH - .25, 30)
        trip.heading = 0
        trip.rng = Mock()
        trip.rng.getrandbits.return_value = 0xffffff
        trip.rng.randrange.return_value = 0
        trip.feedback = ("+5 Iron", 3)
        trip.hazards = [lander.Hazard("quake", (0, 30), 68, age=43)]
        trip.hazards_tick()
        self.assertEqual((trip.crew, trip.damage, trip.sounds), (11, 6, [4]))
        self.assertEqual(trip.feedback, ("+5 Iron", 3))
        for _ in range(25):
            trip.hazards_tick()
        self.assertEqual((trip.crew, trip.hazards), (11, []))

    def test_hazard_timing_and_lightning_do_not_stack_direct_strikes(self):
        self.game.flight.arrive("Venus")
        trip = lander.Sortie(self.game, (30, 30), overlap=Mock(return_value=False))
        self.assertEqual(trip.chances, {"lavaspot": 36, "quake": 0, "lightning": 72})
        trip.rng = Mock()
        trip.rng.getrandbits.return_value = 0xffffff
        trip.rng.randrange.return_value = 0
        trip.hazards = [lander.Hazard("lightning", (0, 0), 12, True) for _ in range(2)]
        trip.hazards_tick(transit=True)
        self.assertEqual(trip.crew, 12)
        trip.hazards_tick()
        self.assertEqual(trip.crew, 11)
        self.assertTrue(all(h.point == trip.point for h in trip.hazards))
        trip.hazards_tick()
        self.assertEqual(trip.crew, 10)
        trip.rng.randrange.return_value = 10
        trip.hazards_tick()
        self.assertEqual(trip.crew, 10)
        trip.hazards = [lander.Hazard("lavaspot", trip.point, 12, age=4)]
        trip.hazards_tick()
        self.assertEqual([h.age for h in trip.hazards], [5, 1])
        trip.rng.randrange.return_value = 99
        for _ in range(8):
            trip.hazards_tick()
        self.assertEqual([h.age for h in trip.hazards], [9])

    def test_storm_cannot_silence_injury_or_explosion(self):
        with (patch("src.campaign.adventure.SolView"), patch("src.UI.menu_keys.load_bindings", return_value={}),
              patch.object(pygame.mixer, "get_init", return_value=True),
              patch.object(pygame.mixer, "get_num_channels", return_value=32),
              patch.object(pygame.mixer, "Channel") as channel):
            game = Adventure(Mock(), None, None, Mock(enabled=True), self.game)
            game.effect = Mock()
            game.effect.return_value.play.return_value = None
            trip = Mock(sounds=[2, 4, 12])
            game.play_effects(trip)
        self.assertEqual([c.args[0] for c in channel.call_args_list], [0, 31])
        self.assertEqual(trip.sounds, [])

    def test_last_casualty_flashes_then_explodes_before_return(self):
        self.game.flight.arrive("Mercury")
        with patch("src.campaign.adventure.SolView"), patch("src.UI.menu_keys.load_bindings", return_value={}):
            g = Adventure(Mock(), None, None, None, self.game)
        g.orbit_action("Launch")
        g.transit = None
        trip = g.sortie
        trip.crew = 1
        trip.chances = dict.fromkeys(trip.chances, 0)
        trip.injure()
        self.assertEqual((trip.sounds, trip.damage, trip.feedback), ([4], 6, None))
        g.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
        self.assertIs(g.sortie, trip)
        effects = []
        def flush(t):
            effects.extend(t.sounds)
            t.sounds.clear()
        g.play_effects = flush
        for _ in range(len(lander.FLASH)):
            g.tick()
        self.assertEqual((effects, trip.death), ([4, 12], 0))
        for _ in range(lander.DEATH_WAIT - 1):
            g.tick()
        self.assertIs(g.sortie, trip)
        g.tick()
        self.assertIsNone(g.sortie)
        self.assertIsNone(g.transit)
        self.assertEqual((self.game.landers, self.game.crew, self.game.ticks), (0, 38, 0))

    def test_report_reveals_by_letter_with_punctuation_delays_and_skip(self):
        report = SurfaceReport("AB, C.\n\nD")
        self.assertTrue(report.update(500))
        self.assertEqual(report.visible, 1)
        self.assertFalse(report.update(549))
        self.assertTrue(report.update(600))
        self.assertEqual(report.visible, 3)
        self.assertFalse(report.update(800))
        self.assertTrue(report.update(1000))
        self.assertFalse(report.complete)
        report.reveal()
        self.assertTrue(report.complete)
        self.assertFalse(report.update(1001))
        self.assertEqual(report.letters[-1], (0, 2, "D"))

    def test_destroyed_deposit_stays_off_map_and_out_of_hold(self):
        s = self.game
        s.flight.arrive("Mercury")
        target = sol.deposits("Mercury")[0]
        trip = lander.Sortie(s, target.point, overlap=Mock(return_value=False))
        trip.point = target.point[0] - 6, target.point[1]
        trip.heading = 4
        for _ in range(4):
            trip.update_shots(True, False)
        self.assertFalse(trip.shots)
        self.assertTrue(trip.impact)
        trip.point = target.point
        trip.collect()
        trip.takeoff()
        self.assertEqual(sum(s.cargo), 0)
        self.assertNotIn(0, dict(lander.remaining(self.reload(), "Mercury")))

    def test_fuel_site_and_landing_guards(self):
        s = self.game
        for name in (*sol.GIANTS, "Earth"):
            s.flight.orbit = name
            self.assertTrue(lander.landing_error(s))
        s.flight.orbit = "Mercury"
        for key, low in (("fuel", 73), ("landers", 0), ("crew", 0)):
            with patch.object(s, key, low), self.assertRaises(ValueError):
                lander.Sortie(s, (0, 0), overlap=Mock(return_value=False))
        self.assertEqual(s.sorties, 0)
        s.fuel = 74
        trip = lander.Sortie(s, (0, 0), overlap=Mock(return_value=False))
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
        trip = lander.Sortie(s, nodes[0].point, overlap=Mock(return_value=False))
        trip.point = nodes[0].point
        trip.collect()
        self.assertEqual((trip.cargo[6], s.cargo[6]), (10, 0))
        trip.takeoff()
        self.assertEqual(trip.notice, "")
        s = self.reload()
        self.assertEqual(s.cargo[6], 10)
        self.assertNotIn(nodes[0], [n for _, n in lander.remaining(s, "Mercury")])
        self.assertIn(nodes[1], [n for _, n in lander.remaining(s, "Mercury")])

    def test_lost_lander_and_replacement(self):
        s = self.game
        s.flight.orbit = "Mercury"
        trip = lander.Sortie(s, (78, 22), overlap=Mock(return_value=True))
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
        trip = lander.Sortie(s, sol.BASE, overlap=Mock(return_value=False))
        trip.point = sol.BASE
        trip.tick()
        self.assertTrue(trip.done and trip.report and s.moonbase_on_ship)
        self.assertEqual((s.fuel, s.crew), (970, 50))
        trip = lander.Sortie(s, sol.BASE, overlap=Mock(return_value=False))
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
    def test_exit_mid_conversation_leaves_manual_save_and_replays_from_first_question(self):
        s = self.game
        s.flight.arrive("Earth")
        s.flight.target = "Starbase"
        s.probe_delivered = s.starbase_visited = True
        s.fuel = 120
        manual = state.save_game(s, slot=1)
        original = manual.read_bytes()
        with patch.object(commander, "Transmission") as tx, patch("src.campaign.adventure.SolView"):
            exchange = tx.return_value.exchange
            def visit(game):
                session = Adventure(Mock(), None, None, None, game)
                for _ in range(600):
                    if session.tick() == "hayes":
                        commander.speak_to_commander(session.content, None, None, None, game)
                        return
                self.fail("Never reached Hayes")

            exchange.side_effect = ["need_fuel_mercury", CampaignExit]
            with self.assertRaises(CampaignExit):
                visit(s)
            self.assertEqual(s.fuel, 620)
            self.assertEqual(state.checkpoints(), [manual])
            restored = state.load_game(manual)
            self.assertEqual((restored.fuel, restored.given_fuel), (120, False))
            exchange.reset_mock()
            exchange.side_effect = ["need_fuel_mercury", "well_go_get_them_now", None]
            visit(restored)
            self.assertEqual(exchange.call_args_list[0].args[0], "DO_YOU_HAVE_RADIO_THIS_TIME")
            self.assertEqual(restored.fuel, 620)
        self.assertEqual(state.checkpoints(), [manual])
        self.assertEqual(manual.read_bytes(), original)

    def test_quitting_during_starbase_trade_restores_unsold_cargo_and_restarts_talk(self):
        s = self.game
        s.stage = "docked"
        s.established = s.day
        s.cargo[6] = 13
        manual = state.save_game(s, slot=1)
        with (patch("src.campaign.adventure.SolView"), patch.object(commander, "Transmission") as tx,
              patch("src.campaign.starbase.service", side_effect=[0, 0, 4])):
            tx.return_value.exchange.side_effect = ["have_minerals", SystemExit]
            with self.assertRaises(SystemExit):
                Adventure(Mock(), None, None, None, s).advance_encounters()
            self.assertEqual(s.resource_units, 104)
            self.assertEqual(state.checkpoints(), [manual])
            restored = state.load_game(manual)
            self.assertEqual((restored.cargo[6], restored.resource_units), (13, 0))
            tx.return_value.exchange.side_effect = ["have_minerals", "goodbye_commander", None]
            Adventure(Mock(), None, None, None, restored).advance_encounters()
            self.assertEqual((restored.resource_units, restored.cargo[6]), (104, 0))
            self.assertEqual(state.checkpoints(), [manual])

    def test_missing_commander_pack_does_not_lose_flight(self):
        s = self.game
        s.flight.arrive("Earth")
        s.flight.arrive("Starbase")
        s.probe_delivered = True
        with (
            patch("src.campaign.adventure.SolView"),
            patch("src.UI.menu_keys.load_bindings", return_value=const.DEFAULT_KEYS),
            patch.object(Adventure, "scene", side_effect=["hayes", CampaignExit]) as scene,
            patch.object(commander, "speak_to_commander", side_effect=ContentError("missing speech")),
        ):
            game = Adventure(Mock(), None, None, None, s)
            with self.assertRaises(CampaignExit):
                game.run()
        self.assertEqual(scene.call_count, 2)
        self.assertFalse(s.starbase_visited)
        self.assertIn("missing speech", game.message)

    def test_keyboard_site_cancel_and_manual_lander_control(self):
        s = self.game
        s.flight.arrive("Mercury")
        with (
            patch("src.campaign.adventure.SolView"),
            patch("src.UI.menu_keys.load_bindings", return_value=const.DEFAULT_KEYS),
        ):
            game = Adventure(Mock(), None, None, None, s)
        def press(key):
            game.handle(pygame.event.Event(pygame.KEYDOWN, key=key))
            game.tick()
            game.handle(pygame.event.Event(pygame.KEYUP, key=key))

        press(pygame.K_UP)
        press(pygame.K_UP)
        press(pygame.K_RETURN)
        start = game.site
        press(pygame.K_LEFT)
        self.assertLess(game.site[0], start[0])
        press(pygame.K_ESCAPE)
        self.assertFalse(game.choosing)
        self.assertEqual(game.actions()[game.focus], "Dispatch")
        self.assertEqual(s.fuel, 1000)
        press(pygame.K_RETURN)
        press(pygame.K_RETURN)
        pos = game.sortie.point
        heading = game.sortie.heading
        game.view.local.side_effect = lambda point: point
        game.view.buttons = {}
        for point in (MAP.center, SURFACE.topleft):
            game.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=point))
            game.tick()
            self.assertEqual((game.sortie.point, game.sortie.heading), (pos, heading))
        press(pygame.K_UP)
        self.assertNotEqual(game.sortie.point, pos)
        press(pygame.K_ESCAPE)
        self.assertEqual((s.ticks, s.fuel, s.crew), (0, 926, 50))
        self.assertEqual(game.actions()[game.focus], "Dispatch")

    def test_stun_bolt_hits_a_lunar_tractor_without_awarding_cargo(self):
        self.game.flight.arrive("Earth")
        self.game.flight.arrive("Moon")
        trip = lander.Sortie(self.game, (100, 35), overlap=Mock(return_value=False))
        trip.point = (100, 35)
        trip.heading = 4
        trip.tractors = {4: (106, 35, 4)}
        for _ in range(6):
            trip.tick(fire=True)
        self.assertFalse(trip.shots)
        self.assertEqual(trip.sounds, [5, 12, 6])
        self.assertEqual(len(trip.blasts), 1)
        self.assertIsNone(trip.impact)
        self.assertEqual(sum(trip.cargo), 0)
        self.assertFalse(trip.tractors)
        trip.takeoff()
        revisit = lander.Sortie(self.reload(), (100, 35), overlap=Mock(return_value=False))
        self.assertEqual(len(revisit.tractors), 9)
        self.assertNotIn(4, revisit.tractors)

    def test_lander_launch_shots_and_return(self):
        self.game.flight.arrive("Earth")
        self.game.flight.arrive("Moon")
        with patch("src.campaign.adventure.SolView"), patch("src.UI.menu_keys.load_bindings", return_value=const.DEFAULT_KEYS):
            game = Adventure(Mock(), None, None, None, self.game)
        game.orbit_action("Launch")
        trip = game.sortie
        trip.heading = 4
        trip.point = (sol.WIDTH - 1, 35)
        trip.tractors.clear()
        sounds = []
        def effects(sortie):
            if 10 in sortie.sounds or 11 in sortie.sounds:
                game.view.draw.assert_not_called()
            sounds.extend(sortie.sounds)
            sortie.sounds.clear()
        game.play_effects = effects
        game.view.controls.events.return_value = []

        def heights():
            game.view.draw.reset_mock()
            with patch("src.campaign.adventure.draw_training_cue"), patch.object(pygame.display, "flip"):
                clock = Mock()
                clock.tick.return_value = 1 / lander.FPS
                game.animate_transit(clock)
            return [c.args[1][1][1] for c in game.view.draw.call_args_list if c.args[1][0] == "surface"]

        descent = heights()
        self.assertGreater(descent[0], 275)
        self.assertEqual(descent[-1], 0)
        for key in (pygame.K_TAB, pygame.K_RCTRL):
            game.handle(pygame.event.Event(pygame.KEYDOWN, key=key))
            game.handle(pygame.event.Event(pygame.KEYUP, key=key))
            game.tick()
            self.assertEqual(trip.shots[0].point, (.5, 35))
            for _ in range(15):
                game.tick()
            self.assertFalse(trip.shots)
        game.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RSHIFT))
        ascent = heights()
        self.assertEqual(ascent[:14], descent[:-15:-1])
        self.assertEqual(sounds, [10, 5, 5, 11])
        self.assertEqual(game.message, "")
        self.assertEqual(self.game.crew, 50)

    def test_play_from_sol_to_ilwrath_handoff(self):
        self.enterContext(patch("src.campaign.adventure.SolView"))
        self.enterContext(patch("src.UI.menu_keys.load_bindings", return_value=const.DEFAULT_KEYS))
        content = Mock()
        content.text.return_value = "#(MOONBASE 1)\nSurface report"
        game = Adventure(content, None, None, None, self.game)
        game.view.local.side_effect = lambda point: point
        game.view.buttons = {}
        s = self.game

        def key(code):
            game.handle(pygame.event.Event(pygame.KEYDOWN, key=code))

        def click_map(x, y):
            game.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1,
                                          pos=(MAP.x + 4*x, MAP.y + 4*y)))

        def fly(target):
            key(pygame.K_DOWN)
            choices, columns = navigation.destination_grid(s.flight)
            here, there = choices.index(game.flight_focus), choices.index(target)
            for _ in range(here % columns):
                key(pygame.K_LEFT)
            rows = there // columns - here // columns
            for _ in range(abs(rows)):
                key(pygame.K_DOWN if rows > 0 else pygame.K_UP)
            for _ in range(there % columns):
                key(pygame.K_RIGHT)
            self.assertEqual(game.flight_focus, target)
            key(pygame.K_RETURN)
            for _ in range(600):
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
            for _ in range(3):
                key(pygame.K_SPACE)
            self.assertEqual(s.scans[s.flight.orbit], lander.ALL)
            fuel = s.fuel
            click_map(*site)
            self.assertEqual(s.fuel, fuel)
            key(pygame.K_RETURN)
            # Place the lander at the chosen site after its randomized drift.
            game.sortie.point = site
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
        self.assertEqual(game.report.text, "Surface report")
        key(pygame.K_RETURN)
        self.assertTrue(game.report.complete)
        key(pygame.K_RETURN)
        key(pygame.K_BACKSPACE)
        fly("Starbase")
        self.assertEqual(talk(s, "base_was_abandoned")[-1], "HERE_COMES_ILWRATH")
        self.assertTrue(self.reload().ilwrath_pending)
        with patch.object(commander, "Transmission") as transmission:
            commander.speak_to_commander(content, None, None, None, self.game)
            transmission.assert_not_called()
        self.assertEqual(s.fuel, 896)
