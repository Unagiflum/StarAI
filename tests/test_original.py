"""Original pilots use current mechanics, Awesome decisions and private RNG."""

import random
import unittest
from unittest import mock

import src.const as const
from src.Battle.battle import _controller_hud_badges, prepare_battle_ai
from src.Battle.battle_ai import controls_for_action_index
from src.Objects.Ships.catalog import SHIP_DEFINITIONS
from src.Objects.Ships.registry import get_ability_class
from src.configuration import Fleets, FleetsCodec, PlayerFleet, controller_chain
from src.training.baseline.observation_view import ObservationView, wrap_degrees
from src.training.baseline import arena
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER, action_for_index
from src.training.observation import encode_observation
from src.training.original import OriginalController, TACTICS
from src.training.original.cyborg import Frame
from src.training.original.geometry import bearing_after, intercept
from tests.test_baseline_strategy import _simulation


class OriginalTests(unittest.TestCase):
    def fight(self, name, other="Earthling", *, distance=2000):
        self.sim = _simulation(name, other)
        self.me, self.other = self.sim.player1, self.sim.player2
        self.sim.world.objects[:] = [self.me, self.other]
        for ship, y in ((self.me, 3000), (self.other, 3000-distance)):
            ship.position = [3000., float(y)]
            ship.heading = ship.rotation = 0
            ship.velocity = [0., 0.]
            ship.perception_delay_frames = 10
            ship.current_energy = ship.max_energy
        self.pilot = OriginalController(name, seed=0)

    def sample(self):
        return self.pilot.observe(self.me, self.other, game_objects=self.sim.world, frame_id=0)

    def action(self):
        return action_for_index(self.pilot.decide(self.sample()))

    def add(self, name, distance=40):
        obj = get_ability_class(name)(self.other)
        obj.position = [3000., 3000. - distance]
        obj.velocity = [0., 10.]
        self.sim.world.add(obj)
        return obj

    def test_immediate_view_is_local_and_respects_warp(self):
        self.fight("Earthling", "KzerZa")
        self.add("KzerZaA1")
        original = ObservationView(self.sample())
        ordinary = ObservationView(encode_observation(
            self.me, self.other, game_objects=self.sim.world, frame_id=0))
        self.assertEqual((original.perception_delay, ordinary.perception_delay), (0, 10))
        self.assertEqual((len(original.enemy_objects), len(ordinary.enemy_objects)), (1, 0))
        self.assertTrue(self.action().a2)
        self.other.entry_frames_left = const.ENTRY_REVEAL_FRAMES_LEFT + 1
        self.assertIsNone(ObservationView(self.sample()).enemy)
        self.assertIsNone(ObservationView(self.sample()).enemy_ship_type)

    def test_wrap_lead_and_swept_hits(self):
        self.assertEqual(intercept(25, 0, -80, 0, 5, 2), 1)
        self.assertEqual(intercept(85, 0, -40, 0, 5, 2), 2)
        self.assertGreater(intercept(85, 0, -40, 0, 5, 1), 2)
        self.fight("Spathi", distance=3900)
        self.other.velocity = [0, -30]
        target = ObservationView(self.sample()).enemy
        self.assertAlmostEqual(wrap_degrees(bearing_after(target, 5, 0)), 180)

    def test_fine_turn_and_rear_missile(self):
        self.fight("Spathi", distance=300)
        self.other.position[0] += 30
        frame = Frame("Spathi", ObservationView(self.sample()), random.Random(4))
        frame.steer(frame.enemy.bearing)
        self.assertEqual(frame.turn, 1)
        self.assertAlmostEqual(frame.rotation, 360 / 64)
        self.other.position = [3000, 3300]
        self.assertTrue(self.action().a2)

    def test_fire_on_the_tick_the_actual_cooldown_expires(self):
        self.fight("Earthling", "Mycon", distance=600)
        self.me.action1_timer = 2
        wait = self.action()
        self.assertFalse(wait.a1)
        self.sim.step(actions={1: wait})
        self.assertEqual(self.me.action1_timer, 1)
        launch = self.action()
        self.assertTrue(launch.a1)
        self.sim.step(actions={1: launch})
        self.assertTrue(any(obj.name == "EarthlingA1" for obj in self.sim.world.objects))
        self.assertGreater(self.me.action1_timer, 1)

    def test_special_and_combined_readiness_follow_their_own_timers(self):
        self.fight("Syreen", distance=400)
        self.me.action2_timer = 2
        self.assertFalse(self.action().a2)
        self.me.action2_timer = 1
        self.assertTrue(self.action().a2)
        self.fight("Orz", "Druuge")
        self.me.action3_timer = 2
        self.assertFalse(self.action().a2)
        self.me.action3_timer = 1
        launch = self.action()
        self.assertTrue(launch.a1 and launch.a2)
        self.sim.step(actions={1: launch})
        self.assertEqual(len(self.me.active_marines), 1)

    def test_orz_launches_and_respects_point_defense(self):
        self.fight("Orz", "Druuge")
        action = self.action()
        self.assertTrue(action.a1 and action.a2)
        self.fight("Orz", "Earthling")
        self.me.turret.relative_heading = 2
        action = self.action()
        self.assertTrue(action.a2 and action.turn_left)
        self.assertFalse(action.a1)

    def test_private_draws_and_marine_contact(self):
        for name in ("Utwig", "Yehat"):
            self.fight(name, "Orz")
            marine = self.add("OrzA3")
            marine.mode = marine.OUTBOUND
            state = self.sim.rng.getstate()
            outcomes = [self.action().a2 for _ in range(24)]
            self.assertEqual(set(outcomes), {False, True})
            self.pilot = OriginalController(name, seed=0)
            self.assertEqual(outcomes, [self.action().a2 for _ in range(24)])
            self.assertEqual(self.sim.rng.getstate(), state)
            for marine.mode in (marine.RETURNING, marine.BOARDED):
                self.assertFalse(any(self.action().a2 for _ in range(12)))

    def test_planet_protection_and_no_incompatible_fire(self):
        for name in ("Utwig", "Yehat"):
            self.fight(name, distance=500)
            self.sim.world.add(self.me.planet)
            self.me.planet.position = [3000., 2800.]
            self.me.velocity = [0., -24.]
            self.me.current_energy = self.me.a2_cost
            action = self.action()
            self.assertTrue(action.a2)
            self.assertFalse(action.a1)

    def test_bypass_projectiles_do_not_spend_battery(self):
        for foe in ("Melnorme", "Vux", "Chenjesu"):
            self.fight("Utwig", foe)
            self.add(foe + "A2")
            self.assertFalse(self.action().a2)

    def test_catalog_and_seeded_arena_both_sides(self):
        self.assertEqual(set(TACTICS), set(SHIP_TYPE_CATALOG_ORDER))

        def fly(delay):
            match = arena.ArenaMatch("Arilou", "Yehat", 42,
                                     ship_perception_delay=delay, opponent_perception_delay=delay)
            return arena.run_match(match, frames=180, controllers={
                1: OriginalController(match.ship, 1), 2: OriginalController(match.opponent, 2),
            })

        self.assertEqual(fly(0), fly(10))

    def test_launch_transform_and_defense_choices(self):
        # Typical standing starts, guns forward. Each pair straddles a
        # UQM special trigger, including point defense and crew immunity.
        for ship, foe, yes, no in (
            ("Shofixti", "Vux", 200, 900), ("Syreen", "Mycon", 500, 1300),
            ("Ilwrath", "Utwig", 1800, 200), ("Chmmr", "Pkunk", 1600, 400),
            ("ZoqFotPik", "Vux", 180, 500), ("Mmrnmrhm", "Earthling", 1800, 300),
        ):
            for distance, expected in ((yes, True), (no, False)):
                with self.subTest(ship=ship, distance=distance):
                    self.fight(ship, foe, distance=distance)
                    self.assertEqual(self.action().a2, expected)
        self.fight("Syreen", "Slylandro", distance=300)
        self.assertFalse(self.action().a2)
        for ship in ("KzerZa", "Androsynth"):
            self.fight(ship, "Druuge")
            self.assertTrue(self.action().a2)
        self.fight("KzerZa", "Earthling")
        self.assertFalse(self.action().a2)

    def test_energy_specials_and_movement(self):
        self.fight("Pkunk")
        self.assertFalse(self.action().a2)
        self.me.current_energy -= 1
        self.assertTrue(self.action().a2)
        self.fight("Druuge", distance=500)
        self.me.current_energy = 0
        self.assertTrue(self.action().a2)
        self.me.current_hp = 1
        self.assertFalse(self.action().a2)
        self.fight("Mycon")
        self.me.current_hp -= 1
        self.assertTrue(self.action().a2)
        self.fight("Supox", distance=400)
        self.other.rotation = 180
        self.other.heading = 32
        a = self.action()
        self.assertTrue(a.a1 and a.a2 and a.thrust)
        self.fight("Thraddash", distance=1600)
        a = self.action()
        self.assertTrue(a.a2 and not a.thrust)
        self.fight("Umgah", distance=-400)
        self.assertTrue(self.action().a2)
        self.fight("Vux", distance=400)
        self.other.position[0] += 100
        self.assertTrue(self.action().a2)

    def test_real_hold_and_release(self):
        for name in ("Melnorme", "Chenjesu", "KohrAh"):
            with self.subTest(name=name):
                self.fight(name, "Mycon", distance=1100)
                self.sim._update_tracking_lists()
                action = self.action()
                self.assertTrue(action.a1)
                self.sim.step(actions={1: action})
                if name == "Melnorme":
                    self.assertFalse(self.action().a1)
                else:
                    self.assertTrue(self.action().a1)
                    self.other.position[0] += 1500
                    self.assertFalse(self.action().a1)
                self.pilot.reset()
                self.assertEqual(self.pilot.memory.saw_ticks, 0)

    def test_probe_and_arilou(self):
        self.fight("Slylandro", distance=600)
        a = self.action()
        self.assertTrue(a.a1 and not a.thrust)
        self.fight("Arilou", "KzerZa")
        self.add("KzerZaA1")
        actions = [self.action() for _ in range(32)]
        self.assertIn(16, {a.mask for a in actions})
        self.assertTrue(any(a.thrust for a in actions))


class OriginalBattleTests(unittest.TestCase):
    def test_choice_round_trip_and_fallbacks(self):
        codec = FleetsCodec(SHIP_DEFINITIONS)
        fleets = Fleets(PlayerFleet(("Orz",), "original"), PlayerFleet(("Utwig",), "original"))
        self.assertEqual(codec.decode(codec.encode(fleets)), fleets)
        self.assertEqual(controller_chain("original"), ("original",))
        self.assertEqual(controller_chain("user"), ("user", "default", "coded"))

    def test_both_sides_without_inference_match_seeded_arena_decisions(self):
        match = arena.ArenaMatch("Utwig", "Arilou", 321, ship_perception_delay=10)
        sim, _ = arena.new_arena_battle(match)
        manager = prepare_battle_ai({1: "original", 2: "original"}, model_inference_available=False)
        manager.bind_round(sim)
        self.assertEqual(manager.pilot_sources(), ())
        pilots = {i: OriginalController.for_player(ship, arena._battle_key(match), i)
                  for i, ship in enumerate((match.ship, match.opponent), 1)}
        for _ in range(100):
            state = sim.rng.getstate()
            actions = manager.actions_for_frame(sim)
            self.assertEqual(state, sim.rng.getstate())
            for i, me, other in ((1, sim.player1, sim.player2), (2, sim.player2, sim.player1)):
                pilot = pilots[i]
                sample = pilot.observe(me, other, game_objects=sim.world, frame_id=sim.frame_id)
                self.assertEqual(actions[i], controls_for_action_index(pilot.decide(sample)))
                self.assertEqual(_controller_hud_badges(manager)[i].kind, "original")
            sim.step(actions=actions)

    def test_original_failure_shows_coded_and_restores_normal_delay(self):
        sim = _simulation("Yehat", "Mycon")
        sim.player1.perception_delay_frames = 9
        manager = prepare_battle_ai({1: "original"}, model_inference_available=False)
        manager.bind_round(sim)
        self.assertEqual(manager.label_for_player(1), "Original")
        with mock.patch.object(OriginalController, "decide", side_effect=ValueError):
            manager.actions_for_frame(sim)
        self.assertEqual(_controller_hud_badges(manager)[1].kind, "coded")
        self.assertEqual(const.perception_delay_for(sim.player1), 9)
