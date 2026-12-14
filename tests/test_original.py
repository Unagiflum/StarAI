"""Original pilots use current mechanics, Awesome decisions and private RNG."""

import random
import unittest

import src.const as const
from src.Objects.Ships.registry import get_ability_class
from src.training.baseline.observation_view import ObservationView, wrap_degrees
from src.training.contracts import action_for_index
from src.training.observation import encode_observation
from src.training.original import OriginalController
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
