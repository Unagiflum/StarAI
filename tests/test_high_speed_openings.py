"""Opening distribution, paired geometry and challenge eligibility."""

from collections import Counter
from dataclasses import replace
import math
from types import SimpleNamespace
import unittest

import src.const as const
from src.Objects.Ships.catalog import ABILITY_DEFINITIONS
from src.training.baseline import arena
from src.training.ppo import rollout
from work.ppo import challenge


class HighSpeedTests(unittest.TestCase):
    def test_one_fast_side_in_one_fifth_of_eligible_training_openings(self):
        counts = Counter()
        for seed in range(10_000):
            match = rollout.with_training_delays(arena.ArenaMatch("Earthling", "Spathi", seed))
            sides = [
                SimpleNamespace(player=p, name=name, inertia=True, max_thrust=limit,
                                velocity=[0, 0])
                for p, name, limit in ((1, "Earthling", 24), (2, "Spathi", 48))
            ]
            fast = arena._apply_high_speed_start(match, *sides)
            counts[fast] += 1
            for ship in sides:
                speed = math.hypot(*ship.velocity)
                if ship.player == fast:
                    self.assertGreaterEqual(speed, ship.max_thrust * 1.10)
                    self.assertLessEqual(speed, min(ship.max_thrust * 1.75, const.MAX_GRAV_WHIP))
                else:
                    self.assertEqual(speed, 0)
        self.assertAlmostEqual(counts[None] / 10000, .80, delta=.015)
        for p in (1, 2):
            self.assertAlmostEqual(counts[p] / 10000, .10, delta=.015)

    def test_ability_ratings_and_paired_benchmark_openings(self):
        for name, seed, expected in (
            ("Thraddash", 1, ABILITY_DEFINITIONS["ThraddashA2"].reunk_thrust),
            ("Druuge", 17, ABILITY_DEFINITIONS["DruugeA1"].max_recoil),
        ):
            with self.subTest(ship=name):
                match = arena.ArenaMatch(name, "Spathi", seed)
                training = rollout.with_training_delays(match)
                sim, _ = arena.new_arena_battle(training)
                paired, _ = arena.new_arena_battle(replace(training, variant="paired"))
                standard, _ = arena.new_arena_battle(rollout.with_evaluation_delays(match))
                self.assertEqual(sim.high_speed_player, 1)
                self.assertAlmostEqual(math.hypot(*sim.player1.velocity), expected)
                self.assertEqual(paired.player1.velocity, sim.player1.velocity)
                self.assertIsNone(standard.high_speed_player)
                self.assertLessEqual(math.hypot(*standard.player1.velocity), standard.player1.max_thrust)
                self.assertAlmostEqual(
                    math.atan2(*sim.player1.velocity), math.atan2(*standard.player1.velocity)
                )
                self.assertEqual(sim.player2.velocity, standard.player2.velocity)
                self.assertEqual(sim.rng.getstate(), standard.rng.getstate())
                for a, b in ((sim.player1, standard.player1), (sim.player2, standard.player2)):
                    self.assertEqual((a.position, a.heading), (b.position, b.heading))
        self.assertGreater(ABILITY_DEFINITIONS["DruugeA1"].max_recoil, const.MAX_GRAV_WHIP)

    def test_forced_challenge_only_accelerates_requested_eligible_side(self):
        for side in ("ship", "opponent"):
            match = challenge.challenge_match("Arilou", "Druuge", 8, "partial", speed_start=side)
            sim, _ = arena.new_arena_battle(match)
            ordinary, _ = arena.new_arena_battle(replace(match, speed_start="standard"))
            self.assertEqual(sim.player1.velocity, ordinary.player1.velocity)
            if side == "ship":
                self.assertIsNone(sim.high_speed_player)
                self.assertEqual(sim.player2.velocity, ordinary.player2.velocity)
                self.assertIsNone(challenge.compare((match, None, None, None, None, None, None)))
            else:
                self.assertEqual(sim.high_speed_player, 2)
                self.assertAlmostEqual(math.hypot(*sim.player2.velocity), 96)

    def test_close_vux_and_non_inertial_ships_keep_their_opening_speed(self):
        for name in ("Vux", "Arilou", "Slylandro"):
            match = arena.ArenaMatch(name, "Spathi", 1)
            normal, _ = arena.new_arena_battle(match)
            if name == "Vux":
                self.assertEqual(normal.player1.velocity, [0, 0])
            forced, _ = arena.new_arena_battle(replace(match, speed_start="ship"))
            self.assertIsNone(forced.high_speed_player)
            self.assertEqual(forced.player1.velocity, normal.player1.velocity)
            self.assertEqual(forced.player2.velocity, normal.player2.velocity)

    def test_momentum_stays_with_the_survivor_only(self):
        match = arena.ArenaMatch("Earthling", "Druuge", 3, speed_start="opponent")
        sim, _ = arena.new_arena_battle(match)
        sim.world.objects[:] = [sim.player1, sim.player2]
        sim.player2.planet = None
        velocity = list(sim.player2.velocity)
        sim.player1.current_hp = 0
        sim.step()
        self.assertEqual(sim.player2.velocity, velocity)
        self.assertEqual(sim.player1.velocity, [0, 0])
        sim.player2.current_hp = 0
        sim.step()
        self.assertEqual(sim.player2.velocity, [0, 0])
