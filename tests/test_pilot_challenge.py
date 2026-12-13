"""A paired challenge uses the same opening and an unrevealed lineup."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from src.training.baseline import arena
from src.training.baseline.controller import BaselineController
from src.training.model_registry import PilotRepository
from src.training.ppo import rollout
from work.ppo import challenge


class ChallengeTests(unittest.TestCase):
    def test_opening_has_the_requested_impairments_and_no_future_identity(self):
        match = challenge.challenge_match("Utwig", "Mycon", 3, "impaired")
        self.assertEqual(match, challenge.challenge_match("Utwig", "Mycon", 3, "impaired"))
        self.assertEqual(set((match.opponent, *match.opponent_successors)), set(challenge.SHIPS))
        sim, _ = arena.new_arena_battle(match)
        self.assertEqual(sim.player1.current_hp, 10)
        self.assertEqual(sim.player1.current_energy, round(10 * .25))
        self.assertEqual(sim.player1.limpets_attached, 2)
        self.assertEqual(sim.player2.current_hp, 16)
        self.assertEqual(sim.player2.current_energy, 30)
        self.assertEqual(sim.player2.perception_delay_frames, 0)
        self.assertGreater(sim.player1.perception_delay_frames, 0)
        swapped, _ = arena.new_arena_battle(replace(match, opponent_successors=()))
        for p in (1, 2):
            np.testing.assert_array_equal(rollout.observe(sim, p), rollout.observe(swapped, p))
        changed, _ = arena.new_arena_battle(replace(match, seed=4))
        self.assertNotEqual(sim.player1.position, changed.player1.position)

    def test_permanent_replacements_rotate_controllers_and_preserve_the_viewer(self):
        match = replace(challenge.challenge_match("Mycon", "Vux", 6, "advantage"),
                        opponent_successors=("Chmmr", "Druuge"))
        opponents, seen = [], []

        def factory(name):
            opponents.append(name)
            return BaselineController(name)

        def step(sim):
            if sim.frame_id and len(seen) < len(opponents) < 4:
                seen.append((sim.player1, sim.player2.name, sim.player2.limpets_attached))
                sim.player2.current_hp = 0

        arena.run_match(match, frames=350, opponent_factory=factory, on_step=step,
                        stop=lambda: len(opponents) >= 4)
        self.assertEqual(opponents, ["Vux", "Chmmr", "Druuge", "Vux"])
        self.assertTrue(all(p is seen[0][0] and n == 2 for p, _, n in seen))
        with self.assertRaisesRegex(ValueError, "opponent_factory"):
            arena.run_match(match, frames=1, controllers={2: BaselineController("Vux")})

    def test_natural_rebirth_does_not_consume_a_successor(self):
        match = challenge.challenge_match("Earthling", "Pkunk", 5, "partial")
        sim, _ = arena.new_arena_battle(match, rebirth=True)
        bird = sim.player2
        with mock.patch.object(sim, "_attempt_rebirth", return_value=True):
            bird.current_hp = 0
            sim.step(actions={})
        self.assertTrue(sim.training_ship_absent(2))
        self.assertIs(sim.player2, bird)
        for _ in range(500):
            sim.step(actions={})
            if not sim.training_ship_absent(2):
                break
        self.assertFalse(sim.training_ship_absent(2))
        self.assertIs(sim.player2, bird)
        with mock.patch.object(sim, "_attempt_rebirth", return_value=False):
            bird.current_hp = 0
            sim.step(actions={})
        self.assertEqual(sim.player2.name, match.opponent_successors[0])

    def test_missing_pilot_fallback_is_explicit_and_only_for_opponents(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            repo = PilotRepository(root / "old", root / "new")
            keys = challenge.freeze(root, repo, "Yehat", "coded", "coded", ["default"])
            self.assertEqual(keys["default"], dict.fromkeys(challenge.SHIPS, "coded"))
            with self.assertRaisesRegex(ValueError, "No user pilot"):
                challenge.freeze(root, repo, "Yehat", "coded", "user", ["default"])

    def test_repeated_starts_do_not_inflate_the_paired_sample_size(self):
        pairs = []
        with mock.patch.object(challenge, "FRAMES", 3):
            for seed in (5, 6):
                for profile in challenge.PROFILES:
                    match = challenge.challenge_match("Mycon", "Vux", seed, profile)
                    pairs.append(challenge.compare((
                        match, None, "coded", "coded", "coded", profile,
                        dict.fromkeys(challenge.SHIPS, "coded"),
                    )))
        data = challenge.report(pairs)
        json.dumps(data, allow_nan=False)
        self.assertEqual(len(data["starts"]), 6)
        self.assertEqual(data["overall"]["paired_output"]["count"], 2)
        self.assertEqual(data["overall"]["paired_output"]["mean"], 0)
        self.assertIsNone(challenge.stats(pairs[:3])["paired_output"]["low"])
        self.assertEqual(set(data["by_profile"]), set(challenge.PROFILES))
