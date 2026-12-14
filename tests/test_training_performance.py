"""Small source-only checks for the PPO benchmark. Never launch a panel here."""

from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.training import contracts, pilot_network, torch_backend
from src.training.baseline import arena
from src.training.ppo import rollout
from work.ppo import performance_inputs as inputs
from work.ppo import performance_records as records
from work.ppo import probe_environment, training_performance as runner


class PerformanceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_private_environment_even_on_error(self):
        before = os.environ.copy()
        previous = tempfile.tempdir

        def fail(run, args):
            self.assertEqual(run, self.root / "private")
            self.assertEqual(Path(os.environ["STARAI_DATA_DIR"]), run / "data")
            self.assertEqual(Path(tempfile.gettempdir()), run)
            for name in ("SDL_VIDEODRIVER", "SDL_AUDIODRIVER"):
                self.assertEqual(os.environ[name], "dummy")
            raise RuntimeError("interrupted")

        with (
            patch.object(probe_environment, "OUTPUT", self.root),
            patch.object(runner, "benchmark", fail),
            patch.object(sys, "argv", ["runner", "--panel", "quick", "--run-id", "private"]),
        ):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                runner.main()
            with self.assertRaises(FileExistsError):
                runner.main()
        self.assertEqual(os.environ.copy(), before)
        self.assertEqual(tempfile.tempdir, previous)
        with self.assertRaises(ValueError):
            runner.environment(self.root / ".." / "escape")

    def test_pilots_are_distinct_repeatable_and_nonconstant(self):
        pilot = inputs.fixture_pilot("Orz")
        self.assertEqual(pilot.architecture(), pilot_network.pilot_architecture_metadata())
        self.assertEqual(pilot.matchup_key("Orz"), inputs.fixture_pilot("Orz").matchup_key("Orz"))
        self.assertFalse(np.array_equal(pilot.mean, inputs.fixture_pilot("Yehat").mean))
        self.assertTrue(np.all(np.isfinite(pilot.scale) & (pilot.scale > 0)))
        values = np.random.default_rng(123).normal(size=(16, contracts.OBSERVATION_INPUT_SIZE))
        logits = pilot.logits(values)
        self.assertEqual(logits.dtype, np.float32)
        self.assertGreater(len(set(logits.argmax(axis=1))), 1)

    @unittest.skipUnless(torch_backend.TORCH_AVAILABLE, "ShipTraining needs Torch")
    def test_frozen_panels_replay_in_production_order_and_reject_changes(self):
        # Small arrays keep this a sampler test. ShipTraining must see only private paths.
        self.enterContext(patch.object(pilot_network, "PILOT_HIDDEN_WIDTH", 4))
        self.enterContext(patch.object(tempfile, "tempdir", str(self.root)))
        first, second, third = [self.root / name for name in ("first", "second", "third")]
        for run in (first, second, third):
            run.mkdir()
        fixtures, original, _ = inputs.prepare(first, None)
        _, replay, _ = inputs.prepare(second, fixtures)
        self.assertEqual(original, replay)
        self.assertEqual(len(set(p["arrays"] for p in original["pilots"].values())), 25)
        for name, panel in replay["panels"].items():
            jobs = inputs.replay_jobs(second / "pilots", panel)
            quick = name == "quick"
            opponents = inputs.QUICK_OPPONENTS if quick else contracts.SHIP_TYPE_CATALOG_ORDER
            seeds = [131700] if quick else [131700, 131701, 131702]
            expected = arena.build_matches(inputs.PANELS[name], opponents, seeds)
            self.assertEqual([job.match for job in jobs], expected)
            self.assertEqual(len(jobs), {"quick": 32, "mixed": 900, "empty": 300}[name])
            self.assertEqual(len(panel["pool"]), 0 if name == "empty" else 25)
            for job, row in zip(jobs, panel["rows"], strict=True):
                self.assertEqual(job.frames, 240 if quick else 1200)
                self.assertTrue(Path(job.pilot_path).is_relative_to(second))
                self.assertEqual(job.opponent.original, row["controller"] == "original")
                self.assertEqual(bool(job.opponent.pilot_path), row["controller"] == "neural")
                delayed = rollout.with_training_delays(job.match)
                self.assertEqual(row["delays"], [delayed.ship_perception_delay, delayed.opponent_perception_delay])
                if job.opponent.pilot_path:
                    self.assertTrue(Path(job.opponent.pilot_path).is_relative_to(second))
            kinds = [r["controller"] for r in panel["rows"]]
            if quick:
                self.assertEqual(kinds, (["coded", "original", "neural"] * 11)[:32])
            else:
                self.assertEqual(set(kinds), {"coded", "original"} if name == "empty"
                                 else {"coded", "original", "neural"})
        index = fixtures / "inputs.json"
        replay["panels"]["mixed"]["rows"].reverse()
        index.write_text(json.dumps(replay), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "frozen inputs"):
            inputs.prepare(third, fixtures)
        index.write_text(json.dumps(original), encoding="utf-8")
        inputs.fixture_pilot("Orz").save(fixtures / "Yehat.npz")
        fourth = self.root / "fourth"
        fourth.mkdir()
        with self.assertRaisesRegex(ValueError, "frozen inputs"):
            inputs.prepare(fourth, fixtures)

    def test_results_must_arrive_in_input_order(self):
        class ReversedPool:
            def fly(self, function, jobs, should_abort):
                return [(index, None, {}) for index, _ in reversed(list(jobs))]

        with self.assertRaisesRegex(RuntimeError, "job order"):
            runner.measure(ReversedPool(), [None, None], [{}, {}])

    def test_digest_covers_samples_and_rejects_invalid_shapes(self):
        job = rollout.RolloutJob(arena.ArenaMatch("Orz", "Orz", 131700), "private")
        fight = rollout.Fight(
            observations=np.zeros((2, contracts.OBSERVATION_INPUT_SIZE), np.float16),
            actions=np.array([2, 1], np.int64), rewards=np.zeros(2, np.float32),
            ends=np.array([0, 1], np.float32),
        )
        before = records.fight_record(job, fight)
        self.assertEqual(before["samples"], 2)
        self.assertNotEqual(before, records.fight_record(job, replace(fight, actions=fight.actions[::-1])))
        self.assertNotEqual(before, records.fight_record(job, replace(fight, quiet_cost=0.125)))
        for bad in (replace(fight, observations=fight.observations[:, :-1]),
                    replace(fight, rewards=fight.rewards.astype(np.float64)),
                    replace(fight, ends=np.zeros(2, np.float32))):
            with self.assertRaises(ValueError):
                records.fight_record(job, bad)
