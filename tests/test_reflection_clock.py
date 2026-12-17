"""Elapsed-time comparisons for the offline D21 trial."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.persistence import atomic_write_json, read_json
from src.training import torch_backend
from src.training.baseline import arena
from src.training.ppo import rollout
from tests.test_enforced_reflection import symmetric_copy
from work.ppo import reflection_clock as clock
from work.ppo.reflection_clock_report import compare_clock


class ClockTests(unittest.TestCase):
    def test_uses_latest_completed_policy_and_stops_at_the_earlier_finish(self):
        times = dict(control=[0., 20., 40.], enforced=[0., 30., 60.])
        scores = dict(control=np.array([[1, 2], [2, 1], [5, 6]]),
                      enforced=np.array([[0, 1], [4, 5], [14, 15]]))
        report = compare_clock(times, scores)
        self.assertEqual([(r["seconds"], r["control"], r["enforced"]) for r in report["matched"]],
                         [(0, 0, 0), (20, 1, 0), (30, 1, 1), (40, 2, 1)])
        self.assertEqual(report["at_stop"]["mean"], -1)
        self.assertEqual(report["at_finish"]["mean"], 9)
        # The last update at exactly 40 s has zero duration in the integral.
        expected = arena.paired_difference([1.5, 1.5], [1., 2.])
        self.assertEqual(report["average"], asdict(expected))

    def test_reporting_budgets_do_not_change_duration_weights(self):
        times = dict(control=[0., 45., 90.], enforced=[0., 15., 75.])
        scores = dict(control=np.array([[0.], [5.], [10.]]),
                      enforced=np.array([[1.], [6.], [9.]]))
        report = compare_clock(times, scores)
        self.assertEqual([r["seconds"] for r in report["matched"]], [0, 15, 30, 45, 60, 75])
        self.assertEqual(report["average"]["base_mean"], 2.)
        self.assertEqual(report["average"]["other_mean"], 5.)
        self.assertEqual(report["at_stop"]["mean"], 4.)


class ResumeTests(unittest.TestCase):
    def test_refuses_a_change_of_evaluation_panel(self):
        with TemporaryDirectory() as temp:
            source, target = Path(temp) / "early", Path(temp) / "late"
            atomic_write_json(source / "settings.json", dict(steps=40, evaluation=[1, 2]))
            atomic_write_json(target / "settings.json", dict(steps=100, evaluation=[3, 4]))
            with self.assertRaisesRegex(ValueError, "identical settings"):
                clock.restore(source, target, {})

    @unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
    def test_extension_matches_continuous_training_and_keeps_both_clocks(self):
        torch = torch_backend.require_torch()
        copy = symmetric_copy()
        obs = np.random.default_rng(8).normal(size=(24, copy.input_size)).astype(np.float16)
        fight = rollout.Fight(obs, np.arange(24), np.ones(24, np.float32),
                              np.zeros(24, np.float32), final_observation=obs[0])

        def update(pool, model, arm, step, path, roster):
            self.assertTrue(path.exists())
            return dict(arm=arm, step=step+1, **asdict(model.update([fight], step)))

        with (TemporaryDirectory() as temp, patch.object(clock.screen, "update", update),
              patch.object(clock.trials, "draw", return_value=[]), patch.object(clock, "log")):
            source, target, full = [Path(temp) / name for name in ("early", "late", "full")]
            for directory, steps in ((source, 4), (target, 5), (full, 5)):
                atomic_write_json(directory / "settings.json", dict(steps=steps, copy=copy.matchup_key(clock.SHIP)))
            clock.train(None, source, copy, "cpu", 4)
            history = read_json(source / "updates.json")
            atomic_write_json(source / "control_4.json", {"cached": True})
            clock.train(None, target, copy, "cpu", 5, source)
            clock.train(None, full, copy, "cpu", 5)
            self.assertEqual(read_json(source / "updates.json"), history)
            self.assertEqual(read_json(target / "control_4.json"), {"cached": True})
            updated = read_json(target / "updates.json")
            self.assertEqual(updated[:8], history)
            self.assertEqual(len(updated), 10)
            for arm in clock.screen.ARMS:
                before, after = [r for r in updated if r["arm"] == arm][-2:]
                self.assertEqual(after["elapsed"], before["elapsed"] + after["wall"])
                states = [torch.load(d / f"{arm}_learner.pt", map_location="cpu", weights_only=True)
                          for d in (full, target)]
                for state in states:
                    self.assertEqual((state["arm"], state["step"]), (arm, 5))
                torch.testing.assert_close(states[0]["model"], states[1]["model"], rtol=0, atol=0)
