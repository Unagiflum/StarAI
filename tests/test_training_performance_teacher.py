"""Acceptance checks for the private numerical teacher comparison."""

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.training import torch_backend
from src.training.ppo import learner, rollout
from test_pilot_network import random_pilot
from work.ppo import performance_teacher as probe
from work.ppo import performance_update as update
from work.ppo.performance_learning import learner_hashes


class ComparisonTests(unittest.TestCase):
    def test_unbalanced_subsets_keep_cell_weights_and_count_tick_zero(self):
        from work.ppo.performance_teacher_flights import summarize

        def pair(net, tick):
            return dict(direct=dict(dealt=3, taken=2), cache=dict(dealt=2 + net, taken=1),
                        first=None if tick is None else dict(tick=tick))

        rows = [dict(cell=["weak", "weak"])] * 2 + [dict(cell=["strong", "weak"])]
        results = [pair(0, None), pair(-2, 0), pair(1, 10)]
        summary = summarize(rows, results)
        self.assertEqual(summary["diverged"], 2)
        self.assertEqual(summary["median_tick"], 5)
        self.assertEqual(summary["net_change"], -1 / 3)
        self.assertEqual(summary["equal_cell_change"], 0)
        with self.assertRaises(ValueError):
            summarize(rows, results[:2])

    def test_first_draw_matches_two_independent_rollouts(self):
        from dataclasses import replace
        from src.training.baseline import arena
        from work.ppo import performance_records as records
        from work.ppo.performance_teacher_flights import paired_fights

        original = random_pilot(4)
        pilots = {"a": original, "b": replace(original, layers=random_pilot(5).layers)}
        match = arena.ArenaMatch("Yehat", "Orz", 131700)
        a, b = (rollout.RolloutJob(match, name, frames=24) for name in pilots)
        with patch.object(rollout, "load_pilot", side_effect=pilots.get):
            self.assertIsNone(paired_fights((a, a))["first"])
            result = paired_fights((a, b))
            direct, other = rollout.rollout(a), rollout.rollout(b)
        self.assertEqual(result["direct"]["digest"], records.fight_record(a, direct)["digest"])
        self.assertEqual(result["cache"]["digest"], records.fight_record(b, other)["digest"])
        row = result["first"]["row"]
        np.testing.assert_array_equal(direct.actions[:row], other.actions[:row])
        self.assertNotEqual(direct.actions[row], other.actions[row])
        self.assertGreaterEqual(result["first"]["direct_margin"], 0)
        self.assertGreaterEqual(result["first"]["cache_margin"], 0)

    def test_action_bias_is_weighted_by_rows_and_not_cancelled_across_actions(self):
        shadow = probe.Shadow()
        for n, sign in ((3, 1), (1, -1)):
            reference = np.full((n, 2), 0.5, dtype=np.float32)
            actual = reference + sign * np.array([2**-20, -(2**-20)], np.float32)
            shadow.compare(np.log(actual), np.log(reference), actual, reference)
        report = shadow.summary()
        self.assertEqual(report["probability"]["action_bias"], [2**-21, -(2**-21)])
        self.assertEqual(report["probability"]["bias"], 0)
        self.assertEqual(report["violations"], 0)
        self.assertFalse(report["bounded"])
        self.assertEqual(report["top_changes"], 1)
        self.assertEqual(report["largest_log_margin"], 0)

    def test_large_or_invalid_individual_errors_cannot_average_out(self):
        shadow = probe.Shadow()
        zero = np.zeros((2, 2), dtype=np.float32)
        delta = np.array([[-0.001, 0.001], [0.001, -0.001]], dtype=np.float32)
        shadow.compare(delta, zero, zero, zero)
        shadow.compare(zero, zero, delta, zero)
        report = shadow.summary()
        self.assertFalse(report["bounded"])
        self.assertEqual(report["violations"], 8)
        self.assertEqual(report["log"]["changed"], 4)
        self.assertAlmostEqual(report["log"]["p99"], 0.001)
        self.assertAlmostEqual(report["probability"]["rms"], 0.001 / np.sqrt(2))
        for bad in (zero + np.inf, zero + np.nan, zero[:1]):
            with self.assertRaises(ValueError):
                shadow.compare(zero, zero, bad, zero)

    def test_only_downstream_policy_results_can_change_between_modes(self):
        output = dict(stats=dict(approximate_kl=0.01, strayed=0.2, samples=6),
                      hashes=dict(policy="A", policy_optimizer="B", critic="C", teacher="D",
                                  critic_optimizer="E"), fights="F", scores={"pilot": 1})
        changed = copy.deepcopy(output)
        changed["hashes"].update(policy="P", policy_optimizer="O")
        changed["stats"].update(approximate_kl=0.009, strayed=0.199)
        self.assertEqual(probe.invariant(changed), probe.invariant(output))
        for key, attr in (("hashes", "critic"), ("hashes", "teacher"), ("hashes", "critic_optimizer"),
                          ("stats", "samples"), ("scores", "pilot")):
            other = copy.deepcopy(changed)
            other[key][attr] = None
            self.assertNotEqual(probe.invariant(other), probe.invariant(output))
        self.assertNotEqual(probe.invariant(dict(changed, fights="X")), probe.invariant(output))
        self.assertEqual(output["hashes"]["policy"], "A")

    @unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
    def test_shadow_preserves_cache_replay_and_never_reuses_a_previous_updates_rows(self):
        pilot = random_pilot(input_size=9)
        first = learner.PPOLearner(pilot, device="cpu", seed=19)
        second = learner.PPOLearner(pilot, device="cpu", seed=19)
        rng = np.random.default_rng(4)
        shadow = probe.Shadow()
        with (tempfile.TemporaryDirectory() as directory,
              patch.multiple(learner, MINIBATCH=4, EPOCHS=3, KL_STOP=1.0)):
            method = update.cached_update(Path(directory))
            for i in (3, 4):
                # Exclude the final unbootstrapped sample and retain a short minibatch.
                fight = rollout.Fight(rng.normal(size=(8, 9)).astype(np.float16), np.arange(8, dtype=np.int64),
                                      rng.normal(size=8).astype(np.float32), np.zeros(8, np.float32))
                with patch.object(first.teacher, "logits_from_standardized",
                                  wraps=first.teacher.logits_from_standardized) as teacher:
                    expected = method(first, [fight], i)
                    self.assertEqual(teacher.call_count, 2)
                with update.observe_lines(method, {"distance =": "teacher"}, shadow.observe):
                    actual = method(second, [fight], i)
                self.assertEqual(expected, actual)
                self.assertEqual(learner_hashes(first.state_dict()), learner_hashes(second.state_dict()))
        report = shadow.summary()
        self.assertEqual(report["batches"], 12)
        self.assertEqual(report["probability"]["values"], 2 * 7 * 3 * 24)
        self.assertTrue(report["bounded"])
