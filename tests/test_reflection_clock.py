"""Elapsed-time comparisons for the offline D21 trial."""

from dataclasses import asdict
import unittest

import numpy as np

from src.training.baseline import arena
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
