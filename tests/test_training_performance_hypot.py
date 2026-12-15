"""D20 distance probes. The source suite never loads or builds a binary."""

import math
import sys
import unittest
from unittest.mock import patch

from src import const, toroidal
from src.Battle import battle_init, computer_control
from work.ppo import performance_geometry as geometry
from work.ppo import performance_native as native


class DistanceBoundaryTests(unittest.TestCase):
    def test_a_one_ulp_change_can_flip_both_spawn_comparisons(self):
        # Fixed examples from the private Windows C hypot probe. Simulate the
        # rounding explicitly so this also exercises the test on other CPUs.
        first = (0, 0)
        second = (1999.9955511775247, 4.218444038831288)
        point = (5019.920777027356, 4012.7125366435785)
        self.assertEqual(math.dist(first, second), const.SHIP_SPAWN_SEPARATION)
        self.assertEqual(math.dist(point, const.PLANET_POSITION), const.GRAVITY_RANGE)
        for value, allowed in ((2000.0, True), (math.nextafter(2000.0, 0), False)):
            with patch.object(battle_init, "wrapped_distance", return_value=value):
                self.assertEqual(battle_init.validate_ship_positions(first, second), allowed)
        for value, allowed in ((1020.0, False), (math.nextafter(1020.0, math.inf), True)):
            with patch.object(battle_init, "wrapped_distance", return_value=value):
                self.assertEqual(battle_init.validate_ship_position(point), allowed)

    def test_probe_checks_actual_predicates_even_inside_numeric_tolerance(self):
        def shifted(a, b):
            value = math.hypot(*toroidal.wrapped_delta(a, b))
            return math.nextafter(value, math.inf)

        with (patch.object(toroidal, "wrapped_distance", shifted),
              patch.object(battle_init, "wrapped_distance", shifted),
              patch.object(computer_control, "wrapped_distance", shifted)):
            results = geometry.boundary_checks()
        self.assertFalse(geometry.qualifies(dict(max_ulps=1, boundaries=results)))
        for name, item in results.items():
            counts = item["counts"]
            self.assertTrue(all(counts[k] > 0 for k in ("inside", "equal", "outside")))
            self.assertGreater(counts["blocked" if name == "range" else "admitted"], 0)
            self.assertEqual(counts["over_limit"], 0)
            self.assertNotEqual(item["first"]["before"], item["first"]["after"])

    def test_only_distance_is_bound_in_the_private_hypot_mode(self):
        self.assertIs(toroidal.wrapped_distance, battle_init.wrapped_distance)
        self.assertEqual(native.HYPOT.bindings, ("wrapped_distance",))
        if native.HYPOT.name in sys.modules:
            from src.training.ppo import identity

            extension = sys.modules[native.HYPOT.name]
            self.assertIs(toroidal.wrapped_distance, extension.wrapped_distance)
            self.assertEqual(toroidal.wrapped_delta.__module__, "src.toroidal")
            self.assertIn(native.HYPOT.name, identity._overrides())
            for size in (0, -1, math.nan, math.inf):
                with self.assertRaises(ValueError):
                    extension.wrapped_distance((0, 0), (1, 2), size)
            with self.assertRaises(ValueError):
                extension.wrapped_distance((0, 0), (1, math.nan))
        else:
            results = geometry.boundary_checks()
            self.assertTrue(geometry.qualifies(dict(max_ulps=0, boundaries=results)))
            self.assertFalse(geometry.qualifies(dict(max_ulps=3, boundaries=results)))
