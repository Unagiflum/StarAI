"""Exercise the Python control and any already loaded private precision probes."""

import math
import sys
import unittest
from unittest.mock import patch

import numpy as np

from src import const
from src.Battle.collision_geometry import segment_circle_intercept
from src.Objects.Ships.KzerZa.A1.KzerZaA1 import KzerZaA1
from src.training import contracts as c, observation, original
from src.training.baseline.controller import BaselineController
from src.training.baseline.observation_view import ObservationView, bearing_of
from src.training.ppo import rollout
from tests.test_shield_timing import battle, fighter
from tests.test_training_observation import _ship
from work.ppo import performance_native as native, performance_precision as precision
from work.ppo.performance_arrays import example
from work.ppo.performance_projection import Python


def slot_writers():
    yield "python", observation._encode_object_slot
    if native.PRECISION.name in sys.modules:
        for mode in precision.MODES:
            yield mode, precision.Projection(sys.modules[native.PRECISION.name], mode).slot


class PrecisionTests(unittest.TestCase):
    def test_seed_533074_and_both_sides_of_each_gravity_threshold(self):
        rows = precision.boundaries()
        result = precision.integrate(rows, 1)[0]
        x, y, vx, vy, first, second = result[0]
        self.assertEqual((first, second), (3, 3))
        self.assertAlmostEqual(math.dist([x, y], const.PLANET_POSITION), 1019.5)
        self.assertAlmostEqual(math.hypot(vx, vy), 1.)
        self.assertEqual(result[1:7, 4].tolist(), [3, 3, 2, 1, 3, 3])
        self.assertEqual(result[7, 4:].tolist(), [2, 2])
        self.assertEqual(result[-1, 4:].tolist(), [1, 1])
        # Even wide arithmetic cannot recover information lost on input.
        rounded = precision.integrate(np.array(rows, np.float32).tolist(), 1)[0]
        report = precision.compare(result, rounded, precision.MOTION, motion=True)
        self.assertEqual(report["first_excess"]["row"], 3)
        self.assertEqual(rounded[7, 4:].tolist(), [2, 3])

    def test_wrapped_position_error_velocity_and_discrete_thresholds(self):
        a = np.array([[7999.999, 0.002, 0., 1., 3, 3]])
        b = np.array([[0.002, 7999.999, 0.001, 0.998, 3, 2]])
        result = precision.compare(a, b, precision.MOTION, motion=True)
        self.assertAlmostEqual(result["fields"]["x"]["bias"], .003)
        self.assertAlmostEqual(result["fields"]["y"]["bias"], -.003)
        self.assertEqual(result["excess"], 2)
        self.assertEqual(result["first_excess"]["field"], "vy")

    def test_near_zero_direction_and_circular_error_around_pi(self):
        before = np.zeros((2, c.OBJECT_SLOT_SIZE))
        before[:, 0] = 1
        before[:, 3:5] = [1e-10, -1.]
        after = before.copy()
        after[0, 3] *= -1
        after[1, 1] = 1e-15
        result = precision.compare(before, after, c.OBJECT_SLOT_FIELDS)
        self.assertAlmostEqual(result["fields"]["radians"]["maximum"], 2e-10, delta=1e-15)
        self.assertEqual(result["excess"], 1)
        self.assertEqual(result["first_excess"]["field"], "expires")
        policy = precision.compare(before, after, c.OBJECT_SLOT_FIELDS, standardized=True)
        self.assertNotIn("radians", policy["fields"])

    def test_nonfinite_and_missing_data_never_pass_the_error_screen(self):
        expected = np.ones((2, 1))
        for value in (np.nan, np.inf, -np.inf):
            for a, b in ((expected, expected * value), (expected * value, expected)):
                with self.assertRaises(ValueError):
                    precision.compare(a, b, ["x"])
        for invalid in (expected[:0], expected[0], expected[:, :0]):
            with self.assertRaises(ValueError):
                precision.compare(expected, invalid, ["x"])

    def test_tangency_near_far_seam_is_a_false_contact_if_positions_narrow(self):
        def contact(y):
            return segment_circle_intercept((7980., 7000.), (8000., 7000.), (7990., y), 5.)

        self.assertIsNotNone(contact(7004.9999))
        self.assertEqual(contact(7005.), [7990., 7000.])
        self.assertIsNone(contact(7005.0001))
        self.assertEqual(contact(float(np.float32(7005.0001))), [7990., 7000.])

    def test_chmmr_stationary_enemy_velocity_must_cancel_before_bearing(self):
        # Quick job 7, seed 131700, weak/weak, first split at tick 94.
        viewer = _ship("Chmmr", player=2, position=[801.2105209981208, 6852.123606335349],
                       velocity=[-32.290800421237535, -13.502007560204], rotation=309.375,
                       action1_timer=0, action2_timer=0)
        enemy = _ship("Yehat", player=1, position=[298., 533.], velocity=[0., 0.])
        for mode, writer in slot_writers():
            with patch.object(observation, "_encode_object_slot", writer):
                values = original.OriginalController.observe(viewer, enemy, game_objects=[viewer, enemy])
            view = ObservationView(values)
            target = bearing_of(view.me.velocity_forward + view.enemy.velocity_forward,
                                view.me.velocity_right + view.enemy.velocity_right)
            command = c.action_for_index(original.OriginalController("Chmmr", 131700).decide(values))
            if mode in ("mixed", "single"):
                self.assertGreater(target, 90.)
                self.assertFalse(command.a2)
            else:
                self.assertEqual(target, 0.)
                self.assertTrue(command.a2)

    def test_long_subpixel_integration_and_negative_wrap(self):
        rows = [(7999., 0., 0.0001, -0.0001, 0., 0., -1., 0.)]
        result = precision.integrate(rows, precision.TICKS)
        self.assertAlmostEqual(result[-1, 0, 0], 7999.48, places=7)
        self.assertAlmostEqual(result[-1, 0, 1], 7999.52, places=7)
        self.assertEqual(np.float32(7999.0001), np.float32(7999.))

    def test_utwig_one_point_survives_float32_read_in_both_player_slots(self):
        for _, writer in slot_writers():
            for player in (1, 2):
                sim, me, carrier, _ = battle("Utwig", player=player)
                me.current_energy = 1
                carrier.position = [3000., 2200.]
                fighter(sim, carrier, timer=1)
                with patch.object(observation, "_encode_object_slot", writer):
                    values = rollout.observe(sim, player)
                self.assertEqual(values.dtype, np.float32)
                self.assertLess(ObservationView(values).me.battery, 1.)
                action = c.action_for_index(BaselineController("Utwig").decide(values))
                self.assertTrue(action.a2)
                self.assertFalse(action.a1)
                self.assertEqual(me.current_energy, 1)

    def test_expiry_uses_integer_ticks_while_observation_reports_seconds(self):
        for _, writer in slot_writers():
            _, _, carrier, _ = battle()
            obj = KzerZaA1(carrier)
            obj.expiration_timer = 2
            for remaining in (1, 0):
                self.assertEqual(obj.update(), remaining > 0)
                self.assertIs(type(obj.expiration_timer), int)
                own = observation._object_slot_own(obj)
                values = writer(obj, (0., 0.), (0., 0.), 0., observation._ship_axes(0.), 1., own)
                self.assertEqual(values[:2], [1., 1.])
                self.assertAlmostEqual(values[2] * const.FPS, remaining)


if native.PRECISION.name in sys.modules:
    extension = sys.modules[native.PRECISION.name]

    class NativePrecisionTests(unittest.TestCase):
        def test_all_modes_preserve_ties_empty_rows_and_inverse_distance_cap(self):
            for mode in precision.MODES:
                writer = precision.Projection(extension, mode)
                for count in (38, 1, 8, 0, 17):
                    frame = example(count, 3)
                    expected = Python().encode(frame)
                    actual = writer.encode(frame)
                    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
                    self.assertEqual(sum(actual[c.OBJECT_SLOT_OFFSET:c.CONTEXT_OFFSET:c.OBJECT_SLOT_SIZE]), count)
                self.assertEqual(writer.buffer.inputs.dtype, precision.MODES[mode][0])
                self.assertEqual(writer.buffer.raw.dtype, precision.MODES[mode][1])
                self.assertEqual(writer.buffer.stored.dtype, precision.MODES[mode][0])

        def test_invalid_buffers_nonfinite_values_and_zero_scale(self):
            for mode in precision.MODES:
                for motion in (False, True):
                    buf = precision.Buffer(extension, mode, 2, motion=motion)
                    buf.inputs.fill(1)
                    for value in (math.inf, -math.inf, math.nan):
                        buf.inputs[1, 0] = value
                        with self.assertRaises(ValueError):
                            buf.compute(2)
                    buf.inputs[1, 0] = 1
                    buf.inputs[0, 6 if motion else 16] = 0
                    with self.assertRaises(ValueError):
                        buf.compute(2)
                    with self.assertRaises(ValueError):
                        buf.kernel(buf.inputs, buf.raw[:1], *buf.args)
                    self.assertEqual(buf.compute(0).shape, (0, buf.raw.shape[1]))

        def test_wide_motion_matches_python_and_narrow_modes_flip_outer_and_inner_tests(self):
            rows = precision.boundaries()
            expected = precision.integrate(rows, 1)[0]
            for mode in precision.MODES:
                buf = precision.Buffer(extension, mode, len(rows), motion=True)
                buf.inputs[:] = rows
                actual = buf.compute(len(rows))
                if mode == "double":
                    np.testing.assert_array_equal(actual, expected)
                else:
                    self.assertEqual(actual[3, 4], 3)
                    self.assertEqual(actual[4, 4], 3)
                    self.assertEqual(actual[7, 5], 3)
                    self.assertEqual(actual[0, 4:].tolist(), [3, 3])
