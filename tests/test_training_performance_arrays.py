"""Source-only slot checks. The benchmark alone imports Numba and compiles the JIT."""

import math
import sys
import unittest

import numpy as np

from src.training import contracts as c
from work.ppo import performance_arrays as benchmark, performance_native as native
from work.ppo import performance_projection as projection


def candidates():
    yield projection.Arrays(projection.vectorized)
    yield projection.Arrays(projection.serial)
    if native.SLOTS.name in sys.modules:
        yield projection.Cython(sys.modules[native.SLOTS.name])


class ProjectionTests(unittest.TestCase):
    def test_all_occupancies_both_seams_and_tied_keys(self):
        samples = [benchmark.example(n, i) for n in range(c.OBJECT_SLOT_COUNT + 1) for i in range(4)]
        reference = np.asarray([projection.Python().encode(frame) for frame in samples])
        occupied = reference[:, c.OBJECT_SLOT_OFFSET:c.CONTEXT_OFFSET:c.OBJECT_SLOT_SIZE].sum(axis=1)
        np.testing.assert_array_equal(occupied, np.repeat(np.arange(c.OBJECT_SLOT_COUNT + 1), 4))
        for writer in candidates():
            actual = np.asarray([writer.encode(frame) for frame in samples])
            result = benchmark.compare(reference, actual)
            self.assertEqual(result["occupied"], int(occupied.sum()))
            np.testing.assert_array_equal(actual.astype(np.float32), reference.astype(np.float32))

    def test_dense_sparse_empty_reuse_keeps_previous_lists_and_non_slot_fields(self):
        for writer in candidates():
            frames = [benchmark.example(n, 0) for n in (38, 5, 0, 38)]
            for frame in frames:
                frame[-1][c.OBJECT_SLOT_OFFSET - 1] = 7.25
                frame[-1][c.CONTEXT_OFFSET] = -0.0
                frame[-1][c.OBJECT_SLOT_OFFSET] = 99.0  # Stale capture must never seed an output.
            values = [writer.encode(frame) for frame in frames]
            self.assertEqual(len({id(row) for row in values}), len(values))
            for frame, row in zip(frames, values, strict=True):
                self.assertIs(type(row), list)
                self.assertEqual(len(row), c.OBSERVATION_INPUT_SIZE)
                self.assertEqual(row[c.OBJECT_SLOT_OFFSET - 1], 7.25)
                self.assertEqual(math.copysign(1, row[c.CONTEXT_OFFSET]), -1.0)
                self.assertEqual(frame[-1][c.OBJECT_SLOT_OFFSET], 99.0)
                np.testing.assert_allclose(row, projection.Python().encode(frame), atol=1e-14, rtol=1e-14)
            self.assertFalse(any(values[2][c.OBJECT_SLOT_OFFSET:c.CONTEXT_OFFSET]))

    def test_zero_range_and_saturation_boundary(self):
        for writer in candidates():
            frame = benchmark.example(1, 0)
            item = frame[3][0][2][0]
            for distance in (0.0, 1e-12, math.nextafter(20.0, 0), 20.0, math.nextafter(20.0, math.inf)):
                item.position = (distance, -0.0)
                with np.errstate(all="raise"):
                    row = writer.encode(frame)[c.OBJECT_SLOT_OFFSET:]
                self.assertEqual(row[5], 5.0 if distance <= 20 else 100.0 / distance)
                if not distance:
                    self.assertEqual(row[3:5], [0.0, 1.0])
                    self.assertEqual(row[8:10], [0.0, 0.0])
                else:
                    self.assertAlmostEqual(row[3], 1.0)
                    self.assertAlmostEqual(row[4], 0.0)

    def test_rank_limits_and_scattered_exports_do_not_assume_contiguous_groups(self):
        frame = benchmark.example(38, 2)
        groups = frame[3]
        groups[:] = [groups[2], groups[-1]]
        offset, limit, targets = groups[-1]
        extra = benchmark.Target("extra", 1.0, (0.0, 0.0), (0.0, 1.0), (0.0, 5.0, 0.0, 0.0, 0.99))
        targets.extend([extra, extra])
        for writer in candidates():
            values = writer.encode(frame)
            i = c.OBJECT_SLOT_OFFSET + offset
            self.assertEqual(values[i+12], 0.99)
            self.assertEqual(values[i+c.OBJECT_SLOT_SIZE+12], 0.99)
            self.assertEqual(sum(values[i:c.CONTEXT_OFFSET:c.OBJECT_SLOT_SIZE]), limit)
            self.assertFalse(any(values[c.OBJECT_SLOT_OFFSET:c.OBJECT_SLOT_OFFSET+groups[0][0]]))
            np.testing.assert_allclose(values, projection.Python().encode(frame), atol=1e-14, rtol=1e-14)

    def test_first_recorded_distance_discrepancy_stays_below_storage_precision(self):
        _, velocity, rotation, groups, raw = benchmark.example(1, 0)
        origin = (7660.830820397572, 3893.5782756610784)
        groups[0][2][0].position = (7257.777385489012, 5041.034259657241)
        frame = origin, velocity, rotation, groups, raw
        index = c.OBJECT_SLOT_OFFSET + 5
        expected = 100.0 / math.hypot(-403.0534349085601, 1147.4559839961626)
        self.assertEqual(projection.Python().encode(frame)[index], expected)
        for writer in candidates():
            value = writer.encode(frame)[index]
            self.assertAlmostEqual(value, expected, delta=1e-15)
            self.assertEqual(np.float32(value), np.float32(expected))


class ComparisonTests(unittest.TestCase):
    def test_all_empty_observations_have_no_occupied_error_distribution(self):
        raw = np.zeros((2, c.OBSERVATION_INPUT_SIZE), dtype=np.float64)
        result = benchmark.compare(raw, raw.copy())
        self.assertEqual(result["occupied"], 0)
        self.assertFalse(result["fields"])
        self.assertIsNone(result["first"])
        for bad in (raw[:, :-1], raw.astype(np.float32), raw[0]):
            with self.assertRaises(ValueError):
                benchmark.compare(bad, bad)

    def test_only_calculated_fields_may_differ_within_tolerance(self):
        reference = np.array([projection.Python().encode(benchmark.example(1, 0))])
        slot = c.OBJECT_SLOT_OFFSET
        for index, value in ((0, 1e-18), (slot, 1.0 - 1e-16), (slot+10, 0.0),
                             (slot+c.OBJECT_SLOT_SIZE+5, -0.0), (slot+5, float("nan")), (slot+5, 4.999)):
            wrong = reference.copy()
            wrong[0, index] = value
            with self.assertRaises(ValueError):
                benchmark.compare(reference, wrong)
        close = reference.copy()
        close[0, slot+5] = math.nextafter(5.0, 0.0)
        report = benchmark.compare(reference, close)
        self.assertEqual(report["first"]["field"], c.OBSERVATION_FIELD_NAMES[slot+5])
        self.assertEqual(report["fields"]["inverse_distance"]["changed"], 1)
        self.assertLess(report["fields"]["inverse_distance"]["bias"], 0)

    def test_sustained_break_even_ignores_an_isolated_win_and_uses_paired_times(self):
        def row(times):
            return dict(sizes=times, seconds=dict(encode=times[-1]), dense_combined=times[-1])

        blocks = [dict(python=row([2, 2, 2, 2]), numpy=row([1, 3, 1, 1]), numba=row([1, 1, 1, 2])),
                  dict(python=row([4, 4, 4, 4]), numpy=row([3, 6, 3, 3]), numba=row([1, 1, 1, 5])),
                  dict(python=row([1, 1, 1, 1]), numpy=row([2, 2, 2, 2]), numba=row([1, 1, 1, 2]))]
        result = benchmark.summarize(blocks, "numpy")
        self.assertEqual(result["break_even"], 2)
        self.assertEqual(result["encode"]["median"], 0.75)
        self.assertIsNone(benchmark.summarize(blocks, "numba")["break_even"])
