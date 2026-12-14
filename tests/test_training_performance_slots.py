"""Check the active slot writer and the private trace without compiling an extension."""

import math
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src import const
from src.training import contracts, observation as obs, original
from src.training.ppo import rollout
from src.training.visible_progress import VisibleProgress
from tests.test_training_observation import _field, _obj, _object_field, _ship
from work.ppo import performance_native as native, performance_slots as slots


class SlotTests(unittest.TestCase):
    def test_full_ordering_key_world_ties_and_duplicate_references(self):
        viewer = _ship(player=1, position=[0, 0])
        enemy = _ship("Ilwrath", player=2, position=[100, 0], trackable=False, fade_direction=-1)

        def shot(name, player, x, damage):
            return _obj(name, parent=enemy, player=player, position=[x, 0], current_damage=damage)

        # Both sides of the seam have the same distance. Only the last two
        # objects have identical keys, with damage identifying their order.
        shots = [shot("BA1", 1, 10, 1), shot("AA1", 2, 10, 2),
                 shot("AA1", 1, const.ARENA_SIZE - 10, 3), shot("ZA1", 2, 9, 4),
                 shot("AA1", 1, 10, 6), shot("AA1", 1, 10, 5)]
        values = obs.encode_observation(viewer, enemy, game_objects=[*shots, shots[4], enemy, viewer])
        self.assertIs(type(values), list)
        self.assertEqual(values[_field("enemy", "cloak_transition_direction")], -1.0)
        self.assertEqual([values[_object_field("enemy_a1", i, "expected_crew_effect")] for i in range(6)],
                         [-n / 10 for n in (4, 6, 5, 3, 2, 1)])
        self.assertEqual(values[_object_field("enemy_a1", 6, "present")], 0.0)

    def test_tied_omitted_attacks_use_world_order_even_when_position_sorts_the_other_way(self):
        viewer = _ship(player=1, position=[50, 50], rotation=0)
        enemy = _ship("Chmmr", player=2, position=[500, 500])

        def unit(x):
            return _obj("ChmmrSatellite", parent=enemy, position=[x, 50], laser_timer=3)

        nearby = [unit(x) for x in range(51, 59)]
        for ends, sine in (((100, 0), 1.0), ((0, 100), -1.0)):
            objects = nearby + [unit(x) for x in ends]
            values = obs.encode_observation(viewer, enemy, game_objects=objects)
            index = contracts.OMITTED_ATTACK_INDEX
            self.assertEqual(values[index], 4 / const.FPS)
            self.assertAlmostEqual(values[index+1], sine)

    def test_slot_trace_records_filtered_viewers_without_advancing_history_twice(self):
        first = _ship(player=1, position=[0, 0], perception_delay_frames=5)
        second = _ship("Mycon", player=2, position=[1, 2], perception_delay_frames=5)
        shot = _obj("MyconA1", parent=second, position=[15, 10], world_entry_frame=9)
        context = obs.build_observation_context(first, second, [shot, shot])
        args = dict(context=context, game_objects=[shot], frame_id=10)
        for ship in (first, second):
            ship._pilot_progress = Mock(wraps=VisibleProgress())

        def fly(job):
            obs.pilot_observation(first, second, **args)
            original.OriginalController.observe(first, second, **args)
            obs.pilot_observation(second, first, **args)
            shot.position[0] = 200

        with patch.object(rollout, "rollout", fly), patch.object(slots.records, "fight_record"):
            trace, _ = slots.capture(None)
        for ship in (first, second):
            ship._pilot_progress.update.assert_called_once()
        self.assertEqual([r["player"] for r in trace], [1, 1, 2])
        delayed, immediate, reverse = slots.frames(trace)
        self.assertEqual(delayed[-1][_object_field("enemy_a1", 0, "present")], 0.0)
        self.assertEqual(immediate[-1][_object_field("enemy_a1", 0, "present")], 1.0)
        self.assertEqual(reverse[-1][_object_field("friendly_a1", 0, "present")], 1.0)
        self.assertEqual(immediate[-1][contracts.PERCEPTION_DELAY_INDEX], 0.0)
        self.assertEqual([o.position for _, _, group in immediate[3] for o in group], [(1, 2), (15, 10)])

    def test_new_empty_frame_does_not_mutate_previous_list_or_retain_occupied_slots(self):
        viewer = _ship(player=1, position=[10, 12])
        enemy = _ship(player=2, position=[10, 12])
        full = obs.encode_observation(viewer, enemy, game_objects=[_obj("Asteroid")])
        saved = np.asarray(full, dtype=np.float64).tobytes()
        enemy.entry_frames_left = const.ENTRY_REVEAL_FRAMES_LEFT + 1
        empty = obs.encode_observation(viewer, enemy, game_objects=[])
        self.assertFalse(any(empty[contracts.OBJECT_SLOT_OFFSET:contracts.CONTEXT_OFFSET]))
        self.assertEqual(full[_object_field("enemy_ship", 0, "inverse_distance")], 5.0)
        self.assertEqual(np.asarray(full, dtype=np.float64).tobytes(), saved)


if native.SLOTS.name in sys.modules:
    extension = sys.modules[native.SLOTS.name]

    class NativeSlotTests(unittest.TestCase):
        def test_sparse_and_dense_buffers_match_float64_including_signed_zeros(self):
            self.assertIs(obs._write_object_slots, extension.write_object_slots)
            rng = np.random.default_rng(131700)
            half = const.ARENA_SIZE / 2
            points = [(0.0, -0.0), (half, -half), (math.nextafter(half, math.inf), -half),
                      (-half, math.nextafter(-half, 0)), (20.0, 0.0), (math.nextafter(20.0, math.inf), 0.0)]
            points += rng.uniform(-2 * half, 2 * half, size=(32, 2)).tolist()
            own = (1.0, 0.5, -0.0, -0.2, 0.1)
            items = [slots.Target("test", 1.0, tuple(p), tuple(v), own)
                     for p, v in zip(points, rng.normal(size=(38, 2)).tolist(), strict=True)]
            origin = (0.0, 0.0)
            velocity = (-0.0, 4.25)
            previous = None
            for n in (38, 1, 12, 0):
                selected = obs._nearest_objects(origin, items, n)
                rows = [(13 * i, delta, obj.velocity, own)
                        for i, (obj, delta) in enumerate(extension.nearest(origin, items, n))]
                for rotation in (-0.0, 5.625, 355.0, -450.0):
                    args = velocity, rotation, obs._ship_axes(math.radians(rotation)), obs._velocity_scale()
                    expected = [0.0] * contracts.OBSERVATION_INPUT_SIZE
                    for i, (obj, delta) in enumerate(selected):
                        start = contracts.OBJECT_SLOT_OFFSET + 13 * i
                        expected[start:start+13] = obs._encode_object_slot(obj, delta, *args, own)
                    block = extension.project(rows, *args)
                    self.assertTrue(block.flags.c_contiguous)
                    self.assertFalse(np.shares_memory(block, previous))
                    previous = block
                    actual = [0.0] * len(expected)
                    extension.export_rows(rows, block, actual)
                    self.assertEqual(np.asarray(actual).tobytes(), np.asarray(expected).tobytes())
                    reference = expected[contracts.OBJECT_SLOT_OFFSET:contracts.CONTEXT_OFFSET]
                    self.assertEqual(block.tobytes(), np.asarray(reference).tobytes())

        def test_invalid_offsets_or_short_buffers_cannot_overwrite_adjacent_fields(self):
            args = (0, 0), 0.0, obs._ship_axes(0), 1.0
            block = extension.project([], *args)
            values = [0.0] * contracts.OBSERVATION_INPUT_SIZE
            for index in (-13, 1, len(block)):
                rows = [(index, (0, 0), (1, 2), (0.0,) * 5)]
                with self.assertRaises(ValueError):
                    extension.project(rows, *args)
                with self.assertRaises(ValueError):
                    extension.export_rows(rows, block, values)
            with self.assertRaises(ValueError):
                extension.export_rows([], block[:-1], values)
            with self.assertRaises(ValueError):
                extension.export_rows([], block, [])
            self.assertFalse(any(values))
