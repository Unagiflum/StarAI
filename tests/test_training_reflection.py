"""Physical reflection, copy augmentation and the learner's normalization."""

import unittest

import numpy as np

from src import const
from src.training import torch_backend
from src.training.contracts import ACTION_INDEX_TABLE, OBSERVATION_INPUT_SIZE, OMITTED_ATTACK_INDEX
from src.training.observation import encode_observation
from src.training.ppo import learner, reflection
from tests.test_training_observation import _obj, _ship


def scene(side):
    def ship(direction, x, y):
        turn = "turn_right" if direction > 0 else "turn_left"
        return _ship(
            "Orz", position=[side * x % const.ARENA_SIZE, y], velocity=[side * 5., 12.],
            rotation=direction * 45 % 360, turret_heading=direction * 4 % const.SHIP_DIRECTIONS,
            confused_turn_direction=direction, confused_timer=2, perception_delay_frames=0,
            turn_right_active=direction > 0, turn_left_active=direction < 0,
            input_pressed_frames={turn: 9}, input_repeat_delay_frames=5,
        )

    me = ship(side, 5, 900.)
    enemy = ship(-side, -100, 800.)
    # The ninth shot is a threat outside the eight nearest A1 slots.
    shots = [_obj("OrzA1", parent=enemy, position=[side * (5 + 20*i) % const.ARENA_SIZE, 900.],
                  velocity=[-side * 30., 12.], current_damage=3, size=(10, 10))
             for i in range(1, 10)]
    return np.array(encode_observation(me, enemy, frame_id=10, game_objects=[me, enemy, *shots]))


class ReflectionTests(unittest.TestCase):
    def test_transform_matches_independently_encoded_reflected_scene(self):
        raw, mirrored = scene(1), scene(-1)
        self.assertNotEqual(raw[OMITTED_ATTACK_INDEX + 1], 0)
        np.testing.assert_allclose(raw[reflection.COLUMNS] * reflection.SIGNS, mirrored, atol=1e-12)

    def test_all_fields_and_actions_round_trip(self):
        indices = np.arange(OBSERVATION_INPUT_SIZE)
        flipped = indices[reflection.COLUMNS] * reflection.SIGNS
        np.testing.assert_array_equal(flipped[reflection.COLUMNS] * reflection.SIGNS, indices)
        self.assertEqual(sum(reflection.SIGNS == -1), 127)
        self.assertEqual(sum(reflection.COLUMNS != indices), 8)
        for i, action in enumerate(ACTION_INDEX_TABLE):
            j = reflection.ACTIONS[i]
            self.assertEqual(reflection.ACTIONS[j], i)
            other = ACTION_INDEX_TABLE[j]
            self.assertEqual((action.turn_left, action.turn_right, action.thrust, action.a1, action.a2),
                             (other.turn_right, other.turn_left, other.thrust, other.a1, other.a2))

    def test_statistics_include_both_orientations_without_copying_the_table(self):
        data = np.random.default_rng(7).normal(4., 3., (57, OBSERVATION_INPUT_SIZE)).astype(np.float16)
        both = np.vstack((data, data[:, reflection.COLUMNS] * reflection.SIGNS))
        expected = learner.input_rescaling(both)
        actual = learner.input_rescaling(data, chunk=16, mirror=True)
        np.testing.assert_array_equal(actual, expected)

    @unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
    def test_copy_uses_matching_actions_and_observations_and_commutes_with_clipping(self):
        torch = torch_backend.require_torch()
        data = np.random.default_rng(2).normal(2., 1., (24, OBSERVATION_INPUT_SIZE)).astype(np.float16)
        labels = np.arange(24)
        policy, _ = learner.fit_copy(data, labels, seed=7, device="cpu")
        expected = learner.input_rescaling(data, mirror=True)
        np.testing.assert_array_equal((policy.mean, policy.scale), expected)
        data[0] *= 100
        raw = torch.tensor(data, dtype=torch.float32)
        transform = reflection.Reflection(torch, "cpu")
        flip = torch.arange(24) % 2 == 0
        x, y = transform.copy_batch(raw, torch.tensor(labels), flip)
        np.testing.assert_array_equal(x[::2], data[::2, reflection.COLUMNS] * reflection.SIGNS)
        np.testing.assert_array_equal(x[1::2], data[1::2])
        np.testing.assert_array_equal(y[::2], reflection.ACTIONS[::2])
        np.testing.assert_array_equal(y[1::2], labels[1::2])
        np.testing.assert_array_equal(policy.standardize(x[::2]),
                                      transform.observations(torch.tensor(policy.standardize(data[::2]))))
        np.testing.assert_array_equal(raw, data)
