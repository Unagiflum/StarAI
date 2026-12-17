"""Physical reflection, copy augmentation and the learner's normalization."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from src import const
from src.training import torch_backend
from src.training.contracts import ACTION_INDEX_TABLE, OBSERVATION_INPUT_SIZE, OMITTED_ATTACK_INDEX
from src.training.observation import encode_observation
from src.training.ppo import learner, reflection, rollout
from tests.test_pilot_network import random_pilot
from tests.test_training_observation import _obj, _ship
from work.ppo import reflection_trials as trials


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


class TrialTests(unittest.TestCase):
    def test_starts_are_balanced_distinct_and_held_out(self):
        seeds = set(trials.SEEDS) | set(trials.COPY_SEEDS) | {78902}
        for i in range(trials.ITERATIONS):
            roster = trials.draw("Yehat", i)
            self.assertEqual(roster, trials.draw("Yehat", i))
            self.assertEqual(len(roster), 100)
            self.assertEqual(len({(m.opponent, m.ship_condition, m.opponent_condition)
                                  for m, _ in roster}), 100)
            seed, = {m.seed for m, _ in roster}
            self.assertNotIn(seed, seeds)
            seeds.add(seed)

    def test_diagnostics_distinguish_a_fixed_right_turn_from_consistent_steering(self):
        class Pilot:
            def __init__(self, fixed):
                self.fixed = fixed

            def logits(self, observations):
                scores = np.zeros((len(observations), len(ACTION_INDEX_TABLE)))
                scores[:, 4] = 1 if self.fixed else observations[:, odd]
                scores[:, 2] = -scores[:, 4]
                return scores

        odd = np.flatnonzero(reflection.SIGNS == -1)[0]
        observations = np.ones((4, OBSERVATION_INPUT_SIZE), np.float32)
        labels = np.full(4, 4)
        for fixed in (False, True):
            stats = trials.diagnostics(Pilot(fixed), (observations, labels))
            self.assertEqual(stats["agreement"], 1.)
            self.assertEqual(stats["steering"], float(fixed))
            self.assertEqual(stats["bias"], float(fixed))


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
    def test_copy_updates_pair_original_draws_and_labels_in_one_mean_loss(self):
        torch = torch_backend.require_torch()
        for count in (24, 2048):
            with self.subTest(count=count):
                data = np.random.default_rng(4).normal(size=(count, OBSERVATION_INPUT_SIZE)).astype(np.float16)
                labels = np.arange(count) % len(ACTION_INDEX_TABLE)
                generator = torch.Generator().manual_seed(learner.stream_seed("copy rows", 7))
                indices = torch.randint(count, (count,), generator=generator).numpy()
                network = learner.build_pilot_network(learner.pilot_architecture_metadata())
                optimizer = torch.optim.AdamW(network.parameters())
                loss = torch.nn.functional.cross_entropy
                with (patch.object(learner, "COPY_EPOCHS", 1),
                      patch.object(learner, "build_pilot_network", return_value=network),
                      patch.object(torch.optim, "AdamW", return_value=optimizer),
                      patch.object(network, "forward", wraps=network.forward) as forward,
                      patch.object(torch.nn.functional, "cross_entropy", wraps=loss) as objective):
                    _, actual_loss = learner.fit_copy(data, labels, device="cpu", seed=7)
                forward.assert_called_once()
                objective.assert_called_once()
                x, = forward.call_args.args
                logits, y = objective.call_args.args
                self.assertEqual(len(x), 2 * count)
                np.testing.assert_array_equal(x[:count], data[indices])
                np.testing.assert_array_equal(x[count:], data[indices][:, reflection.COLUMNS] * reflection.SIGNS)
                np.testing.assert_array_equal(y[:count], labels[indices])
                np.testing.assert_array_equal(y[count:], reflection.ACTIONS[labels[indices]])
                self.assertEqual(actual_loss, loss(logits.detach(), y).item())
                self.assertEqual(optimizer.state[next(network.parameters())]["step"].item(), 1)

    @unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
    def test_copy_normalization_commutes_with_reflection_and_clipping(self):
        torch = torch_backend.require_torch()
        data = np.random.default_rng(2).normal(2., 1., (24, OBSERVATION_INPUT_SIZE)).astype(np.float16)
        labels = np.arange(24)
        policy, _ = learner.fit_copy(data, labels, seed=7, device="cpu")
        expected = learner.input_rescaling(data, mirror=True)
        np.testing.assert_array_equal((policy.mean, policy.scale), expected)
        data[0] *= 100
        raw = torch.tensor(data, dtype=torch.float32)
        transform = reflection.Reflection(torch, "cpu")
        np.testing.assert_array_equal(policy.standardize(transform.observations(raw)),
                                      transform.observations(torch.tensor(policy.standardize(data))))
        np.testing.assert_array_equal(raw, data)


@unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
class PenaltyTests(unittest.TestCase):
    def test_policy_distance_compares_reflected_actions_and_has_two_gradients(self):
        torch = torch_backend.require_torch()
        transform = reflection.Reflection(torch, "cpu")
        logits = torch.arange(24, dtype=torch.float32).reshape(1, 24)
        left = logits.clone().requires_grad_()
        right = logits.clone().requires_grad_()
        p, q = left.log_softmax(1), right.log_softmax(1)
        self.assertEqual(transform.policy_distance(p, q[:, transform.actions]).item(), 0.)
        distance = transform.policy_distance(p, q)
        self.assertGreater(distance.item(), 0.)
        distance.backward()
        self.assertGreater(left.grad.abs().sum().item(), 0.)
        self.assertGreater(right.grad.abs().sum().item(), 0.)

    def test_symmetry_uses_only_real_ppo_samples_and_resumes_exactly(self):
        torch = torch_backend.require_torch()
        policy = random_pilot()
        policy.mean.fill(0.)
        policy.scale.fill(1.)
        data = np.random.default_rng(13).normal(size=(24, OBSERVATION_INPUT_SIZE)).astype(np.float16)
        fight = rollout.Fight(data, np.arange(24), np.ones(24, np.float32),
                              np.zeros(24, np.float32), final_observation=data[0])
        model = learner.PPOLearner(policy, device="cpu", seed=7)
        warm = model.update([fight], 0, symmetry=.05)
        self.assertFalse(warm.policy_updated)
        self.assertEqual(warm.samples, 24)
        self.assertEqual(warm.reward, 24)
        initial = deepcopy(model.state_dict())
        i = learner.WARMUP_ITERATIONS
        stats = model.update([fight], i, symmetry=.05)
        self.assertTrue(stats.policy_updated)
        self.assertEqual((stats.samples, stats.lives, stats.fights), (24, 1, 1))
        resumed = learner.PPOLearner(policy, device="cpu")
        resumed.load_state_dict(deepcopy(initial))
        self.assertEqual(resumed.update([fight], i, symmetry=.05), stats)
        torch.testing.assert_close(model.state_dict(), resumed.state_dict(), atol=0, rtol=0)

        control = learner.PPOLearner(policy, device="cpu")
        control.load_state_dict(initial)
        control.update([fight], i)
        for branch in ("policy", "critic"):
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(
                getattr(model, branch).parameters(), getattr(control, branch).parameters()
            )))

    def test_penalty_cannot_reflect_incompatibly_normalized_samples(self):
        model = learner.PPOLearner(random_pilot(), device="cpu")
        with self.assertRaisesRegex(ValueError, "symmetric input normalization"):
            model.update([], 0, symmetry=.05)
