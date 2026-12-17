"""The D21 screen must use the same policy in fights, checks and PPO."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.training import torch_backend
from src.training.ppo import learner, reflection, rollout
from tests.test_pilot_network import random_pilot
from work.ppo import enforced_reflection as screen


def mirror(x):
    return x[..., reflection.COLUMNS] * reflection.SIGNS


def symmetric_copy():
    pilot = random_pilot()
    return replace(pilot, mean=(pilot.mean + mirror(pilot.mean)) / 2,
                   scale=(pilot.scale + pilot.scale[reflection.COLUMNS]) / 2)


class WorkerTests(unittest.TestCase):
    def test_numpy_averages_logits_before_sampling_or_greedy_selection(self):
        base = symmetric_copy()
        projected = screen.flying_policy(base, "enforced")
        rows = np.random.default_rng(3).normal(size=(32, base.input_size)).astype(np.float32)
        rows[0] *= 100
        for x in (rows, rows[0]):
            # Use the same matrix sizes, but reflect before normalization and clipping.
            a, b = base.logits(np.stack((x, mirror(x))))
            np.testing.assert_array_equal(projected.logits(x), (a + b[..., reflection.ACTIONS]) / 2)
            np.testing.assert_array_equal(projected.logits(x), projected.logits(mirror(x))[..., reflection.ACTIONS])

    def test_control_flights_match_the_trainer_with_both_scripted_opponents(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "pilot.npz"
            pilot = symmetric_copy()
            pilot.save(path)
            match = screen.trials.matches("Yehat", 1)[0]
            for opponent in (rollout.BASELINE, rollout.ORIGINAL):
                job = rollout.RolloutJob(match, str(path), opponent=opponent, frames=96)
                expected = rollout.rollout(job)
                actual = screen.train_fight((job, "control"))
                self.assertGreater(len(actual), 0)
                for key, value in vars(expected).items():
                    np.testing.assert_array_equal(getattr(actual, key), value)
                other = screen.train_fight((job, "enforced"))
                self.assertFalse(np.array_equal(actual.actions, other.actions))
            check = rollout.EvaluationJob(match, str(path), frame_limit=96)
            self.assertEqual(screen.evaluate((check, "control")), rollout.evaluate(check))
            self.assertEqual(screen.evaluate((check, "enforced")), rollout.evaluate_with_weights(
                check, screen.flying_policy(pilot, "enforced")))


@unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
class LearnerTests(unittest.TestCase):
    def test_needs_symmetric_normalization(self):
        with self.assertRaisesRegex(ValueError, "symmetric"):
            screen.make_learner(random_pilot(), "Vux", "cpu", "enforced")

    def test_workers_policy_teacher_and_critic_agree_through_an_update(self):
        torch = torch_backend.require_torch()
        base = symmetric_copy()
        control, model = [screen.make_learner(base, "Vux", "cpu", arm) for arm in screen.ARMS]
        torch.testing.assert_close(model.state_dict(), control.state_dict(), atol=0, rtol=0)
        data = np.random.default_rng(13).normal(size=(24, base.input_size)).astype(np.float16)
        x, y = torch.tensor(data).float(), torch.tensor(mirror(data))
        fight = rollout.Fight(data, np.arange(24), np.ones(24, np.float32),
                              np.zeros(24, np.float32), final_observation=data[0])
        with torch.no_grad():
            values = (control.critic(x) + control.critic(y)) / 2
            torch.testing.assert_close(model.critic(x), values)
            torch.testing.assert_close(model.policy(x), model.teacher(x))
            self.assertFalse(model.teacher.training)
            self.assertAlmostEqual(model._final_values([fight])[0], values[0].item(), places=5)
        warm = model.update([fight], 0)
        self.assertFalse(warm.policy_updated)
        self.assertEqual(model.pilot().matchup_key("Vux"), base.matchup_key("Vux"))
        stats = model.update([fight], learner.WARMUP_ITERATIONS)
        self.assertTrue(stats.policy_updated)
        self.assertEqual((stats.samples, stats.fights, stats.reward), (24, 1, 24))
        self.assertNotEqual(model.pilot().matchup_key("Vux"), base.matchup_key("Vux"))
        with torch.no_grad():
            self.assertFalse(torch.equal(model.critic(x), values))
            torch.testing.assert_close(model.critic(x), model.critic(y), atol=0, rtol=0)
            worker = screen.flying_policy(model.pilot(), "enforced")
            logits = model.policy.logits_from_standardized(x)
            np.testing.assert_allclose(logits, worker.logits_from_standardized(data), atol=2e-5)
            opposite = model.policy.logits_from_standardized(y)
            torch.testing.assert_close(logits, opposite[:, reflection.ACTIONS], atol=0, rtol=0)
            np.testing.assert_allclose(model.teacher(x), screen.flying_policy(base, "enforced").logits(data),
                                       atol=2e-5)
