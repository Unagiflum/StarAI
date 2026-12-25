"""CPU differential checks of the CUDA teacher cache and its direct fallback."""
from copy import deepcopy
from dataclasses import replace
from unittest import TestCase, skipIf
from unittest.mock import patch

import numpy as np

from src.training import torch_backend
from src.training.ppo import learner, rollout
from test_pilot_network import random_pilot
from work.ppo.performance_learning import learner_hashes


@skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
class TeacherCacheTests(TestCase):
    def setUp(self):
        self.enterContext(patch.multiple(learner, MINIBATCH=8, EPOCHS=3, KL_STOP=1e9))
        self.pilot = random_pilot(seed=7)

    def model(self, paired=False):
        copy = replace(self.pilot, enforce_symmetry=paired, mean=np.zeros_like(self.pilot.mean),
                       scale=np.ones_like(self.pilot.scale))
        return learner.PPOLearner(copy, device="cpu", seed=99)

    def fights(self, seed):
        rng = np.random.default_rng(seed)

        def sample(n):
            return rollout.Fight(
                rng.normal(size=(n, self.pilot.input_size)).astype(np.float16),
                rng.integers(24, size=n, dtype=np.int64),
                rng.normal(size=n).astype(np.float32), np.zeros(n, np.float32))

        end = sample(7)
        end.ends[-1] = 1
        cutoff = sample(6)
        return [sample(5), end, replace(cutoff, final_observation=cutoff.observations[-1])]

    def test_cpu_and_updates_without_a_penalty_do_not_populate_a_cache(self):
        model = self.model()
        with patch.object(model, "_teacher_cache", side_effect=AssertionError):
            model.update(self.fights(41), 3)
            with patch.object(model, "_can_cache_teacher", return_value=True):
                model.update(self.fights(42), 1)
                model.update(self.fights(43), 46, stray_half_life=7)
                with patch.object(learner, "EPOCHS", 1):
                    model.update(self.fights(44), 4)

    def test_both_reflection_modes_rebuild_after_resume_and_input_changes(self):
        for paired in (False, True):
            direct, candidate = self.model(paired), self.model(paired)
            for step in (3, 4, 5):
                with self.subTest(paired=paired, step=step):
                    fights = self.fights(step)
                    before = [f.observations.copy() for f in fights]
                    expected = direct.update(fights, step)
                    with (patch.object(candidate, "_can_cache_teacher", return_value=True),
                          patch.object(candidate, "_teacher_cache", wraps=candidate._teacher_cache) as build):
                        self.assertEqual(candidate.update(fights, step), expected)
                    build.assert_called_once()
                    self.assertEqual(learner_hashes(candidate.state_dict()), learner_hashes(direct.state_dict()))
                    self.assertEqual(candidate.state_dict().keys(), direct.state_dict().keys())
                    for fight, rows in zip(fights, before, strict=True):
                        np.testing.assert_array_equal(fight.observations, rows)
                    if step == 3:
                        restored = self.model(paired)
                        restored.load_state_dict(deepcopy(candidate.state_dict()))
                        candidate = restored

    def test_position_dependent_rounding_rejects_cache_before_first_step(self):
        direct, candidate = self.model(), self.model()
        calls = []

        def teacher(x):
            calls.append(len(x))
            logits = x.new_zeros((len(x), 24))
            logits[:, 0] = x[:, 0] + x.new_tensor(range(len(x))) * .01
            return logits

        fights = self.fights(23)
        with patch.object(direct.teacher, "logits_from_standardized", teacher):
            expected = direct.update(fights, 3)
        self.assertEqual(calls, [8, 8, 1] * 3)
        calls.clear()
        with (patch.object(candidate.teacher, "logits_from_standardized", teacher),
              patch.object(candidate, "_can_cache_teacher", return_value=True)):
            actual = candidate.update(fights, 3)
        self.assertEqual(calls, [8] * 4 + [8, 8, 1] * 3)
        self.assertEqual(actual, expected)
        self.assertEqual(learner_hashes(candidate.state_dict()), learner_hashes(direct.state_dict()))

    def test_too_few_trainable_rows_never_reuse_the_full_buffer(self):
        model = self.model()
        fights = self.fights(5)[:1]
        with (patch.object(model, "_can_cache_teacher", return_value=True),
              patch.object(model.teacher, "logits_from_standardized",
                           wraps=model.teacher.logits_from_standardized) as teacher):
            model.update(fights, 3)
        self.assertEqual([len(c.args[0]) for c in teacher.call_args_list], [4] * 3)
