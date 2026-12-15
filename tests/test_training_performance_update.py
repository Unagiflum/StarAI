"""Small local PPO probes. No worker pools, benchmark panels or training files."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.training import torch_backend
from src.training.baseline import arena
from src.training.ppo import learner, rollout
from test_pilot_network import random_pilot
from work.ppo import performance_profile as profile
from work.ppo import performance_records as records
from work.ppo import performance_update as probe
from work.ppo.performance_learning import learner_hashes
from work.ppo.performance_replay import difference


class InferenceTests(unittest.TestCase):
    def test_product_timers_preserve_both_pilots_draws_and_the_stored_arrays(self):
        pilots = {"trainee": random_pilot(4), "opponent": random_pilot(5)}
        job = rollout.RolloutJob(arena.ArenaMatch("Yehat", "Orz", 131700), "trainee",
                                 rollout.Opponent("opponent"), frames=8)
        with patch.object(rollout, "load_pilot", side_effect=pilots.get):
            control = rollout.rollout(job)
            measured, data = profile.inference(job)
        self.assertEqual(records.fight_record(job, control), records.fight_record(job, measured))
        self.assertEqual(data["inference_calls"]["matmul"], 2 * job.frames * len(pilots["trainee"].layers))
        self.assertEqual(data["inference_calls"]["standardize"], 2 * job.frames + 1)
        self.assertIs(type(pilots["trainee"].layers[0][0]), np.ndarray)


@unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
class UpdateTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.multiple(learner, MINIBATCH=5, EPOCHS=3, KL_STOP=1.0))
        self.pilot = random_pilot(input_size=9)
        self.control = learner.PPOLearner.update
        rng = np.random.default_rng(42)

        def fight(ends, bootstrap=False):
            n = len(ends)
            return rollout.Fight(rng.normal(size=(n, 9)).astype(np.float16), rng.integers(24, size=n, dtype=np.int64),
                                 rng.normal(size=n).astype(np.float32), np.asarray(ends, np.float32),
                                 final_observation=np.ones(9, np.float16) if bootstrap else None)

        self.fights = [fight([]), fight([0, 1, 0, 1]), fight([0, 0, 0], True), fight([0, 0])]

    def model(self):
        return learner.PPOLearner(self.pilot, device="cpu", seed=31)

    def test_profile_matches_real_update_and_restores_tensor_methods(self):
        control, measured = self.model(), self.model()
        tensor = control.torch.Tensor
        before = tensor.to, tensor.cpu
        expected = control.update(self.fights, learner.WARMUP_ITERATIONS)
        path = self.root / "profile.json"
        result = probe.profile_update(self.control, measured, self.fights, learner.WARMUP_ITERATIONS, path)
        profile_data = probe.learn.read(path)
        self.assertEqual((tensor.to, tensor.cpu), before)
        self.assertEqual(expected, result)
        self.assertEqual(learner_hashes(control.state_dict()), learner_hashes(measured.state_dict()))
        self.assertEqual(profile_data["bytes"], {})
        self.assertEqual(profile_data["policy_steps"], 6)
        self.assertEqual(profile_data["critic_steps"], 6)
        self.assertTrue(set(probe.STAGES.values()) <= profile_data["seconds"].keys())

    def test_monitor_is_released_after_a_failed_probe(self):
        def target():
            return 42

        def fail(name, frame):
            raise RuntimeError("interrupted")

        markers = {"return 42": "answer"}
        with self.assertRaisesRegex(RuntimeError, "interrupted"), probe.observe_lines(target, markers, fail):
            target()
        seen = []
        with probe.observe_lines(target, markers, lambda name, frame: seen.append(name)):
            self.assertEqual(target(), 42)
        self.assertEqual(target(), 42)
        self.assertEqual(seen, ["answer"])

    def test_critic_warmup_and_kl_stop_skip_teacher_and_policy_steps(self):
        with patch.object(learner, "KL_STOP", -1.0):
            for update in (self.control, probe.cached_update(self.root)):
                model = self.model()
                trace = []
                with patch.object(model.teacher, "logits_from_standardized",
                                  wraps=model.teacher.logits_from_standardized) as teacher:
                    before = learner_hashes(model.state_dict())
                    warm = probe.trace_update(model, self.fights, 0, update=update, trace=trace)
                    self.assertFalse(warm.policy_updated)
                    self.assertEqual(before["policy"], learner_hashes(model.state_dict())["policy"])
                    teacher.assert_not_called()
                    trained = probe.trace_update(model, self.fights, 3, update=update, trace=trace)
                    self.assertEqual(teacher.call_count, 2)
                self.assertTrue(trained.policy_updated)
                steps = trace[-1]["batches"]
                self.assertEqual(len(steps), 6)
                self.assertEqual([i for i, step in enumerate(steps) if "policy_grad" in step], [0, 1])
                self.assertEqual(steps[1]["kl"], trained.approximate_kl)

    def test_first_reshuffle_detects_a_shape_dependent_teacher_even_when_row_order_matches(self):
        # A controlled rounding difference avoids depending on the local matrix library.
        def replay(update, vary):
            model = self.model()

            def teacher(inputs):
                logits = inputs.new_zeros((len(inputs), 24))
                if vary and len(inputs) < learner.MINIBATCH:
                    logits[:, 0] = 2**-17
                return logits

            trace, errors = [], []
            with patch.object(model.teacher, "logits_from_standardized", teacher):
                probe.trace_update(model, self.fights, 3, update=update, trace=trace, errors=errors)
            return trace[0], errors[0]

        candidate = probe.cached_update(self.root)
        self.assertIs(self.control, learner.PPOLearner.update)
        self.assertEqual(replay(self.control, False), replay(candidate, False))
        expected, clean = replay(self.control, True)
        trial, errors = replay(candidate, True)
        self.assertEqual(clean["changed"], 0)
        self.assertEqual(difference(expected, trial)["field"], "batches[2].teacher")
        self.assertEqual(expected["inputs"], trial["inputs"])
        for left, right in zip(expected["batches"], trial["batches"], strict=True):
            self.assertEqual(left["rows"], right["rows"])
            self.assertEqual(left["critic_grad"], right["critic_grad"])
        self.assertNotEqual(expected["batches"][2]["policy_grad"], trial["batches"][2]["policy_grad"])
        self.assertEqual(errors["values"], 8 * 24 * learner.EPOCHS)
        self.assertEqual(errors["first"]["batch"], 3)
        self.assertEqual(set(errors["by_size"]), {"3->5", "5->3"})
        self.assertEqual(sum(errors["by_size"].values()), errors["changed"])
        self.assertGreater(errors["rms"], 0)
