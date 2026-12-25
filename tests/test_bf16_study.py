"""CPU checks for isolated precision experiments, without any timings."""
from copy import deepcopy
from unittest import TestCase, skipIf
from unittest.mock import patch
import weakref

import numpy as np

from src.training import torch_backend
from src.training.ppo import learner, rollout
from test_pilot_network import random_pilot
from work.ppo import bf16_math, bf16_quality, bf16_study


class PanelTests(TestCase):
    def test_paired_bootstrap_uses_training_blocks_and_absolute_differences(self):
        def row(value):
            return {"greedy": {"dealt": value}}

        data = {ship: {base: {"control": row(base), "other": row(base + .25)} for base in (1, 2)}
                for ship in ("Vux", "Yehat")}
        result = bf16_quality.compare(data, "dealt", "greedy")
        self.assertEqual(result["control"]["mean"], 1.5)
        self.assertEqual(result["other"]["interval"], [.25, .25])
        self.assertEqual(result["other"]["positive"], 4)
        self.assertEqual(result["other"]["by_ship"], {"Vux": .25, "Yehat": .25})

    def test_roster_has_all_cells_and_disjoint_seeds(self):
        for base in bf16_quality.STREAMS:
            rows = bf16_quality.roster("Vux", base, 6)
            self.assertEqual(rows, bf16_quality.roster("Vux", base, 6))
            self.assertEqual(len(rows), 100)
            self.assertTrue(all(op.pilot_path is None for _, op in rows))
            self.assertTrue({m.seed for m, _ in rows}.isdisjoint(bf16_quality.CHECKS))


@skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
class MathTests(TestCase):
    def test_forward_and_bias_are_exact_and_split_recovers_most_roundoff(self):
        torch = torch_backend.get_torch()
        generator = torch.Generator().manual_seed(491)
        x, w, bias, upstream = [torch.randn(size, generator=generator, requires_grad=True)
                               for size in ((31, 73), (22, 73), (22,), (31, 22))]
        y = torch.nn.functional.linear(x, w, bias)
        expected = torch.autograd.grad(y, (x, w, bias), upstream)
        for split in (False, True):
            z = bf16_math.gradient_linear(torch, split)(x, w, bias)
            self.assertTrue(torch.equal(z, y))
            dx, dw, db = torch.autograd.grad(z, (x, w, bias), upstream)
            self.assertTrue(torch.equal(db, expected[2]))
            for actual, target in zip((dx, dw), expected[:2], strict=True):
                diff = bf16_study.gradient_error(target.numpy(), actual.numpy())
                self.assertLess(diff["relative_norm"], 2e-5 if split else .005)
                self.assertGreater(diff["changed"], 0)

    def test_local_modes_restore_layers_and_leave_frozen_teacher_alone(self):
        model = learner.PPOLearner(random_pilot(input_size=9), device="cpu")
        layers = (model.teacher.layers[0], model.critic[0], model.policy.layers[0], model.policy.layers[-1])
        original = [layer.forward for layer in layers]
        for arm in ("critic", "backward", "split"):
            with self.assertRaises(InterruptedError), bf16_math.mode(model, arm):
                self.assertEqual([layer.forward != before for layer, before in zip(layers, original, strict=True)],
                                 [False, True, arm != "critic", False])
                raise InterruptedError
            self.assertEqual([layer.forward for layer in layers], original)

    def test_direct_comparison_does_not_retain_the_observation_tensor(self):
        model = learner.PPOLearner(random_pilot(input_size=9), device="cpu")
        original = model._can_cache_teacher
        with bf16_math.mode(model, "direct"):
            rows = model.torch.zeros(8, 9)
            reference = weakref.ref(rows)
            self.assertFalse(model._can_cache_teacher(rows))
            del rows
            self.assertIsNone(reference())
        self.assertEqual(model._can_cache_teacher, original)

    def test_critic_warmup_records_zero_steps_for_uninitialized_policy_adam(self):
        model = learner.PPOLearner(random_pilot(input_size=9), device="cpu")
        data = rollout.Fight(np.zeros((9, 9), np.float16), np.zeros(9, np.int64),
                             np.ones(9, np.float32), np.zeros(9, np.float32))
        with patch.multiple(learner, EPOCHS=2, MINIBATCH=8):
            warm = bf16_study.signature(model, model.update([data], 0))
            active = bf16_study.signature(model, model.update([data], 3))
        self.assertEqual(warm["steps"], dict(policy_optimizer=0, critic_optimizer=2))
        self.assertEqual(active["steps"], dict(policy_optimizer=2, critic_optimizer=4))

    def test_manual_gradients_replay_and_critic_only_preserves_first_policy_update(self):
        model = learner.PPOLearner(random_pilot(input_size=9), device="cpu")
        state = deepcopy(model.state_dict())
        rng = np.random.default_rng(30)
        data = rollout.Fight(rng.normal(size=(27, 9)).astype(np.float16),
                             rng.integers(24, size=27, dtype=np.int64), rng.normal(size=27).astype(np.float32),
                             np.zeros(27, np.float32))
        baseline = {}
        # CPU GEMM can be position-dependent. Use a row-local teacher for
        # this test of the audit itself, independent of the CPU library.
        with (patch.object(model.teacher, "logits_from_standardized", lambda x: x.repeat(1, 3)[:, :24]),
              patch.multiple(learner, EPOCHS=2, MINIBATCH=8),
              patch.object(model, "_can_cache_teacher", return_value=True)):
            for name in ("control", "direct", "backward", "critic", "split"):
                model.load_state_dict(deepcopy(state))
                first = bf16_study.audit(model, [data], 3, name, baseline)
                model.load_state_dict(deepcopy(state))
                with bf16_math.mode(model, name):
                    stats = model.update([data], 3)
                self.assertEqual(first["signature"], bf16_study.signature(model, stats))
                self.assertEqual(first["cache_hits"] > 0, name != "direct")
                if name == "control":
                    reference = first["signature"]
                elif name == "direct":
                    self.assertEqual(reference, first["signature"])
                elif name == "critic":
                    self.assertEqual(first["deployed"]["policy"]["log"]["changed"], 0)
                    self.assertGreater(first["deployed"]["critic"]["changed"], 0)
                    for key in ("policy", "policy_optimizer"):
                        self.assertEqual(reference["hashes"][key], first["signature"]["hashes"][key])
