"""Small CPU-only checks for the isolated GPU investigation. No timed runs."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.training import torch_backend
from src.training.baseline import arena
from src.training.contracts import action_for_index
from src.training.ppo import learner, rollout
from test_pilot_network import random_pilot
from work.ppo import gpu_audit, gpu_deployments, gpu_investigation, gpu_variants
from work.ppo.performance_learning import learner_hashes


def fight(n=19):
    rng = np.random.default_rng(42)
    return rollout.Fight(rng.normal(size=(n, 9)).astype(np.float16),
                         rng.integers(24, size=n, dtype=np.int64),
                         rng.normal(size=n).astype(np.float32), np.zeros(n, np.float32))


class ComparisonTests(unittest.TestCase):
    def test_restore_fights_with_and_without_bootstrap_and_reject_mismatched_hashes(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        fights = [fight(3), fight(5)]
        fights[0].ends[-1] = 1
        for final in (None, np.ones(9, np.float16)):
            fights[1] = replace(fights[1], final_observation=final, quiet_cost=1.25)
            gpu_investigation.save_fights(root, fights)
            restored = gpu_investigation.load_fights(root)
            self.assertEqual(gpu_investigation.records(fights), gpu_investigation.records(restored))
        (root / "hashes.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "Frozen fight"):
            gpu_investigation.load_fights(root)

    def test_reversed_orders_pair_rounds_and_exclude_warmup(self):
        arms = ["control", "cache", "partial"]
        orders = list(gpu_variants.orders(arms, 4))
        self.assertEqual(orders[0], (0, arms))
        for first, second in ((1, 2), (3, 4)):
            self.assertEqual(orders[first][1], orders[second][1][::-1])
        rows = [dict(pair=pair, arm=arm, seconds=(2 if arm == "control" else 1) * pair if pair else 99)
                for pair, order in orders for arm in order if arm != "partial" or pair < 3]
        results = gpu_variants.paired_results(rows)
        self.assertNotIn("partial", results)
        self.assertEqual(results["cache"], dict(rounds=4, seconds=2.5, speedup=2., interval=[2., 2.]))

    def test_numerical_limits_and_nonfinite_values(self):
        reference = np.array([0., 2.])
        self.assertEqual(gpu_audit.errors(reference, reference + 2e-5)["violations"], 1)
        self.assertEqual(gpu_audit.errors(reference, reference + 2e-5, relative=False)["violations"], 2)
        with self.assertRaises(ValueError):
            gpu_audit.errors(reference, np.array([np.inf, 0.]))

    def test_sampled_divergence_uses_only_active_decisions(self):
        job = rollout.EvaluationJob(arena.ArenaMatch("Yehat", "Orz", 141700), "test", greedy=False)
        seed = rollout.stable_seed("pilot", rollout.battle_key(job.match))
        noise = np.random.default_rng(seed).gumbel(size=(2, 24))
        a = np.zeros((4, 24), np.float32)
        b = a.copy()
        b[3, 5] = 100
        i = int(noise[1].argmax())
        self.assertNotEqual(i, 5)
        mask = np.array([-1, action_for_index(int(noise[0].argmax())).mask, -1, action_for_index(i).mask])
        alt = mask.copy()
        alt[3] = action_for_index(5).mask
        first = gpu_deployments.first_difference(job, (None, mask, a), (None, alt, b))
        self.assertEqual((first["tick"], first["control"], first["trial"]), (3, i, 5))
        self.assertAlmostEqual(first["margin"], noise[1, i] - noise[1, 5])


class EagerStep(gpu_variants.CapturedStep):
    """Run the generated graph body on CPU, including the two eager optimizer steps."""

    def run(self, compute, rows):
        result = compute(rows)
        self.calls += 1
        self.model.critic_optimizer.step()
        self.model.policy_optimizer.step()
        return result


@unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
class VariantTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.multiple(learner, MINIBATCH=4, EPOCHS=3, KL_STOP=1e9))
        self.enterContext(patch.object(gpu_variants, "CapturedStep", EagerStep))
        self.pilot = random_pilot(input_size=9)

    def run_update(self, arm, iteration, n=19, progress=None):
        model = learner.PPOLearner(self.pilot, device="cpu", seed=31)
        update = gpu_variants.make_method(self.root, learner, arm)
        sizes = []

        def teacher(x):
            # Both row identity and matrix shape affect the teacher result.
            sizes.append(len(x))
            out = x.new_zeros((len(x), 24))
            out[:, 0] = x[:, 0] + (.125 if len(x) == learner.MINIBATCH else .5)
            return out

        with (patch.object(model.teacher, "logits_from_standardized", teacher),
              patch.object(model, "_can_cache_teacher", return_value=True)):
            result = update(model, [fight(n)], iteration, progress=progress)
        return (result, learner_hashes(model.state_dict())), sizes, getattr(model, "graph_calls", 0)

    def test_reshuffles_use_full_shape_cache_and_always_recompute_short_batches(self):
        expected, direct, _ = self.run_update("control", 3)
        actual, cached, _ = self.run_update("cache", 3)
        self.assertEqual(direct, [4, 4, 4, 4, 2] * 3)
        # Five full windows, one validation shuffle and the three direct tails.
        self.assertEqual(cached, [4] * 6 + [2] * 3)
        self.assertEqual(actual, expected)
        for n in (3, 17):
            with self.subTest(n=n):
                self.assertEqual(self.run_update("cache", 3, n)[0], self.run_update("control", 3, n)[0])

    def test_graph_body_matches_after_warmup_and_across_short_batches(self):
        steps = []
        actual, _, calls = self.run_update("graph", 3, progress=lambda done, total: steps.append((done, total)))
        self.assertEqual(calls, 9)
        self.assertEqual(steps, [(done, 15) for done in range(16)])
        self.assertEqual(actual, self.run_update("control", 3)[0])

    def test_no_teacher_during_warmup_and_only_final_batches_when_penalty_ends(self):
        for iteration, expected in ((0, []), (94, [2, 2, 2])):
            for arm in ("cache", "graph"):
                with self.subTest(iteration=iteration, arm=arm):
                    result, seen, calls = self.run_update(arm, iteration)
                    self.assertEqual(seen, expected)
                    self.assertEqual(calls, 0)
                    self.assertEqual(result, self.run_update("control", iteration)[0])

    def test_early_kl_stop_leaves_remaining_critic_updates_intact(self):
        with patch.object(learner, "KL_STOP", -1.0):
            expected = self.run_update("control", 3)[0]
            for arm in ("cache", "graph"):
                self.assertEqual(self.run_update(arm, 3)[0], expected)
