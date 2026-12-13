"""The isolated PPO screen uses the ordinary game and held-out deployment scores."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from src.persistence import read_json
from src.training import torch_backend
from src.training.contracts import OBSERVATION_INPUT_SIZE
from src.training.ppo import learner, rollout, trainer
from test_pilot_network import random_pilot
from work.ppo import challenge, stage6, stage6_continue


class LearningTargetTests(unittest.TestCase):
    def test_signed_harm_and_death_stay_on_the_last_decision(self):
        pilot = rollout.RecordingPilot(random_pilot(), seed=0, record_taken=True)
        pilot.in_play = True
        pilot.decide(np.zeros(OBSERVATION_INPUT_SIZE, np.float32))
        actor = object()
        simulation = SimpleNamespace(player1=actor)
        watch = SimpleNamespace(before=SimpleNamespace(self_ship=actor), quiet_frame=False,
                                observe=lambda sim: True, snapshot=lambda sim: None)
        pilot.watch = watch
        watch.effects = [SimpleNamespace(component=rollout.DEALT[0], amount=0.75),
                         SimpleNamespace(component=rollout.TAKEN[0], amount=0.5)]
        pilot.on_step(simulation)
        watch.effects = [SimpleNamespace(component=rollout.TAKEN[0], amount=-0.25),
                         SimpleNamespace(component=rollout.TAKEN[1], amount=1.0)]
        simulation.player1 = object()
        pilot.on_step(simulation)
        pilot.on_step(simulation)
        f = pilot.fight()
        self.assertEqual(f.ends.tolist(), [1])
        self.assertEqual(f.taken.tolist(), [1.25])
        self.assertEqual(f.learning_rewards(0.25).tolist(), [0.4375])
        self.assertEqual(f.learning_rewards(0).tolist(), [0.75])
        self.assertIs(f.learning_rewards(1), f.rewards)
        self.assertEqual(f.net_harm, -0.5)
        with self.assertRaises(ValueError):
            replace(f, taken=None).learning_rewards(0)

    def test_discount_reaches_bootstrap_and_trace_without_crossing_death(self):
        f = rollout.Fight(
            np.zeros((3, 1)), np.zeros(3), np.array([-1., -0.125, 0.5]), np.array([1, 0, 0]),
            quiet_cost=0.125, taken=np.array([1., 0., -0.5]),
        )
        values = np.array([1., 2., 3.])
        gamma = 0.9995
        result = learner.advantages([f], values, [4.], gamma=gamma, own_loss=0.)
        last = gamma * 4 - 3
        np.testing.assert_allclose(result, [
            -1., -0.125 + gamma * 3 - 2 + gamma * learner.LAMBDA * last, last,
        ])
        self.assertAlmostEqual(f.net_harm, -0.5)


class ScreenTests(unittest.TestCase):
    def test_trials_use_separate_seed_blocks_and_one_changed_setting(self):
        seeds = [s for i in range(stage6.ITERATIONS) for s in stage6.training_seeds(i)]
        self.assertEqual(len(set(seeds)), 30)
        self.assertFalse(set(seeds) & set(stage6.HELD_OUT))
        self.assertFalse(set(stage6.HELD_OUT) & set(trainer.FINAL_SEEDS + trainer.EVALUATION_SEEDS))
        for name, settings in stage6.TRIALS.items():
            changes = sum(v != stage6.TRIALS["control"][k] for k, v in settings.items())
            self.assertEqual(changes, int(name != "control"))

    @patch.object(trainer, "game_fingerprint", return_value="game")
    def test_continuation_keeps_previous_seeds_and_reserves_two_fresh_panels(self, _fingerprint):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            (source / "training.pth").write_bytes(b"iteration ten")
            run = stage6_continue.continuation("Umgah", source, {})
            later = stage6_continue.quiet_trial("Umgah", source, {})
            final = stage6_continue.hundred_trial("Umgah", source, {})
        self.assertEqual(list(run["trials"]), ["control", "long"])
        self.assertEqual(run["training_seeds"][:10], stage6.manifest("Umgah")["training_seeds"])
        self.assertEqual(run["training_seeds"][10], [100100, 100101, 100102])
        self.assertEqual(run["training_seeds"][-1], [100290, 100291, 100292])
        self.assertEqual(later["training_seeds"][:30], run["training_seeds"])
        self.assertEqual(len(later["training_seeds"]), 60)
        self.assertEqual(later["trials"]["control"], later["trials"]["reduced"])
        self.assertEqual(later["pace_overrides"]["reduced"],
                         dict(run["pace"], cost_per_10_seconds=0.05))
        self.assertEqual(final["training_seeds"][:60], later["training_seeds"])
        self.assertEqual(len(final["training_seeds"]), 100)
        self.assertEqual(final["trials"], {"control": run["trials"]["control"]})
        self.assertNotIn("pace_overrides", final)
        blocks = [*final["training_seeds"], stage6.HELD_OUT, trainer.FINAL_SEEDS,
                  trainer.EVALUATION_SEEDS, run["held_out"], run["rotating"],
                  later["held_out"], later["rotating"], final["held_out"], final["rotating"]]
        self.assertEqual(len(set().union(*blocks)), sum(map(len, blocks)))

    def test_evaluation_pairs_every_start_and_rejects_missing_or_mismatched_rows(self):
        rows = [rollout.Evaluation(opp, seed, cell, 0., 1., 1, 0)
                for opp in stage6.SHIP_TYPE_CATALOG_ORDER for seed in stage6.HELD_OUT
                for cell in stage6.deployment.CELL_ORDER]
        trial = [replace(r, dealt=0.5) for r in rows]
        result = stage6.compare(rows, trial)
        self.assertEqual(result["dealt"]["count"], 400)
        self.assertEqual(result["dealt"]["mean"], 0.5)
        self.assertEqual(result["early_empty_loss"]["mean"], -1.)
        self.assertEqual(len(result["by_cell"]), 100)
        with self.assertRaises(ValueError):
            stage6.compare(rows, trial[::-1])
        with self.assertRaises(ValueError):
            stage6.compare(rows[1:], trial[1:])
        with self.assertRaises(ValueError):
            stage6.compare(rows + rows, trial + trial)
        with self.assertRaises(ValueError):
            stage6.compare(rows, trial, stage6_continue.FIXED)

    @patch.object(stage6, "SHIP_TYPE_CATALOG_ORDER", ("Umgah",))
    @patch.object(stage6, "log")
    def test_rotations_count_each_start_once_and_group_repeated_geometry(self, _log):
        run = dict(rotating=[900, 901], rosters={r: {"Umgah": "coded"} for r in stage6_continue.ROSTERS})
        pilots = {name: random_pilot(seed) for seed, name in enumerate(("control", "long", "installed"))}

        def fly(function, jobs):
            self.assertIs(function, stage6_continue.fly_start)
            self.assertEqual(len(jobs), 18)
            for match, _, candidates, _ in jobs:
                self.assertEqual(set(candidates), {"coded", "control", "long", "installed"})
                result = stage6.deployment.DeploymentResult(
                    "Umgah", "Umgah", "default", match.seed, "SS", 0, 0, 0., 0, 1, 1, 0, 1, False,
                    frame_limit=challenge.FRAMES,
                )
                yield {name: challenge.Flight(replace(result, deployment_harm=float(name == "long")),
                                              ("Umgah",)) for name in candidates}

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "Umgah"
            panel = stage6_continue.rotating_panel
            data = panel(SimpleNamespace(map=fly), directory, "Umgah", pilots, run)
            comparison = data["comparisons"]["long_vs_control"]
            self.assertEqual(comparison["overall"]["paired_output"]["count"], 2)
            self.assertEqual(comparison["overall"]["paired_output"]["mean"], 1.)
            self.assertEqual(len(comparison["starts"]), 18)
            self.assertEqual(set(comparison["by_profile"]), set(challenge.PROFILES))
            self.assertEqual(set(comparison["by_roster"]), set(stage6_continue.ROSTERS))
            # JSON stores each flight's tuple of opponents as a list.
            self.assertEqual(panel(None, directory, "Umgah", pilots, run), json.loads(json.dumps(data)))
            with self.assertRaises(ValueError):
                panel(None, directory, "Umgah", pilots, dict(run, rotating=[902, 903]))

    @patch.object(trainer, "game_fingerprint", return_value="original")
    def test_resume_refuses_changed_game(self, fingerprint):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "Yehat"
            stage6.check_run(directory, "Yehat")
            stage6.check_run(directory, "Yehat")
            fingerprint.return_value = "updated"
            with self.assertRaises(ValueError):
                stage6.check_run(directory, "Yehat")

    @unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
    @patch.object(trainer, "game_fingerprint", return_value="game")
    @patch.object(stage6, "ITERATIONS", 1)
    @patch.object(learner, "WARMUP_ITERATIONS", 0)
    @patch.object(learner, "EPOCHS", 1)
    def test_common_samples_distinct_updates_and_resume(self, _fingerprint):
        copy = random_pilot(width=512)
        initial = dict(copy=trainer.pilot_arrays(copy),
                       learner=learner.PPOLearner(copy, device="cpu").state_dict())
        rng = np.random.default_rng(123)
        f = rollout.Fight(rng.standard_normal((12, OBSERVATION_INPUT_SIZE)).astype(np.float16),
                          np.arange(12), np.zeros(12), np.ones(12), taken=np.arange(12) / 12)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "Umgah"
            stage6.check_run(directory, "Umgah")
            def fly(function, jobs):
                self.assertIs(function, rollout.rollout)
                self.assertEqual(len(jobs), 300)
                self.assertTrue(all(j.record_taken for j in jobs))
                return [f]
            pilots = stage6.train(SimpleNamespace(map=fly), directory, "Umgah", initial, "cpu")
            history = read_json(directory / "history.json")
            self.assertEqual(len(history[0]["batches"]), 1)
            self.assertEqual(history[0]["updates"]["zero"]["learning_reward"], 5.5)
            self.assertNotEqual(pilots["zero"].matchup_key("Umgah"), pilots["control"].matchup_key("Umgah"))
            resumed = stage6.train(None, directory, "Umgah", initial, "cpu")
            for name in pilots:
                self.assertEqual(pilots[name].matchup_key("Umgah"), resumed[name].matchup_key("Umgah"))

            # Continue two branches in their own directory without repeating the first fights.
            torch = torch_backend.require_torch()
            def load(path):
                return torch.load(path / "training.pth", weights_only=True, map_location="cpu")

            parent = load(directory)
            saved_bytes = (directory / "training.pth").read_bytes()
            copy.save(directory / "copy.npz")
            for name in stage6_continue.BRANCHES:
                panel = dict(run=stage6.manifest("Umgah"), pilot=pilots[name].matchup_key("Umgah"))
                (directory / (name + ".json")).write_text(json.dumps(panel))
            with patch.object(stage6, "ROOT", directory.parent):
                _, _, old = stage6_continue.load_parent(directory, "Umgah", "cpu")
                self.assertEqual(set(old), {"control1", "long1"})
                (directory / "long.json").write_text(json.dumps(dict(panel, pilot="stale")))
                with self.assertRaisesRegex(ValueError, "Unverified iteration 1 long"):
                    stage6_continue.load_parent(directory, "Umgah", "cpu")

            target = directory / "continued"
            run = stage6.manifest("Umgah")
            run["training_seeds"].append(stage6.training_seeds(1))
            run["trials"] = {k: stage6.TRIALS[k] for k in stage6_continue.BRANCHES}
            stage6.check_run(target, "Umgah", run=run)

            def next_batch(function, jobs):
                self.assertEqual({j.match.seed for j in jobs}, set(stage6.training_seeds(1)))
                return fly(function, jobs)

            stage6.train(SimpleNamespace(map=next_batch), target, "Umgah", initial, "cpu",
                         run=run, parent=parent)
            after = load(target)
            self.assertEqual((directory / "training.pth").read_bytes(), saved_bytes)
            self.assertEqual(after["history"][:1], history)
            self.assertEqual(set(after["models"]), set(stage6_continue.BRANCHES))
            for model in after["models"].values():
                for optimizer in ("policy_optimizer", "critic_optimizer"):
                    self.assertTrue(all(v["step"].item() == 2 for v in model[optimizer]["state"].values()))
            with self.assertRaises(ValueError):
                stage6.train(None, target, "Umgah", initial, "cpu", run=dict(run, harm=0), parent=parent)

            # Both trials start with identical policies but require different rollout costs.
            fork = stage6_continue.fork_control(after)
            quiet = stage6_continue.quiet_trial("Umgah", target, {})
            quiet["training_seeds"] = [stage6.training_seeds(i) for i in range(3)]
            branch = directory / "quiet"
            stage6.check_run(branch, "Umgah", run=quiet)
            costs = []
            def quiet_batch(function, jobs):
                costs.append(jobs[0].pace.cost_per_10_seconds)
                self.assertTrue(all(j.pace.limit_seconds == 15 for j in jobs))
                return fly(function, jobs)

            stage6.train(SimpleNamespace(map=quiet_batch), branch, "Umgah", initial, "cpu",
                         run=quiet, parent=fork)
            self.assertEqual(costs, [0.25, 0.05])
            trained = load(branch)
            for model in trained["models"].values():
                for optimizer in ("policy_optimizer", "critic_optimizer"):
                    self.assertTrue(all(v["step"].item() == 3 for v in model[optimizer]["state"].values()))

            final = stage6_continue.hundred_trial("Umgah", branch, {})
            final["training_seeds"] = [stage6.training_seeds(i) for i in range(4)]
            last = directory / "last"
            stage6.check_run(last, "Umgah", run=final)
            costs.clear()
            stage6.train(SimpleNamespace(map=quiet_batch), last, "Umgah", initial, "cpu",
                         run=final, parent=trained)
            self.assertEqual(costs, [0.25])
            result = load(last)
            self.assertEqual(set(result["models"]), {"control"})
            self.assertEqual(result["history"][:3], trained["history"])
            for optimizer in ("policy_optimizer", "critic_optimizer"):
                steps = result["models"]["control"][optimizer]["state"].values()
                self.assertTrue(all(v["step"].item() == 4 for v in steps))
