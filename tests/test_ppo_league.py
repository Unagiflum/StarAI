"""The opponent pool and the training schedule (spec D7, D8)."""

import json
import os
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np

import src.const as const
from src.training import torch_backend
from src.training.baseline import arena
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER
from src.training.model_registry import PilotRepository
from src.training.original import OriginalController
from src.training.ppo import identity, league, rollout
from src.training.ppo.rollout import BASELINE, Evaluation
from src.training.ppo.schedule import (
    DEFAULT_TURN_ITERATIONS,
    ExploiterSettings,
    Schedule,
    load_schedule,
    read_progress,
    save_schedule,
)

from test_pilot_network import random_pilot
from test_ppo_training import fight


class PoolTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.pool = league.OpponentPool.beside(Path(directory.name))

    def test_score_keys_and_panel_halves_follow_insertions_even_when_the_clock_reverses(self):
        pilot = random_pilot(width=8)
        other = league.OpponentPool(self.pool.directory.parent / "another")

        def populate(pool, times):
            with mock.patch.object(league.time, "time", side_effect=times):
                return [
                    pool.add(ship, pilot, kind=league.EXPLOITER, iteration=30)
                    for ship in ("Vux", "Vux", "Yehat", "Yehat")
                ]

        first = populate(self.pool, [5, 5, 2, 2])
        second = populate(other, [100, 110, 120, 130])
        names = [item.name for item in first]
        self.assertEqual(names, [item.name for item in second])
        self.assertEqual(len(set(names)), 4)
        self.assertEqual(len({item.path(self.pool) for item in first}), 4)
        rows = [Evaluation("", 0, "", dealt=i, taken=0, frames=1, longest_gap=0) for i in range(4)]
        summary = league.summarize_panel(names, rows, self.pool)
        self.assertEqual((summary["pool_older"], summary["pool_newer"]), (0.5, 2.5))

    def test_legacy_pool_cannot_feed_or_be_overwritten_by_a_new_run(self):
        folder = self.pool.ship_directory("Vux")
        folder.mkdir(parents=True)
        index = folder / "index.json"
        old = '[{"name":"old timestamped opponent"}]'
        index.write_text(old)
        with self.assertRaisesRegex(RuntimeError, "Incompatible opponent pool"):
            self.pool.check_compatible()
        with self.assertRaisesRegex(RuntimeError, "Incompatible opponent pool"):
            self.pool.add("Vux", random_pilot(width=8), kind=league.MAIN, iteration=1)
        self.assertEqual(index.read_text(), old)
        self.assertEqual(list(folder.iterdir()), [index])

    def test_earlier_builds_pool_entries_keep_their_sequence_across_ships(self):
        pilot = random_pilot(width=8)
        entry = self.pool.add("Vux", pilot, kind=league.MAIN, iteration=1)
        index = self.pool.ship_directory("Vux") / "index.json"
        sequence = self.pool.directory / "sequence.json"
        rows = json.loads(index.read_bytes())
        self.assertNotIn("game", rows[0])
        rows[0]["game"] = "old"
        index.write_text(json.dumps(rows))
        sequence.write_text(json.dumps({"sequence": 1, "game": "old"}))

        self.assertEqual(self.pool.newest("Vux"), entry)
        second = self.pool.add("Yehat", pilot, kind=league.MAIN, iteration=2)
        self.assertEqual(second.sequence, 2)
        self.assertEqual(json.loads(sequence.read_bytes()), {"sequence": 2})
        self.pool.check_compatible()

        for value in (1, {"sequence": 1}, {"sequence": False}, {}):
            sequence.write_text(json.dumps(value))
            with self.assertRaisesRegex(RuntimeError, "opponent pool"):
                self.pool.add("Orz", pilot, kind=league.MAIN, iteration=3)
            self.assertFalse(self.pool.ship_directory("Orz").exists())
            self.assertEqual(json.loads(sequence.read_bytes()), value)

    def test_the_pool_keeps_the_newest_versions_and_a_few_spaced_out_older_ones(self):
        pilot = random_pilot(width=8)
        for iteration in range(0, 130, 10):
            self.pool.add("Vux", pilot, kind=league.MAIN, iteration=iteration)

        def iterations():
            return [(entry.iteration, entry.kept) for entry in self.pool.entries("Vux")]

        # Leaving the newest five: 0 is kept, 50 is the next 50 iterations on.
        newest = [(iteration, False) for iteration in range(80, 130, 10)]
        self.assertEqual(iterations(), [(0, True), (50, True), *newest])
        self.assertEqual(len(list(self.pool.ship_directory("Vux").glob("*.npz"))), 7)
        self.assertEqual(self.pool.newest("Vux").iteration, 120)
        self.assertIsNone(self.pool.newest("Vux", league.EXPLOITER))
        self.assertEqual(self.pool.entries("Spathi"), [])

        # An exploiter leaving the newest isn't kept; 100 replaces 0.
        self.pool.add("Vux", pilot, kind=league.EXPLOITER, iteration=30)
        for iteration in (130, 140):
            self.pool.add("Vux", pilot, kind=league.MAIN, iteration=iteration)
        self.assertEqual(iterations()[:2], [(50, True), (100, True)])
        self.assertEqual(len(self.pool.entries("Vux")), league.KEPT_VERSIONS + league.POOL_VERSIONS)
        self.assertEqual(
            len(list(self.pool.ship_directory("Vux").glob("*.npz"))), league.KEPT_VERSIONS + league.POOL_VERSIONS
        )

    def test_scripted_mix_and_weighted_pool_versions(self):
        pilot = random_pilot(width=8)
        easy = self.pool.add("Vux", pilot, kind=league.MAIN, iteration=1)
        hard = self.pool.add("Vux", pilot, kind=league.MAIN, iteration=2)
        matches = [arena.ArenaMatch("Yehat", "Vux", seed) for seed in range(2000)]
        scores = {easy.name: 2.0, hard.name: -2.0}

        chosen = league.choose_opponents(matches, self.pool, scores, random.Random(0))

        names = [name for _opponent, name in chosen]
        baselines = names.count(league.baseline_name("Vux"))
        originals = names.count(league.original_name("Vux"))
        self.assertAlmostEqual(baselines / len(names), 0.35, delta=0.04)
        self.assertAlmostEqual(originals / len(names), 0.15, delta=0.03)
        self.assertAlmostEqual((baselines + originals) / len(names), 0.5, delta=0.04)
        self.assertGreater(names.count(hard.name), 3 * names.count(easy.name))
        self.assertGreater(names.count(easy.name), 0)
        for opponent, name in chosen:
            self.assertEqual(opponent.original, name == league.original_name("Vux"))
            if name == hard.name:
                self.assertEqual(opponent.pilot_path, str(hard.path(self.pool)))
                self.assertFalse(opponent.greedy)

    def test_no_versions_uses_both_scripts_but_exploiter_fallback_stays_coded(self):
        matches = [arena.ArenaMatch("Spathi", "Orz", i) for i in range(2000)]
        actual = league.choose_opponents(matches, self.pool, {}, random.Random(7))
        self.assertEqual(actual, league.choose_opponents(matches, None, {}, random.Random(7)))
        original = (rollout.ORIGINAL, league.original_name("Orz"))
        coded = (BASELINE, league.baseline_name("Orz"))
        self.assertEqual(set(actual), {coded, original})
        self.assertAlmostEqual(actual.count(original) / len(actual), 0.3, delta=0.03)
        exploiters = league.choose_opponents(matches, self.pool, {}, random.Random(7), only={})
        self.assertEqual(set(exploiters), {coded})

    def test_original_rollout_and_evaluation_fly_the_selected_hull_at_zero_delay(self):
        match = arena.ArenaMatch("Yehat", "Orz", 172)
        path = self.pool.directory.parent / "sample.npz"
        random_pilot(width=8).save(path)
        job = rollout.RolloutJob(match, str(path), opponent=rollout.ORIGINAL, frames=64)
        pilot = job.opponent.controller(rollout.battle_key(match), match.opponent)
        self.assertIsInstance(pilot, OriginalController)
        self.assertEqual(pilot.ship_name, "Orz")
        self.assertEqual(rollout.EvaluationJob(match, str(path)).opponent, BASELINE)
        with self.assertRaises(ValueError):
            rollout.Opponent(pilot_path=str(path), original=True)
        # Only the Original opponent's delay changes. Both the resulting
        # trajectory and the trainee's own sampled delay should be identical.
        sampled = rollout.with_training_delays(match)

        def run(delay):
            fixed = replace(sampled, opponent_perception_delay=delay)
            with mock.patch.object(rollout, "with_training_delays", return_value=fixed):
                return rollout.rollout(job)

        with mock.patch.object(OriginalController, "observe", wraps=OriginalController.observe) as observe:
            first, second = run(0), run(10)
            self.assertEqual(observe.call_count, 128)
            check = rollout.evaluate(rollout.EvaluationJob(
                match, str(path), opponent=rollout.ORIGINAL, frame_limit=12))
            self.assertEqual(observe.call_count, 128 + check.frames)
        self.assertEqual(len(first), 64)
        np.testing.assert_array_equal(first.observations, second.observations)
        np.testing.assert_array_equal(first.actions, second.actions)
        np.testing.assert_array_equal(first.rewards, second.rewards)

    def test_ships_without_versions_meet_their_baseline_and_exploiters_meet_given_pilots(self):
        entry = self.pool.add("Vux", random_pilot(width=8), kind=league.MAIN, iteration=1)
        matches = [arena.ArenaMatch("Yehat", "Spathi", 1), arena.ArenaMatch("Yehat", "Vux", 2)]

        plain = league.choose_opponents(matches, self.pool, {}, random.Random(0), baseline_share=0.0)
        only = league.choose_opponents(matches, self.pool, {}, random.Random(0), only={"Vux": entry})

        self.assertEqual(plain[0], (BASELINE, league.baseline_name("Spathi")))
        self.assertEqual(plain[1][1], entry.name)
        self.assertEqual(only[0], (BASELINE, league.baseline_name("Spathi")))
        self.assertEqual(only[1][1], entry.name)

    def test_one_pool_read_per_opponent_preserves_draws_even_for_empty_pools(self):
        self.pool.add("Vux", random_pilot(width=8), kind=league.MAIN, iteration=1)
        matches = arena.build_matches(["Yehat"], ["Vux", "Spathi"], [1, 2, 3])
        rng = random.Random(10)
        expected = [league.choose_opponents([m], self.pool, {}, rng)[0] for m in matches]
        with mock.patch.object(self.pool, "entries", wraps=self.pool.entries) as entries:
            actual = league.choose_opponents(matches, self.pool, {}, random.Random(10))
        self.assertEqual(actual, expected)
        self.assertEqual(entries.call_args_list, [mock.call("Vux"), mock.call("Spathi")])

    def test_scores_follow_recent_net_harm(self):
        scores = {}
        league.update_scores(scores, ["a", "a"], [fight([1.0], [0]), fight([-1.0], [0])])

        self.assertAlmostEqual(scores["a"], 1.0 - league.SCORE_SMOOTHING * 2.0)

    def test_the_panel_meets_every_version_but_no_baseline_and_compares_older_with_newer(self):
        # The baselines are left to the check that ends every turn (2026-12-08).
        older = self.pool.add("Vux", random_pilot(width=8), kind=league.MAIN, iteration=1)
        newer = self.pool.add("Vux", random_pilot(width=8), kind=league.MAIN, iteration=2)

        jobs = league.panel_jobs("Yehat", "pilot.npz", self.pool)
        names = [name for _job, name in jobs]

        per_pairing = len(league.PANEL_SEEDS) * 4
        self.assertEqual(len(names), 2 * per_pairing)
        self.assertEqual(names.count(older.name), per_pairing)
        self.assertTrue(all(job.opponent.greedy for job, _name in jobs))
        self.assertTrue(all(job.opponent.pilot_path for job, _name in jobs))
        self.assertEqual(league.panel_jobs("Yehat", "pilot.npz", league.OpponentPool(self.pool.directory / "x")), [])

        def row(net):
            return Evaluation("", 0, "", dealt=max(net, 0), taken=max(-net, 0), frames=1, longest_gap=0)

        rows = [row(-1.0 if name == older.name else 1.0) for name in names]
        summary = league.summarize_panel(names, rows, self.pool)

        self.assertEqual(summary["pool_versions"], 2)
        self.assertNotIn("baselines", summary)
        self.assertAlmostEqual(summary["pool_older"], -1.0)
        self.assertAlmostEqual(summary["pool_newer"], 1.0)
        self.assertIsNone(summary["pool_kept"])
        self.assertEqual(summary["pace_p90"], 0.0)
        self.assertEqual(summary["results"][older.name], [-1.0, per_pairing])

    def test_the_panel_flies_kept_older_versions_when_asked_and_reports_them_apart(self):
        pilot = random_pilot(width=8)
        for iteration in range(0, 60, 10):
            self.pool.add("Vux", pilot, kind=league.MAIN, iteration=iteration)
        kept = self.pool.entries("Vux")[0]
        self.assertTrue(kept.kept)

        without = [name for _job, name in league.panel_jobs("Yehat", "p.npz", self.pool, include_kept=False)]
        names = [name for _job, name in league.panel_jobs("Yehat", "p.npz", self.pool)]
        self.assertNotIn(kept.name, without)
        self.assertIn(kept.name, names)

        def row(name):
            net = -2.0 if name == kept.name else 1.0
            gap = 30 * const.FPS if name == kept.name else const.FPS
            return Evaluation("", 0, "", dealt=max(net, 0), taken=max(-net, 0), frames=1, longest_gap=gap)

        summary = league.summarize_panel(names, [row(name) for name in names], self.pool)
        self.assertAlmostEqual(summary["pool_kept"], -2.0)
        self.assertAlmostEqual(summary["pool_older"], 1.0)
        self.assertAlmostEqual(summary["pool_newer"], 1.0)
        self.assertEqual(summary["pool_versions"], league.POOL_VERSIONS + 1)
        # 8 of 48 fights were 30 s quiet: more than a tenth, so the P90 is 30 s.
        self.assertAlmostEqual(summary["pace_p90"], 30.0)
        without_rows = [row(name) for name in without]
        self.assertAlmostEqual(league.summarize_panel(without, without_rows, self.pool)["pace_p90"], 1.0)


class FakeWorkers:
    """Stands in for the worker processes: evaluations come back with a set
    net harm and rollouts as short synthetic fights."""

    def __init__(self, net=0.25):
        self.net = net
        self.jobs = []

    def map(self, function, jobs, chunksize=1):
        jobs = list(jobs)
        self.jobs.extend(jobs)
        if function is rollout.evaluate:
            return [
                Evaluation(job.match.opponent, job.match.seed,
                           arena.CELL_CODES[job.match.ship_condition, job.match.opponent_condition],
                           dealt=self.net, taken=0.0, frames=60, longest_gap=0)
                for job in jobs
            ]
        rng = np.random.default_rng(len(self.jobs))
        return [fight(rng.normal(0, 1, 8), [0] * 7 + [1]) for _job in jobs]


class ExploiterWorkers(FakeWorkers):
    """Evaluations where the pilot deals 0.5 and the baseline 0.1."""

    def map(self, function, jobs, chunksize=1):
        if function is not rollout.evaluate:
            return super().map(function, jobs, chunksize)
        jobs = list(jobs)
        self.jobs.extend(jobs)
        return [
            Evaluation(job.match.opponent, job.match.seed,
                       arena.CELL_CODES[job.match.ship_condition, job.match.opponent_condition],
                       dealt=0.5 if job.pilot_path else 0.1,
                       taken=0.0, frames=60, longest_gap=0)
            for job in jobs
        ]


class PausingWorkers(FakeWorkers):
    """Results come one at a time, as the worker pool's do; the pause comes
    after ``after`` of them, and closing the results (which cancels the
    fights still waiting) is noted."""

    def __init__(self, after, net=0.25):
        super().__init__(net)
        self.after = after
        self.returned = 0
        self.closed = False

    def paused(self):
        return self.returned >= self.after

    def map(self, function, jobs, chunksize=1):
        results = super().map(function, jobs, chunksize)

        def one_at_a_time():
            try:
                for result in results:
                    self.returned += 1
                    yield result
            finally:
                self.closed = True

        return one_at_a_time()


class FightPoolTests(unittest.TestCase):
    """``FightPool.fly``, with threads standing in for the worker processes
    and the pool's abandon event read as ``arena.run_match`` reads it."""

    def pool(self, workers=2):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        from src.training.ppo import trainer

        executor = ThreadPoolExecutor(max_workers=workers)
        self.addCleanup(executor.shutdown, wait=True)
        return trainer.FightPool(executor, workers, threading.Event())

    def endless(self, pool, started):
        """A fight that lasts until the pool's workers are told to give up."""

        import time

        def fly(job):
            started.append(job)
            while not pool.abandon.is_set():
                time.sleep(0.005)
            raise arena.FightAbandoned()

        return fly

    def test_results_come_in_the_jobs_order_and_each_is_counted(self):
        import time

        from src.training.ppo import trainer

        pool = self.pool()
        counts = []

        def fly(job):
            time.sleep(0.01 * (5 - job))
            return job * 10

        results = trainer.collect(pool, fly, range(5), lambda: False, counts.append)

        self.assertEqual(results, [0, 10, 20, 30, 40])
        self.assertEqual(counts, [1, 2, 3, 4, 5])
        self.assertFalse(pool.abandon.is_set())

    def test_a_pause_gives_up_the_fights_under_way_and_starts_no_more(self):
        """2026-12-08: a pause used to wait for every fight under way, and
        for those queued behind them, about 8 s in all."""

        import time

        from src.training.ppo import trainer

        pool = self.pool(workers=2)
        started = []
        began = time.time()

        with self.assertRaises(trainer.Paused):
            pool.fly(self.endless(pool, started), range(6), lambda: len(started) >= 2)

        self.assertLess(time.time() - began, 1.0)
        # One fight per worker: none waited queued behind them.
        self.assertEqual(sorted(started), [0, 1])
        # The pool is ready for the next fights.
        self.assertFalse(pool.abandon.is_set())

    def test_a_failed_fight_gives_up_the_others_and_raises_its_error(self):
        pool = self.pool(workers=2)
        started = []
        endless = self.endless(pool, started)

        def fly(job):
            if job == 1:
                raise ValueError("fight 1 failed")
            return endless(job)

        with self.assertRaisesRegex(ValueError, "fight 1 failed"):
            pool.fly(fly, range(4), lambda: False)
        self.assertEqual(started, [0])

    def test_the_workers_are_given_the_pools_abandon_event(self):
        from src.training.ppo import trainer

        made = {}
        with mock.patch.dict(os.environ), \
                mock.patch.object(trainer.torch_backend, "require_torch"), \
                mock.patch.object(trainer, "ProcessPoolExecutor", side_effect=lambda **options: made.update(options)):
            pool = trainer.open_pool(3)

        self.assertEqual((pool.workers, made["max_workers"]), (3, 3))
        self.assertIs(made["initializer"], arena._worker_init)
        self.assertEqual(made["initargs"], (arena.DEFAULT_PERCEPTION_DELAY, pool.abandon, True,
                                            trainer.game_fingerprint()))

        self.addCleanup(arena.abandon_fights_on, None)
        with mock.patch.object(arena, "request_current_process_below_normal_priority"), \
                mock.patch.object(arena, "request_current_process_high_qos"), \
                mock.patch.object(arena, "_COMPACT_RESOURCES", None), \
                mock.patch.object(arena, "apply_arena_settings"):
            arena._worker_init(*made["initargs"])
            self.assertIsNotNone(arena._COMPACT_RESOURCES)
        self.assertIs(arena._abandon, pool.abandon)

    def test_mismatched_worker_cannot_begin_and_changed_batch_cannot_return(self):
        with (mock.patch.object(arena, "request_current_process_below_normal_priority"),
              mock.patch.object(arena, "request_current_process_high_qos"),
              mock.patch.object(arena, "apply_arena_settings") as apply):
            with self.assertRaisesRegex(RuntimeError, "different game"):
                arena._worker_init(expected_game="different")
            apply.assert_not_called()

        pool = self.pool()
        with mock.patch.dict(os.environ):
            def change(job):
                os.environ["OPENBLAS_CORETYPE"] = "changed"
                return job

            with self.assertRaisesRegex(RuntimeError, "dependencies changed"):
                pool.fly(change, [1], lambda: False)
        self.assertEqual(pool.fly(abs, [-2], lambda: False), [2])


class TrainerTestCase(unittest.TestCase):
    """A repository and opponent pool in a temporary folder."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.repository = PilotRepository(root / "release", root / "models")
        self.pool = league.OpponentPool.beside(self.repository.user_dir)

    def training(self, ship="Yehat", **options):
        from src.training.ppo import trainer

        options.setdefault("log", lambda _: None)
        training = trainer.ShipTraining(
            ship, repository=self.repository, device="cpu", pool=self.pool, **options
        )
        self.addCleanup(training.close)
        return training

    def trained(self, ship="Yehat", iteration=12, **options):
        """A main pilot past its copy, saved as if it had trained."""

        from src.training.ppo import learner, trainer

        copy = random_pilot(width=512)
        training = self.training(ship, **options)
        training.state["copy"] = trainer.pilot_arrays(copy)
        training.state["stage"] = trainer.STAGE_PPO
        training.state["iteration"] = iteration
        training.learner = learner.PPOLearner(copy, device="cpu")
        training._save(training.learner.pilot(), note="test")
        return training


@unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
class TrainerLeagueTests(TrainerTestCase):
    def test_new_copy_enforces_symmetry_in_the_game_pool_and_both_learners(self):
        from src.training.contracts import OBSERVATION_INPUT_SIZE
        from src.training.model_loader import load_inference_model
        from src.training.pilot_network import PilotWeights
        from src.training.ppo import reflection, trainer

        main = self.training()
        workers = FakeWorkers()
        rows = np.random.default_rng(5).normal(size=(24, OBSERVATION_INPUT_SIZE)).astype(np.float16)
        with mock.patch.object(main, "_copy_data", return_value=(rows, np.arange(24))):
            self.assertTrue(main.make_copy(workers))
        checked = {job.pilot_path for job in workers.jobs if job.pilot_path}
        self.assertEqual(len(checked), 1)
        pilot = PilotWeights.load(next(iter(checked)))
        self.assertTrue(pilot.enforce_symmetry)
        self.assertTrue(main.learner.pilot().enforce_symmetry)
        self.assertTrue(main.state["champion"]["pilot"]["enforce_symmetry"])
        stored = self.repository.user_pilot("Yehat")
        game = load_inference_model(stored, device_choice="cpu").model
        self.assertTrue(game.enforce_symmetry)
        entry = self.pool.add("Yehat", pilot, kind=league.MAIN, iteration=0)
        for other in (trainer.flyable_pilot(stored), rollout.load_pilot(str(entry.path(self.pool)))):
            self.assertEqual(other.matchup_key("Yehat"), pilot.matchup_key("Yehat"))

        torch = torch_backend.require_torch()
        x = torch.tensor(rows).float()
        y = reflection.Reflection(torch, "cpu").observations(x)
        with torch.no_grad():
            torch.testing.assert_close(game(x), game(y)[:, reflection.ACTIONS], rtol=0, atol=0)
            np.testing.assert_allclose(game(x), pilot.logits(rows), rtol=1e-4, atol=1e-5)
            for training in (self.training(), self.training(role=trainer.ROLE_EXPLOITER)):
                training._ensure_learner()
                model = training.learner
                self.assertTrue(model.pilot().enforce_symmetry)
                torch.testing.assert_close(model.policy(x), game(x), rtol=0, atol=0)
                torch.testing.assert_close(model.teacher(x), game(x), rtol=0, atol=0)
                torch.testing.assert_close(model.critic(x), model.critic(y), rtol=0, atol=0)

    def test_resume_ignores_build_on_schedule_metadata_main_and_exploiter(self):
        from src.training.ppo import pilot_files, trainer

        main = self.trained()
        plan = Schedule(ships=("Yehat",)).start_run({"Yehat": 12})
        self.assertNotIn("game", plan.to_json())
        self.assertEqual(plan, Schedule.from_json(dict(plan.to_json(), game="previous")))
        pilot_files.check_training_files(plan, self.repository.user_dir)
        metadata = json.loads(main.metadata_path.read_bytes())
        metadata["training"]["game"] = "previous"
        main.metadata_path.write_text(json.dumps(metadata))
        exploiter = self.training(role=league.EXPLOITER)
        for session in (exploiter, main):
            saved = dict(session.state, game="previous", opponent_scores={"Vux:baseline": 0.75})
            trainer._write_state(session.state_path, saved)

        with mock.patch.object(identity, "loaded", side_effect=AssertionError("Unexpected source scan")):
            pilot_files.check_training_files(plan, self.repository.user_dir)
            trainer.check_resume(plan.ships, self.repository, self.pool, main.runtime)
            for session in (exploiter, main):
                before = session.state_path.read_bytes()
                resumed = self.training(role=session.role)
                self.assertEqual(resumed.state["opponent_scores"], {"Vux:baseline": 0.75})
                self.assertEqual(resumed.state["seed_base"], session.state["seed_base"])
                self.assertEqual(resumed.iteration, session.iteration)
                self.assertEqual(session.state_path.read_bytes(), before)

        with self.assertRaisesRegex(RuntimeError, "Incompatible paused"):
            pilot_files.check_training_files(replace(plan, version=3), self.repository.user_dir)
        metadata["training"]["state_version"] = 3
        main.metadata_path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(RuntimeError, "Incompatible PPO save"):
            pilot_files.check_training_files(plan, self.repository.user_dir)

    def test_unsaved_exploiter_retries_and_next_exploiter_gets_new_streams(self):
        from src.training.ppo import trainer

        self.trained(iteration=30)

        def streams():
            training = self.training(role=league.EXPLOITER, exploiter_run=(0, 0))
            training._ensure_learner()
            self.assertFalse(training.state_path.exists())
            return training.state["seed_base"], training.learner.seed

        with mock.patch.object(trainer.time, "time", return_value=123.0):
            first = streams()
        self.assertEqual(streams(), first)
        self.pool.add("Yehat", random_pilot(width=8), kind=league.EXPLOITER, iteration=30)
        for i in range(league.POOL_VERSIONS):
            self.pool.add("Yehat", random_pilot(width=8), kind=league.MAIN, iteration=40+i)
        self.assertIsNone(self.pool.newest("Yehat", league.EXPLOITER))
        following = streams()
        self.assertNotEqual(first[0], following[0])
        self.assertNotEqual(first[1], following[1])

    def test_endless_main_skips_reserved_exploiter_ranges(self):
        from src.training.ppo import trainer

        boundary = (trainer.EXPLOITER_SEED_BASE - trainer.TRAINING_SEED_BASE) // 10
        main = [seed for i in range(boundary - 1, boundary + 141)
                for seed in trainer.iteration_seeds(trainer.TRAINING_SEED_BASE, i, league.MAIN)]
        # Preserve all seeds used by earlier 30-iteration exploiters.
        exploiters = {seed for slot in range(3) for i in range(30)
                      for seed in trainer.iteration_seeds(trainer.EXPLOITER_SEED_BASE +
                                                         slot * trainer.EXPLOITER_SEED_STRIDE, i, league.EXPLOITER)}
        self.assertEqual(main[3], trainer.EXPLOITER_SEED_BASE + 300)
        self.assertEqual(main, sorted(set(main)))
        self.assertTrue(exploiters.isdisjoint(main))

    def test_incompatible_learner_rejected_before_the_schedule_advances(self):
        from src.training.ppo import service, trainer

        last = self.trained(ship="Vux", iteration=30)
        settings = dict(last.state["runtime"])
        last.state["runtime"] = dict(settings, threads=settings["threads"] + 1)
        trainer._write_state(last.state_path, last.state)
        path = self.repository.user_dir.parent / "schedule.json"
        save_schedule(Schedule(ships=("Yehat", "Vux")).start_run({"Vux": 30}), path)
        previous = path.read_bytes()
        # The saved fixture is a CPU learner. Isolate a thread mismatch
        # even when earlier tests have initialized the host's CUDA runtime.
        with (
            mock.patch("src.training.windows_qos.request_current_process_below_normal_priority"),
            mock.patch.object(torch_backend.require_torch().cuda, "is_available", return_value=False),
            mock.patch.object(trainer, "open_pool") as open_pool,
        ):
            with self.assertRaisesRegex(RuntimeError, "Incompatible PPO settings"):
                service._run(path, self.repository.default_dir, self.repository.user_dir, None, None, 1, print)
        open_pool.assert_not_called()
        self.assertEqual(previous, path.read_bytes())
        last.state.update(runtime=settings, version=trainer.STATE_VERSION - 1)
        trainer._write_state(last.state_path, last.state)
        with self.assertRaisesRegex(RuntimeError, "Incompatible PPO state"):
            self.training("Vux", replace_existing=True)
        self.assertFalse((path.parent / "models_backup").exists())

    def test_a_turn_ends_with_a_snapshot_and_a_panel_the_screen_can_show(self):
        training = self.trained(fight_frames=120 * const.FPS)
        workers = FakeWorkers(net=0.25)

        summary = training.end_turn(workers)

        self.assertEqual([entry.iteration for entry in self.pool.entries("Yehat")], [12])
        self.assertAlmostEqual(summary["pool_newer"], 0.25)
        self.assertIsNone(summary["pool_older"])
        # Only the pool's one version: the baselines are the check's.
        per_pairing = len(league.PANEL_SEEDS) * 4
        self.assertEqual(len(workers.jobs), per_pairing)
        self.assertEqual({job.frame_limit for job in workers.jobs}, {120 * const.FPS})
        progress = read_progress("Yehat", self.repository.user_dir)
        self.assertEqual(progress.panel["pool_newer"], 0.25)
        self.assertNotIn("results", progress.panel)

        # Too soon for another snapshot; the panel, due (12 to 21 passes 20), still flies.
        training.state["iteration"] += league.SNAPSHOT_EVERY - 1
        training.end_turn(FakeWorkers(), every=10)
        self.assertEqual(len(self.pool.entries("Yehat")), 1)
        self.assertEqual(len(training.state["panels"]), 2)

    def test_the_panel_flies_on_multiples_of_its_interval_and_on_first_and_last_turns(self):
        from src.training.ppo.schedule import PANEL_EVERY

        pilot = random_pilot(width=8)
        for ship in SHIP_TYPE_CATALOG_ORDER:
            for iteration in range(0, 50, 10):
                self.pool.add(ship, pilot, kind=league.MAIN, iteration=iteration)
        lines = []
        training = self.trained(iteration=100)
        training.log = lines.append
        per_pairing = len(league.PANEL_SEEDS) * 4
        fights = len(SHIP_TYPE_CATALOG_ORDER) * league.POOL_VERSIONS * per_pairing
        self.assertEqual(PANEL_EVERY, 30)

        # The first panel flies, though 100 is no multiple; the Yehat's
        # snapshot pushes its oldest out.
        self.assertIsNotNone(training.end_turn(FakeWorkers(), every=30))

        # Turns of 10 fly it on the turns that reach 120 and 150; the rest only snapshot.
        flown = []
        for _turn in range(6):
            training.state["iteration"] += 10
            workers = FakeWorkers()
            flown.append(training.end_turn(workers, every=30) is not None)
            self.assertEqual(self.pool.newest("Yehat").iteration, training.iteration)
            self.assertEqual(len(workers.jobs), fights if flown[-1] else 0)
        self.assertEqual(flown, [False, True, False, False, True, False])
        self.assertIn("Yehat panel waits until iteration 180", lines)
        # A skipped panel still saves the turn: the screen shows the last one.
        self.assertEqual(self.training().state["last_snapshot"], 160)
        self.assertEqual(read_progress("Yehat", self.repository.user_dir).panel["iteration"], 150)

        # The run's last turn always flies one, but never twice at an iteration.
        training.state["iteration"] += 7
        self.assertIsNotNone(training.end_turn(FakeWorkers(), last=True, every=30))
        self.assertIsNone(training.end_turn(FakeWorkers(), last=True, every=30))
        # Resumed at 167, the next flies on the turn that passes 180.
        training.state["iteration"] += 10
        self.assertIsNone(training.end_turn(FakeWorkers(), every=30))
        training.state["iteration"] += 10
        self.assertIsNotNone(training.end_turn(FakeWorkers(), every=30))
        # Left out, the interval is PANEL_EVERY.
        training.state["iteration"] = 209
        self.assertIsNone(training.end_turn(FakeWorkers()))
        training.state["iteration"] = 210
        self.assertIsNotNone(training.end_turn(FakeWorkers()))

    def test_the_panel_interval_is_rounded_up_to_whole_turns(self):
        from src.training.ppo.schedule import TURN_ITERATIONS_RANGE, panel_interval

        self.assertEqual(
            [panel_interval(turn) for turn in (5, 6, 7, 10, 15, 20, 25, 30, 40, 50)],
            [30, 30, 35, 30, 30, 40, 50, 30, 40, 50],
        )
        for turn in range(TURN_ITERATIONS_RANGE[0], TURN_ITERATIONS_RANGE[1] + 1):
            self.assertEqual(panel_interval(turn) % turn, 0, turn)
            self.assertGreaterEqual(panel_interval(turn), 30, turn)

    def test_an_iteration_records_how_the_pilot_did_against_each_opponent(self):
        from src.training.ppo.damage_rewards import DamageRewards

        self.pool.add("Vux", random_pilot(width=8), kind=league.MAIN, iteration=5)
        rewards = DamageRewards(0.75, 0.4)
        training = self.trained(iteration=0, damage_rewards=rewards)
        workers = FakeWorkers()

        training.iterate(workers)

        self.assertEqual(training.iteration, 1)
        self.assertEqual({job.damage_rewards for job in workers.jobs}, {rewards})
        names = set(training.state["opponent_scores"])
        self.assertIn(league.baseline_name("Vux"), names)
        self.assertTrue(any(league.original_name(ship) in names for ship in SHIP_TYPE_CATALOG_ORDER))
        self.assertIn(self.pool.newest("Vux").name, names)
        vux_pilots = {job.opponent.pilot_path for job in workers.jobs if job.match.opponent == "Vux"}
        self.assertEqual(vux_pilots, {None, str(self.pool.newest("Vux").path(self.pool))})

    def test_the_screen_reads_the_latest_checks_pace(self):
        training = self.trained()
        training.state["evaluations"].append(
            {"net_difference": 0.1, "net_half_width": 0.2,
             "pace": {"limit": 15.0, "pilot_p90": 7.9, "baseline_p90": 6.2}}
        )
        training._save(training.learner.pilot(), note="test")

        progress = read_progress("Yehat", self.repository.user_dir)

        self.assertEqual((progress.pace_p90, progress.baseline_pace_p90, progress.pace_limit), (7.9, 6.2, 15.0))

    def test_every_few_panels_also_fly_the_kept_older_versions(self):
        pilot = random_pilot(width=8)
        for iteration in range(0, 60, 10):
            self.pool.add("Vux", pilot, kind=league.MAIN, iteration=iteration)
        kept = self.pool.entries("Vux")[0].path(self.pool)
        training = self.trained(iteration=100)
        flew_kept = []
        for _ in range(league.PANEL_KEPT_EVERY + 1):
            workers = FakeWorkers()
            self.assertIsNotNone(training.end_turn(workers))
            flew_kept.append(any(job.opponent.pilot_path == str(kept) for job in workers.jobs))
            # Far enough on for the next panel to be due.
            training.state["iteration"] += 30

        self.assertEqual(flew_kept, [True] + [False] * (league.PANEL_KEPT_EVERY - 1) + [True])
        self.assertIsNotNone(training.state["panels"][0]["pool_kept"])
        self.assertIsNone(training.state["panels"][1]["pool_kept"])

    def test_only_a_pause_cuts_the_copy_short_not_the_turn_clock(self):
        stops_seen = []

        def copy(_pool, should_stop):
            stops_seen.append(should_stop())
            return False

        training = self.training()
        training.make_copy = copy
        training.run(FakeWorkers(), should_stop=lambda: True, should_pause=lambda: False)
        training.run(FakeWorkers(), should_stop=lambda: True, should_pause=lambda: True)
        # Run from the command line, without a separate pause, it stops as told.
        training.run(FakeWorkers(), should_stop=lambda: True)

        self.assertEqual(stops_seen, [False, True, True])

    def test_a_pause_drops_the_step_under_way_and_cancels_the_fights_waiting(self):
        from src.training.ppo import trainer

        training = self.trained(iteration=12)
        saved_at = training.saved_at
        workers = PausingWorkers(after=3)

        with self.assertRaises(trainer.Paused):
            training.run(workers, target_iterations=13, should_abort=workers.paused)

        # Three fights of the iteration's came back; the rest were cancelled.
        self.assertEqual(workers.returned, 3)
        self.assertLess(workers.returned, trainer.FIGHTS_PER_ITERATION)
        self.assertTrue(workers.closed)
        # Nothing was saved: training continues from iteration 12.
        self.assertEqual(training.saved_at, saved_at)
        self.assertEqual(read_progress("Yehat", self.repository.user_dir).iteration, 12)
        self.assertEqual(self.training().iteration, 12)
        # Paused before a step begins, no fight is flown.
        idle = PausingWorkers(after=0)
        with self.assertRaises(trainer.Paused):
            training.run(idle, target_iterations=13, should_abort=idle.paused)
        self.assertEqual(idle.jobs, [])

    def test_a_panel_cut_short_by_a_pause_adds_its_snapshot_once(self):
        from src.training.ppo import trainer

        training = self.trained(iteration=12)
        workers = PausingWorkers(after=1)
        training.checks.should_abort = workers.paused
        with self.assertRaises(trainer.Paused):
            training.end_turn(workers)
        self.assertEqual([entry.iteration for entry in self.pool.entries("Yehat")], [12])

        # Resumed, the turn flies its panel again, without a second snapshot.
        resumed = self.training()
        resumed.end_turn(FakeWorkers())
        self.assertEqual([entry.iteration for entry in self.pool.entries("Yehat")], [12])
        self.assertEqual(len(resumed.state["panels"]), 1)

    def test_an_exploiter_starts_from_the_copy_meets_current_pilots_and_joins_the_pool(self):
        from src.training.ppo import trainer

        with self.assertRaises(RuntimeError):
            self.training(role=trainer.ROLE_EXPLOITER)
        main = self.trained()
        self.pool.add("Vux", random_pilot(width=8), kind=league.MAIN, iteration=3)
        vux = self.pool.add("Vux", random_pilot(width=8), kind=league.MAIN, iteration=4)
        self.pool.add("Vux", random_pilot(width=8), kind=league.EXPLOITER, iteration=30)

        exploiter = self.training(role=trainer.ROLE_EXPLOITER, fight_frames=35 * const.FPS)
        matches = trainer.training_matches("Yehat", ["Vux", "Spathi"], [1])
        names = {name for _opponent, name in exploiter.opponents_for(matches)}

        self.assertEqual(exploiter.stage, trainer.STAGE_PPO)
        self.assertEqual(exploiter.iteration, 0)
        self.assertEqual(names, {vux.name, league.baseline_name("Spathi")})
        self.assertFalse(exploiter.done())

        yehat = self.pool.add("Yehat", random_pilot(width=8), kind=league.MAIN, iteration=12)
        # Pause just short of the target and resume for exactly one update.
        exploiter.state["iteration"] = 12
        exploiter.run(ExploiterWorkers(), target_iterations=13)
        self.assertEqual(exploiter.iteration, 13)
        self.assertFalse(exploiter.done())
        self.assertIsNone(self.pool.newest("Yehat", league.EXPLOITER))
        exploiter = self.training(role=trainer.ROLE_EXPLOITER, fight_frames=35 * const.FPS)
        workers = ExploiterWorkers()
        exploiter.run(workers)

        self.assertTrue(exploiter.done())
        self.assertEqual(self.pool.newest("Yehat", league.EXPLOITER).iteration, 14)
        self.assertAlmostEqual(exploiter.state["history"][-1]["stray_weight"], 0.3 * 0.5 ** (10 / 7))
        self.assertFalse(exploiter.state_path.exists())
        # The main pilot's files are untouched.
        self.assertEqual(read_progress("Yehat", self.repository.user_dir).iteration, main.iteration)
        # Its check flew it and the baseline in the same fights against the
        # pilots it hunted, and was kept.
        checked = [job for job in workers.jobs if isinstance(job, rollout.EvaluationJob)]
        self.assertEqual(len(checked), 2 * 2 * len(league.PANEL_SEEDS) * 4)
        self.assertEqual({job.frame_limit for job in checked}, {35 * const.FPS})
        self.assertEqual({job.opponent.pilot_path for job in checked},
                         {str(vux.path(self.pool)), str(yehat.path(self.pool))})
        checks = json.loads((self.pool.ship_directory("Yehat") / trainer.EXPLOITER_CHECKS_FILE).read_text())
        self.assertEqual(len(checks), 1)
        self.assertEqual(set(checks[0]["targets"]), {"Yehat", "Vux"})
        self.assertAlmostEqual(checks[0]["exploiter"], 0.5)
        self.assertAlmostEqual(checks[0]["baseline"], 0.1)
        self.assertAlmostEqual(checks[0]["net_difference"], 0.4)
        line = trainer._exploiter_check_line("Yehat", checks[0])
        self.assertIn("found an edge", line)
        self.assertIn("net damage +0.333 vs the baseline's +0.067: +0.267", line)

    def test_only_exploiters_halve_the_penalty_after_seven_policy_iterations(self):
        main = self.trained(iteration=10)
        exploiter = self.training(role=league.EXPLOITER)
        exploiter.state["iteration"] = 10
        # Three critic-only iterations, then seven with policy updates.
        self.assertAlmostEqual(exploiter.iterate(FakeWorkers()).stray_weight, 0.15)
        self.assertAlmostEqual(main.iterate(FakeWorkers()).stray_weight, 0.3 * 0.5 ** (7 / 15))

    def test_custom_exploiter_uses_its_half_life_and_finishes_at_its_own_target(self):
        self.trained()
        statuses = []
        settings = ExploiterSettings(iterations=18, half_life=13)
        exploiter = self.training(
            role=league.EXPLOITER, exploiter_settings=settings,
            status=lambda text, done, total, **extra: statuses.append((text, done, total)),
        )
        exploiter.state["iteration"] = 16
        self.assertAlmostEqual(exploiter.iterate(FakeWorkers()).stray_weight, 0.15)
        self.assertEqual(statuses[0][0], "Simulating")
        self.assertEqual(exploiter.iteration, 17)
        self.assertFalse(exploiter.done())
        resumed = self.training(role=league.EXPLOITER, exploiter_settings=settings)
        with mock.patch.object(resumed, "finish_exploiter") as finish:
            resumed.run(FakeWorkers(), target_iterations=30)
        self.assertTrue(resumed.done())
        self.assertEqual(resumed.iteration, 18)
        finish.assert_called_once()

    def test_exploiter_saved_past_the_new_target_only_needs_its_check(self):
        main = self.trained()
        self.pool.add("Yehat", main.learner.pilot(), kind=league.MAIN, iteration=main.iteration)
        previous = self.training(role=league.EXPLOITER)
        previous.state["iteration"] = 27
        previous._ensure_learner()
        previous._save(previous.learner.pilot(), note="previous target")
        resumed = self.training(role=league.EXPLOITER)
        workers = ExploiterWorkers()
        resumed.run(workers)
        self.assertTrue(workers.jobs)
        self.assertTrue(all(isinstance(job, rollout.EvaluationJob) for job in workers.jobs))
        self.assertEqual(self.pool.newest("Yehat", league.EXPLOITER).iteration, 27)

    def test_a_pause_cuts_an_exploiters_fights_short_too(self):
        from src.training.ppo import trainer

        self.trained(iteration=40)
        exploiter = self.training(role=trainer.ROLE_EXPLOITER)
        exploiter.iterate(FakeWorkers())
        saved_at = exploiter.saved_at
        workers = PausingWorkers(after=1)

        with self.assertRaises(trainer.Paused):
            exploiter.run(workers, should_abort=workers.paused)

        # One fight came back and the rest were cancelled (2026-12-08: the
        # exploiter used to fly all of them, then learn from and save them).
        self.assertEqual(workers.returned, 1)
        self.assertTrue(workers.closed)
        self.assertEqual(exploiter.iteration, 1)
        self.assertEqual(exploiter.saved_at, saved_at)
        self.assertEqual(self.training(role=trainer.ROLE_EXPLOITER).iteration, 1)

    def test_an_exploiters_iteration_reports_fights_then_critic_batches(self):
        from src.training.ppo import learner, trainer

        self.trained(iteration=40)
        statuses = []
        exploiter = self.training(
            role=trainer.ROLE_EXPLOITER,
            status=lambda text, done, total: statuses.append((text, done, total)),
        )
        exploiter.iterate(FakeWorkers())

        fights = trainer.FIGHTS_PER_ITERATION
        self.assertEqual(statuses[0], ("Simulating", 0, fights))
        switch = statuses.index(("Learning", 0, None))
        self.assertEqual(statuses[switch - 1], ("Simulating", fights, fights))
        self.assertEqual(statuses[switch + 1], ("Learning", 0, learner.EPOCHS))
        self.assertEqual(statuses[-1], ("Learning", learner.EPOCHS, learner.EPOCHS))

    def test_an_exploiter_flies_fights_its_main_pilot_never_flew(self):
        from src.training.ppo import trainer

        main = self.trained(iteration=40)
        self.pool.add("Yehat", main.learner.pilot(), kind=league.MAIN, iteration=40)
        exploiter = self.training(role=trainer.ROLE_EXPLOITER)
        exploiter_workers, main_workers = FakeWorkers(), FakeWorkers()

        exploiter.iterate(exploiter_workers)
        main.state["iteration"] = 0
        main.iterate(main_workers)

        exploiter_seeds = {job.match.seed for job in exploiter_workers.jobs}
        main_seeds = {job.match.seed for job in main_workers.jobs if isinstance(job, rollout.RolloutJob)}
        self.assertTrue(all(seed >= trainer.EXPLOITER_SEED_BASE for seed in exploiter_seeds))
        self.assertFalse(exploiter_seeds & main_seeds)
        # The base is kept, so a paused exploiter goes on with its own seeds.
        exploiter._save(exploiter.learner.pilot(), note="test")
        resumed = self.training(role=trainer.ROLE_EXPLOITER)
        self.assertEqual(resumed.state["seed_base"], exploiter.state["seed_base"])


class BaselineCheckStoreTests(unittest.TestCase):
    """The baseline's half of a check is kept until the game changes
    (2026-12-08)."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = self.root / "baseline_checks"
        self.statuses = []

    def checks(self, ship="Yehat", *, fight_frames=arena.DEFAULT_FRAMES):
        from src.training.ppo import trainer

        checks = trainer.PilotChecks(
            ship, log=lambda _: None, store=self.store, fight_frames=fight_frames,
            status=lambda text, done=None, total=None: self.statuses.append((text, done, total)),
        )
        self.addCleanup(checks.close)
        return checks

    def check(self, workers, seeds=None, ship="Yehat"):
        """A check's result and how many baseline fights it flew."""

        from src.training.ppo import trainer

        result = self.checks(ship).evaluate_pilot(workers, "pilot.npz", seeds or trainer.EVALUATION_SEEDS)
        return result, sum(job.pilot_path is None for job in workers.jobs)

    def test_baselines_are_cached_separately_by_fight_length(self):
        for seconds, cached in ((50, False), (20, False), (200, False), (20, True), (50, True)):
            with self.subTest(seconds=seconds, cached=cached):
                workers = FakeWorkers()
                frames = seconds * const.FPS
                result = self.checks(fight_frames=frames).evaluate_pilot(workers, "pilot.npz")
                self.assertEqual(result["frame_limit"], frames)
                self.assertEqual({job.frame_limit for job in workers.jobs}, {frames})
                self.assertEqual(any(job.pilot_path is None for job in workers.jobs), not cached)

    def test_a_check_flies_the_baseline_once_until_the_game_changes(self):
        from src.training.ppo import trainer

        fights = trainer.FIGHTS_PER_ITERATION * len(trainer.EVALUATION_SEEDS) // trainer.SEEDS_PER_ITERATION
        with mock.patch.object(trainer, "game_fingerprint", return_value="one"):
            first, flown = self.check(FakeWorkers(net=0.25))
            self.assertEqual(flown, fights)
            self.assertEqual(self.statuses[-1], ("Checking", 2 * fights, 2 * fights))

            # The next turn's check flies only the pilot, against the kept results.
            workers = ExploiterWorkers()
            second, flown = self.check(workers)
            self.assertEqual((flown, len(workers.jobs)), (0, fights))
            self.assertEqual(self.statuses[-1], ("Checking", fights, fights))
            self.assertEqual(second["baseline_nets"], first["baseline_nets"])
            self.assertAlmostEqual(second["net_difference"], 0.5 - 0.25)

            # Other seeds and other ships are kept beside them.
            _result, flown = self.check(FakeWorkers(), seeds=(7,))
            self.assertEqual(flown, fights // 2)
            self.assertEqual(self.check(FakeWorkers())[1], 0)
            self.assertEqual(self.check(FakeWorkers(), seeds=(7,))[1], 0)
            self.assertEqual(self.check(FakeWorkers(), ship="Vux")[1], fights)
            self.assertEqual(sorted(path.name for path in self.store.iterdir()), ["Vux.json", "Yehat.json"])

        # A changed game flies them again.
        with mock.patch.object(trainer, "game_fingerprint", return_value="two"):
            self.assertEqual(self.check(FakeWorkers())[1], fights)
            self.assertEqual(self.check(FakeWorkers())[1], 0)
            # A damaged file is flown again too.
            (self.store / "Yehat.json").write_text("not json", encoding="utf-8")
            self.assertEqual(self.check(FakeWorkers())[1], fights)

    def test_code_and_runtime_change_the_baseline_key_but_leave_the_fight_panel_alone(self):
        from src.training.ppo import trainer

        root = self.root / "game"
        root.mkdir()
        (root / "logic.py").write_bytes(b"game")
        (root / "hull.png").write_bytes(b"hull")
        binary = self.root / "mask.pyd"
        binary.write_bytes(b"mask")
        private = self.root / "kernel.pyd"
        private.write_bytes(b"candidate")
        self.enterContext(mock.patch.object(const, "SOURCE_ROOT", root))
        self.enterContext(mock.patch.object(identity, "_dependencies", return_value={"mask": binary}))
        original = identity.loaded.__wrapped__()

        def check_keys(game):
            with mock.patch.object(identity, "loaded", return_value=game):
                return trainer.game_fingerprint(), trainer.evaluation_fingerprint("Yehat")

        control = check_keys(original)
        self.assertEqual(control, check_keys(identity.loaded.__wrapped__()))
        (root / "menu.py").write_bytes(b"new label")
        changed = check_keys(identity.loaded.__wrapped__())
        self.assertNotEqual(control[0], changed[0])
        self.assertEqual(control[1], changed[1])
        (root / "menu.py").unlink()
        for owner, name in ((identity, "PRECISION"), (np, "__version__")):
            with mock.patch.object(owner, name, "changed"):
                changed = check_keys(identity.loaded.__wrapped__())
                self.assertNotEqual(control[0], changed[0])
                self.assertEqual(control[1], changed[1])
        with mock.patch.object(identity, "_overrides", return_value={"private": private}):
            first = check_keys(identity.loaded.__wrapped__())
            self.assertNotEqual(control, first)
            private.write_bytes(b"replacement")
            self.assertNotEqual(first, check_keys(identity.loaded.__wrapped__()))
        with mock.patch.object(identity, "loaded", return_value=original):
            self.assertFalse(trainer.game_changed())
            binary.write_bytes(b"changed")
            self.assertTrue(trainer.game_changed())
        self.assertNotEqual(control, check_keys(identity.loaded.__wrapped__()))

    def test_after_the_game_on_disk_changes_the_baseline_is_neither_reused_nor_kept(self):
        """The workers fly the code they loaded, so once ``src`` is edited
        during a run their results mustn't be filed under the edited game,
        nor checked against results kept for it (2026-12-08)."""

        from src.training.ppo import trainer

        fights = trainer.FIGHTS_PER_ITERATION * len(trainer.EVALUATION_SEEDS) // trainer.SEEDS_PER_ITERATION
        lines = []
        with mock.patch.object(trainer, "game_fingerprint", return_value="loaded"):
            with mock.patch.object(identity, "game_changed", return_value=False):
                self.assertEqual(self.check(FakeWorkers())[1], fights)
                self.assertEqual(self.check(FakeWorkers())[1], 0)
            kept = (self.store / "Yehat.json").read_bytes()

            with mock.patch.object(identity, "game_changed", return_value=True):
                checks = trainer.PilotChecks("Yehat", log=lines.append, store=self.store)
                self.addCleanup(checks.close)
                for seeds in (trainer.EVALUATION_SEEDS, (7,), trainer.EVALUATION_SEEDS):
                    workers = FakeWorkers()
                    checks.evaluate_pilot(workers, "pilot.npz", seeds)
                    self.assertGreater(sum(job.pilot_path is None for job in workers.jobs), 0)
                    # Flown once, it is reused while the process lasts.
                    workers = FakeWorkers()
                    checks.evaluate_pilot(workers, "pilot.npz", seeds)
                    self.assertEqual(sum(job.pilot_path is None for job in workers.jobs), 0)
                    checks._baseline_rows.clear()
                # Nothing was filed, and the log heard of it once.
                self.assertEqual((self.store / "Yehat.json").read_bytes(), kept)
                self.assertEqual(sum("has changed since training started" in line for line in lines), 1)
                self.assertEqual(self.check(FakeWorkers(), ship="Vux")[1], fights)
                self.assertFalse((self.store / "Vux.json").exists())

            with mock.patch.object(identity, "_game_files_stamp", return_value=("edited",)):
                self.assertTrue(trainer.game_changed())
                self.assertEqual(self.check(FakeWorkers())[1], fights)

    def test_the_pool_hashes_the_game_before_its_workers_load_it(self):
        from src.training.ppo import trainer

        order = []
        with mock.patch.dict(os.environ), \
                mock.patch.object(trainer.torch_backend, "require_torch"), \
                mock.patch.object(trainer, "game_fingerprint", side_effect=lambda: order.append("hash")), \
                mock.patch.object(trainer, "ProcessPoolExecutor", side_effect=lambda **_: order.append("workers")):
            trainer.open_pool(1)

        self.assertEqual(order, ["hash", "workers"])

    def test_without_a_store_a_check_keeps_the_baseline_only_while_it_lasts(self):
        from src.training.ppo import trainer

        checks = trainer.PilotChecks("Yehat", log=lambda _: None)
        self.addCleanup(checks.close)
        first, second = FakeWorkers(), FakeWorkers()
        checks.evaluate_pilot(first, "pilot.npz")
        checks.evaluate_pilot(second, "pilot.npz")

        self.assertGreater(sum(job.pilot_path is None for job in first.jobs), 0)
        self.assertEqual(sum(job.pilot_path is None for job in second.jobs), 0)
        self.assertFalse(self.store.exists())

    def test_fingerprint_ignores_bytecode_and_explorer_settings_but_tracks_game_files(self):
        from src.training.ppo import trainer

        root = self.root / "src"
        (root / "Objects").mkdir(parents=True)
        (root / "battle.py").write_text("x = 1", encoding="utf-8")
        (root / "Objects" / "ships.json").write_text("{}", encoding="utf-8")
        executable = self.root / "game.exe"
        executable.write_bytes(b"code")
        first = trainer.fingerprint_files(root, [executable])

        (root / "__pycache__").mkdir()
        (root / "__pycache__" / "battle.cpython-312.pyc").write_bytes(b"compiled")
        (root / "Objects" / "desktop.ini").write_bytes(b"[ViewState]")
        (root / "Desktop.INI").write_bytes(b"changed")
        self.assertEqual(trainer.fingerprint_files(root, [executable]), first)
        with mock.patch.object(trainer.const, "SOURCE_ROOT", root):
            stamp = identity._game_files_stamp()
            self.assertEqual({name for name, _size, _time in stamp}, {"Objects/ships.json", "battle.py"})
            self.assertEqual(identity._game_files_stamp(), stamp)
        (root / "Objects" / "ships.json").write_text('{"speed": 2}', encoding="utf-8")
        with mock.patch.object(trainer.const, "SOURCE_ROOT", root):
            self.assertNotEqual(identity._game_files_stamp(), stamp)
        second = trainer.fingerprint_files(root, [executable])
        self.assertNotEqual(second, first)
        (root / "game.ini").write_bytes(b"rules")
        third = trainer.fingerprint_files(root, [executable])
        self.assertNotEqual(third, second)
        executable.write_bytes(b"other code")
        self.assertNotEqual(trainer.fingerprint_files(root, [executable]), third)
        self.assertRegex(trainer.game_fingerprint(), r"^[0-9a-f]{64}$")


def check(iteration, nets, seeds=(1000, 1001), harm=None):
    """A check's result as ``PilotChecks.evaluate_pilot`` gives it, scored
    under ``harm`` (default: the current one)."""

    from src.training.harm import HARM_VERSION

    from src.training.ppo.trainer import evaluation_fingerprint

    return {"iteration": iteration, "harm": HARM_VERSION if harm is None else harm,
            "panel_key": evaluation_fingerprint("Yehat", seeds),
            "seeds": list(seeds), "nets": list(nets), "baseline_nets": [0.0] * len(nets),
            "outputs": list(nets), "baseline_outputs": [0.0] * len(nets),
            "dealt_difference": float(np.mean(nets)), "dealt_half_width": 0.1,
            "net_difference": float(np.mean(nets)), "net_half_width": 0.1}


@unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
class PlayablePilotTests(TrainerTestCase):
    """The user's pilot file holds the best checked pilot, not the newest
    (2026-12-05)."""

    def played(self):
        from src.training.model_loader import load_inference_model
        from src.training.pilot_network import PilotWeights

        loaded = load_inference_model(self.repository.user_pilot("Yehat"), device_choice="cpu")
        return PilotWeights.from_network(loaded.model)

    def test_playable_prefers_output_even_when_net_exchange_is_worse(self):
        from src.training.ppo import trainer

        training = self.trained(iteration=0)
        pilot = random_pilot(width=16, seed=1)
        self.assertTrue(training.consider_playable(check(0, [0.2, 0.3]), pilot))
        better = check(10, [-0.4, -0.5])
        better.update(outputs=[0.8, 0.7], dealt_difference=0.75)
        self.assertTrue(training.consider_playable(better, pilot))
        champion = training.state["champion"]
        self.assertEqual(champion["nets"], [-0.4, -0.5])
        self.assertEqual(champion["outputs"], [0.8, 0.7])
        self.assertFalse(training.consider_playable(check(20, [0.3, 0.4]), pilot))
        del champion["outputs"]
        self.assertIsNone(trainer.playable_comparison(champion, better))

    def test_final_panel_extends_both_sides_and_changes_the_cache_identity(self):
        from src.training.ppo import trainer

        checks = trainer.PilotChecks("Yehat", log=lambda _: None)
        self.addCleanup(checks.close)
        workers = FakeWorkers()
        seeds = (31, 32)
        first = checks.evaluate_pilot(workers, "pilot.npz", seeds)
        self.assertTrue(all(job.frame_limit == 1200 for job in workers.jobs))
        workers.jobs.clear()
        with mock.patch.object(trainer, "FINAL_SEEDS", seeds):
            second = checks.evaluate_pilot(workers, "pilot.npz", seeds)
        self.assertTrue(any(job.pilot_path is None for job in workers.jobs))
        self.assertTrue(all(job.frame_limit == 2400 for job in workers.jobs))
        self.assertNotEqual(first["panel_key"], second["panel_key"])
        self.assertIsNone(trainer.playable_comparison(first, second))

    def test_matchups_are_absolute_scores_from_the_playable_pilots_fresh_starts(self):
        from src.training.contracts import SHIP_TYPE_CATALOG_ORDER

        training = self.trained(iteration=0)
        pilot = random_pilot(width=16, seed=1)
        nets = []
        for i in range(len(SHIP_TYPE_CATALOG_ORDER)):
            nets.extend([i, -2, 99, 99, i + 1, -1, 99, 99])
        self.assertTrue(training.consider_playable(check(0, nets), pilot))
        self.assertFalse(training.consider_playable(check(10, [-2] * len(nets)), pilot))
        training._save(pilot, note="test")
        playable = self.repository.user_pilot("Yehat").metadata["training"]["playable"]
        self.assertEqual(playable["matchups"], {
            name: [i + 0.5, -1.5] for i, name in enumerate(SHIP_TYPE_CATALOG_ORDER)
        })

    def test_the_users_pilot_is_the_best_checked_one(self):
        training = self.trained(iteration=0)
        copy, worse, better = (random_pilot(width=16, seed=seed) for seed in (1, 2, 3))

        self.assertTrue(training.consider_playable(check(0, [0.2, 0.4]), copy))
        self.assertFalse(training.consider_playable(check(10, [0.3, 0.1]), worse))
        newest = random_pilot(width=16, seed=4)
        training._save(newest, note="test")

        np.testing.assert_array_equal(self.played().layers[0][0], copy.layers[0][0])
        metadata = self.repository.user_pilot("Yehat").metadata
        self.assertEqual(metadata["training"]["playable"]["iteration"], 0)
        self.assertIn("flies the copy", metadata["training"]["note"])

        # As good on the same fights is enough: the newer one plays.
        self.assertTrue(training.consider_playable(check(20, [0.3, 0.3]), better))
        training._save(newest, note="test")
        np.testing.assert_array_equal(self.played().layers[0][0], better.layers[0][0])
        # The schedule still reads the training's own progress.
        self.assertEqual(read_progress("Yehat", self.repository.user_dir).iteration, training.iteration)

    def test_legacy_champion_keeps_its_margin_through_resume_save_and_release(self):
        from src.training.ppo import trainer
        from src.training.release_pilots import release_pilots

        training = self.trained(iteration=9)
        pilot = training.learner.pilot()
        old = check(5, [0.25] * 200)
        del old["panel_key"]
        old["fingerprint"] = "old-game"
        self.assertTrue(training.consider_playable(old, pilot))
        champion = training.state["champion"]
        champion.pop("panel_key", None)
        for fingerprint in ("old-game", None):
            with self.subTest(fingerprint=fingerprint):
                if fingerprint:
                    champion["fingerprint"] = fingerprint
                else:
                    champion.pop("fingerprint")
                trainer._write_state(training.state_path, dict(training.state, game="old-game"))
                resumed = self.training()
                workers = FakeWorkers()
                resumed._recheck_playable(workers)
                self.assertFalse(workers.jobs)
                self.assertFalse(resumed.consider_playable(check(10, [0.15] * 200), pilot))
                resumed._save(pilot, note="resumed")
                self.assertEqual(read_progress("Yehat", self.repository.user_dir).playable_mean, 0.25)
                release = release_pilots(self.repository.user_dir, self.repository.default_dir)
                self.assertEqual(len(release.pilots), 1)
                selected = release.pilots[0]
                self.assertEqual((selected.ship, selected.playable_iteration), ("Yehat", 5))
                self.assertEqual((selected.dealt_difference, selected.dealt_half_width), (0.25, 0.1))
                self.assertTrue(resumed.consider_playable(check(10, [0.30] * 200), pilot))

    def test_recheck_only_for_incompatible_panel_or_incomplete_rows(self):
        training = self.trained(iteration=9)
        pilot = training.learner.pilot()
        self.assertFalse(training.consider_playable(check(5, [0.25] * 200, seeds=(1, 2)), pilot))
        self.assertTrue(training.consider_playable(check(5, [0.25] * 200), pilot))
        for change in (dict(panel_key="different"), dict(seeds=[7, 8]), dict(outputs=[]), dict(nets=[])):
            with self.subTest(change=change):
                training.state["champion"].update(change)
                workers = FakeWorkers(net=0.25)
                training._recheck_playable(workers)
                self.assertTrue(any(getattr(job, "pilot_path", None) for job in workers.jobs))
                workers.jobs.clear()
                training._recheck_playable(workers)
                self.assertFalse(workers.jobs)

    def test_changing_duration_rechecks_legacy_champion_and_separates_history(self):
        from src.training.ppo import trainer

        training = self.trained(iteration=9)
        pilot = training.learner.pilot()
        old = check(0, [0.5] * 200)
        old.pop("panel_key")
        training.consider_playable(old, pilot)
        training.state["champion"].pop("frame_limit")
        training.state["evaluations"] = [old, check(5, [0.2] * 200)]
        training.state["panels"] = [{"iteration": 5, "harm": old["harm"], "pool_newer": 0.1}]
        training._save(pilot, note="before changing duration")

        frames = 125 * const.FPS
        resumed = self.training(fight_frames=frames)
        workers = FakeWorkers(net=0.75)
        resumed._recheck_playable(workers)
        self.assertEqual(len(workers.jobs), 400)
        self.assertEqual({job.frame_limit for job in workers.jobs}, {frames})
        champion = resumed.state["champion"]
        self.assertEqual(champion["frame_limit"], frames)
        self.assertIsNone(trainer.playable_comparison(old, champion))
        resumed._recheck_playable(workers)
        self.assertEqual(len(workers.jobs), 400)

        result = resumed.evaluate_pilot(FakeWorkers(net=0.6), "pilot.npz")
        resumed.state["evaluations"].append(result)
        self.assertFalse(resumed.consider_playable(result, pilot))
        resumed._save(pilot, note="after changing duration")
        progress = read_progress("Yehat", self.repository.user_dir)
        self.assertEqual(progress.playable_mean, 0.75)
        self.assertEqual([row[0] for row in progress.dealt_history], [0, 9])
        self.assertEqual((progress.older_checks, progress.older_panels), (1, 1))
        self.assertFalse(progress.panel_history)
        self.assertFalse(progress.panel)
        self.assertEqual(len(resumed.state["evaluations"]), 3)

    def test_a_turn_is_checked_once_at_its_end(self):
        # Checks used to come every 10 iterations, whatever the turn (2026-12-05).
        training = self.trained(iteration=3)
        before = len(training.state["evaluations"])
        events = []
        training.on_update = events.append
        training.checks.status = lambda label, done, total: events.append(label)

        training.run(FakeWorkers(net=0.25), target_iterations=5)

        self.assertEqual(training.iteration, 5)
        self.assertEqual(len(training.state["evaluations"]) - before, 1)
        self.assertEqual([event for event in events if isinstance(event, int)], [4, 5])
        self.assertLess(events.index(5), events.index("Checking"))

    def test_a_check_keeps_each_fight_but_the_pilots_metadata_does_not(self):
        frames = 300 * const.FPS
        training = self.trained(iteration=9, fight_frames=frames)
        training.state["champion"] = None
        workers = FakeWorkers(net=0.25)

        # The last iteration of a turn is checked.
        training.iterate(workers, check=True)

        latest = training.state["evaluations"][-1]
        self.assertEqual({j.frames for j in workers.jobs if isinstance(j, rollout.RolloutJob)}, {frames})
        self.assertEqual({j.frame_limit for j in workers.jobs if isinstance(j, rollout.EvaluationJob)}, {frames})
        self.assertEqual(latest["frame_limit"], frames)
        self.assertEqual(len(latest["nets"]), len(latest["baseline_nets"]))
        self.assertGreater(len(latest["nets"]), 0)
        metadata = self.repository.user_pilot("Yehat").metadata
        self.assertNotIn("nets", metadata["training"]["latest_evaluation"])
        self.assertNotIn("outputs", metadata["training"]["latest_evaluation"])
        self.assertEqual(len(latest["outputs"]), len(latest["nets"]))
        self.assertEqual(set(latest["by_cell"]), set(SHIP_TYPE_CATALOG_ORDER))
        self.assertTrue(all(set(cells) == set(arena.CELL_CODES.values()) for cells in latest["by_cell"].values()))
        # Training state from before pilots were chosen had no playable
        # pilot: the copy was checked too, and the newest, as good, plays.
        copies = [job for job in workers.jobs if isinstance(job, rollout.EvaluationJob)
                  and job.pilot_path and job.pilot_path.endswith("copy.npz")]
        self.assertEqual(len(copies), len(latest["nets"]))
        self.assertEqual(training.state["champion"]["iteration"], 10)

    def test_a_playable_pilot_scored_under_another_harm_is_checked_again_first(self):
        from src.training.harm import HARM_VERSION

        lines = []
        training = self.trained(iteration=9)
        training.log = lines.append
        old = random_pilot(width=512, seed=8)
        stale = check(5, [2.0, 2.0], harm=HARM_VERSION - 1)
        training.state["evaluations"].append(stale)
        # The incumbent was promoted while the old rules still applied.
        training.consider_playable(check(5, [2.0, 2.0]), old)
        training.state["champion"]["harm"] = HARM_VERSION - 1
        training._save(training.learner.pilot(), note="test")
        # Its margin shows blank until it flies again, on the screen too.
        metadata = self.repository.user_pilot("Yehat").metadata
        self.assertIsNone(metadata["training"]["playable"]["net_difference"])
        self.assertIsNone(metadata["training"]["playable"]["dealt_difference"])
        self.assertIsNone(metadata["training"]["playable"]["matchups"])
        self.assertIsNone(read_progress("Yehat", self.repository.user_dir).net_difference)

        workers = FakeWorkers(net=0.25)
        training.iterate(workers, check=True)

        latest = training.state["evaluations"][-1]
        again = [job for job in workers.jobs if isinstance(job, rollout.EvaluationJob)
                 and job.pilot_path and job.pilot_path.endswith("playable.npz")]
        self.assertEqual(len(again), len(latest["nets"]))
        self.assertTrue(any("checked again under the new scoring rules" in line for line in lines))
        # Compared like for like (both at 0.25, so the newer plays), and
        # nothing is flown again at the next check.
        self.assertEqual(training.state["champion"]["iteration"], 10)
        self.assertEqual(training.state["champion"]["harm"], HARM_VERSION)
        metadata = self.repository.user_pilot("Yehat").metadata
        self.assertIsNotNone(metadata["training"]["playable"]["net_difference"])
        self.assertIsNotNone(metadata["training"]["playable"]["dealt_difference"])
        self.assertIsNotNone(read_progress("Yehat", self.repository.user_dir).net_difference)
        workers.jobs.clear()
        training.iterate(workers, check=True)
        self.assertFalse(any(isinstance(job, rollout.EvaluationJob) and job.pilot_path
                             and job.pilot_path.endswith("playable.npz") for job in workers.jobs))

    def test_standalone_checks_use_saved_training_length_and_double_it_for_finals(self):
        from src.training.ppo import trainer
        from src.training.ppo.pace import PaceRule

        for ship, seconds in (("Yehat", 20), ("Vux", 300)):
            self.trained(ship, fight_frames=seconds * const.FPS, pace=PaceRule(limit_seconds=11, on=ship == "Yehat"))
            for final in (False, True):
                with self.subTest(ship=ship, final=final):
                    workers = FakeWorkers()
                    result = trainer.check_pilot(
                        ship, workers, repository=self.repository, final=final, log=lambda _: None
                    )
                    limit = seconds * const.FPS * (2 if final else 1)
                    self.assertEqual(result["pace"]["limit"], 11 if ship == "Yehat" else None)
                    self.assertEqual(result["frame_limit"], limit)
                    self.assertEqual({job.frame_limit for job in workers.jobs}, {limit})
                    self.assertEqual({job.pilot_path is None for job in workers.jobs}, {True, False})
            self.assertEqual(trainer.final_tests(self.repository)[-1]["frame_limit"], 2 * seconds * const.FPS)

    def test_any_pilot_the_game_flies_can_be_checked_and_final_tests_are_counted(self):
        from src.training.ppo import trainer

        # Installed by hand: no training state, which training would refuse.
        trainer.install_pilot("Yehat", random_pilot(width=16), repository=self.repository)
        lines = []

        result = trainer.check_pilot("Yehat", FakeWorkers(), repository=self.repository, final=True,
                                     log=lines.append)
        self.assertEqual(result["seeds"], list(trainer.FINAL_SEEDS))
        self.assertEqual(result["frame_limit"], 100 * const.FPS)
        self.assertEqual(len(trainer.final_tests(self.repository)), 1)
        self.assertFalse(any("final seeds" in line for line in lines))

        trainer.check_pilot("Yehat", FakeWorkers(), repository=self.repository, final=True, log=lines.append)
        self.assertTrue(any("met the final seeds 1 time(s) before" in line for line in lines))
        self.assertEqual(len(trainer.final_tests(self.repository)), 2)
        # An ordinary check isn't counted.
        trainer.check_pilot("Yehat", FakeWorkers(), repository=self.repository, log=lines.append)
        self.assertEqual(len(trainer.final_tests(self.repository)), 2)
        with self.assertRaises(trainer.PilotInUseError):
            trainer.check_pilot("Vux", FakeWorkers(), repository=self.repository)
        with self.assertRaises(trainer.PilotInUseError):
            trainer.check_pilot("Yehat", FakeWorkers(), repository=self.repository, default=True)

        # User-Trained without a pilot of the player's own flies the Default
        # pilot, and so is it checked.
        write_default_pilot(self.repository, "Vux", random_pilot(width=16, seed=7))
        trainer.check_pilot("Vux", FakeWorkers(), repository=self.repository, final=True, log=lines.append)
        self.assertEqual(trainer.final_tests(self.repository)[-1]["source"], "default")


def write_default_pilot(repository, ship, pilot, iteration=30):
    """A Default pilot, as a release leaves it: checked, at ``iteration``."""

    from src.persistence import atomic_write_json
    from src.training.checkpoint import save_training_checkpoint
    from src.training.model_registry import metadata_from_state, model_paths

    pth_path, metadata_path = model_paths(repository.default_dir, ship)
    save_training_checkpoint(pth_path, pilot.to_network(), extra_state={"completed_batches": iteration})
    atomic_write_json(
        metadata_path,
        metadata_from_state(
            ship=ship,
            description="PPO pilot",
            architecture=pilot.architecture(),
            training={"method": "ppo", "playable": {"iteration": iteration}},
            progress={"completed_batches": iteration, "stage": "ppo"},
        ),
    )


@unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
class DefaultPilotTests(TrainerTestCase):
    """Default pilots play no part in training (spec D12)."""

    def test_a_new_pilot_copies_the_baseline_though_the_ship_has_a_default_pilot(self):
        from src.training.ppo import trainer

        write_default_pilot(self.repository, "Yehat", random_pilot(width=16, seed=5), iteration=30)
        copies = []
        training = self.training()

        def copy(pool, should_stop):
            copies.append(pool)
            return False

        training.make_copy = copy
        training.run(FakeWorkers(), target_iterations=30, should_stop=lambda: False)

        self.assertEqual(len(copies), 1)
        self.assertEqual((training.stage, training.iteration), (trainer.STAGE_COPY, 0))
        self.assertFalse(self.repository.user_pilot("Yehat").is_user)

    def test_the_schedule_counts_a_ship_without_a_pilot_of_its_own_from_nothing(self):
        write_default_pilot(self.repository, "Yehat", random_pilot(width=16), iteration=30)

        progress = read_progress("Yehat", self.repository.user_dir)

        self.assertEqual((progress.stage, progress.iteration, progress.copied), ("waiting", 0, False))

    def test_a_default_pilot_never_stops_training_the_users_pilot(self):
        # Released pilots used to be read-only slots that blocked training.
        from src.training.ppo import trainer

        write_default_pilot(self.repository, "Yehat", random_pilot(width=16, seed=5))
        trained = self.trained()
        trained._save(random_pilot(width=16, seed=6), note="test")

        resumed = self.training()
        self.assertEqual(resumed.iteration, 12)
        self.assertTrue(self.repository.user_pilot("Yehat").is_user)
        trainer.install_pilot("Vux", random_pilot(width=16), repository=self.repository)


class PaceTests(unittest.TestCase):
    def test_pace_compares_quiet_spells_with_the_baseline_and_names_the_opponents_run_from(self):
        from src.training.ppo import trainer

        def rows(gaps_by_opponent):
            return [
                Evaluation(opponent, seed, "SS", dealt=0.0, taken=0.0, frames=1, longest_gap=int(gap * const.FPS))
                for opponent, gaps in gaps_by_opponent.items()
                for seed, gap in enumerate(gaps)
            ]

        calm = [2.0] * 8
        base = rows({"Vux": calm, "KohrAh": calm[:7] + [20.0], "Chmmr": calm})
        mine = rows({"Vux": calm, "KohrAh": [20.0] * 5 + [2.0] * 3, "Chmmr": [20.0] * 2 + [2.0] * 6})

        pace = trainer.pace_summary("Yehat", base, mine)

        self.assertEqual(pace["limit"], 15.0)
        self.assertEqual(pace["baseline_p90"], 2.0)
        self.assertEqual(pace["pilot_p90"], 20.0)
        self.assertAlmostEqual(pace["pilot_over"], 7 / 24)
        self.assertAlmostEqual(pace["baseline_over"], 1 / 24)
        self.assertEqual(pace["quieter"], [["KohrAh", 5, 1, 8], ["Chmmr", 2, 0, 8]])
        # The opponents it is quiet against longest, with the baseline's mean.
        self.assertEqual([row[0] for row in pace["longest"]], ["KohrAh", "Chmmr", "Vux"])
        self.assertAlmostEqual(pace["longest"][0][1], (5 * 20.0 + 3 * 2.0) / 8)
        self.assertAlmostEqual(pace["longest"][0][2], (7 * 2.0 + 20.0) / 8)
        # Every ship has the same limit since 2026-12-05, the Mycon too.
        self.assertEqual(trainer.pace_summary("Mycon", base, mine)["limit"], 15.0)

        # The limit is the one the pilot trains under.
        from src.training.ppo.pace import PaceRule

        strict = trainer.pace_summary("Yehat", base, mine, PaceRule(limit_seconds=20))
        self.assertEqual(strict["limit"], 20.0)
        self.assertEqual((strict["pilot_over"], strict["quieter"]), (0.0, []))
        # Off, nothing is over: the P90s stay for comparison.
        off = trainer.pace_summary("Yehat", base, mine, PaceRule(on=False))
        self.assertIsNone(off["limit"])
        self.assertIsNone(off["pilot_over"])
        self.assertEqual(off["quieter"], [])
        self.assertEqual(off["pilot_p90"], 20.0)


class ScheduleTests(unittest.TestCase):
    def steps_of(self, schedule, iterations, *, limit=10_000):
        """Every step of the run, as (kind, ship, end), with ``iterations``
        moved on as if each step trained fully."""

        from src.training.ppo.schedule import EXPLOITER

        steps = []
        for _ in range(limit):
            step, schedule = schedule.next_step(iterations)
            if step is None:
                return steps, schedule
            steps.append((step.kind, step.ship, step.end))
            if step.kind == EXPLOITER:
                self.assertEqual(step.end, schedule.exploiter_settings.iterations)
                schedule = schedule.exploiter_done()
            else:
                iterations[step.ship] = step.end
                schedule = schedule.turn_done()
        self.fail("the run never finished")

    def test_one_iteration_turns_alternate_even_with_different_starting_counts(self):
        iterations = {"Yehat": 47, "Vux": 200}
        schedule = Schedule(ships=("Yehat", "Vux"), turn_iterations=1, run_iterations=2)
        steps, finished = self.steps_of(schedule.start_run(iterations), iterations)
        self.assertEqual(steps, [
            ("main", "Yehat", 48), ("main", "Vux", 201),
            ("main", "Yehat", 49), ("main", "Vux", 202),
        ])
        self.assertTrue(finished.finished)

    def test_a_run_brings_ships_to_a_multiple_then_gives_each_the_same_turns(self):
        # Ships of a run advance together: one ahead stays ahead (2026-12-05).
        schedule = Schedule(ships=("Yehat", "Vux"), turn_iterations=10, run_iterations=300, exploiters=False)
        iterations = {"Yehat": 47, "Vux": 200}
        schedule = schedule.start_run(iterations)
        self.assertEqual((schedule.target("Yehat"), schedule.target("Vux")), (350, 500))

        steps, finished = self.steps_of(schedule, iterations)

        # The first round only brings the Yehat to 50; then turns alternate.
        self.assertEqual(steps[:5], [
            ("main", "Yehat", 50), ("main", "Yehat", 60), ("main", "Vux", 210),
            ("main", "Yehat", 70), ("main", "Vux", 220),
        ])
        self.assertEqual(iterations, {"Yehat": 350, "Vux": 500})
        self.assertEqual(sum(ship == "Vux" for _kind, ship, _end in steps), 30)
        self.assertTrue(finished.finished)
        self.assertFalse(finished.in_run)
        self.assertEqual(finished.next_step(iterations)[0], None)

    def test_a_run_rounds_up_to_whole_turns_so_every_ship_has_the_same_left(self):
        schedule = Schedule(ships=("Yehat", "Vux"), turn_iterations=7, run_iterations=300, exploiters=False)
        schedule = schedule.start_run({"Yehat": 1, "Vux": 0})
        # 300 is 43 turns of 7: 301 each, from 7 and from 0.
        self.assertEqual((schedule.target("Yehat"), schedule.target("Vux")), (308, 301))
        # Before a run, the target is a preview from where the ship stands.
        self.assertEqual(Schedule(run_iterations=300).target("Yehat", 47), 350)
        self.assertEqual(schedule.target("Yehat", 120), 308)

    def test_a_turn_cut_short_by_a_pause_finishes_first(self):
        schedule = Schedule(ships=("Yehat", "Vux"), exploiters=False).start_run({"Yehat": 0, "Vux": 0})
        step, schedule = schedule.next_step({"Yehat": 0, "Vux": 0})
        self.assertEqual((step.ship, step.end), ("Yehat", 10))

        # Paused at 4, and again at 10 before its panel: still the Yehat's turn.
        step, schedule = schedule.next_step({"Yehat": 4, "Vux": 0})
        self.assertEqual((step.ship, step.end), ("Yehat", 10))
        step, schedule = schedule.next_step({"Yehat": 10, "Vux": 0})
        self.assertEqual((step.ship, step.end), ("Yehat", 10))
        step, _schedule = schedule.turn_done().next_step({"Yehat": 10, "Vux": 0})
        self.assertEqual((step.ship, step.end), ("Vux", 10))

    def test_custom_phases_match_actual_turns_and_resume_counts(self):
        for interval, expected in ((16, [20, 30, 50]), (3, [20, 30, 40, 50, 60])):
            settings = ExploiterSettings(first=13, interval=interval, iterations=8, half_life=2)
            plan = Schedule(ships=("Yehat",), turn_iterations=10, run_iterations=70, exploiter_settings=settings)
            self.assertEqual(plan.cleared().exploiter_settings, settings)
            self.assertEqual(plan.iterations_before_exploiters({}), 20)
            self.assertEqual([plan.phase_at(i) for i in range(plan.exploiter_phases())], expected)
            steps, _ = self.steps_of(plan.start_run({}), {})
            self.assertEqual([steps[i-1][2] for i, step in enumerate(steps) if step[0] == "exploiter"], expected)
            paused = replace(plan.start_run({}), phase=True, phases=1, exploiter_iteration=6)
            self.assertEqual(Schedule.from_json(paused.to_json()), paused)
            self.assertEqual(paused.exploiter_iterations_trained(), 14)
            self.assertEqual(paused.exploiter_iterations_left(), 8 * len(expected) - 14)

    def test_saved_exploiter_settings_have_defaults_and_stay_in_range(self):
        old = Schedule(ships=("Vux",)).start_run({}).to_json()
        del old["exploiter_settings"]
        self.assertEqual(Schedule.from_json(old).exploiter_settings, ExploiterSettings(20, 110, 14, 7))
        old["exploiter_settings"] = dict(first="bad", interval=0, iterations=45, half_life=-1)
        self.assertEqual(Schedule.from_json(old).exploiter_settings, ExploiterSettings(20, 1, 30, 1))

    def test_two_iteration_turns_run_seven_exploiter_phases_in_750_iterations(self):
        schedule = Schedule(ships=("Yehat",), turn_iterations=2, run_iterations=750, fight_seconds=200)
        self.assertEqual(schedule.exploiter_iterations_left(), 98)
        steps, finished = self.steps_of(schedule.start_run({}), {"Yehat": 0})
        phases = [(steps[i-1][2], end) for i, (kind, _, end) in enumerate(steps) if kind == "exploiter"]
        self.assertEqual(phases, [(at, 14) for at in (20, 130, 240, 350, 460, 570, 680)])
        self.assertEqual(finished.phases, 7)

    def test_exploiters_train_at_20_iterations_then_every_110_but_not_after_the_last_round(self):
        def phases(turn, run):
            return Schedule(ships=("Yehat",), turn_iterations=turn, run_iterations=run).exploiter_phases()

        # After rounds reaching 20 and 130.
        self.assertEqual(phases(10, 200), 2)
        self.assertEqual(phases(10, 130), 1)
        # A turn of 20 reaches 20, then 140. A turn of 40 reaches 40, then 160.
        self.assertEqual(phases(20, 200), 2)
        self.assertEqual(phases(40, 160), 1)
        self.assertEqual(phases(40, 200), 2)
        self.assertEqual(phases(10, 20), 0)
        self.assertEqual(Schedule(ships=("Yehat",), exploiters=False).exploiter_phases(), 0)

        schedule = Schedule(ships=("Yehat", "Vux"), turn_iterations=10, run_iterations=200)
        steps, _finished = self.steps_of(schedule.start_run({}), {"Yehat": 0, "Vux": 0})
        exploiters = [index for index, step in enumerate(steps) if step[0] == "exploiter"]
        self.assertEqual([steps[index][1] for index in exploiters], ["Yehat", "Vux", "Yehat", "Vux"])
        self.assertEqual(steps[exploiters[0] - 1], ("main", "Vux", 20))
        self.assertEqual(steps[exploiters[2] - 1], ("main", "Vux", 130))

    def test_the_wait_for_exploiters_counts_the_iterations_trained_before_their_phase(self):
        from src.training.ppo.schedule import EXPLOITER

        schedule = Schedule(ships=("Yehat", "Vux"), turn_iterations=10, run_iterations=200)
        iterations = {"Yehat": 7, "Vux": 20}
        # Before the run: Yehat to 10, then both two turns, to 30 and 40.
        self.assertEqual(schedule.iterations_before_exploiters(iterations), 3 + 20 + 20)
        schedule = schedule.start_run(iterations)
        # Walk the run: before each main turn, the wait is the iterations of
        # the turns left until the next phase; during a phase there is none.
        plan = []
        walking, moved = schedule, dict(iterations)
        while True:
            step, walking = walking.next_step(moved)
            if step is None:
                break
            plan.append((walking, dict(moved), step))
            if step.kind == EXPLOITER:
                walking = walking.exploiter_done()
            else:
                moved[step.ship] = step.end
                walking = walking.turn_done()
        phases_seen = 0
        for index, (state, before, step) in enumerate(plan):
            wait = state.iterations_before_exploiters(before)
            if step.kind == EXPLOITER:
                self.assertIsNone(wait)
                continue
            following = next((i for i in range(index, len(plan)) if plan[i][2].kind == EXPLOITER), None)
            if following is None:
                self.assertIsNone(wait)
                continue
            expected = sum(
                plan[i][2].end - plan[i][1][plan[i][2].ship] for i in range(index, following)
            )
            self.assertEqual(wait, expected, (index, step))
            phases_seen += 1
        self.assertGreater(phases_seen, 0)
        self.assertIsNone(Schedule(ships=("Yehat",), exploiters=False).iterations_before_exploiters({}))

    def test_an_exploiter_cut_short_continues_and_the_phase_reaches_every_ship(self):
        schedule = Schedule(ships=("Yehat", "Vux"), turn_iterations=10, run_iterations=200)
        schedule = replace(schedule.start_run({}), round=3, phase=True)
        self.assertEqual(schedule.exploiter_iterations_left(), 2 * 2 * 14)

        iterations = {"Yehat": 20, "Vux": 20}
        step, schedule = schedule.next_step(iterations)
        self.assertEqual((step.kind, step.ship), ("exploiter", "Yehat"))
        schedule = schedule.exploiter_paused(12)
        self.assertEqual(schedule.exploiter_iterations_left(), 2 * 2 * 14 - 12)
        previous = schedule.exploiter_paused(19)
        self.assertEqual(previous.exploiter_iterations_trained(), 14)
        self.assertEqual(previous.exploiter_iterations_left(), 42)
        step, schedule = schedule.next_step(iterations)
        self.assertEqual((step.kind, step.ship), ("exploiter", "Yehat"))
        step, schedule = schedule.exploiter_done().next_step(iterations)
        self.assertEqual((step.kind, step.ship), ("exploiter", "Vux"))
        step, schedule = schedule.exploiter_done().next_step(iterations)
        self.assertEqual((step.kind, step.ship, step.end), ("main", "Yehat", 30))
        self.assertEqual(schedule.phases, 1)
        self.assertEqual(schedule.exploiter_iterations_left(), 2 * 14)

    def walk(self, schedule, iterations, count):
        """``schedule`` after ``count`` steps, with ``iterations`` moved on
        as if each trained fully."""

        from src.training.ppo.schedule import EXPLOITER

        for _ in range(count):
            step, schedule = schedule.next_step(iterations)
            if step.kind == EXPLOITER:
                schedule = schedule.exploiter_done()
            else:
                iterations[step.ship] = step.end
                schedule = schedule.turn_done()
        return schedule

    def test_a_run_under_way_can_be_shortened_but_not_to_end_before_the_next_round(self):
        schedule = Schedule(ships=("Yehat", "Vux"), turn_iterations=10, run_iterations=200)
        iterations = {"Yehat": 0, "Vux": 0}
        # Rounds 1 to 3, the exploiter phase after the second, then the Yehat's turn in round 4.
        schedule = self.walk(schedule.start_run(iterations), iterations, 9)
        self.assertEqual((schedule.round, iterations), (4, {"Yehat": 40, "Vux": 30}))
        self.assertEqual(schedule.shortest_run, 50)

        # Whole turns, and no end before round 5.
        self.assertEqual(schedule.with_run_length(10).run_length, 50)
        self.assertEqual(schedule.with_run_length(124).run_length, 120)
        self.assertEqual(schedule.with_run_length(5000).run_length, 1000)
        shorter = schedule.with_run_length(120)
        self.assertEqual((shorter.target("Yehat"), shorter.target("Vux")), (120, 120))

        steps, finished = self.steps_of(shorter, iterations)

        self.assertEqual(iterations, {"Yehat": 120, "Vux": 120})
        self.assertTrue(finished.finished)
        # The phase after 130 is past the shorter run's end. The one after 20 was flown.
        self.assertFalse(any(kind == "exploiter" for kind, _ship, _end in steps))
        self.assertEqual(shorter.exploiter_phases(), 1)
        self.assertEqual(shorter.exploiter_iterations_left(), 0)

    def test_a_run_under_way_can_grow_and_gains_the_exploiter_phases_it_reaches(self):
        schedule = Schedule(ships=("Yehat",), turn_iterations=10, run_iterations=20)
        iterations = {"Yehat": 0}
        schedule = self.walk(schedule.start_run(iterations), iterations, 2)
        # The last round is under way: the run can't be shorter, only longer.
        self.assertEqual((schedule.round, schedule.shortest_run), (2, 20))
        self.assertEqual(schedule.with_run_length(10).run_length, 20)

        longer = schedule.with_run_length(200)
        steps, _finished = self.steps_of(longer, iterations)

        self.assertEqual(iterations, {"Yehat": 200})
        self.assertEqual([step for step in steps if step[0] == "exploiter"], [("exploiter", "Yehat", 14)] * 2)
        self.assertEqual(longer.exploiter_phases(), 2)

    def test_a_runs_length_moves_in_whole_turns_only_while_it_is_under_way(self):
        schedule = Schedule(ships=("Yehat",), turn_iterations=15, run_iterations=200)
        self.assertEqual(schedule.with_run_length(215).run_iterations, 215)
        self.assertEqual(schedule.with_run_length(1).run_iterations, 1)
        self.assertEqual(schedule.with_run_length(0).run_iterations, 1)
        under_way = schedule.start_run({"Yehat": 0})
        self.assertEqual(under_way.with_run_length(215).run_iterations, 210)
        self.assertEqual(under_way.with_run_length(10).run_iterations, 15)
        self.assertEqual(under_way.with_run_length(5000).run_iterations, 990)

    def test_an_endless_run_trains_on_with_its_exploiter_phases_and_nothing_to_estimate(self):
        from src.training.ppo.schedule import ShipProgress, exploiter_estimate

        schedule = Schedule(ships=("Yehat", "Vux"), turn_iterations=10, run_iterations=30, endless=True)
        iterations = {"Yehat": 0, "Vux": 0}
        schedule = schedule.start_run(iterations)
        # Far past its length: into round 40, with phases after 20, 130, 240 and 350.
        schedule = self.walk(schedule, iterations, 40 * 2 - 1 + 4 * 2)

        self.assertEqual((schedule.round, iterations), (40, {"Yehat": 400, "Vux": 390}))
        self.assertFalse(schedule.finished)
        self.assertEqual(schedule.phases, 4)
        self.assertIsNone(schedule.target("Yehat"))
        self.assertEqual(schedule.turn_end("Yehat"), 400)
        self.assertIsNone(schedule.exploiter_phases())
        self.assertIsNone(schedule.exploiter_iterations_left())
        self.assertIsNone(exploiter_estimate(schedule, {"Yehat": ShipProgress("Yehat", "ppo", 400)}))
        self.assertEqual(schedule.exploiter_iterations_trained(), 4 * 2 * 14)
        # At round 46 the Vux has 70 to go and the Yehat 60.
        self.assertEqual(schedule.iterations_before_exploiters(iterations), 130)
        # Saved and loaded, it is still endless.
        self.assertTrue(Schedule.from_json(schedule.to_json()).endless)

    def test_an_endless_run_given_an_end_finishes_no_sooner_than_the_next_round(self):
        iterations = {"Yehat": 0}
        schedule = Schedule(ships=("Yehat",), turn_iterations=10, run_iterations=200, endless=True)
        schedule = self.walk(schedule.start_run(iterations), iterations, 6)
        self.assertEqual((schedule.round, iterations["Yehat"]), (5, 50))

        # Its length, if still ahead; otherwise the round after this one.
        self.assertEqual(schedule.with_endless(False).run_length, 200)
        ended = replace(schedule, run_iterations=30).with_endless(False)
        self.assertEqual((ended.endless, ended.run_length), (False, 60))
        steps, finished = self.steps_of(ended, iterations)
        self.assertEqual((steps, iterations["Yehat"]), ([("main", "Yehat", 60)], 60))
        self.assertTrue(finished.finished)

        # Past the slider's range, the end stays where it was given, saved
        # and moved.
        far = replace(schedule, round=120).with_endless(False)
        self.assertEqual(far.run_length, 1210)
        self.assertEqual(Schedule.from_json(far.to_json()).run_length, 1210)
        self.assertEqual(far.with_run_length(1180).run_length, 1210)
        self.assertEqual(replace(far, run_iterations=1300).with_run_length(1250).run_length, 1250)

    def test_the_schedule_is_held_while_it_is_changed(self):
        from src.persistence import file_lock
        from src.training.ppo.schedule import schedule_lock, update_schedule

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "pilot_training.json"
        save_schedule(Schedule(ships=("Yehat",)), path)

        with schedule_lock(path) as held:
            self.assertTrue(held)
            # Another holder waits, then goes ahead without it.
            with file_lock(path.with_name("pilot_training.json.lock"), wait=0.05) as other:
                self.assertFalse(other)
        changed = update_schedule(lambda schedule: schedule.with_run_length(120), path)

        self.assertEqual(changed.run_iterations, 120)
        self.assertEqual(load_schedule(path).run_iterations, 120)
        with schedule_lock(path) as held:
            self.assertTrue(held)

    def test_clearing_ends_the_run_and_keeps_the_settings(self):
        schedule = Schedule(ships=("Yehat",), turn_iterations=5, run_iterations=50, exploiters=False)
        schedule = schedule.start_run({"Yehat": 3}).add_seconds("Yehat", 90).add_exploiter_seconds(30, 2)
        self.assertTrue(schedule.in_run)
        self.assertEqual(schedule.seconds, {"Yehat": 90.0})

        cleared = schedule.cleared()

        self.assertEqual(cleared, Schedule(turn_iterations=5, run_iterations=50, exploiters=False))
        self.assertFalse(cleared.in_run)
        self.assertEqual(schedule.without("Yehat").seconds, {})

    def test_the_schedule_survives_saving_and_bad_files(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "pilot_training.json"
        schedule = replace(
            Schedule(ships=("Yehat", "Vux"), turn_iterations=5).start_run({"Yehat": 3, "Vux": 0}),
            round=2, next_index=1, current="Vux", phase=True, exploiter_index=1, exploiter_iteration=4,
        ).add_seconds("Vux", 12.5).add_exploiter_seconds(40.0, 3)

        save_schedule(schedule, path)
        self.assertEqual(load_schedule(path), schedule)

        path.write_text(
            '{"version": 2, "ships": ["Yehat", 7], "turn_iterations": 9999, "next_index": "x",'
            ' "starts": {"Yehat": 4, "Nowhere": 1}, "current": "Vux"}',
            encoding="utf-8",
        )
        loaded = load_schedule(path)
        self.assertEqual(loaded.ships, ("Yehat",))
        self.assertEqual(loaded.turn_iterations, 50)
        self.assertEqual(loaded.next_index, 0)
        self.assertEqual(loaded.starts, {"Yehat": 4})
        self.assertIsNone(loaded.current)
        # A schedule from before runs keeps its ships and settings, not its place.
        path.write_text(
            '{"ships": ["Yehat"], "turn_iterations": 2, "next_index": 3, "elapsed_seconds": 50.0}',
            encoding="utf-8",
        )
        self.assertEqual(load_schedule(path), Schedule(ships=("Yehat",), turn_iterations=2))
        # One saved when turns were minutes gets the default turn.
        path.write_text('{"ships": ["Yehat"], "turn_minutes": 5.0}', encoding="utf-8")
        self.assertEqual(load_schedule(path).turn_iterations, DEFAULT_TURN_ITERATIONS)
        path.write_text("not json", encoding="utf-8")
        self.assertEqual(load_schedule(path), Schedule())

    def test_the_schedule_keeps_its_pace_rule_within_range(self):
        from src.training.ppo.pace import DEFAULT_PACE, PaceRule

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "pilot_training.json"
        rule = PaceRule(limit_seconds=12, on=False, cost_per_10_seconds=0.6)
        schedule = Schedule(ships=("Yehat",), pace=rule).start_run({"Yehat": 0})

        save_schedule(schedule, path)
        self.assertEqual(load_schedule(path).pace, rule)
        # Clearing keeps it, as it keeps the other settings.
        self.assertEqual(schedule.cleared().pace, rule)

        # One saved before the rule could be set trains under the default.
        path.write_text('{"version": 2, "ships": ["Yehat"]}', encoding="utf-8")
        self.assertEqual(load_schedule(path).pace, DEFAULT_PACE)
        path.write_text(
            '{"version": 2, "pace": {"limit_seconds": 99, "cost_per_10_seconds": -1, "on": true}}',
            encoding="utf-8",
        )
        self.assertEqual(load_schedule(path).pace, PaceRule(limit_seconds=30, cost_per_10_seconds=0.0))
        path.write_text('{"version": 2, "pace": {"limit_seconds": "x", "cost_per_10_seconds": "nan"}}',
                        encoding="utf-8")
        self.assertEqual(load_schedule(path).pace, DEFAULT_PACE)

    def test_damage_settings_default_for_old_schedules_and_survive_clear(self):
        from src.training.ppo.damage_rewards import DamageRewards
        from src.training.ppo.schedule import Schedule

        old = {"version": 4, "ships": ["Vux"]}
        self.assertEqual(Schedule.from_json(old).damage_for("Vux"), DamageRewards())
        schedule = Schedule.from_json(dict(old, damage_rewards={"taken": 1.125, "exponent": "bad"},
                                           damage_overrides={"Vux": {"taken": -1, "exponent": 2},
                                                             "Umgah": None, "unknown": {}}))
        self.assertEqual(schedule.damage_rewards, DamageRewards(1.12, 0.5))
        self.assertEqual(schedule.damage_overrides, {"Vux": DamageRewards(0, 1)})
        run = schedule.start_run({})
        self.assertEqual(Schedule.from_json(run.to_json()), run)
        self.assertEqual(run.cleared().damage_for("Vux"), DamageRewards(0, 1))
        self.assertEqual(run.cleared().damage_for("Umgah"), schedule.damage_rewards)

    def test_ship_pacing_is_optional_and_independent_of_schedule_order(self):
        from src.training.ppo.pace import PaceRule
        from src.training.ppo.schedule import Schedule

        old = {"version": 4, "ships": ["Ilwrath"], "pace": {"limit_seconds": 20}}
        schedule = Schedule.from_json(old)
        self.assertEqual(schedule.pace_for("Ilwrath"), PaceRule(limit_seconds=20))
        self.assertEqual(schedule.pace_overrides, {})
        schedule = Schedule.from_json(dict(old, pace_overrides={
            "Slylandro": {"limit_seconds": 1, "cost_per_10_seconds": 2},
            "Ilwrath": None, "unknown": {"on": False},
        }))
        self.assertEqual(schedule.pace_overrides, {"Slylandro": PaceRule(limit_seconds=5, cost_per_10_seconds=1)})
        run = schedule.with_ships(["Slylandro", "Ilwrath"]).start_run({})
        self.assertEqual(Schedule.from_json(run.to_json()), run)
        self.assertEqual(run.cleared().pace_overrides, schedule.pace_overrides)

    def test_the_schedule_keeps_its_fight_length_in_whole_steps_within_range(self):
        from src.training.baseline import arena
        from src.training.ppo.schedule import DEFAULT_FIGHT_SECONDS

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "pilot_training.json"
        # The default is the length training fights had before it could be set.
        self.assertEqual(Schedule().fight_frames, arena.DEFAULT_FRAMES)
        self.assertEqual(DEFAULT_FIGHT_SECONDS * const.FPS, arena.DEFAULT_FRAMES)

        schedule = Schedule(ships=("Yehat",), fight_seconds=120).start_run({"Yehat": 0})
        save_schedule(schedule, path)
        self.assertEqual(load_schedule(path).fight_seconds, 120)
        self.assertEqual(load_schedule(path).fight_frames, 120 * const.FPS)
        self.assertEqual(schedule.cleared().fight_seconds, 120)

        for saved, kept in (('"x"', 50), ("999", 300), ("200", 200), ("298", 300), ("10", 20), ("132", 130), ("133", 135),
                            ('"nan"', 50), ("null", 50)):
            path.write_text(f'{{"version": 2, "fight_seconds": {saved}}}', encoding="utf-8")
            self.assertEqual(load_schedule(path).fight_seconds, kept, saved)
        path.write_text('{"version": 2}', encoding="utf-8")
        self.assertEqual(load_schedule(path).fight_seconds, DEFAULT_FIGHT_SECONDS)

    def test_estimates_count_down_to_each_ships_target_and_the_exploiters(self):
        from src.training.ppo.schedule import ShipProgress, estimates, exploiter_estimate

        progress = {
            "Yehat": ShipProgress("Yehat", "ppo", 40, seconds=40 * 60 + 600, copy_seconds=600),
            "Vux": ShipProgress("Vux", "copy", 0),
        }
        found = estimates(progress, {"Yehat": 100, "Vux": 100})
        # The Yehat at its own 60 s; the Vux's copy at the Yehat's 600 s first.
        self.assertEqual((found["Yehat"].remaining, found["Yehat"].step), (60 * 60, 60))
        self.assertEqual((found["Vux"].remaining, found["Vux"].step), (600 + 100 * 60, 600))
        done = estimates(progress, {"Yehat": 40})["Yehat"]
        self.assertEqual((done.remaining, done.step), (0, 0.0))

        schedule = Schedule(ships=("Yehat", "Vux"), turn_iterations=10, run_iterations=200)
        # Two phases of two exploiters, at the ships' 60 s until they have their own time.
        self.assertEqual(exploiter_estimate(schedule, progress).remaining, 2 * 2 * 14 * 60)
        timed = schedule.start_run({}).add_exploiter_seconds(300, 10)
        self.assertEqual(exploiter_estimate(timed, progress).step, 30)

    def test_rolling_times_replace_old_speeds_and_survive_resume(self):
        from src.training.ppo.schedule import TIMING_WINDOW, ShipProgress, estimates

        plan = Schedule(ships=("Yehat",), turn_iterations=5, run_iterations=10)
        progress = {"Yehat": ShipProgress("Yehat", "ppo", 100, seconds=24000, last_panel=90)}
        plan = plan.with_timing("Yehat", "main", "Simulating", 200)
        for _ in range(TIMING_WINDOW):
            plan = plan.with_timing("Vux", "main", "Simulating", 15)
        for phase, seconds in (("Learning", 17), ("Learning", 19), ("Checking", 8), ("Panel", 20)):
            plan = plan.with_timing("Yehat", "main", phase, seconds)
        plan = Schedule.from_json(json.loads(json.dumps(plan.to_json())))
        self.assertEqual(len(plan.timings["main:Simulating"]), TIMING_WINDOW)
        # Ten iterations, two checks and only the final panel.
        self.assertEqual(estimates(progress, {"Yehat": 110}, plan)["Yehat"].remaining, 10 * 33 + 2 * 8 + 20)
        self.assertNotIn("main:Simulating", plan.without("Vux").timings)
        changed = replace(plan, fight_seconds=100)
        self.assertEqual(estimates(progress, {"Yehat": 110}, changed)["Yehat"].remaining, 2400)

    def test_copy_alignment_turn_and_overlapping_first_regular_and_final_panels(self):
        from src.training.ppo.schedule import ActivePhase, ShipProgress, estimates

        plan = Schedule(ships=("Vux",), turn_iterations=10)
        for phase, duration in (("Copying", 100), ("Simulating", 2), ("Learning", 3), ("Checking", 7), ("Panel", 11)):
            plan = plan.with_timing("Vux", "main", phase, duration)

        def remaining(item, target, active=None):
            return estimates({"Vux": item}, {"Vux": target}, plan, active)["Vux"].remaining

        fresh = ShipProgress("Vux")
        # Copy and its check, checks at 10/20/30/40, panels at 10/30/40.
        self.assertEqual(remaining(fresh, 40), 100 + 5 * 7 + 40 * 5 + 3 * 11)
        checking = ActivePhase("Vux", "Checking", 0, 0.0)
        self.assertEqual(remaining(fresh, 40, checking), 5 * 7 + 40 * 5 + 3 * 11)
        # The alignment turn ends at 30. Its first panel is also a regular panel.
        item = ShipProgress("Vux", "ppo", 27)
        self.assertEqual(remaining(item, 60), 33 * 5 + 4 * 7 + 2 * 11)
        self.assertEqual(remaining(item, 30), 3 * 5 + 7 + 11)
        plan = replace(plan.start_run({"Vux": 27}), current="Vux", round=0)
        # Pausing in a panel keeps the update and check. Resume owes only the panel.
        saved = replace(item, iteration=30)
        self.assertEqual(remaining(saved, 30), 11)
        self.assertEqual(remaining(replace(saved, last_panel=30), 30), 0)

    def test_exploiter_phase_budgets_include_current_and_future_checks(self):
        from src.training.ppo.schedule import ActivePhase, exploiter_estimate

        plan = Schedule(ships=("Yehat", "Vux"), run_iterations=200).start_run({})
        plan = replace(plan, phase=True, exploiter_index=1, exploiter_iteration=4)
        for phase, duration in (("Simulating", 2), ("Learning", 3), ("Checking", 7)):
            plan = plan.with_timing("Yehat", "exploiter", phase, duration)
        plan = plan.with_timing("Yehat", "main", "Simulating", 200)
        # Ten more iterations for the current exploiter, two more exploiters next phase.
        self.assertEqual(exploiter_estimate(plan, {}).remaining, 38 * 5 + 3 * 7)
        live = ActivePhase("Vux", "Learning", 5, 0.0)
        eta = exploiter_estimate(plan, {}, live)
        self.assertEqual((eta.remaining, eta.step), (37 * 5 - 2 + 3 * 7, 3))
        last = replace(plan, phases=1, exploiter_iteration=14)
        self.assertEqual(exploiter_estimate(last, {}).remaining, 7)
        eta = exploiter_estimate(last, {}, ActivePhase("Vux", "Checking", 14, 0.0))
        self.assertEqual((eta.remaining, eta.step), (7, 7))
        self.assertEqual(exploiter_estimate(last.exploiter_done(), {}).remaining, 0)
        self.assertIsNone(exploiter_estimate(replace(last, endless=True), {}))

    def test_endless_time_share_uses_recent_phases_and_omits_copies(self):
        from src.training.ppo.schedule import endless_exploiter_share

        plan = Schedule(ships=("Vux",), endless=True, turn_iterations=10)
        for name, seconds in (("Copying", 1000), ("Simulating", 10), ("Learning", 5), ("Checking", 10), ("Panel", 30)):
            plan = plan.with_timing("Vux", "main", name, seconds)
        for name, seconds in (("Simulating", 4), ("Learning", 2), ("Checking", 8)):
            plan = plan.with_timing("Vux", "exploiter", name, seconds)
        main = 110 * (10 + 5 + 10 / 10 + 30 / 30)
        extra = 14 * (4 + 2) + 8
        self.assertAlmostEqual(endless_exploiter_share(plan, {}), extra / (main + extra))

    def test_clock_times_count_hours_past_a_day(self):
        from src.training.ppo.schedule import format_clock

        self.assertEqual(format_clock(0), "00:00:00")
        self.assertEqual(format_clock(5.9), "00:00:05")
        self.assertEqual(format_clock(3 * 3600 + 5 * 60 + 7), "03:05:07")
        self.assertEqual(format_clock(131 * 3600 + 20 * 60 + 5), "131:20:05")

    def test_deleting_a_pilot_removes_its_training_and_pool_folder_only(self):
        from src.training.model_registry import model_paths, pilot_training_state_path
        from src.training.ppo import pilot_files

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        models = Path(directory.name) / "models"
        models.mkdir()
        pool = league.OpponentPool.beside(models)

        def make(ship, *, trained=True):
            model, metadata = model_paths(models, ship)
            files = [model, metadata, model.with_name("_" + model.name)]
            if trained:
                files.append(pilot_training_state_path(model))
                (pool.ship_directory(ship)).mkdir(parents=True, exist_ok=True)
                (pool.ship_directory(ship) / "index.json").write_text("[]", encoding="utf-8")
            for path in files:
                path.write_text("x", encoding="utf-8")
            return files

        yehat, vux = make("Yehat"), make("Vux")
        by_hand = make("Spathi", trained=False)
        self.assertTrue(pilot_files.is_trained(models, "Yehat"))
        self.assertFalse(pilot_files.is_trained(models, "Spathi"))

        pilot_files.delete_pilot(models, "Yehat")

        self.assertFalse(any(path.exists() for path in yehat))
        self.assertFalse(pool.ship_directory("Yehat").exists())
        self.assertTrue(all(path.exists() for path in vux + by_hand))

        pilot_files.delete_all_pilots(models)
        self.assertFalse(any(path.exists() for path in vux))
        self.assertFalse(pool.directory.exists())
        # A pilot installed by hand, without training, stays.
        self.assertTrue(all(path.exists() for path in by_hand))

    def test_the_newest_exploiter_check_is_found_across_ships(self):
        from src.training.ppo import pilot_files

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        models = Path(directory.name)
        pool = league.OpponentPool.beside(models)
        self.assertIsNone(pilot_files.latest_exploiter_check(models))
        for ship, created, gain in (("Yehat", 5.0, -12.0), ("Vux", 9.0, 9.0)):
            pool.ship_directory(ship).mkdir(parents=True)
            (pool.ship_directory(ship) / league.EXPLOITER_CHECKS_FILE).write_text(
                json.dumps([{"created": created, "net_difference": gain},
                            {"created": 1.0, "net_difference": 20.0}]), encoding="utf-8"
            )

        self.assertEqual(pilot_files.latest_exploiter_check(models),
                         ("Vux", {"created": 9.0, "net_difference": 9.0}, 12.0))

    def test_a_ship_without_a_pilot_is_waiting(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        progress = read_progress("Yehat", Path(directory.name))

        self.assertEqual((progress.stage, progress.iteration), ("waiting", 0))


if __name__ == "__main__":
    unittest.main()
