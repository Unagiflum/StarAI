"""The opponent pool and the training schedule (spec D7, D8)."""

import os
import random
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np

from src.training import torch_backend
from src.training.baseline import arena
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER
from src.training.model_registry import TrainingModelRepository
from src.training.ppo import league, rollout
from src.training.ppo.rollout import BASELINE, Evaluation
from src.training.ppo.schedule import Schedule, load_schedule, read_progress, save_schedule

from test_pilot_network import random_pilot
from test_ppo_training import fight


class PoolTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.pool = league.OpponentPool.beside(Path(directory.name))

    def test_the_pool_keeps_the_newest_versions_and_deletes_the_rest(self):
        pilot = random_pilot(width=8)
        for iteration in range(league.POOL_VERSIONS + 2):
            self.pool.add("Vux", pilot, kind=league.MAIN, iteration=iteration)

        entries = self.pool.entries("Vux")
        self.assertEqual([entry.iteration for entry in entries], list(range(2, league.POOL_VERSIONS + 2)))
        self.assertEqual(len(list(self.pool.ship_directory("Vux").glob("*.npz"))), league.POOL_VERSIONS)
        self.assertEqual(self.pool.newest("Vux").iteration, league.POOL_VERSIONS + 1)
        self.assertIsNone(self.pool.newest("Vux", league.EXPLOITER))
        self.assertEqual(self.pool.entries("Spathi"), [])

    def test_about_half_the_fights_meet_baselines_and_the_hardest_version_most(self):
        pilot = random_pilot(width=8)
        easy = self.pool.add("Vux", pilot, kind=league.MAIN, iteration=1)
        hard = self.pool.add("Vux", pilot, kind=league.MAIN, iteration=2)
        matches = [arena.ArenaMatch("Yehat", "Vux", seed) for seed in range(2000)]
        scores = {easy.name: 2.0, hard.name: -2.0}

        chosen = league.choose_opponents(matches, self.pool, scores, random.Random(0))

        names = [name for _opponent, name in chosen]
        baselines = names.count(league.baseline_name("Vux"))
        self.assertAlmostEqual(baselines / len(names), league.BASELINE_SHARE, delta=0.05)
        self.assertGreater(names.count(hard.name), 3 * names.count(easy.name))
        self.assertGreater(names.count(easy.name), 0)
        for opponent, name in chosen:
            if name == hard.name:
                self.assertEqual(opponent.pilot_path, str(hard.path(self.pool)))
                self.assertFalse(opponent.greedy)

    def test_ships_without_versions_meet_their_baseline_and_exploiters_meet_given_pilots(self):
        entry = self.pool.add("Vux", random_pilot(width=8), kind=league.MAIN, iteration=1)
        matches = [arena.ArenaMatch("Yehat", "Spathi", 1), arena.ArenaMatch("Yehat", "Vux", 2)]

        plain = league.choose_opponents(matches, self.pool, {}, random.Random(0), baseline_share=0.0)
        only = league.choose_opponents(matches, self.pool, {}, random.Random(0), only={"Vux": entry})

        self.assertEqual(plain[0], (BASELINE, league.baseline_name("Spathi")))
        self.assertEqual(plain[1][1], entry.name)
        self.assertEqual(only[0], (BASELINE, league.baseline_name("Spathi")))
        self.assertEqual(only[1][1], entry.name)

    def test_scores_follow_recent_net_harm(self):
        scores = {}
        league.update_scores(scores, ["a", "a"], [fight([1.0], [0]), fight([-1.0], [0])])

        self.assertAlmostEqual(scores["a"], 1.0 - league.SCORE_SMOOTHING * 2.0)

    def test_the_panel_meets_every_baseline_and_version_and_compares_older_with_newer(self):
        older = self.pool.add("Vux", random_pilot(width=8), kind=league.MAIN, iteration=1)
        newer = self.pool.add("Vux", random_pilot(width=8), kind=league.MAIN, iteration=2)

        jobs = league.panel_jobs("Yehat", "pilot.npz", self.pool)
        names = [name for _job, name in jobs]

        per_pairing = len(league.PANEL_SEEDS) * 4
        self.assertEqual(names.count(league.baseline_name("Spathi")), per_pairing)
        self.assertEqual(names.count(older.name), per_pairing)
        self.assertTrue(all(job.opponent.greedy for job, name in jobs if name == older.name))

        def row(net):
            return Evaluation("", 0, "", dealt=max(net, 0), taken=max(-net, 0), frames=1, longest_gap=0)

        rows = [row(-1.0 if name == older.name else 1.0 if name == newer.name else 0.5) for name in names]
        summary = league.summarize_panel(names, rows, self.pool)

        self.assertEqual(summary["pool_versions"], 2)
        self.assertAlmostEqual(summary["baselines"], 0.5)
        self.assertAlmostEqual(summary["pool_older"], -1.0)
        self.assertAlmostEqual(summary["pool_newer"], 1.0)
        self.assertEqual(summary["results"][older.name], [-1.0, per_pairing])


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
                Evaluation(job.match.opponent, job.match.seed, "", dealt=self.net, taken=0.0, frames=60, longest_gap=0)
                for job in jobs
            ]
        rng = np.random.default_rng(len(self.jobs))
        return [fight(rng.normal(0, 1, 8), [0] * 7 + [1]) for _job in jobs]


@unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
class TrainerLeagueTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.repository = TrainingModelRepository(root / "bundled", root / "models")
        self.pool = league.OpponentPool.beside(self.repository.user_dir)

    def training(self, ship="Yehat", **options):
        from src.training.ppo import trainer

        training = trainer.ShipTraining(
            ship, 1, repository=self.repository, device="cpu", log=lambda _: None, pool=self.pool, **options
        )
        self.addCleanup(training.close)
        return training

    def trained(self, ship="Yehat", iteration=12):
        """A main pilot past its copy, saved as if it had trained."""

        from src.training.ppo import learner, trainer

        copy = random_pilot(width=512)
        training = self.training(ship)
        training.state["copy"] = trainer.pilot_arrays(copy)
        training.state["stage"] = trainer.STAGE_PPO
        training.state["iteration"] = iteration
        training.learner = learner.PPOLearner(copy, device="cpu")
        training._save(training.learner.pilot(), note="test")
        return training

    def test_a_turn_ends_with_a_snapshot_and_a_panel_the_screen_can_show(self):
        training = self.trained()
        workers = FakeWorkers(net=0.25)

        summary = training.end_turn(workers)

        self.assertEqual([entry.iteration for entry in self.pool.entries("Yehat")], [12])
        self.assertAlmostEqual(summary["baselines"], 0.25)
        self.assertAlmostEqual(summary["pool_newer"], 0.25)
        self.assertIsNone(summary["pool_older"])
        per_pairing = len(league.PANEL_SEEDS) * 4
        self.assertEqual(len(workers.jobs), per_pairing * (len(SHIP_TYPE_CATALOG_ORDER) + 1))
        progress = read_progress("Yehat", self.repository.user_dir)
        self.assertEqual(progress.panel["pool_newer"], 0.25)
        self.assertNotIn("results", progress.panel)

        # Too soon for another snapshot; the panel still flies.
        training.state["iteration"] += league.SNAPSHOT_EVERY - 1
        training.end_turn(FakeWorkers())
        self.assertEqual(len(self.pool.entries("Yehat")), 1)
        self.assertEqual(len(training.state["panels"]), 2)

    def test_an_iteration_records_how_the_pilot_did_against_each_opponent(self):
        self.pool.add("Vux", random_pilot(width=8), kind=league.MAIN, iteration=5)
        training = self.trained(iteration=0)
        workers = FakeWorkers()

        training.iterate(workers)

        self.assertEqual(training.iteration, 1)
        names = set(training.state["opponent_scores"])
        self.assertIn(league.baseline_name("Vux"), names)
        self.assertIn(self.pool.newest("Vux").name, names)
        vux_pilots = {job.opponent.pilot_path for job in workers.jobs if job.match.opponent == "Vux"}
        self.assertEqual(vux_pilots, {None, str(self.pool.newest("Vux").path(self.pool))})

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

    def test_an_exploiter_starts_from_the_copy_meets_current_pilots_and_joins_the_pool(self):
        from src.training.ppo import trainer

        with self.assertRaises(RuntimeError):
            self.training(role=trainer.ROLE_EXPLOITER)
        main = self.trained()
        self.pool.add("Vux", random_pilot(width=8), kind=league.MAIN, iteration=3)
        vux = self.pool.add("Vux", random_pilot(width=8), kind=league.MAIN, iteration=4)
        self.pool.add("Vux", random_pilot(width=8), kind=league.EXPLOITER, iteration=30)

        exploiter = self.training(role=trainer.ROLE_EXPLOITER)
        matches = trainer.training_matches("Yehat", ["Vux", "Spathi"], [1])
        names = {name for _opponent, name in exploiter.opponents_for(matches)}

        self.assertEqual(exploiter.stage, trainer.STAGE_PPO)
        self.assertEqual(exploiter.iteration, 0)
        self.assertEqual(names, {vux.name, league.baseline_name("Spathi")})
        self.assertFalse(exploiter.done())

        exploiter.state["iteration"] = trainer.EXPLOITER_ITERATIONS
        exploiter.run(FakeWorkers())

        self.assertTrue(exploiter.done())
        self.assertEqual(self.pool.newest("Yehat", league.EXPLOITER).iteration, trainer.EXPLOITER_ITERATIONS)
        self.assertFalse(exploiter.state_path.exists())
        # The main pilot's slot is untouched.
        self.assertEqual(read_progress("Yehat", self.repository.user_dir).iteration, main.iteration)


class ScheduleTests(unittest.TestCase):
    def test_ships_take_turns_and_skip_finished_ones(self):
        schedule = Schedule(ships=("Yehat", "Vux", "Spathi"), exploiters=False)
        order = []
        for _ in range(5):
            ship, schedule = schedule.next_ship({"Vux": True})
            order.append(ship)

        self.assertEqual(order, ["Yehat", "Spathi", "Yehat", "Spathi", "Yehat"])
        self.assertEqual(schedule.rounds, 2)
        self.assertEqual(Schedule(ships=("Yehat",)).next_ship({"Yehat": True})[0], None)

    def test_an_exploiter_is_due_after_each_full_round(self):
        schedule = Schedule(ships=("Yehat", "Vux"))
        self.assertIsNone(schedule.next_exploiter_ship()[0])
        _ship, schedule = schedule.next_ship({})
        self.assertIsNone(schedule.next_exploiter_ship()[0])
        _ship, schedule = schedule.next_ship({})

        self.assertEqual(schedule.next_exploiter_ship()[0], "Yehat")
        paused = schedule.exploiter_paused()
        self.assertIsNone(paused.next_exploiter_ship()[0])
        finished = schedule.exploiter_finished()
        self.assertIsNone(finished.next_exploiter_ship()[0])
        _ship, finished = finished.next_ship({})
        _ship, finished = finished.next_ship({})
        self.assertEqual(finished.next_exploiter_ship()[0], "Vux")

    def test_changing_the_ships_keeps_the_next_ship_in_turn(self):
        schedule = Schedule(ships=("Yehat", "Vux", "Spathi"), next_index=1)

        changed = schedule.with_ships(["Spathi", "Vux", "Nowhere"])

        self.assertEqual(changed.ships, ("Spathi", "Vux"))
        self.assertEqual(changed.ships[changed.next_index], "Vux")

    def test_the_schedule_survives_saving_and_bad_files(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "pilot_training.json"
        schedule = Schedule(ships=("Yehat", "Vux"), turn_minutes=5.0, next_index=1, rounds=3, exploiter_due=True)

        save_schedule(schedule, path)
        self.assertEqual(load_schedule(path), schedule)

        path.write_text('{"ships": ["Yehat", 7], "turn_minutes": 9999, "next_index": "x"}', encoding="utf-8")
        loaded = load_schedule(path)
        self.assertEqual(loaded.ships, ("Yehat",))
        self.assertEqual(loaded.turn_minutes, 60.0)
        self.assertEqual(loaded.next_index, 0)
        path.write_text("not json", encoding="utf-8")
        self.assertEqual(load_schedule(path), Schedule())

    def test_a_ship_without_a_pilot_is_waiting(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        progress = read_progress("Yehat", Path(directory.name))

        self.assertEqual((progress.stage, progress.iteration), ("waiting", 0))


if __name__ == "__main__":
    unittest.main()
