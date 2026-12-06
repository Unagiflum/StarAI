"""The opponent pool and the training schedule (spec D7, D8)."""

import json
import os
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np

import src.const as const
from src.training import torch_backend
from src.training.baseline import arena
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER
from src.training.model_registry import TrainingModelRepository
from src.training.ppo import league, rollout
from src.training.ppo.rollout import BASELINE, Evaluation
from src.training.ppo.schedule import (
    DEFAULT_TURN_ITERATIONS,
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
        # 8 of 248 fights were 30 s quiet: the P90 is the rest's 1 s.
        self.assertAlmostEqual(summary["pace_p90"], 1.0)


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


class ExploiterWorkers(FakeWorkers):
    """Evaluations where the pilot deals 0.5 and the baseline 0.1."""

    def map(self, function, jobs, chunksize=1):
        jobs = list(jobs)
        self.jobs.extend(jobs)
        return [
            Evaluation(job.match.opponent, job.match.seed, "", dealt=0.5 if job.pilot_path else 0.1,
                       taken=0.0, frames=60, longest_gap=0)
            for job in jobs
        ]


class TrainerTestCase(unittest.TestCase):
    """A repository and opponent pool in a temporary folder."""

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


@unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
class TrainerLeagueTests(TrainerTestCase):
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
            training.end_turn(workers)
            flew_kept.append(any(job.opponent.pilot_path == str(kept) for job in workers.jobs))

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

        yehat = self.pool.add("Yehat", random_pilot(width=8), kind=league.MAIN, iteration=12)
        # A turn's end below its 30 stops it there, unfinished.
        exploiter.state["iteration"] = 20
        exploiter.run(ExploiterWorkers(), target_iterations=20)
        self.assertEqual(exploiter.iteration, 20)
        self.assertFalse(exploiter.done())
        self.assertIsNone(self.pool.newest("Yehat", league.EXPLOITER))
        exploiter.state["iteration"] = trainer.EXPLOITER_ITERATIONS
        workers = ExploiterWorkers()
        exploiter.run(workers)

        self.assertTrue(exploiter.done())
        self.assertEqual(self.pool.newest("Yehat", league.EXPLOITER).iteration, trainer.EXPLOITER_ITERATIONS)
        self.assertFalse(exploiter.state_path.exists())
        # The main pilot's slot is untouched.
        self.assertEqual(read_progress("Yehat", self.repository.user_dir).iteration, main.iteration)
        # Its check flew it and the baseline in the same fights against the
        # pilots it hunted, and was kept.
        checked = [job for job in workers.jobs if job.opponent.pilot_path is not None]
        self.assertEqual(len(checked), 2 * 2 * len(league.PANEL_SEEDS) * 4)
        self.assertEqual({job.opponent.pilot_path for job in checked},
                         {str(vux.path(self.pool)), str(yehat.path(self.pool))})
        checks = json.loads((self.pool.ship_directory("Yehat") / trainer.EXPLOITER_CHECKS_FILE).read_text())
        self.assertEqual(len(checks), 1)
        self.assertEqual(set(checks[0]["targets"]), {"Yehat", "Vux"})
        self.assertAlmostEqual(checks[0]["exploiter"], 0.5)
        self.assertAlmostEqual(checks[0]["baseline"], 0.1)
        self.assertAlmostEqual(checks[0]["net_difference"], 0.4)
        self.assertIn("found an edge", trainer._exploiter_check_line("Yehat", checks[0]))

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


def check(iteration, nets, seeds=(1000, 1001)):
    """A check's result as ``PilotChecks.evaluate_pilot`` gives it."""

    return {"iteration": iteration, "seeds": list(seeds), "nets": list(nets), "baseline_nets": [0.0] * len(nets),
            "net_difference": float(np.mean(nets)), "net_half_width": 0.1}


@unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
class PlayablePilotTests(TrainerTestCase):
    """The slot holds the best checked pilot, not the newest (2026-12-05)."""

    def played(self):
        from src.training.model_loader import load_inference_model
        from src.training.pilot_network import PilotWeights

        loaded = load_inference_model(self.repository.slot_for("Yehat", 1), device_choice="cpu")
        return PilotWeights.from_network(loaded.model)

    def test_the_slot_keeps_the_best_checked_pilot(self):
        training = self.trained(iteration=0)
        copy, worse, better = (random_pilot(width=16, seed=seed) for seed in (1, 2, 3))

        self.assertTrue(training.consider_playable(check(0, [0.2, 0.4]), copy))
        self.assertFalse(training.consider_playable(check(10, [0.3, 0.1]), worse))
        newest = random_pilot(width=16, seed=4)
        training._save(newest, note="test")

        np.testing.assert_array_equal(self.played().layers[0][0], copy.layers[0][0])
        metadata = self.repository.slot_for("Yehat", 1).metadata
        self.assertEqual(metadata["training"]["playable"]["iteration"], 0)
        self.assertIn("flies the copy", metadata["training"]["note"])

        # As good on the same fights is enough: the newer one plays.
        self.assertTrue(training.consider_playable(check(20, [0.3, 0.3]), better))
        training._save(newest, note="test")
        np.testing.assert_array_equal(self.played().layers[0][0], better.layers[0][0])
        # The schedule still reads the training's own progress.
        self.assertEqual(read_progress("Yehat", self.repository.user_dir).iteration, training.iteration)

    def test_a_check_keeps_each_fight_but_the_slot_metadata_does_not(self):
        training = self.trained(iteration=9)
        training.state["champion"] = None
        workers = FakeWorkers(net=0.25)

        training.iterate(workers)

        latest = training.state["evaluations"][-1]
        self.assertEqual(len(latest["nets"]), len(latest["baseline_nets"]))
        self.assertGreater(len(latest["nets"]), 0)
        metadata = self.repository.slot_for("Yehat", 1).metadata
        self.assertNotIn("nets", metadata["training"]["latest_evaluation"])
        # Training state from before pilots were chosen had no playable
        # pilot: the copy was checked too, and the newest, as good, plays.
        copies = [job for job in workers.jobs if isinstance(job, rollout.EvaluationJob)
                  and job.pilot_path and job.pilot_path.endswith("copy.npz")]
        self.assertEqual(len(copies), len(latest["nets"]))
        self.assertEqual(training.state["champion"]["iteration"], 10)

    def test_any_pilot_the_game_flies_can_be_checked_and_final_tests_are_counted(self):
        from src.training.ppo import trainer

        # Installed by hand: no training state, which training would refuse.
        trainer.install_pilot("Yehat", random_pilot(width=16), 1, repository=self.repository)
        lines = []

        result = trainer.check_slot("Yehat", 1, FakeWorkers(), repository=self.repository, final=True,
                                    log=lines.append)
        self.assertEqual(result["seeds"], list(trainer.FINAL_SEEDS))
        self.assertEqual(len(trainer.final_tests(self.repository)), 1)
        self.assertFalse(any("final seeds" in line for line in lines))

        trainer.check_slot("Yehat", 1, FakeWorkers(), repository=self.repository, final=True, log=lines.append)
        self.assertTrue(any("met the final seeds 1 time(s) before" in line for line in lines))
        self.assertEqual(len(trainer.final_tests(self.repository)), 2)
        # An ordinary check isn't counted.
        trainer.check_slot("Yehat", 1, FakeWorkers(), repository=self.repository, log=lines.append)
        self.assertEqual(len(trainer.final_tests(self.repository)), 2)
        with self.assertRaises(trainer.SlotInUseError):
            trainer.check_slot("Vux", 1, FakeWorkers(), repository=self.repository)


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


class ScheduleTests(unittest.TestCase):
    def test_ships_take_turns_and_skip_finished_ones(self):
        schedule = Schedule(ships=("Yehat", "Vux", "Spathi"), exploiters=False, target_iterations=50)
        iterations = {"Yehat": 0, "Vux": 50, "Spathi": 0}
        order = []
        for _ in range(5):
            ship, schedule = schedule.next_ship(iterations)
            iterations[ship] = schedule.turn_end(iterations[ship])
            order.append(ship)

        self.assertEqual(order, ["Yehat", "Spathi", "Yehat", "Spathi", "Yehat"])
        self.assertEqual(schedule.rounds, 2)
        self.assertEqual(Schedule(ships=("Yehat",)).next_ship({"Yehat": 200})[0], None)

    def test_a_ship_behind_the_others_trains_until_it_is_level(self):
        # Turns used to be minutes, so a slow ship fell behind (2026-12-05).
        schedule = Schedule(ships=("Yehat", "KzerZa", "Spathi"), exploiters=False, next_index=0)
        iterations = {"Yehat": 15, "KzerZa": 5, "Spathi": 12}
        order = []
        for _ in range(5):
            ship, schedule = schedule.next_ship(iterations)
            iterations[ship] = schedule.turn_end(iterations[ship])
            order.append(ship)

        self.assertEqual(order, ["KzerZa", "KzerZa", "Spathi", "Yehat", "KzerZa"])
        self.assertEqual(iterations, {"Yehat": 20, "KzerZa": 30, "Spathi": 20})

    def test_a_turn_trains_to_the_next_multiple_of_its_iterations(self):
        schedule = Schedule(turn_iterations=10, target_iterations=45)

        self.assertEqual(schedule.turn_end(0), 10)
        self.assertEqual(schedule.turn_end(10), 20)
        # A turn cut short by a pause finishes where it would have.
        self.assertEqual(schedule.turn_end(17), 20)
        self.assertEqual(schedule.turn_end(40), 45)
        # An exploiter's turn stops at its own end.
        self.assertEqual(schedule.turn_end(25, 30), 30)

    def test_an_exploiter_turn_is_due_after_every_few_ship_turns(self):
        from src.training.ppo.schedule import EXPLOITER_EVERY_TURNS

        def turns(schedule, count):
            for _ in range(count):
                _ship, schedule = schedule.next_ship({})
            return schedule

        schedule = Schedule(ships=("Yehat", "Vux"))
        self.assertIsNone(schedule.next_exploiter_ship()[0])
        schedule = turns(schedule, EXPLOITER_EVERY_TURNS - 1)
        self.assertIsNone(schedule.next_exploiter_ship()[0])
        schedule = turns(schedule, 1)

        self.assertEqual(schedule.next_exploiter_ship()[0], "Yehat")
        # Unfinished, it waits for the next exploiter turn; finished, the
        # next ship's exploiter comes next.
        paused = schedule.exploiter_paused()
        self.assertIsNone(paused.next_exploiter_ship()[0])
        self.assertEqual(turns(paused, EXPLOITER_EVERY_TURNS).next_exploiter_ship()[0], "Yehat")
        finished = schedule.exploiter_finished()
        self.assertIsNone(turns(finished, EXPLOITER_EVERY_TURNS - 1).next_exploiter_ship()[0])
        self.assertEqual(turns(finished, EXPLOITER_EVERY_TURNS).next_exploiter_ship()[0], "Vux")
        self.assertIsNone(
            turns(Schedule(ships=("Yehat",), exploiters=False), 10).next_exploiter_ship()[0]
        )

    def test_exploiter_turns_wait_until_every_ship_has_a_pilot(self):
        from src.training.ppo.schedule import EXPLOITER_EVERY_TURNS

        schedule = Schedule(ships=("Yehat", "Vux"))
        for _ in range(3 * EXPLOITER_EVERY_TURNS):
            _ship, schedule = schedule.next_ship({}, exploiters_ready=False)
        # Turns before then don't count.
        self.assertEqual(schedule.turns_since_exploiter, 0)
        self.assertFalse(schedule.exploiter_due)
        # One already due waits too.
        due = replace(schedule, exploiter_due=True)
        self.assertIsNone(due.next_exploiter_ship(ready=False)[0])
        self.assertEqual(due.next_exploiter_ship(ready=True)[0], "Yehat")
        for _ in range(EXPLOITER_EVERY_TURNS):
            _ship, schedule = schedule.next_ship({}, exploiters_ready=True)
        self.assertEqual(schedule.next_exploiter_ship(ready=True)[0], "Yehat")

    def test_exploiters_wait_for_main_pilots_that_have_trained_a_while(self):
        from src.training.ppo.schedule import EXPLOITERS_FROM_ITERATION, exploiters_ready

        schedule = Schedule(ships=("Yehat", "Vux"))
        enough = {"Yehat": EXPLOITERS_FROM_ITERATION, "Vux": EXPLOITERS_FROM_ITERATION}
        self.assertTrue(exploiters_ready(schedule, enough, lambda ship: True))
        self.assertFalse(exploiters_ready(schedule, {**enough, "Vux": EXPLOITERS_FROM_ITERATION - 1}, lambda ship: True))
        self.assertFalse(exploiters_ready(schedule, enough, lambda ship: ship != "Vux"))
        # A target below the threshold is enough.
        low = Schedule(ships=("Yehat",), target_iterations=10)
        self.assertTrue(exploiters_ready(low, {"Yehat": 10}, lambda ship: True))

    def test_changing_the_ships_keeps_the_next_ship_in_turn(self):
        schedule = Schedule(ships=("Yehat", "Vux", "Spathi"), next_index=1)

        changed = schedule.with_ships(["Spathi", "Vux", "Nowhere"])

        self.assertEqual(changed.ships, ("Spathi", "Vux"))
        self.assertEqual(changed.ships[changed.next_index], "Vux")

    def test_saving_the_same_ships_keeps_the_exploiter_rotation(self):
        # The screen saves the schedule at every start: a pause used to send
        # the rotation back to the first ship (2026-12-05).
        ships = ("Androsynth", "Arilou", "Chenjesu", "Chmmr")
        schedule = Schedule(ships=ships, next_exploiter=2)

        kept = schedule.with_ships(ships)
        self.assertEqual(kept.next_exploiter, 2)
        self.assertEqual(replace(kept, exploiter_due=True).next_exploiter_ship()[0], "Chenjesu")
        # Reordered, it is still Chenjesu's turn.
        reordered = schedule.with_ships(("Chmmr", "Chenjesu", "Arilou", "Androsynth"))
        self.assertEqual(replace(reordered, exploiter_due=True).next_exploiter_ship()[0], "Chenjesu")
        # Without Chenjesu, the next ship after it in the rotation.
        dropped = schedule.with_ships(("Androsynth", "Arilou", "Chmmr"))
        self.assertEqual(replace(dropped, exploiter_due=True).next_exploiter_ship()[0], "Chmmr")

    def test_the_schedule_survives_saving_and_bad_files(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "pilot_training.json"
        schedule = Schedule(
            ships=("Yehat", "Vux"), turn_iterations=5, next_index=1, rounds=3, exploiter_due=True,
            turns_since_exploiter=2,
        )

        save_schedule(schedule, path)
        self.assertEqual(load_schedule(path), schedule)

        path.write_text('{"ships": ["Yehat", 7], "turn_iterations": 9999, "next_index": "x"}', encoding="utf-8")
        loaded = load_schedule(path)
        self.assertEqual(loaded.ships, ("Yehat",))
        self.assertEqual(loaded.turn_iterations, 50)
        self.assertEqual(loaded.next_index, 0)
        # A schedule saved when turns were minutes gets the default turn.
        path.write_text('{"ships": ["Yehat"], "turn_minutes": 5.0}', encoding="utf-8")
        self.assertEqual(load_schedule(path).turn_iterations, DEFAULT_TURN_ITERATIONS)
        path.write_text("not json", encoding="utf-8")
        self.assertEqual(load_schedule(path), Schedule())

    def test_a_ship_without_a_pilot_is_waiting(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)

        progress = read_progress("Yehat", Path(directory.name))

        self.assertEqual((progress.stage, progress.iteration), ("waiting", 0))


if __name__ == "__main__":
    unittest.main()
