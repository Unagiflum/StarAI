"""Small source-only checks for the PPO benchmark. Never launch a panel here."""

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.training import contracts, pilot_network, torch_backend
from src.training.baseline import arena
from src.training.ppo import league, rollout
from work.ppo import performance_combat as combat
from work.ppo import performance_inputs as inputs
from work.ppo import performance_integration as integration
from work.ppo import performance_learning as learning
from work.ppo import performance_original as original
from work.ppo import performance_package as package
from work.ppo import performance_records as records
from work.ppo import performance_replay as replay
from work.ppo import performance_verify as verify
from work.ppo import probe_environment, training_performance as runner


class PerformanceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_release_inventory_requires_exact_names_and_bytes_without_extracting(self):
        folder = self.root / "StarAI"
        folder.mkdir()
        (folder / "file").write_bytes(b"payload")
        with patch.object(package.zipfile, "ZipFile") as reader:
            bundle = reader.return_value.__enter__.return_value
            item = package.zipfile.ZipInfo("StarAI/file")
            item.file_size = 7
            bundle.infolist.return_value = [package.zipfile.ZipInfo("StarAI/"), item]
            names = [entry.filename for entry in bundle.infolist()]
            bundle.namelist.return_value = names
            bundle.open.return_value = io.BytesIO(b"payload")
            self.assertEqual(package.check_zip(folder, self.root / "fake.zip"), (1, 7))
            bundle.open.return_value = io.BytesIO(b"changed")
            with self.assertRaisesRegex(ValueError, "content differs"):
                package.check_zip(folder, self.root / "fake.zip")
            for invalid in (names[:-1], names + names[1:], [names[0], "../file"]):
                bundle.namelist.return_value = invalid
                with self.assertRaisesRegex(ValueError, "ZIP entries"):
                    package.check_zip(folder, self.root / "fake.zip")
            bundle.extractall.assert_not_called()

    @unittest.skipIf(torch_backend.get_torch() is None, "PyTorch unavailable")
    def test_pilot_inventory_checks_the_selected_files_without_a_source_stamp(self):
        from src.training.release_pilots import release_pilots
        from test_release_pilots import write_pilot

        user = self.root / "user"
        user.mkdir()
        weights, _ = write_pilot(user, "Yehat")
        release = self.root / "_internal" / "pilots" / "release"
        release_pilots(user, release)
        exe = self.root / "fixture.exe"
        self.assertEqual(package.pilots(exe)["pilots"], 1)
        (release / weights.name).write_bytes(b"wrong file")
        with self.assertRaisesRegex(ValueError, "Invalid Default pilot for Yehat"):
            package.pilots(exe)

    def test_release_module_check_rejects_missing_imports_and_private_code(self):
        plain = {"pygame": None}
        ai = dict.fromkeys(("torch", "numpy", "src.training.ppo.trainer", "src.training.ppo.service"))
        package.check_modules(self.root, plain, "plain")
        for device in ("cpu", "cuda"):
            package.check_modules(self.root, ai, device)
            for missing in ai:
                with self.assertRaisesRegex(ValueError, "Missing AI import"):
                    package.check_modules(self.root, {k: None for k in ai if k != missing}, device)
        for name in ("numpy", "torch.nn", "work.ppo", "Cython", "numba"):
            with self.assertRaises(ValueError):
                package.check_modules(self.root, {**plain, name: None}, "plain")
        (self.root / "src").mkdir()
        (self.root / "src/toroidal.pyd").touch()
        with self.assertRaisesRegex(ValueError, "Private experiment"):
            package.check_modules(self.root, ai, "cpu")

    def test_combat_matrix_covers_each_hull_on_each_side_at_all_five_rates(self):
        pairs = combat.pairings(inputs.CATALOG)
        self.assertEqual(combat.RATES, (24, 48, 72, 96, 120))
        self.assertEqual(len(pairs), 25)
        self.assertEqual(combat.LIMIT, 120)
        for side in (0, 1):
            self.assertCountEqual((pair[side] for pair in pairs), inputs.CATALOG)
        self.assertTrue(all(a != b for a, b, _ in pairs))

    def test_integration_signature_checks_order_and_work_separately_from_time(self):
        plan = dict.fromkeys(("packages", "python", "abi", "device", "settings", "workers", "backend",
                              "precision", "hardware", "torch_threads", "workload", "pilots", "jobs"))
        plan.update(panel="mixed", ships=["Orz", "Yehat"])
        rows = [dict(ship=ship, frames=1200, samples=1170, digest=ship, seconds=2) for ship in plan["ships"]]
        expected = integration.result(plan, rows, True)
        self.assertEqual(expected["seconds"]["total"], 4)
        with self.assertRaisesRegex(RuntimeError, "reordered"):
            integration.result(plan, rows[::-1], True)
        rows[0]["seconds"] = 10
        self.assertEqual(integration.result(plan, rows, False)["signature"], expected["signature"])
        rows[0]["samples"] -= 1
        self.assertNotEqual(integration.result(plan, rows, False)["signature"], expected["signature"])
        plan.update(panel="learn", runtime="cpu", exploiter="other")
        rows = [dict(phase="main", seconds=dict(iterate=20, dispatch=15), digest="trained"),
                dict(phase="uncached", digest="game-a", batches=[dict(digest="base"), dict(digest="pilot")]),
                dict(phase="cached", digest="game-a", batches=[dict(digest="pilot")]),
                dict(phase="exploiter", digest="other")]
        expected = integration.result(plan, rows, True)
        self.assertEqual(integration.result(plan, rows[:1], False)["signature"], expected["signature"])
        for check in rows[1:3]:
            check["digest"] = "game-b"
        self.assertEqual(integration.result(plan, rows, True), expected)
        rows[1]["batches"][0]["digest"] = "different"
        self.assertNotEqual(integration.result(plan, rows, True)["side"], expected["side"])

    def test_learner_hashes_distinguish_optimizer_values_shapes_and_types(self):
        state = {name: {} for name in ("teacher", "critic", "policy", "policy_optimizer", "critic_optimizer")}
        values = np.array([1, 2], np.float32)
        state["critic_optimizer"] = {0: {"moment": values}}
        expected = learning.learner_hashes(state)
        self.assertEqual(learning.learner_hashes(deepcopy(state)), expected)
        for changed in (values[::-1], values[None], values.astype(np.float64)):
            state["critic_optimizer"][0]["moment"] = changed
            actual = learning.learner_hashes(state)
            self.assertEqual([k for k in actual if actual[k] != expected[k]], ["critic_optimizer"])

    def test_learner_replay_checks_the_dropped_update_before_accepting_a_retry(self):
        ready = dict(champion="copy")
        policy = dict(state=dict(champion="iteration", policy="new"), jobs=[dict(kind="rollout"), dict(kind="check")])
        continuous = dict(ready=ready, policy=policy)
        pause = dict(ready=ready, dropped=dict(state=dict(champion="copy", policy="new"), jobs=policy["jobs"][:1]))
        self.assertEqual(learning.verify_results(self.root, continuous, pause, continuous),
                         inputs.identity(continuous))
        pause["dropped"]["state"]["policy"] = "changed"
        with self.assertRaisesRegex(RuntimeError, "dropped differs at state.policy"):
            learning.verify_results(self.root, continuous, pause, continuous)
        self.assertEqual(json.loads((self.root / "mismatch.json").read_text())["step"], "dropped")

    def test_learner_overhead_resamples_whole_pairs(self):
        result = learning.paired_times([(1, 2), (10, 20), (3, 6)])
        self.assertEqual(result["median"], 2)
        self.assertEqual(result["interval"], [2, 2])

    def test_private_environment_even_on_error(self):
        before = os.environ.copy()
        previous = tempfile.tempdir

        def fail(run, args, *, configure=None):
            self.assertIsNone(configure)
            self.assertEqual(args.backend, "python")
            self.assertEqual(run, self.root / "private")
            self.assertEqual(Path(os.environ["STARAI_DATA_DIR"]), run / "data")
            self.assertEqual(Path(tempfile.gettempdir()), run)
            for name in ("SDL_VIDEODRIVER", "SDL_AUDIODRIVER"):
                self.assertEqual(os.environ[name], "dummy")
            raise RuntimeError("interrupted")

        with (
            patch.object(probe_environment, "OUTPUT", self.root),
            patch.object(runner, "benchmark", fail),
            patch.object(sys, "argv", ["runner", "--panel", "quick", "--run-id", "private"]),
        ):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                runner.main()
            with self.assertRaises(FileExistsError):
                runner.main()
        self.assertEqual(os.environ.copy(), before)
        self.assertEqual(tempfile.tempdir, previous)
        with self.assertRaises(ValueError):
            runner.environment(self.root / ".." / "escape")

    def test_pilots_are_distinct_repeatable_and_nonconstant(self):
        pilot = inputs.fixture_pilot("Orz")
        self.assertEqual(pilot.architecture(), pilot_network.pilot_architecture_metadata())
        self.assertEqual(pilot.matchup_key("Orz"), inputs.fixture_pilot("Orz").matchup_key("Orz"))
        self.assertFalse(np.array_equal(pilot.mean, inputs.fixture_pilot("Yehat").mean))
        self.assertTrue(np.all(np.isfinite(pilot.scale) & (pilot.scale > 0)))
        values = np.random.default_rng(123).normal(size=(16, contracts.OBSERVATION_INPUT_SIZE))
        logits = pilot.logits(values)
        self.assertEqual(logits.dtype, np.float32)
        self.assertGreater(len(set(logits.argmax(axis=1))), 1)

    def test_parent_prepares_shared_worker_directory_before_spawning(self):
        from src.training.ppo import trainer

        root = self.root / "fresh" / "workers"
        original = arena._worker_init
        expected = nullcontext()

        def open_pool(count):
            self.assertEqual(count, 4)
            self.assertEqual(list(root.iterdir()), [])
            self.assertEqual(arena._worker_init.args[0], root)
            return expected

        with patch.object(trainer, "open_pool", open_pool):
            with runner.workers_for(root, 4) as pool:
                self.assertIs(pool, expected)
            with self.assertRaisesRegex(ValueError, "private"):
                with runner.workers_for(root / ".." / "escape", 4):
                    self.fail("unexpected pool")
        self.assertIs(arena._worker_init, original)

    @unittest.skipUnless(torch_backend.TORCH_AVAILABLE, "ShipTraining needs Torch")
    def test_frozen_panels_replay_in_production_order_and_reject_changes(self):
        # Small arrays keep this a sampler test. ShipTraining must see only private paths.
        self.enterContext(patch.object(pilot_network, "PILOT_HIDDEN_WIDTH", 4))
        self.enterContext(patch.object(tempfile, "tempdir", str(self.root)))
        first, second, third = [self.root / name for name in ("first", "second", "third")]
        for run in (first, second, third):
            run.mkdir()
        fixtures, original, _ = inputs.prepare(first, None)
        _, replay, _ = inputs.prepare(second, fixtures)
        self.assertEqual(original, replay)
        self.assertEqual(len(set(p["arrays"] for p in original["pilots"].values())), 25)
        for name, panel in replay["panels"].items():
            jobs = inputs.replay_jobs(second / "pilots", panel)
            quick = name == "quick"
            opponents = inputs.QUICK_OPPONENTS if quick else contracts.SHIP_TYPE_CATALOG_ORDER
            seeds = [131700] if quick else [131700, 131701, 131702]
            expected = arena.build_matches(inputs.PANELS[name], opponents, seeds)
            self.assertEqual([job.match for job in jobs], expected)
            self.assertEqual(len(jobs), {"quick": 32, "mixed": 900, "empty": 300}[name])
            self.assertEqual(len(panel["pool"]), 0 if name == "empty" else 25)
            for job, row in zip(jobs, panel["rows"], strict=True):
                self.assertEqual(job.frames, 240 if quick else 1200)
                self.assertTrue(Path(job.pilot_path).is_relative_to(second))
                self.assertEqual(job.opponent.original, row["controller"] == "original")
                self.assertEqual(bool(job.opponent.pilot_path), row["controller"] == "neural")
                delayed = rollout.with_training_delays(job.match)
                self.assertEqual(row["delays"], [delayed.ship_perception_delay, delayed.opponent_perception_delay])
                if job.opponent.pilot_path:
                    self.assertTrue(Path(job.opponent.pilot_path).is_relative_to(second))
            kinds = [r["controller"] for r in panel["rows"]]
            if quick:
                self.assertEqual(kinds, (["coded", "original", "neural"] * 11)[:32])
            else:
                self.assertEqual(set(kinds), {"coded", "original"} if name == "empty"
                                 else {"coded", "original", "neural"})
        held = integration.held_out(self.root, fixtures)
        alternate = integration.read(held / "inputs.json")
        self.assertEqual(alternate["pilots"], original["pilots"])
        self.assertEqual(inputs.SEED_BASE, 131700)
        self.assertEqual({r["seed"] for r in alternate["panels"]["mixed"]["rows"]}, {141700, 141701, 141702})
        index = fixtures / "inputs.json"
        replay["panels"]["mixed"]["rows"].reverse()
        index.write_text(json.dumps(replay), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "frozen inputs"):
            inputs.prepare(third, fixtures)
        index.write_text(json.dumps(original), encoding="utf-8")
        inputs.fixture_pilot("Orz").save(fixtures / "Yehat.npz")
        fourth = self.root / "fourth"
        fourth.mkdir()
        with self.assertRaisesRegex(ValueError, "frozen inputs"):
            inputs.prepare(fourth, fixtures)

    def test_results_must_arrive_in_input_order(self):
        class ReversedPool:
            def fly(self, function, jobs, should_abort):
                return [(index, None, {}) for index, _ in reversed(list(jobs))]

        with self.assertRaisesRegex(RuntimeError, "job order"):
            runner.measure(ReversedPool(), [None, None], [{}, {}])

    def test_extended_panels_keep_global_order_when_filtered(self):
        quick = {"rows": [{"ship": ship} for ship in inputs.SHIPS["quick"]], "frames": 240}
        frozen = {"panels": {"quick": quick, "mixed": {"pool": ["fixture"]}}}
        before = inputs.identity(frozen)
        long = inputs.panel_for(frozen, "long", inputs.SHIPS["long"])
        self.assertEqual(long, {**quick, "frames": 4800})
        panel = inputs.panel_for(frozen, "coverage", inputs.CATALOG)
        self.assertEqual(inputs.identity(frozen), before)
        self.assertEqual(panel["frames"], 1200)
        rows = panel["rows"]
        self.assertEqual(len(rows), 675)
        self.assertEqual({r["seed"] for r in rows}, {112345})
        coded = [r for r in rows if r["controller"] == "coded"]
        self.assertEqual([(r["ship"], r["opponent"]) for r in coded],
                         [(s, o) for s in inputs.CATALOG for o in inputs.CATALOG])
        self.assertEqual([tuple(r["cell"]) for r in coded], [arena.CELLS[i % 4] for i in range(625)])
        for controller in ("original", "neural"):
            subset = [r for r in rows if r["controller"] == controller]
            for field in ("ship", "opponent"):
                self.assertCountEqual([r[field] for r in subset], inputs.CATALOG)
        one = inputs.panel_for(frozen, "coverage", ["Orz"])
        self.assertEqual(one["rows"], [r for r in rows if r["ship"] == "Orz"])

    def test_digest_covers_samples_and_rejects_invalid_shapes(self):
        job = rollout.RolloutJob(arena.ArenaMatch("Orz", "Orz", 131700), "private")
        fight = rollout.Fight(
            observations=np.zeros((2, contracts.OBSERVATION_INPUT_SIZE), np.float16),
            actions=np.array([2, 1], np.int64), rewards=np.zeros(2, np.float32),
            ends=np.array([0, 1], np.float32),
        )
        before = records.fight_record(job, fight)
        self.assertEqual(before["samples"], 2)
        self.assertNotEqual(before, records.fight_record(job, replace(fight, actions=fight.actions[::-1])))
        self.assertNotEqual(before, records.fight_record(job, replace(fight, quiet_cost=0.125)))
        taken = replace(fight, taken=np.zeros(2, np.float32))
        self.assertNotEqual(before, records.fight_record(replace(job, record_taken=True), taken))
        bootstrap = replace(fight, ends=np.zeros(2, np.float32), final_observation=fight.observations[0])
        altered = replace(bootstrap, final_observation=bootstrap.final_observation + 1)
        self.assertNotEqual(records.fight_record(job, bootstrap), records.fight_record(job, altered))
        original = records.copy_record(fight.observations, fight.actions)
        self.assertNotEqual(original, records.copy_record(fight.observations, fight.actions[::-1]))
        self.assertEqual(original, records.copy_record(np.asfortranarray(fight.observations), fight.actions))
        for bad in (replace(fight, observations=fight.observations[:, :-1]),
                    replace(fight, rewards=fight.rewards.astype(np.float64)),
                    replace(fight, ends=np.zeros(2, np.float32))):
            with self.assertRaises(ValueError):
                records.fight_record(job, bad)

    def test_job_signatures_follow_content_and_draws_across_private_directories(self):
        job = rollout.RolloutJob(arena.ArenaMatch("Yehat", "Orz", 131700), "a/Yehat.npz",
                                 rollout.Opponent("a/Orz.npz"))
        manifest = dict(pilots={"Yehat": {"arrays": "mine"}, "Orz": {"arrays": "theirs"}},
                        jobs={"rows": [dict(opponent_id="original draw")]})

        def signature(job):
            return inputs.identity(verify.Case("fight", 0, job).inputs(manifest))

        expected = signature(job)
        relocated = replace(job, pilot_path="b/Yehat.npz", opponent=rollout.Opponent("b/Orz.npz"))
        self.assertEqual(signature(relocated), expected)
        self.assertNotEqual(signature(replace(job, record_taken=True)), expected)
        self.assertNotEqual(signature(replace(job, match=replace(job.match, seed=1))), expected)
        manifest["pilots"]["Orz"]["arrays"] = "changed"
        self.assertNotEqual(signature(job), expected)
        manifest["pilots"]["Orz"]["arrays"] = "theirs"
        manifest["jobs"]["rows"][0]["opponent_id"] = "different draw"
        self.assertNotEqual(signature(job), expected)

    def test_deployment_digest_covers_every_returned_field(self):
        match = arena.ArenaMatch("Yehat", "Earthling", 131700)
        case = verify.Case("deployment", 0, rollout.EvaluationJob(match, "Yehat.npz"))
        row = rollout.Evaluation("Earthling", match.seed, "SS", 1., 0., 5, 0)
        with patch.object(rollout, "evaluate", side_effect=[row, replace(row, pressure_frames=1)]):
            first, _ = verify.fly(case)
            second, _ = verify.fly(case)
        self.assertNotEqual(first["digest"], second["digest"])
        delta = replay.first_difference([first], [second])
        self.assertEqual(delta["field"], "deployment.pressure_frames")

    def test_reverse_dispatch_restores_order_before_score_smoothing(self):
        pool = Mock()
        pool.fly.return_value = [dict(index=i, net_harm=float(i)) for i in (1, 0)]
        tasks = [(i, None, "input", self.root / f"{i}.json", "manifest") for i in (1, 0)]
        results, reused = verify.dispatch(pool, tasks, None)
        self.assertEqual(reused, 0)
        self.assertEqual([row["index"] for row in results], [0, 1])
        rows = [dict(ship="Yehat", opponent_id="bot")] * 2
        table = verify.ordered_scores(rows, results)
        self.assertEqual(table["Yehat"]["bot"], league.SCORE_SMOOTHING)
        self.assertEqual(results[0]["score"], ["bot", 0.0])
        pool.fly.return_value.reverse()
        with self.assertRaisesRegex(RuntimeError, "job order"):
            verify.dispatch(pool, tasks, None)

    def test_resume_rejects_different_manifest_and_corrupt_records(self):
        manifest = dict(command=["python"], selection_seconds=1, jobs={"seed": 7}, workers=4)
        key = verify.manifest_key(manifest)
        self.assertEqual(key, verify.manifest_key(dict(manifest, selection_seconds=2)))
        for change in (dict(jobs={"seed": 8}), dict(workers=1), dict(source={"hash": "other"})):
            self.assertNotEqual(key, verify.manifest_key({**manifest, **change}))
        saved = self.root / "0.json"
        task = (0, None, "signature", self.root / "new" / saved.name, key)
        task[3].parent.mkdir()
        row = dict(index=0, case="signature", digest="original")
        checksum = inputs.identity([key, row])
        runner.write_json(saved, dict(record=row, sha256=checksum))
        pool = Mock()
        pool.fly.return_value = []
        self.assertEqual(verify.dispatch(pool, [task], self.root), ([row], 1))
        runner.write_json(saved, dict(record=dict(row, digest="edited"), sha256=checksum))
        with self.assertRaisesRegex(ValueError, "record for job 0"):
            verify.dispatch(pool, [task], self.root)

    def test_object_references_are_per_occurrence_including_ledger_metadata(self):
        from src.training.event_ledger import TrainingBattleEvent
        refs = replay.Occurrences()
        a, b = SimpleNamespace(name="same"), SimpleNamespace(name="same")
        self.assertEqual([refs.ref(obj)[0] for obj in (a, b, a)], [0, 1, 0])
        event = TrainingBattleEvent(5, "release", actor=b, metadata={"affected_objects": (a, b)})
        row = refs.event(event)
        self.assertEqual(row["metadata"]["affected_objects"], [refs.ref(a), row["actor"]])
        self.assertNotIn(str(id(a)), json.dumps(row))

    def test_marker_comparison_preserves_real_objects_and_the_default_trace(self):
        from src.Objects.object import ThrustMarker

        job = rollout.RolloutJob(arena.ArenaMatch("Yehat", "Orz", 131700), "pilot", rollout.ORIGINAL, frames=3)
        step = rollout.RecordingPilot.on_step

        def with_marker(pilot, sim):
            if sim.frame_id == 0:
                sim.set_visual_effects_enabled(False)
                if inject:
                    sim.world.add(ThrustMarker(5, 6))
            step(pilot, sim)

        counts = []
        with (patch.object(rollout, "load_pilot", return_value=inputs.fixture_pilot("Yehat")),
              patch.object(rollout.RecordingPilot, "on_step", with_marker)):
            inject = False
            with replay.trace_frames() as clean:
                rollout.rollout(job)
            inject = True
            with replay.trace_frames() as full:
                rollout.rollout(job)
            with replay.trace_frames(marker_counts=counts) as gameplay:
                rollout.rollout(job)
        self.assertEqual(counts, [1] * 4)
        self.assertEqual(full[0]["state"][-1]["ref"][1], "ThrustMarker")
        self.assertIsNone(replay.first_difference([dict(trace=clean)], [dict(trace=gameplay)]))

    def test_original_replay_checks_side_memory_and_rng_across_resets(self):
        from src.training.original import OriginalController

        pilot = OriginalController.for_player("Pkunk", 51, 2)
        sim, _ = arena.new_arena_battle(arena.ArenaMatch("Yehat", "Pkunk", 51))
        sim.player2.current_energy = 1
        sim.player2.action2_timer = 10
        values = pilot.observe(sim.player2, sim.player1, frame_id=0, game_objects=sim.world)
        events = []
        for observation in (values, None, values):
            action = pilot.reset() if observation is None else pilot.decide(observation)
            events.append((observation, original.decision_state(pilot, action)))
        self.assertEqual(events[0][1][1], events[1][1][1])
        self.assertNotEqual(events[0][1][1], events[2][1][1])
        original.replay("Pkunk", 51, events)
        for field in (0, 1, 2):
            state = list(events[-1][1])
            state[field] = "changed"
            with self.assertRaisesRegex(RuntimeError, "event 2"):
                original.replay("Pkunk", 51, [*events[:2], (values, tuple(state))])

    def test_all_verification_pools_receive_the_selected_imports(self):
        config = object()
        with patch.object(verify, "workers_for", return_value=nullcontext()) as opened:
            arms = list(verify.passes(self.root, SimpleNamespace(workers=4, repeats=1), configure=config))
        self.assertEqual([label for label, *_ in arms], ["1-fresh", "1-warm", "1-reverse", "1-hash", "1-serial"])
        self.assertEqual([call.kwargs["configure"] for call in opened.call_args_list], [config] * 3)

    def test_first_difference_and_saved_replay_for_value_order_and_extra_draw(self):
        # Three real decision ticks only, without a pool, checkpoint or benchmark.
        job = rollout.RolloutJob(arena.ArenaMatch("Yehat", "Earthling", 131700),
                                 "Yehat.npz", rollout.ORIGINAL, frames=3)
        case = verify.Case("fight", 0, job)
        pilot = inputs.fixture_pilot("Yehat")
        with patch.object(rollout, "load_pilot", return_value=pilot):
            clean = verify.replay(case)
            self.assertEqual(clean["digest"], verify.fly(case)[0]["digest"])
            step = rollout.RecordingPilot.on_step

            def draw(pilot, sim):
                step(pilot, sim)
                if sim.frame_id == 2:
                    sim.rng.random()

            with patch.object(rollout.RecordingPilot, "on_step", draw):
                changed = verify.replay(case)
        first = clean["trace"][1]
        self.assertEqual(len(first["raw"]["1"]), contracts.OBSERVATION_INPUT_SIZE)
        self.assertEqual(set(first["rng"]), {"battle", "1", "2"})
        self.assertEqual(first["visible_progress"]["1"], first["raw"]["1"][-2:])
        edited = deepcopy(clean)
        edited["trace"][2]["raw"]["1"][9] += 1e-10
        delta = replay.first_difference([clean, clean], [clean, edited])
        self.assertEqual((delta["job"], delta["frame"], delta["field"]), (1, 2, "raw.1[9]"))
        edited["trace"][1]["state"].reverse()
        delta = replay.first_difference([clean], [edited])
        self.assertEqual((delta["frame"], delta["field"]), (1, "state[0].ref[0]"))
        delta = replay.first_difference([clean], [changed])
        self.assertEqual((delta["frame"], delta["field"]), (2, "rng.battle"))
        pool = Mock()
        pool.fly.side_effect = [[clean], [changed]]
        manifest = dict(pilots={"Yehat": {"arrays": "pilot"}}, jobs={"rows": [{}]})
        config = object()
        with patch.object(verify, "workers_for", return_value=nullcontext(pool)) as opened:
            with self.assertRaisesRegex(RuntimeError, "rng.battle"):
                verify.mismatch(self.root, [case], manifest, delta, [clean], [changed], verify.HASH_SEEDS,
                                configure=config)
        self.assertEqual([call.kwargs["configure"] for call in opened.call_args_list], [config] * 2)
        failure = json.loads((self.root / "mismatch.json").read_text(encoding="utf-8"))
        self.assertEqual(failure["replay"], delta)
        for name in ("expected", "actual"):
            self.assertTrue((self.root / f"{name}.json").is_file())
