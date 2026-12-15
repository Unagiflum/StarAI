"""Small reference-runner checks. Never start a pool or run a training panel."""

from dataclasses import replace
import json
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.training.baseline import arena
from src.training.ppo import league, rollout
from work.ppo import performance_checkpoint as checkpoint
from work.ppo import performance_inputs as inputs
from work.ppo import performance_learn as learn
from work.ppo import performance_masks as masks
from work.ppo import performance_numbers as numbers
from work.ppo import performance_profile as profile
from work.ppo import performance_records as records
from work.ppo import performance_stages as stages
from work.ppo import performance_workers as workers
from work.ppo import performance_world as worlds


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_reuse_exported_copy_checks_inputs_file_and_policy_without_learner_state(self):
        pilot = inputs.fixture_pilot(profile.SHIP)
        source = self.root / "copy.npz"
        pilot.save(source)
        policy = pilot.matchup_key(profile.SHIP)
        manifest = dict(copy=policy, checkpoint="old", inputs_sha256="fixed", copy_file=profile.digest(source))
        path = self.root / "manifest.json"
        path.write_text(json.dumps(manifest))
        target = self.root / "replay.npz"
        self.assertEqual(profile.reuse_copy(self.root, target, "fixed"), (policy, "old"))
        self.assertEqual(source.read_bytes(), target.read_bytes())
        with self.assertRaisesRegex(ValueError, "opponents"):
            profile.reuse_copy(self.root, target, "other")
        for key in ("copy", "copy_file"):
            path.write_text(json.dumps({**manifest, key: "changed"}))
            with self.assertRaisesRegex(ValueError, "trained copy"):
                profile.reuse_copy(self.root, target, "fixed")

    def test_mask_audit_counts_real_dispatches_and_checks_order_independently_of_fight(self):
        job = rollout.RolloutJob(arena.ArenaMatch("Yehat", "Earthling", 131700), "player", frames=3)
        pilot = inputs.fixture_pilot("Yehat")
        with patch.object(rollout, "load_pilot", side_effect=lambda p: pilot if p else None):
            actual = masks.audit((job, "bucket"))
            brute = masks.audit((job, "brute"))
        self.assertEqual(actual["counts"]["masked"], 3)
        self.assertGreater(brute["counts"]["candidates"], actual["counts"]["candidates"])
        rows = dict(python=[actual], masks=[actual], brute=[brute])
        masks.validate(rows)
        with self.assertRaisesRegex(RuntimeError, "order"):
            masks.validate(dict(rows, masks=[dict(actual, ordered_pairs="changed")]))
        with self.assertRaisesRegex(RuntimeError, "Brute-force"):
            masks.validate(dict(rows, brute=[dict(brute, contacts=[["unexpected"]])]))

    def test_world_classification_keeps_order_and_reads_capabilities_each_pass(self):
        from work.ppo._native import world_methods

        world = worlds.scene(22)
        first = world.objects[8]
        world.add(first)
        before = world.collision_snapshot()
        self.assertEqual(before.colliding_projectiles.count(first), 2)
        encoded = worlds.describe(before)
        self.assertEqual(encoded["colliding_projectiles"][0], encoded["colliding_projectiles"][-1])
        index = encoded["colliding_projectiles"][0]
        self.assertIn((index, ["area_targets", "laser_targets", "projectiles"]), encoded["spatial_categories"])
        first.can_collide = False
        for tracking in (True, False):
            for collision in (True, False):
                flags = dict(include_tracking=tracking, include_collision=collision)
                frame = world_methods.frame_snapshot(world, **flags)
                self.assertEqual(frame, world.frame_snapshot(**flags))
                self.assertEqual(frame.objects, world.objects)
                self.assertNotIn(first, frame.colliding_projectiles)
                self.assertEqual(frame.tracked_projectiles.count(first), 2 if tracking else 0)
                self.assertEqual(id(first) in frame.spatial_categories, collision)
        self.assertEqual(before.colliding_projectiles.count(first), 2)

    def test_numeric_trace_preserves_mutable_values_and_missing_attributes(self):
        from src.training import observation

        original = observation._vector

        def read_fields(obj):
            present = observation._has_position(obj)
            position = observation._vector(obj, "position")
            obj.position[0] = 8.0
            return present, position, observation._number(obj, "hp", 3.0)

        with (patch.object(rollout, "rollout", read_fields),
              patch.object(records, "fight_record", side_effect=lambda job, fight: fight)):
            calls, expected = numbers.capture(SimpleNamespace(position=[1.0, 2.0]))
        self.assertIs(original, observation._vector)
        self.assertEqual(calls[-1][1], {})
        replay = tuple(getattr(observation, numbers.HELPERS[i])(SimpleNamespace(**fields), *args)
                       for i, fields, args in calls)
        self.assertEqual(replay, expected)
        self.assertEqual(replay, (True, (1.0, 2.0), 3.0))

    def test_restore_verifies_every_source_and_gives_arms_independent_files(self):
        tree = self.root / "source"
        (tree / "models").mkdir(parents=True)
        pilot = tree / "models/pilot"
        pilot.write_bytes(b"original")
        hashes = checkpoint.file_hashes(tree)
        for arm in ("a", "b"):
            path = self.root / arm
            checkpoint.restore(tree, path, hashes)
            self.assertEqual(checkpoint.file_hashes(path), hashes)
            (path / "models/pilot").write_bytes(b"new")
        stale = tree / "stale"
        stale.write_bytes(b"extra")
        with self.assertRaisesRegex(ValueError, "inventory"):
            checkpoint.restore(tree, self.root / "c", hashes)
        stale.unlink()
        pilot.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "inventory"):
            checkpoint.restore(tree, self.root / "c", hashes)
        self.assertFalse((self.root / "c").exists())

    def test_verify_actual_job_checks_seed_draw_policy_and_horizon(self):
        pilot = inputs.fixture_pilot("Yehat")
        path = self.root / "weights.npz"
        pilot.save(path)
        pool = league.OpponentPool(self.root / "pool")
        entry = pool.add("Vux", inputs.fixture_pilot("Vux"), kind=league.MAIN, iteration=0)
        match = arena.ArenaMatch("Yehat", "Vux", 100030)
        op = rollout.Opponent(str(entry.path(pool)))
        job = rollout.RolloutJob(match, str(path), op)
        session = SimpleNamespace(pool=pool)
        plan = dict(policy=pilot.matchup_key("Yehat"), frames=job.frames, pace=job.pace.to_json(),
                    rows=[inputs._row(match, op, entry.name)])
        learn.verify_jobs(session, plan, [job])
        for changed in (replace(job, frames=1), replace(job, match=replace(match, seed=1)),
                        replace(job, opponent=rollout.ORIGINAL), replace(job, record_taken=True)):
            with self.assertRaisesRegex(RuntimeError, "Changed job"):
                learn.verify_jobs(session, plan, [changed])
        inputs.fixture_pilot("Orz").save(path)
        with self.assertRaisesRegex(RuntimeError, "learner weights"):
            learn.verify_jobs(session, plan, [job])

    def test_worker_transfer_preserves_order_and_marks_parent_receipt(self):
        class Local:
            reverse = False

            def fly(self, function, tasks, abort, each):
                rows = [pickle.loads(pickle.dumps(function(task))) for task in tasks]
                return rows[::-1] if self.reverse else rows

        local = Local()
        observed = stages.ObservedPool(local)
        self.assertEqual(observed.fly(abs, [-7, 8], lambda: False), [7, 8])
        (_, stats, elapsed, _), = observed.batches
        self.assertTrue(all(0 <= item["delivery_seconds"] <= elapsed for item in stats))
        local.reverse = True
        with self.assertRaisesRegex(RuntimeError, "input order"):
            observed.fly(abs, [7, -8], lambda: False)

    def test_tail_is_last_finish_per_worker_and_saturation_counts_idle_workers(self):
        rows = [dict(pid=pid, end=end, seconds=cpu + 1, cpu_seconds=cpu, delivery_seconds=0.1, peak_bytes=peak)
                for pid, end, cpu, peak in [(1, 8, 4, 3), (2, 6, 3, 1), (1, 2, 1, 7)]]
        result = stages.stages(rows, elapsed=10, workers=4)
        self.assertEqual(result["last_worker_delay"], 2)
        self.assertEqual(result["after_last_worker"], 2)
        self.assertEqual(result["worker_peak_bytes"], {1: 7, 2: 1})
        self.assertEqual(result["worker_jobs"], {1: 2, 2: 1})
        self.assertAlmostEqual(result["cpu_fraction"], 0.2)
        self.assertAlmostEqual(result["job_p95_seconds"], 4.9)

    def test_pool_sizes_follow_topology_and_collapse_duplicates(self):
        for physical, logical, expected in (
            (16, 24, [24, 20, 16, 1]), (6, 12, [12, 9, 6, 1]), (8, 8, [8, 4, 1]), (1, 1, [1]),
        ):
            self.assertEqual(workers.counts(dict(logical=logical, core_masks=range(physical))), expected)
        with self.assertRaisesRegex(ValueError, "topology"):
            workers.counts(dict(logical=2, core_masks=[]))

    def test_pool_probe_requires_every_pid_and_checks_loaded_library_independently_of_environment(self):
        cold = dict(workers=[dict(pid=1), dict(pid=2)])
        first = dict(pid=1, blas=1, threads=dict.fromkeys(workers.runner.THREADS, "1"),
                     torch=False, cuda=False, below_normal=True)
        second = dict(first, pid=2)
        workers.validate(cold, [second, first], 2, 1, 16, 16)
        with self.assertRaisesRegex(RuntimeError, "warmed"):
            workers.validate(cold, [first, first], 2, 1, 16, 16)
        with self.assertRaisesRegex(RuntimeError, "Learner"):
            workers.validate(cold, [first, second], 2, 1, 16, 1)
        for change in (dict(blas=2), dict(torch=True), dict(cuda=True), dict(below_normal=False),
                       dict(threads=dict(first["threads"], OMP_NUM_THREADS="2"))):
            with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, "configuration"):
                workers.validate(cold, [first, dict(second, **change)], 2, 1, 16, 16)
        two = [dict(p, blas=2, threads=dict(p["threads"], OPENBLAS_NUM_THREADS="2")) for p in (first, second)]
        workers.validate(cold, two, 2, 2, 16, 16)

    def test_worker_comparison_alternates_orders_and_rejects_changed_outputs(self):
        args = SimpleNamespace(counts=[4, 2], pairs=2, input="checkpoint", device="cpu", compare_blas=False)
        info = dict(hardware=dict(logical=4, core_masks=[3, 12]), simulation=dict(threads={"OPENBLAS_NUM_THREADS": "1"}),
                    torch_threads=2, source={}, packages={}, assets_sha256="assets", pilots={}, jobs={})
        runs = []

        def fake_spawn(root, function, options, count, blas):
            runs.append((count, blas))
            root.mkdir()
            workers.runner.write_json(root / "manifest.json", info)

        def result(root, manifest):
            seconds = 5 if root.name.endswith("4w-1t") else 8
            batch = dict(seconds=seconds, cpu_fraction=0.8, last_worker_delay=1, job_p95_seconds=2,
                         worker_peak_bytes={1: 100})
            return dict(seconds=dict(dispatch=seconds, update=2, iterate=seconds + 2), batch=batch, game="game",
                        replay="changed" if root.name == changed else "same", cold_seconds=1,
                        parent_peak_bytes=500, pause=dict(request_to_return=0.1))

        changed = None
        with (patch.object(workers.runner, "check_paths"), patch.object(records, "base_manifest", return_value=info),
              patch.object(workers, "spawn", fake_spawn), patch.object(workers, "collect", result),
              patch("builtins.print")):
            workers.compare(self.root, args)
            self.assertEqual(runs, [(4, 1), (2, 1), (2, 1), (4, 1)])
            times = workers.read(self.root / "timing.json")["2w-1t"]
            self.assertEqual(times["dispatch"]["pairs"], [[5, 8], [5, 8]])
            self.assertEqual(times["iterate"]["median"], 10 / 7)
            changed = "1-2w-1t"
            other = self.root / "other"
            other.mkdir()
            with self.assertRaisesRegex(RuntimeError, "ordered results"):
                workers.compare(other, args)

    def test_amdahl_uses_only_self_time_and_unreachable_target_is_absent(self):
        rows = profile.exclusive({
            ("src/toroidal.py", 8, "wrapped_delta"): (3, 3, 1, 1, {}),
            ("src/toroidal.py", 22, "wrapped_distance"): (1, 1, 1, 2, {}),
            ("src/training/observation.py", 115, "build_observation_context"): (1, 1, 48, 50, {}),
            ("src/training/observation.py", 278, "encode_observation"): (2, 2, 50, 100, {}),
        })
        ranking = profile.ranked(rows)
        self.assertEqual(profile.functions(rows + rows)[0]["calls"], 4)
        self.assertEqual(sum(r["seconds"] for r in ranking), 100)
        self.assertEqual(ranking[0]["group"], "observation encoding")
        self.assertAlmostEqual(ranking[0]["speedup_at_2x"], 4/3)
        self.assertAlmostEqual(ranking[1]["speed_for_2pct"], 48/46)
        self.assertEqual(ranking[2]["calls"], 4)
        self.assertIsNone(ranking[2]["speed_for_2pct"])

    def test_instruments_preserve_a_short_flight_and_cover_all_four_modules(self):
        from src.training import observation

        job = rollout.RolloutJob(arena.ArenaMatch("Yehat", "Earthling", 131700), "player", frames=3)
        pilot = inputs.fixture_pilot("Yehat")
        delta = observation.wrapped_delta
        with (
            patch.object(rollout, "load_pilot", side_effect=lambda p: pilot if p else None),
            patch.object(profile, "SAMPLE_CALLS", (1,)),
            patch.object(observation, "wrapped_delta", wraps=delta) as geometry,
        ):
            expected = records.fight_record(job, rollout.rollout(job))
            for mode in ("density", "profile", "calls"):
                geometry.reset_mock()
                row = profile.observe((job, self.root, mode))
                geometry.assert_called()
                self.assertEqual(row["digest"], expected["digest"])
                if mode == "density":
                    self.assertEqual(sum(x["frames"] for x in row["objects"] if x["path"] == "mask"), 3)
        functions = json.loads((self.root / "functions.json").read_text(encoding="utf-8"))
        paths = {"src/" + path for path in profile.MODULES}
        groups = {"observation context", "observation encoding", "wrapped geometry",
                  "world bookkeeping", "collision candidates and phases", "neural inference"}
        if delta.__module__ == "work.ppo._native._geometry":
            # cProfile has no Python frame for the private Cython call.
            # Check the executed binding directly, keeping all source checks in Python.
            import sys
            self.assertIs(delta, sys.modules[delta.__module__].wrapped_delta)
            paths.remove("src/toroidal.py")
            groups.remove("wrapped geometry")
        self.assertLessEqual(paths, {r["path"] for r in functions})
        self.assertLessEqual(groups, {r["group"] for r in functions})
