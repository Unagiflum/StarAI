"""No compiler needed. Only the short parity check needs the optional DLL."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes as ct
from dataclasses import fields, replace
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from src import const
from src.training.baseline import arena
from src.training.ppo import identity, native, native_manifest, rollout, trainer


def job(seed=1, opponent="Earthling"):
    return rollout.RolloutJob(arena.ArenaMatch("Yehat", opponent, seed), "me", frames=96)


class SelectionTests(unittest.TestCase):
    def test_only_supported_ordinary_fights(self):
        j = job()
        self.assertTrue(native.eligible(j))
        self.assertTrue(native.eligible(replace(j, opponent=rollout.ORIGINAL)))
        self.assertTrue(native.eligible(job(opponent="Chmmr")))
        self.assertFalse(native.eligible(replace(j, frames=7201)))
        self.assertTrue(native.eligible(rollout.CopyJob(j.match)))
        self.assertTrue(native.eligible(rollout.EvaluationJob(j.match, "me")))
        self.assertTrue(native.eligible(rollout.EvaluationJob(j.match, None)))
        self.assertFalse(native.eligible(rollout.EvaluationJob(j.match, None, frame_limit=7201)))
        for kw in (dict(entry=object()), dict(opponent_entry=object()), dict(variant="custom"),
                   dict(challenge_starts=(object(), object())), dict(opponent_successors=("Yehat",))):
            self.assertFalse(native.eligible(replace(j, match=replace(j.match, **kw))))
            self.assertFalse(native.eligible(rollout.EvaluationJob(replace(j.match, **kw), None)))
            self.assertFalse(native.eligible(rollout.CopyJob(replace(j.match, **kw))))

    def test_dispatch_for_every_ship_and_controller(self):
        from src.training.contracts import SHIP_TYPE_CATALOG_ORDER

        self.assertCountEqual(native.SHIPS, SHIP_TYPE_CATALOG_ORDER)
        for ship in native.SHIPS:
            for enemy in native.SHIPS:
                j = replace(job(), match=arena.ArenaMatch(ship, enemy, 42))
                self.assertTrue(native.eligible(j))
                self.assertTrue(native.eligible(replace(j, opponent=rollout.ORIGINAL)))
                self.assertFalse(native.external_script(replace(j, opponent=rollout.ORIGINAL)))
                self.assertFalse(native.external_script(j))
                self.assertTrue(native.eligible(replace(j, opponent=rollout.Opponent("them", greedy=True))))
        outside = replace(job(opponent="Unknown"), opponent=rollout.Opponent("them"))
        self.assertFalse(native.eligible(outside))

    def test_group_schedule_preserves_all_indices_and_excludes_python(self):
        jobs = [job(i) for i in range(9)]
        jobs.insert(2, replace(job(31), match=replace(job().match, challenge_starts=(1, 2))))
        jobs.insert(4, replace(job(32), frames=200))
        with mock.patch.object(native, "packed", return_value=(object(), True)):
            batch = native.Batch(None, jobs)
        ordinary = [(i,) for i in range(len(jobs))]
        with mock.patch.object(native, "shared_hidden", return_value=False):
            self.assertEqual(batch.schedule(jobs, 1), ordinary)
        with mock.patch.object(native, "shared_hidden", return_value=True), mock.patch.object(native, "_tiles"):
            plan = batch.schedule(jobs, 1)
            self.assertIn((0, 1, 3), plan)
            self.assertIn((2,), plan)
            self.assertIn((4,), plan)
            self.assertEqual(sorted(i for group in plan for i in group), list(range(len(jobs))))
            self.assertEqual(batch.schedule(jobs, 12), ordinary)
            batch.pilots["me"] = (object(), False)
            with mock.patch.object(native, "shared_vector", return_value=False):
                self.assertEqual(batch.schedule(jobs, 1), ordinary)
            with mock.patch.object(native, "shared_vector", return_value=True):
                self.assertEqual(batch.schedule(jobs, 1), plan)
                self.assertIs(batch.tiles["me"], batch.pilots["me"][0])

    def test_unique_reflected_opponents_are_tiled_only_while_flying(self):
        enemies = ("a", "b", "c", "a", "b", "b", "a", "old", "a", "old", "b")
        jobs = [replace(job(i), opponent=rollout.Opponent(p, greedy=i % 2 == 0))
                for i, p in enumerate(enemies)]
        with mock.patch.object(native, "packed", side_effect=lambda p: (p, p != "old")):
            batch = native.Batch(None, jobs)
        with mock.patch.object(native, "shared_hidden", return_value=True), \
                mock.patch.object(native, "shared_vector", return_value=False), \
                mock.patch.object(native, "_tiles", side_effect=lambda w: w) as pack:
            self.assertEqual(batch.schedule(jobs, 1),
                             [(0, 3), (1, 4, 5), (2,), (6, 8), (7, 9), (10,)])
            self.assertEqual(set(batch.tiles), {"a", "b", "me"})
            self.assertEqual(pack.call_count, 3)
            batch.ptr = None
            with mock.patch.object(native, "Owner"), mock.patch.object(native, "run_group", return_value=0) as call:
                batch.fight(jobs[2])
                self.assertEqual(call.call_args.args[-1], "c")
                self.assertNotIn("c", batch.tiles)
                batch.fight(jobs[10])
                self.assertEqual(call.call_args.args[-1], "b")
                self.assertEqual(pack.call_count, 4)

    def test_unsupported_network_and_reuse_within_batch_only(self):
        j = job()
        with mock.patch.object(native, "packed", side_effect=[None, object()]) as pack:
            self.assertEqual(native.Batch(None, [j, j]).indices, set())
            self.assertEqual(native.Batch(None, [j, j]).indices, {0, 1})
            self.assertEqual(pack.call_count, 2)
        with mock.patch.object(rollout.PilotWeights, "load") as load:
            load.return_value = rollout.PilotWeights(np.zeros(682), np.ones(682), ())
            self.assertIsNone(native.packed("me"))

    def test_incompatible_manifest_never_loads_code(self):
        m = native_manifest
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(native, "library") as load:
            root = Path(folder)
            self.assertFalse(m.files(root, False))
            path = root / m.MANIFEST
            files = {m.MANIFEST: (path,), m.DLL: (root / m.DLL,), "openblas.dll": (root / "blas",)}
            settings = {"abi": "abc", "numpy": "test"}
            hashes = {m.DLL: "dll", "openblas.dll": "blas"}
            info = dict(abi=m.ABI, code="code", assets="assets", python="abc", numpy="test", dependencies=hashes)
            for key in info:
                path.write_text(json.dumps({**info, key: "stale"}))
                self.assertIsNone(identity._accelerator(files, hashes, settings, "code", "assets"))
            path.write_text("{")
            self.assertIsNone(identity._accelerator(files, hashes, settings, "code", "assets"))
            load.assert_not_called()
            path.write_text(json.dumps(info))
            load.side_effect = OSError("missing import")
            diagnostics = []
            self.assertIsNone(identity._accelerator(files, hashes, settings, "code", "assets", diagnostics))
            self.assertIn("missing import", diagnostics[0])
            load.assert_called_once()

    def test_source_and_frozen_manifest_require_identical_assets_and_libraries(self):
        m = native_manifest
        settings = {"abi": "cpython", "numpy": "test"}
        deps = {m.DLL: "hash", "openblas.dll": "blas", "native/core.hpp": "header"}
        saved = dict(abi=m.ABI, assets="art", code="py", python="cpython", numpy="test", dependencies=deps)
        self.assertTrue(m.compatible(saved, "py", "art", deps, settings, False))
        self.assertFalse(m.compatible(saved, "py", "art", {**deps, "native/core.hpp": "edit"}, settings, False))
        bundled = {m.DLL: "hash", "openblas.dll": "blas"}
        self.assertTrue(m.compatible(saved, "exe", "art", bundled, settings, True))
        self.assertFalse(m.compatible(saved, "exe", "edit", bundled, settings, True))
        for key in bundled:
            self.assertFalse(m.compatible(saved, "exe", "art", {**bundled, key: "edit"}, settings, True))

    def test_only_ai_bundles_can_include_the_prebuilt_accelerator(self):
        root = Path(__file__).resolve().parents[1]
        for name in ("StarAI_CPUAI", "StarAI_Train", "StarAI"):
            text = (root / f"{name}.spec").read_text(encoding="utf-8")
            self.assertEqual("datas += bundle(project_root)" in text, name != "StarAI")

    def test_ai_bundling_rejects_missing_stale_or_changed_files(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        m = native_manifest
        (root / "native/ppo").mkdir(parents=True)
        (root / "src").mkdir()
        with self.assertRaisesRegex(RuntimeError, "missing or inaccessible"):
            m.bundle(root)
        folder = root / m.DIRECTORY
        folder.mkdir()
        dll = folder / m.DLL
        dll.write_bytes(b"binary fixture")
        info = dict(abi=m.ABI, code=identity.digest([{}, []]), dependencies={m.DLL: m.sha256(dll)})
        (folder / m.MANIFEST).write_text(json.dumps(info))
        self.assertEqual(len(m.bundle(root)), 2)
        dll.write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "starai_ppo.dll changed"):
            m.bundle(root)
        (root / "src/new_menu.py").write_text("# menu update")
        with self.assertRaisesRegex(RuntimeError, "Python sources changed"):
            m.bundle(root)


class NativeReleaseTests(unittest.TestCase):
    def test_parity_verification_rejects_missing_checks_failures_and_unexpected_skips(self):
        from native.ppo import release

        suite = [mock.Mock() for _ in range(len(release.REQUIRED | release.GROUPED))]
        for test, name in zip(suite, sorted(release.REQUIRED | release.GROUPED), strict=True):
            test.id.return_value = name
        by_name = {test.id(): test for test in suite}
        with mock.patch.object(release.unittest, "TextTestRunner") as runner:
            result = runner.return_value.run.return_value
            result.testsRun = len(suite)
            result.expectedFailures = []
            result.skipped = [(by_name["test_complete_fight"], "Optional accelerator unavailable")]
            with self.assertRaisesRegex(RuntimeError, "skipped"):
                release.require_parity(suite)
            result.skipped = [(by_name["test_group_matches_single_decisions_and_cancellation"],
                               "Installed CPU or BLAS uses a different reduction order")]
            release.require_parity(suite)
            with self.assertRaisesRegex(RuntimeError, "Missing"):
                release.require_parity([])
            result.wasSuccessful.return_value = False
            with self.assertRaisesRegex(RuntimeError, "failed"):
                release.require_parity(suite)

    def test_release_fight_requires_native_dispatch_and_byte_exact_results(self):
        from src.training.ppo import release_check

        pool = mock.Mock()
        reference = rollout.Fight(np.zeros((1, 2), np.float16), np.zeros(1, np.int64),
                                  np.zeros(1, np.float32), np.zeros(1, np.float32))
        pool.map.return_value = pool.fly.return_value = [reference]
        pool.coverage = dict(native=0, python=1, scripted=0)
        with self.assertRaisesRegex(RuntimeError, "did not run in C"):
            release_check.check_fight(pool, job())
        pool.coverage = dict(native=1, python=0, scripted=0)
        release_check.check_fight(pool, job())
        pool.fly.return_value = [replace(reference, observations=-reference.observations)]
        with self.assertRaisesRegex(RuntimeError, "observations"):
            release_check.check_fight(pool, job())


class AcceleratorAccessTests(unittest.TestCase):
    def test_build_finds_x64_tools_in_either_program_files_directory(self):
        from native.ppo.build import find_vcvars

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        folders = {"ProgramFiles(x86)": str(root / "x86"), "ProgramFiles": str(root / "x64")}
        with mock.patch.dict(os.environ, folders):
            with self.assertRaisesRegex(RuntimeError, "Visual Studio"):
                find_vcvars()
            for folder in folders.values():
                script = Path(folder) / "Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat"
                script.parent.mkdir(parents=True)
                script.touch()
                self.assertEqual(find_vcvars(), script)
                script.unlink()

    def test_publish_creates_new_files_outside_the_private_build_directory(self):
        from native.ppo.build import publish

        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory(dir=folder) as build:
            output, private = Path(folder), Path(build)
            names = (native_manifest.DLL, native_manifest.MANIFEST)
            for name in names:
                (private / name).write_bytes(name.encode())
                (output / name).write_bytes(b"old")
            publish(private)
            for name in names:
                self.assertEqual((output / name).read_bytes(), name.encode())
                # A move or hard link carries the original file's Windows permissions.
                self.assertFalse((output / name).samefile(private / name))

    def test_inaccessible_native_inputs_leave_a_working_python_trainer(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        m = native_manifest
        required = root / "required.pyd"
        optional = {name: root / name for name in (m.DLL, m.MANIFEST, "native/core.hpp")}
        for path in (required, *optional.values()):
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"fixture")
        self.enterContext(mock.patch.object(identity, "sys", SimpleNamespace(platform="win32")))
        self.enterContext(mock.patch.object(identity, "_overrides", return_value={}))
        self.enterContext(mock.patch.object(identity, "_settings", return_value={"backend": "python"}))
        self.enterContext(mock.patch.object(identity, "_dependencies", return_value={"required": required}))
        self.enterContext(mock.patch.object(identity, "_game_files_stamp", return_value=()))
        self.enterContext(mock.patch.object(m, "files", return_value=optional))
        bind = self.enterContext(mock.patch.object(identity, "_bind_library"))
        self.enterContext(mock.patch.dict(os.environ, STARAI_PPO_NATIVE="0"))
        reference = identity.loaded.__wrapped__()
        os.environ["STARAI_PPO_NATIVE"] = "1"

        def read(path):
            if path == denied:
                raise PermissionError(path)
            return m.sha256(path)

        with mock.patch.object(identity, "_sha256", side_effect=read):
            for denied in optional.values():
                with self.subTest(denied=denied):
                    game = identity.loaded.__wrapped__()
                    self.assertEqual(game.fingerprint, reference.fingerprint)
                    with mock.patch.object(identity, "loaded", return_value=game):
                        identity.require_current()
                        self.assertIsNone(identity.rollout_library())
            denied = required
            with self.assertRaises(PermissionError):
                identity.loaded.__wrapped__()
        # Also cover failure before hashing, when collecting file metadata.
        optional[m.DLL].unlink()
        self.assertEqual(identity.loaded.__wrapped__().fingerprint, reference.fingerprint)
        bind.assert_not_called()


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.dll = mock.Mock()
        self.dll.blas.scipy_openblas_get_num_threads64_.return_value = 8
        self.pool = self.enterContext(trainer.FightPool(ThreadPoolExecutor(2), 2, threading.Event(), self.dll))
        self.enterContext(mock.patch.object(identity, "require_current"))
        self.enterContext(mock.patch.object(native, "packed", return_value=object()))
        def challenge(seed):
            j = job(seed, "Chmmr")
            starts = (arena.ChallengeStart(1., .5), arena.ChallengeStart(1., 1.))
            return replace(j, match=replace(j.match, challenge_starts=starts))

        self.jobs = [job(), challenge(2), job(3), challenge(4)]

    def fly(self, py, cpp, abort=lambda: False, each=None):
        with mock.patch.object(trainer, "rollout", py), mock.patch.object(native.Batch, "fight", cpp):
            return self.pool.fly(py, self.jobs, abort, each)

    def test_native_worker_requests_high_qos_once_even_if_denied(self):
        requested = []

        def denied():
            requested.append(threading.get_ident())
            return False

        with (mock.patch.object(native.windows_qos, "request_current_thread_high_qos", denied),
              native.Batch(self.dll, []).running(1) as workers):
            worker = workers.submit(threading.get_ident).result()
            self.assertNotEqual(worker, threading.get_ident())
            self.assertEqual(requested, [worker])
            self.assertEqual(workers.submit(threading.get_ident).result(), worker)
        self.assertEqual(requested, [worker])

    def test_group_counts_exclude_abandoned_batches_and_single_fights(self):
        from src.training.ppo import service

        self.jobs = [replace(job(i), opponent=rollout.Opponent("them") if i < 3 else rollout.BASELINE)
                     for i in range(8)]
        with (mock.patch.object(native, "packed", return_value=(object(), True)),
              mock.patch.object(native, "shared_hidden", return_value=True),
              mock.patch.object(native, "_tiles", return_value=object()),
              mock.patch.object(native.Batch, "group", side_effect=lambda jobs: [1] * len(jobs))):
            with self.assertRaises(trainer.Paused):
                self.fly(lambda j: 0, lambda *_: 1, abort=lambda: True)
            self.assertEqual((self.pool.grouped_fights, self.pool.grouped_opponents), (0, 0))
            self.assertEqual(self.fly(lambda j: 0, lambda *_: 1), [1] * 8)
        lines = []
        service.log_coverage(self.pool, lines.append)
        self.assertIn("8/8 native", lines[0])
        self.assertIn("6 grouped (3 on both sides)", lines[0])

    def test_mixed_out_of_order_results_and_progress(self):
        release = threading.Event()
        counts = []

        def cpp(batch, j):
            if j.match.seed == 1:
                self.assertTrue(release.wait(5))
            return -j.match.seed

        def progress(count):
            if count == 1:
                release.set()
            counts.append(count)

        self.pool.on_coverage = mock.Mock()
        self.assertEqual(self.fly(lambda j: j.match.seed, cpp, each=progress), [-1, 2, -3, 4])
        self.pool.on_coverage.assert_called_once_with(native=2, scripted=0, python=2)
        self.assertEqual(counts, [1, 2, 3, 4])
        self.assertEqual(self.dll.blas.scipy_openblas_set_num_threads64_.call_args_list,
                         [mock.call(1), mock.call(8)])
        self.dll.control_free.assert_called_once()
        self.dll.cancel.assert_not_called()

    def test_pause_limits_in_flight_work_and_drains_both_paths_before_retry(self):
        started, stopped = [], []
        event = threading.Event()
        self.dll.cancel.side_effect = lambda _: event.set()

        def wait_for_cancel(j, flag):
            started.append(j.match.seed)
            if flag.wait(5):
                stopped.append(j.match.seed)

        with self.assertRaises(trainer.Paused):
            self.fly(lambda j: wait_for_cancel(j, self.pool.abandon), lambda b, j: wait_for_cancel(j, event),
                     abort=lambda: len(started) == 2)
        self.assertEqual(sorted(started), [1, 2])
        self.assertEqual(sorted(stopped), [1, 2])
        self.assertFalse(self.pool.abandon.is_set())
        self.assertEqual(sum(self.pool.coverage.values()), 0)
        self.assertEqual(self.fly(lambda j: 0, lambda b, j: 1), [1, 0, 1, 0])

    def test_native_failure_propagates_without_python_retry(self):
        seen = []

        def failing(batch, j):
            raise ValueError("native failure")

        with self.assertRaisesRegex(ValueError, "native failure"):
            self.fly(lambda j: seen.append(j.match.seed), failing)
        self.assertNotIn(1, seen)
        self.assertEqual(sum(self.pool.coverage.values()), 0)
        self.dll.cancel.assert_called_once()
        self.dll.control_free.assert_called_once()

    def test_check_dispatch_is_tied_to_callable_and_job_type(self):
        jobs = [rollout.EvaluationJob(j.match, None) for j in self.jobs]
        with mock.patch.object(trainer, "evaluate", lambda j: j.match.seed), \
                mock.patch.object(native.Batch, "fight", lambda b, j: -j.match.seed):
            self.assertEqual(self.pool.fly(trainer.evaluate, jobs, lambda: False), [-1, 2, -3, 4])
            self.assertEqual(self.pool.fly(trainer.evaluate, self.jobs, lambda: False), [1, 2, 3, 4])

    def test_copy_jobs_keep_custom_matches_in_the_worker_pool(self):
        jobs = [rollout.CopyJob(j.match) for j in self.jobs]
        with mock.patch.object(trainer, "copy_rollout", lambda j: j.match.seed), \
                mock.patch.object(native.Batch, "fight", lambda b, j: -j.match.seed):
            self.assertEqual(self.pool.fly(trainer.copy_rollout, jobs, lambda: False), [-1, 2, -3, 4])

    def test_no_native_dispatch_for_other_callables(self):
        self.assertEqual(self.pool.fly(lambda j: j.match.seed, self.jobs, lambda: False), [1, 2, 3, 4])
        self.assertEqual(self.pool.coverage, {"native": 0, "scripted": 0, "python": 4})
        self.dll.control_new.assert_not_called()

    def test_scripted_physics_is_counted_separately_from_fully_native_fights(self):
        with mock.patch.object(native, "external_script", return_value=True), \
                mock.patch.object(native, "scripted_fight", lambda j: 7):
            self.assertEqual(self.fly(lambda j: 0, lambda b, j: 1), [7, 0, 7, 0])
        self.assertEqual(self.pool.coverage, {"native": 0, "scripted": 2, "python": 2})


class ParityTests(unittest.TestCase):
    def test_group_matches_single_decisions_and_cancellation(self):
        dll = identity.rollout_library()
        if dll is None:
            self.skipTest("Optional accelerator unavailable")
        from test_pilot_network import random_pilot
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mirror.npz"
            pilot = random_pilot(width=512)
            replace(pilot, mean=np.zeros_like(pilot.mean), scale=np.ones_like(pilot.scale),
                    enforce_symmetry=True).save(path)
            jobs = [replace(job(seed, name), pilot_path=str(path), opponent=opponent, frames=240)
                    for seed, name, opponent in (
                        (719, "Earthling", rollout.BASELINE), (31, "Utwig", rollout.ORIGINAL),
                        (512, "Chmmr", rollout.Opponent(str(path))))]
            batch = native.Batch(dll, jobs)
            with batch.running(1):
                if not native.shared_hidden(dll):
                    self.skipTest("Installed CPU or BLAS uses a different reduction order")
                tiles = native._tiles(batch.pilots[str(path)][0])
                reference = [native.Owner(j, batch.pilots, trace=True) for j in jobs]
                for owner in reference:
                    self.assertEqual(dll.generate(ct.byref(owner.desc), batch.ptr), 0)
                for count in (1, 2, 3):
                    actual = [native.Owner(j, batch.pilots, trace=True) for j in jobs[:count]]
                    self.assertEqual(native.run_group(dll, actual, tiles, batch.ptr), 0)
                    for a, b in zip(actual, reference[:count], strict=True):
                        for key in ("raw", "logits", "applied", "trace"):
                            np.testing.assert_array_equal(getattr(a, key), getattr(b, key), key)
                        for f in fields(a.fight()):
                            np.testing.assert_array_equal(getattr(a.fight(), f.name),
                                                          getattr(b.fight(), f.name), f.name)
                batch.cancel()
                self.assertEqual(native.run_group(dll, [native.Owner(jobs[0], batch.pilots)],
                                                  tiles, batch.ptr), 1)

    def test_grouped_opponent_preserves_each_sampling_mode_and_rng(self):
        dll = identity.rollout_library()
        if dll is None:
            self.skipTest("Optional accelerator unavailable")
        from test_pilot_network import random_pilot
        with tempfile.TemporaryDirectory() as folder:
            paths = [str(Path(folder) / f"pilot{i}.npz") for i in range(2)]
            for seed, path in enumerate(paths):
                pilot = random_pilot(seed=seed, width=512)
                replace(pilot, mean=np.zeros_like(pilot.mean), scale=np.ones_like(pilot.scale),
                        enforce_symmetry=True).save(path)
            jobs = [replace(job(i, "Druuge"), pilot_path=paths[0], frames=480,
                            opponent=rollout.Opponent(paths[1], greedy=i % 2 == 0))
                    for i in range(4)]
            batch = native.Batch(dll, jobs)
            with batch.running(1):
                if not native.shared_hidden(dll):
                    self.skipTest("Installed CPU or BLAS uses a different reduction order")
                self.assertEqual(batch.schedule(jobs, 1), [(0, 1, 2), (3,)])
                first, second = (batch.tiles[p] for p in paths)
                reference = [native.Owner(j, batch.pilots, trace=True) for j in jobs[:3]]
                for owner in reference:
                    self.assertEqual(dll.generate(ct.byref(owner.desc), batch.ptr), 0)
                for n in (1, 2, 3):
                    actual = [native.Owner(j, batch.pilots, trace=True) for j in jobs[:n]]
                    self.assertEqual(native.run_group(dll, actual, first, batch.ptr, second), 0)
                    for a, b in zip(actual, reference[:n], strict=True):
                        for key in ("raw", "logits", "applied", "trace"):
                            np.testing.assert_array_equal(getattr(a, key), getattr(b, key), key)
                for actual, ref in zip(batch.group(jobs[:3]), reference, strict=True):
                    for f in fields(actual):
                        np.testing.assert_array_equal(getattr(actual, f.name),
                                                      getattr(ref.fight(), f.name), f.name)
                # The independent fight builds its own opponent tiles on demand.
                del batch.tiles[paths[1]]
                for j, ref in zip(jobs[:2], reference[:2], strict=True):
                    actual = batch.fight(j)
                    for f in fields(actual):
                        np.testing.assert_array_equal(getattr(actual, f.name),
                                                      getattr(ref.fight(), f.name), f.name)
                    self.assertNotIn(paths[1], batch.tiles)
                # Different snapshots or a script cannot share the second matrix.
                for opponent in (rollout.BASELINE, rollout.Opponent(paths[0])):
                    other = native.Owner(replace(jobs[1], opponent=opponent), batch.pilots)
                    self.assertEqual(native.run_group(dll, [reference[0], other], first,
                                                      batch.ptr, second), -1)

    def test_unconfirmed_vector_reductions_use_the_regular_opponent(self):
        jobs = [replace(job(i), opponent=rollout.Opponent("other")) for i in range(4)]
        with mock.patch.object(native, "packed", side_effect=lambda p: (p, p == "me")):
            batch = native.Batch(None, jobs)
        with mock.patch.object(native, "shared_hidden", return_value=True), \
                mock.patch.object(native, "shared_vector", return_value=False), \
                mock.patch.object(native, "_tiles", return_value="packed"):
            self.assertEqual(batch.schedule(jobs, 1), [(0, 1, 2), (3,)])
            self.assertEqual(batch.tiles, {"me": "packed"})

    def test_vector_groups_match_blas_for_both_network_modes_and_short_tail(self):
        dll = identity.rollout_library()
        if dll is None:
            self.skipTest("Optional accelerator unavailable")
        from test_pilot_network import random_pilot
        with tempfile.TemporaryDirectory() as folder:
            paths = [str(Path(folder) / f"pilot{i}.npz") for i in range(2)]
            for i, path in enumerate(paths):
                pilot = random_pilot(seed=i + 7, width=512)
                replace(pilot, mean=np.zeros_like(pilot.mean), scale=np.ones_like(pilot.scale),
                        enforce_symmetry=bool(i)).save(path)
            for trainee, enemy in ((1, 0), (0, 1), (0, 0)):
                jobs = [replace(job(i, "Druuge"), pilot_path=paths[trainee],
                                opponent=rollout.Opponent(paths[enemy], greedy=i % 2 == 0), frames=240)
                        for i in range(4)]
                batch = native.Batch(dll, jobs)
                with batch.running(1):
                    if not native.shared_vector(dll):
                        self.skipTest("Installed CPU or BLAS uses a different reduction order")
                    self.assertEqual(batch.schedule(jobs, 1), [(0, 1, 2), (3,)])
                    self.assertIs(batch.tiles[paths[0]], batch.pilots[paths[0]][0])
                    first, second = batch.tiles[paths[trainee]], batch.tiles[paths[enemy]]
                    reference = [native.Owner(j, batch.pilots, trace=True) for j in jobs]
                    for o in reference:
                        self.assertEqual(dll.generate(ct.byref(o.desc), batch.ptr), 0)
                    for count in (2, 3):
                        actual = [native.Owner(j, batch.pilots, trace=True) for j in jobs[:count]]
                        self.assertEqual(native.run_group(dll, actual, first, batch.ptr, second), 0)
                        for a, b in zip(actual, reference[:count], strict=True):
                            for key in ("logits", "applied", "trace"):
                                np.testing.assert_array_equal(getattr(a, key), getattr(b, key), key)
                    single = batch.fight(jobs[-1])
                    for f in fields(single):
                        np.testing.assert_array_equal(getattr(single, f.name),
                                                      getattr(reference[-1].fight(), f.name), f.name)

    def test_deployments_stop_independently_and_match_all_fields(self):
        dll = identity.rollout_library()
        if dll is None:
            self.skipTest("Optional accelerator unavailable")
        from test_pilot_network import random_pilot
        with tempfile.TemporaryDirectory() as folder, self.compact_arena():
            pilot = random_pilot(width=512)
            path = str(Path(folder) / "pilot.npz")
            replace(pilot, mean=np.zeros_like(pilot.mean), scale=np.ones_like(pilot.scale),
                    enforce_symmetry=True).save(path)
            jobs = [
                rollout.EvaluationJob(arena.ArenaMatch("Yehat", "Chmmr", 1000, ship_condition=arena.WEAK), path),
                rollout.EvaluationJob(arena.ArenaMatch("Yehat", "Utwig", 1001), path, greedy=False),
                rollout.EvaluationJob(arena.ArenaMatch("Yehat", "Pkunk", 1000), path,
                                      opponent=rollout.Opponent(path, greedy=True)),
                rollout.EvaluationJob(arena.ArenaMatch("Yehat", "Vux", 1001), path, opponent=rollout.ORIGINAL),
                # A howitzer expires before its final predicted collision.
                rollout.EvaluationJob(arena.ArenaMatch("Orz", "Chenjesu", 132299,
                                                       ship_condition=arena.WEAK,
                                                       opponent_condition=arena.WEAK), None),
                rollout.EvaluationJob(arena.ArenaMatch("Pkunk", "Chmmr", 432, ship_condition=arena.WEAK), None),
                rollout.EvaluationJob(arena.ArenaMatch("Utwig", "Syreen", 11), None,
                                      opponent=rollout.Opponent(path), frame_limit=32),
            ]
            batch = native.Batch(dll, jobs)
            self.assertEqual(len(jobs), len(batch.indices))
            with batch.running(1):
                expected = [rollout.evaluate(j) for j in jobs]
                self.assertEqual([batch.fight(j) for j in jobs], expected)
                self.assertTrue(any(not r.survived_cap for r in expected))
                if native.shared_hidden(dll):
                    self.assertIn((0, 1, 2), batch.schedule(jobs, 1))
                    self.assertEqual(batch.group(jobs[:3]), expected[:3])

    def test_copy_observations_and_expert_labels_are_byte_exact(self):
        dll = identity.rollout_library()
        if dll is None:
            self.skipTest("Optional accelerator unavailable")
        from test_pilot_network import random_pilot
        with tempfile.TemporaryDirectory() as folder, self.compact_arena():
            path = str(Path(folder) / "student.npz")
            random_pilot(width=512).save(path)
            jobs = [
                rollout.CopyJob(arena.ArenaMatch("Chmmr", "Yehat", 1)),
                rollout.CopyJob(arena.ArenaMatch("Pkunk", "Chmmr", 11, ship_condition=arena.WEAK),
                                path, trainer.COPY_STUDENT_SHARE),
                rollout.CopyJob(arena.ArenaMatch("Druuge", "Shofixti", 15), path, 1.0),
            ]
            batch = native.Batch(dll, jobs)
            self.assertEqual(len(jobs), len(batch.indices))
            with batch.running(1):
                self.assertEqual(batch.schedule(jobs, 1), [(0,), (1,), (2,)])
                for j in jobs:
                    for a, b in zip(rollout.copy_rollout(j), batch.fight(j), strict=True):
                        self.assertEqual(a.shape, b.shape)
                        self.assertEqual(a.dtype, b.dtype)
                        self.assertTrue(a.tobytes() == b.tobytes(), j.match)

    @contextmanager
    def compact_arena(self):
        from src.resources import HeadlessAssetManager
        self.addCleanup(const.apply_display_settings, SimpleNamespace(
            video_frame_rate=const.VIDEO_FPS,
            ship_crosshairs=const.SHIP_CROSSHAIRS,
            show_planet_gravity_marker=const.SHOW_PLANET_GRAVITY_MARKER,
        ))
        with (
            mock.patch.object(arena, "_COMPACT_RESOURCES", HeadlessAssetManager()),
            mock.patch.object(arena, "_RESOURCES", None),
            mock.patch.object(rollout, "_LOADED", {}),
        ):
            yield

    def test_complete_fight(self):
        dll = identity.rollout_library()
        if dll is None:
            self.skipTest("Optional accelerator unavailable")
        from test_pilot_network import random_pilot
        with tempfile.TemporaryDirectory() as folder, self.compact_arena():
            path = Path(folder) / "pilot.npz"
            random_pilot(width=512).save(path)
            jobs = [replace(job(), pilot_path=str(path), record_taken=True)]
            jobs.append(replace(jobs[0], match=arena.ArenaMatch("Spathi", "Druuge", 42)))
            jobs.append(replace(jobs[0], match=arena.ArenaMatch("Supox", "Yehat", 43), opponent=rollout.ORIGINAL))
            for i, ship in enumerate(native.SHIPS):
                enemy = native.SHIPS[(i + 1) % len(native.SHIPS)]
                match = arena.ArenaMatch(ship, enemy, 131700 + i, ship_condition=arena.WEAK)
                jobs.append(replace(jobs[0], match=match, opponent=rollout.Opponent(str(path)),
                                    damage_rewards=rollout.DamageRewards(1.4, 0.25)))
                jobs.append(replace(jobs[0], match=match, opponent=rollout.ORIGINAL))
                jobs.append(replace(jobs[0], match=match, opponent=rollout.BASELINE))
            # Fire ten point-defence beams through a Kohr-Ah cloud. The
            # observation includes eight and predicts contact for the rest.
            def fixed_policy(name, actions):
                pilot = random_pilot(width=512)
                for weight, bias in pilot.layers:
                    weight.fill(0)
                    bias.fill(0)
                pilot.layers[-1][1].fill(-100)
                pilot.layers[-1][1][actions] = 0
                file = Path(folder) / f"{name}.npz"
                pilot.save(file)
                return str(file)

            jobs.append(rollout.RolloutJob(
                arena.ArenaMatch("Earthling", "KohrAh", 7960),
                fixed_policy("Earthling", [0, 12]),
                rollout.Opponent(fixed_policy("KohrAh", [12])),
                frames=8,
            ))
            # Zero-mean columns preserve the sign of zero in the half-precision
            # rows. Chmmr satellites have -0.0 expected crew damage.
            centered = Path(folder) / "centered.npz"
            pilot = random_pilot(width=512)
            replace(pilot, mean=np.zeros_like(pilot.mean), scale=np.ones_like(pilot.scale),
                    enforce_symmetry=True).save(centered)
            jobs.append(rollout.RolloutJob(
                arena.ArenaMatch("Yehat", "Chmmr", 141730), str(centered), frames=12,
            ))
            batch = native.Batch(dll, jobs)
            self.assertEqual(batch.indices, set(range(len(jobs))))
            with batch.running(1) as executor:
                for j in jobs:
                    with self.subTest(match=j.match):
                        expected = rollout.rollout(j)
                        actual = executor.submit(batch.fight, j).result()
                        for f in fields(expected):
                            a, b = getattr(actual, f.name), getattr(expected, f.name)
                            np.testing.assert_array_equal(a, b, f.name)
                            if isinstance(a, np.ndarray):
                                self.assertEqual(a.dtype, b.dtype, f.name)
                                self.assertTrue(a.tobytes() == b.tobytes(), f.name)
