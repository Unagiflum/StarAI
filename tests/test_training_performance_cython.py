"""Source-only tests for the disposable module and comparison runners."""

import json
from pathlib import Path
import pickle
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from work.ppo import performance_compare as compare
from work.ppo import performance_cython as cython
from work.ppo.probe_environment import digest
from work.ppo.training_performance import write_json


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(cython, "OUTPUT", self.root))
        self.build = self.root / "build"
        self.build.mkdir()
        self.manifest = dict(abi=cython.SUFFIX, python=sys.version, extensions={
            name: dict(source=digest(path), sha256="binary-" + name)
            for name, path in cython.SOURCES.items()
        })
        write_json(self.build / "manifest.json", self.manifest)

    def test_single_and_combined_choices_survive_spawn_serialization(self):
        for variant in ("python", "world", "collisions", "observation", "toroidal", "all"):
            config = pickle.loads(pickle.dumps(cython.imports(self.build, variant)))
            for name, source in cython.SOURCES.items():
                compiled = variant in ("all", source.stem)
                path = config.paths[name]
                if compiled:
                    self.assertTrue(path.is_relative_to(self.build / "lib"))
                    self.assertTrue(path.name.endswith(cython.SUFFIX))
                    self.assertEqual(config.hashes[name], "binary-" + name)
                else:
                    self.assertEqual(path, source)
                    self.assertEqual(config.hashes[name], digest(source))
                self.assertEqual(config.find_spec(name, None).origin, str(path))
            self.assertIsNone(config.find_spec("src.const", None))

    def test_prediction_comparisons_select_the_intended_trainee_and_both_candidates(self):
        for panel, extra, ship in (("mixed", ["--ship", "Orz"], "Orz"), ("mixed", [], "Yehat"),
                                   ("empty", [], "Yehat")):
            argv = ["compare", "--run-id", "test", "--panel", panel, "--fixtures", str(self.root),
                    "--threats", str(self.build), *extra]
            with (patch.object(sys, "argv", argv), patch.object(compare, "compare") as run,
                  patch.object(compare, "new_run", return_value=self.root / (panel + ship))):
                compare.main()
            args = run.call_args.args[1]
            self.assertEqual((args.panel, args.ship), (panel, ship))
            self.assertEqual(args.variants, ["homing", "threats"])

    def test_rejects_wrong_build_directory_abi_and_source_before_import(self):
        with self.assertRaisesRegex(ValueError, "private"):
            cython.imports(self.root, "all")
        with patch.dict(self.manifest, abi="different"):
            write_json(self.build / "manifest.json", self.manifest)
            with self.assertRaisesRegex(ValueError, "interpreter"):
                cython.imports(self.build, "world")
        self.manifest["extensions"]["src.toroidal"]["source"] = "changed"
        write_json(self.build / "manifest.json", self.manifest)
        with self.assertRaisesRegex(ValueError, "Stale"):
            cython.imports(self.build, "all")

    def test_python_comparison_snapshots_only_the_private_encoder(self):
        source = self.root / "candidate.py"
        source.write_bytes(b"original")
        with patch.object(compare, "OUTPUT", self.build), self.assertRaisesRegex(ValueError, "private"):
            compare.observation_config(self.build, source)
        with patch.object(compare, "OUTPUT", self.root):
            config = compare.observation_config(self.build, source)
        source.write_bytes(b"modified")
        name = "src.training.observation"
        self.assertEqual(config.paths[name].read_bytes(), b"original")
        self.assertEqual(config.hashes[name], digest(config.paths[name]))
        self.assertEqual(config.paths, {**cython.SOURCES, name: self.build / "observation.py"})

    def test_arena_snapshots_are_private_and_checked_before_import(self):
        source = self.root / "arena.py"
        source.write_bytes(b"original")
        with patch.object(compare, "OUTPUT", self.build), self.assertRaisesRegex(ValueError, "private"):
            compare.arena_config(self.build, source)
        with patch.object(compare, "OUTPUT", self.root):
            config = pickle.loads(pickle.dumps(compare.arena_config(self.build, source)))
        source.write_bytes(b"changed")
        path = self.build / "arena.py"
        self.assertEqual(config.paths, {"src.training.baseline.arena": path})
        self.assertEqual(path.read_bytes(), b"original")
        self.assertEqual(config.hashes[compare.ARENA], digest(path))
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "before import"):
            config(self.root)

    def test_same_bytes_at_wrong_origin_and_changed_bytes_are_both_rejected(self):
        path = self.root / "module.py"
        other = self.root / "other.py"
        path.write_bytes(b"original")
        other.write_bytes(path.read_bytes())
        config = cython.Imports({"example": path}, {"example": digest(path)})
        modules = {"example": SimpleNamespace(__file__=str(path))}
        config.check(modules)
        with self.assertRaisesRegex(RuntimeError, "origin"):
            config.check({"example": SimpleNamespace(__file__=str(other))})
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "before import"):
            config(self.root)
        self.assertNotIn(config, sys.meta_path)

    def test_all_warmed_workers_must_match_parent(self):
        parent = dict(paths={"module": "one"}, sha256={"module": "abc"}, pid=10)
        write_json(self.root / "imports.json", parent)
        directory = self.root / "repeat-1"
        for pid in (12, 13):
            child = directory / str(pid)
            child.mkdir(parents=True)
            write_json(child / "imports.json", dict(parent, pid=pid))
        write_json(directory / "startup.json", dict(workers=[dict(pid=12), dict(pid=13)], cold_seconds=2))
        self.assertEqual(compare.verify_workers(self.root, 2), 2)
        with self.assertRaisesRegex(RuntimeError, "Missing"):
            compare.verify_workers(self.root, 3)
        write_json(directory / "13/imports.json", dict(parent, pid=13, sha256={"module": "def"}))
        with self.assertRaisesRegex(RuntimeError, "Worker 13"):
            compare.verify_workers(self.root, 2)

    def test_screen_matches_ordered_work_and_replay_independently_of_elapsed_time(self):
        self.enterContext(patch.object(compare, "verify_workers", return_value=1))
        manifest = dict(ships=["Yehat", "Orz"], source={}, packages={}, game_and_assets="game",
                        assets_sha256="assets", simulation={"overrides": {}, "numpy": "version"},
                        inputs_sha256="fixture", jobs=[1, 2])
        write_json(self.root / "manifest.json", manifest)
        write_json(self.root / "replay.json", "result")

        def collect(ships, seconds):
            rows = [json.dumps(dict(ship=ship, seconds=seconds)) for ship in ships]
            (self.root / "runs.jsonl").write_text("\n".join(rows), encoding="utf-8")
            return compare.collect(self.root, SimpleNamespace(workers=1))

        ships = manifest["ships"]
        first = collect(ships, 3)
        self.assertEqual(first["seconds"], 6)
        self.assertEqual(first["signature"], collect(ships, 4)["signature"])
        simulation = dict(manifest["simulation"], overrides={"geometry": "binary"})
        write_json(self.root / "manifest.json", dict(manifest, simulation=simulation, game_and_assets="trial"))
        trial = collect(ships, 4)
        self.assertEqual(first["signature"], trial["signature"])
        self.assertNotEqual(first["game"], trial["game"])
        simulation["numpy"] = "other"
        write_json(self.root / "manifest.json", dict(manifest, simulation=simulation))
        self.assertNotEqual(first["signature"], collect(ships, 4)["signature"])
        with self.assertRaisesRegex(RuntimeError, "reordered"):
            collect(ships[::-1], 3)
        write_json(self.root / "manifest.json", dict(manifest, jobs=[2, 1]))
        self.assertNotEqual(first["signature"], collect(ships, 3)["signature"])
        write_json(self.root / "manifest.json", manifest)
        write_json(self.root / "replay.json", "different")
        self.assertNotEqual(first["signature"], collect(ships, 3)["signature"])
