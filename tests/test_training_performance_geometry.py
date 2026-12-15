"""Exercise the current geometry bindings. Never compile or activate an extension here."""

import hashlib
import math
from pathlib import Path
import pickle
import sys
import sysconfig
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src import const, toroidal
from src.training import observation
from src.training.ppo import rollout
from work.ppo import performance_geometry as geometry
from work.ppo import performance_native as native
from work.ppo.probe_environment import digest
from work.ppo.training_performance import write_json


class GeometryTests(unittest.TestCase):
    def test_signed_ties_and_adjacent_values_on_each_axis(self):
        for size in (const.ARENA_SIZE, 13, 1.125):
            half = size / 2
            inside, outside = math.nextafter(half, 0), math.nextafter(half, math.inf)
            for d, expected in ((inside, inside), (half, half), (outside, outside - size)):
                for sign in (-1, 1):
                    end = (sign * d, -sign * d)
                    actual = toroidal.wrapped_delta((0, 0), end, size)
                    self.assertIs(type(actual), list)
                    self.assertEqual(actual, [sign * expected, -sign * expected])
                    self.assertEqual(toroidal.wrapped_distance((0, 0), end, size), math.hypot(*actual))

    def test_seams_coincidence_and_negative_midpoint_modulo(self):
        self.assertEqual(toroidal.wrapped_delta([9, 1], (1, 9), 10), [2, -2])
        self.assertEqual(toroidal.nearest_position((1, 9), [9, 1], 10), [11, -1])
        self.assertEqual(toroidal.wrapped_midpoint([1, 1], (9, 7), 10), [0, 9])
        self.assertEqual(toroidal.wrapped_distance((0, 0), (10, -10), 10), 0)
        self.assertEqual(toroidal.wrapped_delta((0, 0), (21, -21), 10), [11, -11])
        delta = toroidal.wrapped_delta((0.0, 0.0), (-0.0, 0.0))
        self.assertEqual([math.copysign(1, d) for d in delta], [-1, 1])
        delta[0] = 1
        self.assertEqual(toroidal.wrapped_delta((0, 0), (0, 0)), [0, 0])

    def test_distance_keeps_python_rounding_at_a_range_boundary(self):
        # MSVC hypot rounds this one higher on the phase 10 host.
        start = (7062.245859833075, 5846.186943880929)
        end = (5436.134088707948, 5618.74077127476)
        boundary = math.hypot(end[0] - start[0], end[1] - start[1])
        self.assertEqual(toroidal.wrapped_distance(from_position=start, to_position=end), boundary)

    def test_view_bounds_follow_both_midpoint_switches_in_time_order(self):
        half = const.ARENA_SIZE / 2
        before = [(0, 0), (half - 30, half - 10)]
        after = [(0, 0), (half + 10, half + 30)]
        x, y = half / 2 - 5, half / 2 + 5
        self.assertEqual(toroidal.swept_view_bounds(before, after),
                         [(point, half + 20, half + 20) for point in ([x, y], [x, y + half], [x + half, y + half])])


class GeometryRunnerTests(unittest.TestCase):
    def test_trace_freezes_positions_and_uses_the_sort_key_name(self):
        item = SimpleNamespace(position=[1.0, 2.0], obj=object(), name="", player_sort=1)
        original = observation._nearest_objects

        def fly(job):
            selection = observation._nearest_objects((0, 0), [item], 1)
            item.position[0] = 4
            return selection[0][1]

        with (patch.object(rollout, "rollout", fly),
              patch.object(geometry.records, "fight_record", side_effect=lambda job, fight: fight)):
            groups, delta = geometry.capture(None)
        self.assertEqual(groups, [((0, 0), [((1.0, 2.0), "object", 1)], 1)])
        self.assertEqual(delta, [1, 2])
        self.assertIs(observation._nearest_objects, original)

    def build_fixture(self, kernel=native.GEOMETRY):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(native, "OUTPUT", root))
        build = root / "private"
        build.mkdir()
        tools = dict(**native.dependencies(kernel), python=sys.version, abi=native.cython.SUFFIX,
                     platform=sysconfig.get_platform(), compile_flags=native.FLAGS,
                     recipe=hashlib.sha256(kernel.recipe.encode()).hexdigest())
        sources = {p.name: digest(p) for p in kernel.sources}
        key = native.cache_key(tools, sources)
        binary = native.cython.binary(build / key, kernel.name)
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b"test bytes only")
        row = dict(sources=sources, key=key, sha256=digest(binary))
        info = dict(toolchain=tools, rebuilds=dict(clean=row), reference=digest(kernel.reference_path))
        write_json(build / "manifest.json", info)
        return build, info, binary

    def test_build_identity_and_spawn_configuration_without_a_compiler(self):
        build, info, binary = self.build_fixture()
        tools = info["toolchain"]
        row = info["rebuilds"]["clean"]
        sources, key = row["sources"], row["key"]
        control = native.imports(build, False)
        self.assertEqual(set(control.paths), {native.GEOMETRY.reference})
        config = pickle.loads(pickle.dumps(native.imports(build, True)))
        self.assertEqual(config.paths[native.GEOMETRY.name], binary)
        self.assertEqual(config.hashes[native.GEOMETRY.name], digest(binary))
        with self.assertRaisesRegex(ValueError, "isolated"):
            config(build.parent.parent)
        for field in ("platform", "abi", "compile_flags", "binaries", "backend", "numpy", "constants"):
            with patch.dict(tools, {field: ["changed"]}):
                self.assertNotEqual(native.cache_key(tools, sources), key)
                write_json(build / "manifest.json", info)
                with self.assertRaises(ValueError):
                    native.imports(build, True)
        for name in sources:
            with patch.dict(sources, {name: "changed"}):
                self.assertNotEqual(native.cache_key(tools, sources), key)
                write_json(build / "manifest.json", info)
                with self.assertRaisesRegex(ValueError, "Stale"):
                    native.imports(build, True)

    def test_slot_build_checks_schema_dependencies_and_cannot_substitute_for_geometry(self):
        kernel = native.SLOTS
        build, info, binary = self.build_fixture(kernel)
        config = pickle.loads(pickle.dumps(native.imports(build, True, kernel)))
        self.assertEqual(config.paths, {kernel.name: binary, kernel.reference: native.cython.SOURCES[kernel.reference]})
        with self.assertRaisesRegex(ValueError, "Stale geometry"):
            native.imports(build, True)
        for field in ("contracts", "observation", "geometry"):
            with patch.dict(info["toolchain"], {field: "changed"}):
                row = info["rebuilds"]["clean"]
                row["key"] = native.cache_key(info["toolchain"], row["sources"])
                write_json(build / "manifest.json", info)
                with self.assertRaisesRegex(ValueError, "Stale slots"):
                    native.imports(build, True, kernel)

    def test_mask_build_binds_spatial_index_and_exact_geometry(self):
        kernel = native.MASKS
        build, info, binary = self.build_fixture(kernel)
        config = pickle.loads(pickle.dumps(native.imports(build, True, kernel)))
        self.assertEqual(config.paths[kernel.name], binary)
        for field in ("spatial", "exact", "geometry"):
            with patch.dict(info["toolchain"], {field: "changed"}):
                row = info["rebuilds"]["clean"]
                row["key"] = native.cache_key(info["toolchain"], row["sources"])
                write_json(build / "manifest.json", info)
                with self.assertRaisesRegex(ValueError, "Stale masks"):
                    native.imports(build, True, kernel)

    def test_world_variants_share_implementation_and_check_role_and_ledger_sources(self):
        kernel = native.WORLD
        build, info, binary = self.build_fixture(kernel)
        pure = pickle.loads(pickle.dumps(native.world_python()))
        compiled = pickle.loads(pickle.dumps(native.imports(build, True, kernel)))
        self.assertEqual(compiled.paths[kernel.name], binary)
        self.assertEqual(pure.hashes[kernel.name], info["rebuilds"]["clean"]["sources"]["world_methods.py"])
        self.assertEqual(compiled.hashes[kernel.reference], pure.hashes[kernel.reference])
        for field in ("roles", "ledger"):
            with patch.dict(info["toolchain"], {field: "changed"}):
                row = info["rebuilds"]["clean"]
                row["key"] = native.cache_key(info["toolchain"], row["sources"])
                write_json(build / "manifest.json", info)
                with self.assertRaisesRegex(ValueError, "Stale world"):
                    native.imports(build, True, kernel)

    def test_threat_build_binds_flight_observation_and_ship_parameters(self):
        kernel = native.THREATS
        build, info, binary = self.build_fixture(kernel)
        config = pickle.loads(pickle.dumps(native.imports(build, True, kernel)))
        self.assertEqual(config.paths[kernel.name], binary)
        pure = pickle.loads(pickle.dumps(native.threats_python()))
        self.assertEqual(pure.hashes[kernel.reference], config.hashes[kernel.reference])
        self.assertEqual(pure.paths[kernel.name].name, "homing.py")
        for module in ("flight", "observation_view", "ship_specs"):
            with patch.dict(info["toolchain"], {module: "changed"}):
                row = info["rebuilds"]["clean"]
                row["key"] = native.cache_key(info["toolchain"], row["sources"])
                write_json(build / "manifest.json", info)
                with self.assertRaisesRegex(ValueError, "Stale threats"):
                    native.imports(build, True, kernel)

    def test_sweep_build_requires_matching_exact_and_wrapped_geometry(self):
        kernel = native.SWEEPS
        build, info, binary = self.build_fixture(kernel)
        config = pickle.loads(pickle.dumps(native.imports(build, True, kernel)))
        self.assertEqual(config.paths[kernel.name], binary)
        self.assertEqual(config.paths[kernel.reference], const.SOURCE_ROOT / "Battle/collision_geometry.py")
        with patch.dict(info["toolchain"], geometry="changed"):
            row = info["rebuilds"]["clean"]
            row["key"] = native.cache_key(info["toolchain"], row["sources"])
            write_json(build / "manifest.json", info)
            with self.assertRaisesRegex(ValueError, "Stale sweeps"):
                native.imports(build, True, kernel)
        info["reference"] = "changed"
        write_json(build / "manifest.json", info)
        with self.assertRaisesRegex(ValueError, "Stale sweeps"):
            native.imports(build, True, kernel)

    def test_missing_damaged_or_stale_build_falls_back_only_in_auto(self):
        build, info, binary = self.build_fixture()

        def unavailable(reason):
            with self.assertRaisesRegex(RuntimeError, "Forced native backend unavailable"):
                native.select(build.parent, "native", build)
            selection, why = native.select(build.parent, "auto", build)
            self.assertIsNone(selection)
            self.assertIn(reason, why)

        with patch.object(native.NativeImports, "__call__") as activate:
            binary.write_bytes(b"changed")
            unavailable("Wrong geometry binary")
            binary.unlink()
            unavailable(binary.name)
            info["reference"] = "stale"
            write_json(build / "manifest.json", info)
            unavailable("Stale")
            (build / "manifest.json").write_text("{}")
            unavailable("toolchain")
            self.assertEqual(native.select(build.parent, "python", build), (None, None))
            self.assertIn("No private", native.select(build.parent, "auto", None)[1])
            activate.assert_not_called()

    def test_auto_resolves_once_and_does_not_hide_selected_failures(self):
        config = Mock()
        with patch.object(native, "imports", return_value=config) as find:
            selected, reason = native.select("parent", "auto", "build")
            self.assertIsNone(reason)
            self.assertIs(selected, config)
            config.assert_called_once_with("parent")
            config.side_effect = RuntimeError("changed in child")
            with self.assertRaisesRegex(RuntimeError, "changed in child"):
                selected("worker")
            find.assert_called_once_with("build", True, native.GEOMETRY)
            config.side_effect = ImportError("cannot load DLL")
            self.assertIn("cannot load DLL", native.select("parent", "auto", "build")[1])
            with self.assertRaisesRegex(RuntimeError, "cannot load DLL"):
                native.select("parent", "native", "build")


# Additional checks only in a process explicitly configured by the private runner.
if native.WORLD.name in sys.modules:
    class PrivateWorldTests(unittest.TestCase):
        def test_world_class_and_fingerprint_use_selected_methods(self):
            from src.Battle.world import World
            from src.training.ppo import identity

            module = sys.modules[native.WORLD.name]
            for name in native.WORLD.bindings:
                self.assertIs(getattr(World, name), getattr(module, name))
            self.assertEqual(identity._overrides()[native.WORLD.name], Path(module.__file__))


if native.SWEEPS.name in sys.modules:
    class NativeSweepTests(unittest.TestCase):
        def test_geometry_and_response_use_the_same_kernel(self):
            from src.Battle import collision_geometry, collision_responses
            from src.training.ppo import identity

            sweep = sys.modules[native.SWEEPS.name].swept_overlap_positions
            self.assertIs(collision_geometry.swept_overlap_positions, sweep)
            self.assertIs(collision_responses.swept_overlap_positions, sweep)
            self.assertIn(native.SWEEPS.name, identity._overrides())


if native.MASKS.name in sys.modules:
    class NativeMaskTests(unittest.TestCase):
        def test_selected_both_bindings_and_decline_unsupported_grid_sizes(self):
            from src.Battle import collision_spatial_index as grid, collisions
            from src.training.ppo import identity

            ext = sys.modules[native.MASKS.name]
            self.assertIs(collisions._PhysicalCellMasks, ext.PhysicalCellMasks)
            self.assertIs(collisions._dispatch_masked_pairs, ext.dispatch_masked_pairs)
            self.assertIn(native.MASKS.name, identity._overrides())
            for count in (0, 1, 62, 64, 65):
                with patch.object(grid, "_AXIS_COUNT", count):
                    self.assertIsNone(ext.PhysicalCellMasks.from_groups({}, {}))


if native.GEOMETRY.name in sys.modules:
    extension = sys.modules[native.GEOMETRY.name]

    class NativeGeometryTests(unittest.TestCase):
        def test_bindings_and_read_only_batch_against_python_arithmetic(self):
            self.assertIs(observation.wrapped_delta, extension.wrapped_delta)
            self.assertIs(toroidal.wrapped_distance, extension.wrapped_distance)
            pairs = np.random.default_rng(131700).random((1000, 4)) * 10
            pairs[:4] = [[0, 0, 5, -5], [9, 2, 1, 9], [2, 2, 2, 2], [0, 0, -0.0, 0.0]]
            pairs.flags.writeable = False

            def wrap(d):
                return d + 10 if d < -5 else d - 10 if d > 5 else d

            expected = [[wrap(c - a), wrap(d - b)] for a, b, c, d in pairs.tolist()]
            actual = extension.batch(pairs, 10)
            self.assertEqual(actual.tobytes(), np.asarray(expected).tobytes())
            lengths = extension.batch(pairs, 10, distances=True)
            self.assertEqual(lengths.tolist(), [math.hypot(*delta) for delta in expected])
            self.assertEqual(extension.batch(pairs[:0]).shape, (0, 2))
            self.assertFalse(np.shares_memory(actual, pairs))

        def test_malformed_buffers_sizes_and_nonfinite_coordinates_raise(self):
            for value in (None, np.zeros(4), np.zeros((1, 3)), np.zeros((2, 4), np.float32),
                          np.zeros((2, 8))[:, ::2], np.full((2, 4), math.nan)):
                with self.assertRaises((TypeError, ValueError)):
                    extension.batch(value)
            for size in (0, -1, math.inf, math.nan):
                with self.assertRaises(ValueError):
                    extension.batch(np.zeros((0, 4)), size)
                with self.assertRaises(ValueError):
                    toroidal.wrapped_delta([0, 0], [0, 0], size)
            for value in (None, [], [0], [0, math.inf], ["x", 0]):
                with self.assertRaises((IndexError, TypeError, ValueError)):
                    toroidal.wrapped_distance([0, 0], value)
