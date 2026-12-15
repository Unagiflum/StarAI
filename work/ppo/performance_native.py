"""Build one private training extension, never the application."""

import argparse
from dataclasses import dataclass
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
from time import perf_counter
from unittest.mock import patch

from work.ppo import performance_cython as cython
from work.ppo import performance_records as records
from work.ppo.probe_environment import OUTPUT, digest, new_run
from work.ppo.training_performance import environment, write_json


NATIVE = Path(__file__).with_name("_native")
FLAGS = ["/fp:strict"]


@dataclass(frozen=True)
class Kernel:
    label: str
    reference: str
    headers: tuple[str, ...] = ("wrapped.pxi",)
    bindings: tuple[str, ...] = ()

    @property
    def reference_path(self):
        return cython.ROOT / (self.reference.replace(".", "/") + ".py")

    @property
    def name(self):
        return f"work.ppo._native._{self.label}"

    @property
    def sources(self):
        return (NATIVE / f"_{self.label}.pyx", *(NATIVE / h for h in self.headers))

    @property
    def recipe(self):
        return f"""
import json, sys
from setuptools import Extension, setup
from Cython.Build import cythonize
name, flags = json.loads(sys.argv.pop(1))
ext = Extension(name, ["_{self.label}.pyx"], extra_compile_args=flags)
setup(name="{self.label}", packages=[], ext_modules=cythonize(
    [ext], include_path=["."], build_dir="generated", annotate=True, language_level=3))
"""


GEOMETRY = Kernel("geometry", "src.toroidal")
HYPOT = Kernel("hypot", "src.toroidal", bindings=("wrapped_distance",))
SLOTS = Kernel("slots", "src.training.observation", bindings=("_write_object_slots",))
PRECISION = Kernel("precision", "src.training.observation", headers=())
MASKS = Kernel("masks", "src.Battle.collisions", bindings=("_PhysicalCellMasks", "_dispatch_masked_pairs"))
SWEEPS = Kernel("sweeps", "src.Battle.collision_geometry", bindings=("swept_overlap_positions",))
WORLD = Kernel("world", "src.Battle.world", headers=("world_methods.py",),
               bindings=("frame_snapshot", "update_objects", "remove_dead_collision_objects"))
THREATS = Kernel("threats", "src.training.baseline.threats", bindings=("threat_path", "first_contact"))
KERNELS = {k.label: k for k in (GEOMETRY, HYPOT, SLOTS, PRECISION, MASKS, SWEEPS, WORLD, THREATS)}


def toolchain(kernel):
    # Discover the same x64 target as build_ext in a normal Windows shell.
    from setuptools._distutils.ccompiler import new_compiler

    if sysconfig.get_platform() != "win-amd64" or any(os.getenv(k) for k in ("CL", "_CL_", "LINK", "_LINK_")):
        raise ValueError("Use a Windows x64 interpreter without compiler or linker overrides")
    compiler = new_compiler()
    compiler.initialize()
    return dict(python=sys.version, abi=cython.SUFFIX, platform=sysconfig.get_platform(),
                tools={k: metadata.version(k) for k in ("Cython", "setuptools", "wheel")},
                binaries={p: digest(Path(p)) for p in (compiler.cc, compiler.linker)},
                includes=type(compiler).include_dirs, compile_flags=compiler.compile_options + FLAGS,
                link_flags=compiler.ldflags_shared, recipe=hashlib.sha256(kernel.recipe.encode()).hexdigest())


def cache_key(tools, sources):
    return hashlib.sha256(json.dumps([tools, sources], sort_keys=True).encode()).hexdigest()


def dependencies(kernel):
    # Bind the game sources and array provider used by the experiment.
    import numpy as np

    deps = dict(backend=kernel.label + "-v1", numpy=np.__version__,
                constants=digest(cython.ROOT / "src/const.py"))
    if kernel in (SLOTS, PRECISION):
        deps.update(contracts=digest(cython.ROOT / "src/training/contracts.py"),
                    geometry=digest(cython.SOURCES[GEOMETRY.reference]),
                    observation=digest(cython.SOURCES[SLOTS.reference]))
    if kernel == PRECISION:
        deps.update(motion=digest(cython.ROOT / "src/Objects/object.py"))
    if kernel == MASKS:
        deps.update(spatial=digest(cython.ROOT / "src/Battle/collision_spatial_index.py"),
                    exact=digest(cython.ROOT / "src/Battle/collision_geometry.py"),
                    geometry=digest(cython.SOURCES[GEOMETRY.reference]))
    if kernel == SWEEPS:
        deps.update(geometry=digest(GEOMETRY.reference_path))
    if kernel == WORLD:
        deps.update(roles=digest(cython.ROOT / "src/collision_capabilities.py"),
                    ledger=digest(cython.ROOT / "src/training/event_ledger.py"))
    if kernel == THREATS:
        for module in ("flight", "observation_view", "ship_specs"):
            deps[module] = digest(kernel.reference_path.with_name(module + ".py"))
    return deps


def build(root, measure_rebuilds, kernel):
    manifest = records.base_manifest(root)
    start = perf_counter()
    tools = toolchain(kernel)
    tools.update(dependencies(kernel))
    command = [sys.executable, "-I", "-B", "-c", kernel.recipe, json.dumps([kernel.name, FLAGS]),
               "build_ext", "--build-lib", "lib", "--build-temp", "obj"]
    manifest.update(toolchain=tools, discovery_seconds=perf_counter() - start, compile_command=command,
                    reference=digest(kernel.reference_path), rebuilds={})
    sources = {p.name: p.read_bytes() for p in kernel.sources}
    for label in (("clean", "unchanged", "edit") if measure_rebuilds else ("clean",)):
        if label == "edit":
            # Change only a staged source. Keep the measured clean binary immutable.
            sources[kernel.sources[-1].name] += b"\n# Rebuild probe\n"
        hashes = {k: hashlib.sha256(v).hexdigest() for k, v in sources.items()}
        key = cache_key(tools, hashes)
        directory = root / key
        module = cython.binary(directory, kernel.name)
        if label != "unchanged":
            directory.mkdir()
            for name, data in sources.items():
                (directory / name).write_bytes(data)
        else:
            stamp = module.stat().st_mtime_ns
        log = root / f"{label}.log"
        with log.open("wb") as stream:
            start = perf_counter()
            subprocess.run(command, cwd=directory, stdout=stream, stderr=subprocess.STDOUT, check=True)
            seconds = perf_counter() - start
        if label == "unchanged" and module.stat().st_mtime_ns != stamp:
            raise RuntimeError("Unexpected rebuild of unchanged extension")
        row = dict(seconds=seconds, key=key, sources=hashes, log=digest(log),
                   sha256=digest(module), bytes=module.stat().st_size,
                   c=digest(directory / f"generated/_{kernel.label}.c"),
                   html=digest(directory / f"generated/_{kernel.label}.html"))
        manifest["rebuilds"][label] = row
        write_json(root / "manifest.json", manifest)
        print(label, seconds, row["sha256"], flush=True)


class NativeImports(cython.Imports):
    """Bind the selected kernel only inside a fresh measurement process."""

    def __call__(self, run):
        if (run.resolve() != run or not run.is_relative_to(OUTPUT)
                or os.environ.get("STARAI_DATA_DIR") != str(run / "data")):
            raise ValueError("Native imports require an isolated run")
        super().__call__(run)
        if GEOMETRY.name in self.paths:
            reference, native = sys.modules[GEOMETRY.reference], sys.modules[GEOMETRY.name]
            if not all(callable(getattr(native, name, None)) for name in ("wrapped_delta", "wrapped_distance", "batch")):
                raise ImportError("Incomplete geometry extension")
            reference.wrapped_delta = native.wrapped_delta
            reference.wrapped_distance = native.wrapped_distance
        for kernel in KERNELS.values():
            if not kernel.bindings or kernel.name not in self.paths:
                continue
            from src.training.ppo import identity

            native = sys.modules[kernel.name]
            bindings = {name: getattr(native, name.removeprefix("_"), None) for name in kernel.bindings}
            if not all(map(callable, bindings.values())):
                raise ImportError(f"Incomplete {kernel.label} extension")
            # The game tracks geometry bindings itself. Register this research-only
            # binding in the private process before the first game fingerprint.
            if identity.loaded.cache_info().currsize:
                raise RuntimeError(f"Game identified before {kernel.label} selection")
            overrides = identity._overrides
            identity._overrides = lambda: {**overrides(), kernel.name: self.paths[kernel.name]}
            reference = sys.modules[kernel.reference]
            owner = reference.World if kernel == WORLD else reference
            for name, function in bindings.items():
                setattr(owner, name, function)
            return


def world_python():
    """Load the very same methods as Python without requiring a compiler."""
    paths = {WORLD.reference: WORLD.reference_path, WORLD.name: NATIVE / "world_methods.py"}
    return NativeImports(paths, {name: digest(path) for name, path in paths.items()})


def threats_python():
    """Specialize constant-speed homing without adding a runtime dependency."""
    paths = {THREATS.reference: THREATS.reference_path, THREATS.name: NATIVE / "homing.py"}
    return NativeImports(paths, {name: digest(path) for name, path in paths.items()})


def imports(root, native, kernel=GEOMETRY):
    if root.resolve() != root or root.parent != OUTPUT:
        raise ValueError("Expected an isolated native build")
    info = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    tools = info["toolchain"]
    if (tools["python"], tools["abi"], tools["platform"]) != (sys.version, cython.SUFFIX, sysconfig.get_platform()):
        raise ValueError("Native build interpreter mismatch")
    row = info["rebuilds"]["clean"]
    sources = {p.name: digest(p) for p in kernel.sources}
    key = cache_key(tools, sources)
    if (row["sources"] != sources or row["key"] != key or info["reference"] != digest(kernel.reference_path)
            or any(tools.get(k) != v for k, v in dependencies(kernel).items())
            or tools["compile_flags"][-len(FLAGS):] != FLAGS
            or "/fp:fast" in tools["compile_flags"]
            or tools["recipe"] != hashlib.sha256(kernel.recipe.encode()).hexdigest()):
        raise ValueError(f"Stale {kernel.label} build")
    paths = {kernel.reference: kernel.reference_path}
    hashes = {kernel.reference: info["reference"]}
    if native:
        path = paths[kernel.name] = cython.binary(root / key, kernel.name)
        hashes[kernel.name] = row["sha256"]
        if path.resolve() != path or digest(path) != row["sha256"]:
            raise ValueError(f"Wrong {kernel.label} binary or location")
    return NativeImports(paths, hashes)


def select(run, requested, build_root, kernel=GEOMETRY):
    """Resolve once, before importing consumers. Children only receive the winner."""
    if requested == "python":
        return None, None
    if requested not in ("auto", "native"):
        raise ValueError(f"Unknown backend {requested}")
    try:
        if build_root is None:
            raise ValueError(f"No private --{kernel.label} build supplied")
        config = imports(build_root, True, kernel)
    except (KeyError, TypeError, ValueError, OSError) as error:
        reason = f"Invalid {kernel.label} build ({error})"
    else:
        try:
            config(run)
        except ImportError as error:
            reason = f"Cannot import {kernel.label} extension ({error})"
        else:
            return config, None
    if requested == "native":
        raise RuntimeError(f"Forced native backend unavailable. {reason}")
    return None, reason


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--kernel", choices=KERNELS, default="geometry")
    parser.add_argument("--measure-rebuilds", action="store_true")
    args = parser.parse_args()
    root = new_run(args.run_id)
    with patch.dict(os.environ, environment(root)), patch.object(tempfile, "tempdir", str(root)):
        build(root, args.measure_rebuilds, KERNELS[args.kernel])


if __name__ == "__main__":
    main()
