"""Build only the private wrapped geometry extension, never the application."""

import argparse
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


NAME = "work.ppo._native._geometry"
REFERENCE = "src.toroidal"
NATIVE = Path(__file__).with_name("_native")
SOURCES = (NATIVE / "_geometry.pyx", NATIVE / "wrapped.pxi")
FLAGS = ["/fp:strict"]
BACKEND_VERSION = "geometry-v1"
COMPILE = """
import json, sys
from setuptools import Extension, setup
from Cython.Build import cythonize
name, flags = json.loads(sys.argv.pop(1))
ext = Extension(name, ["_geometry.pyx"], extra_compile_args=flags)
setup(name="geometry", packages=[], ext_modules=cythonize(
    [ext], include_path=["."], build_dir="generated", annotate=True, language_level=3))
"""


def toolchain():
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
                link_flags=compiler.ldflags_shared, recipe=hashlib.sha256(COMPILE.encode()).hexdigest())


def cache_key(tools, sources):
    return hashlib.sha256(json.dumps([tools, sources], sort_keys=True).encode()).hexdigest()


def dependencies():
    # The extension imports NumPy and reads ARENA_SIZE at module initialization.
    import numpy as np

    return dict(backend=BACKEND_VERSION, numpy=np.__version__,
                constants=digest(cython.ROOT / "src/const.py"))


def build(root, measure_rebuilds):
    manifest = records.base_manifest(root)
    start = perf_counter()
    tools = toolchain()
    tools.update(dependencies())
    command = [sys.executable, "-I", "-B", "-c", COMPILE, json.dumps([NAME, FLAGS]),
               "build_ext", "--build-lib", "lib", "--build-temp", "obj"]
    manifest.update(toolchain=tools, discovery_seconds=perf_counter() - start, compile_command=command,
                    reference=digest(cython.SOURCES[REFERENCE]), rebuilds={})
    sources = {p.name: p.read_bytes() for p in SOURCES}
    for label in (("clean", "unchanged", "edit") if measure_rebuilds else ("clean",)):
        if label == "edit":
            # Change only a staged header. Keep the measured clean binary immutable.
            sources["wrapped.pxi"] += b"\n# Rebuild probe\n"
        hashes = {k: hashlib.sha256(v).hexdigest() for k, v in sources.items()}
        key = cache_key(tools, hashes)
        directory = root / key
        module = cython.binary(directory, NAME)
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
                   c=digest(directory / "generated/_geometry.c"),
                   html=digest(directory / "generated/_geometry.html"))
        manifest["rebuilds"][label] = row
        write_json(root / "manifest.json", manifest)
        print(label, seconds, row["sha256"], flush=True)


class GeometryImports(cython.Imports):
    """Install both functions before any consumer binds its from-imports."""

    def __call__(self, run):
        if (run.resolve() != run or not run.is_relative_to(OUTPUT)
                or os.environ.get("STARAI_DATA_DIR") != str(run / "data")):
            raise ValueError("Geometry imports require an isolated run")
        super().__call__(run)
        if NAME in self.paths:
            reference, native = sys.modules[REFERENCE], sys.modules[NAME]
            if not all(callable(getattr(native, name, None)) for name in ("wrapped_delta", "wrapped_distance", "batch")):
                raise ImportError("Incomplete geometry extension")
            reference.wrapped_delta = native.wrapped_delta
            reference.wrapped_distance = native.wrapped_distance


def imports(root, native):
    if root.resolve() != root or root.parent != OUTPUT:
        raise ValueError("Expected an isolated native build")
    info = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    tools = info["toolchain"]
    if (tools["python"], tools["abi"], tools["platform"]) != (sys.version, cython.SUFFIX, sysconfig.get_platform()):
        raise ValueError("Native build interpreter mismatch")
    row = info["rebuilds"]["clean"]
    sources = {p.name: digest(p) for p in SOURCES}
    key = cache_key(tools, sources)
    if (row["sources"] != sources or row["key"] != key or info["reference"] != digest(cython.SOURCES[REFERENCE])
            or any(tools.get(k) != v for k, v in dependencies().items())
            or tools["compile_flags"][-len(FLAGS):] != FLAGS
            or "/fp:fast" in tools["compile_flags"]
            or tools["recipe"] != hashlib.sha256(COMPILE.encode()).hexdigest()):
        raise ValueError("Stale geometry build")
    paths = {REFERENCE: cython.SOURCES[REFERENCE]}
    hashes = {REFERENCE: info["reference"]}
    if native:
        paths[NAME] = cython.binary(root / key, NAME)
        hashes[NAME] = row["sha256"]
        if paths[NAME].resolve() != paths[NAME] or digest(paths[NAME]) != hashes[NAME]:
            raise ValueError("Wrong geometry binary or location")
    return GeometryImports(paths, hashes)


def select(run, requested, build_root):
    """Resolve once, before importing consumers. Children only receive the winner."""
    if requested == "python":
        return None, None
    if requested not in ("auto", "native"):
        raise ValueError(f"Unknown backend {requested}")
    try:
        if build_root is None:
            raise ValueError("No private --geometry build supplied")
        config = imports(build_root, True)
    except (KeyError, TypeError, ValueError, OSError) as error:
        reason = f"Invalid geometry build ({error})"
    else:
        try:
            config(run)
        except ImportError as error:
            reason = f"Cannot import geometry extension ({error})"
        else:
            return config, None
    if requested == "native":
        raise RuntimeError(f"Forced native backend unavailable. {reason}")
    return None, reason


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--measure-rebuilds", action="store_true")
    args = parser.parse_args()
    root = new_run(args.run_id)
    with patch.dict(os.environ, environment(root)), patch.object(tempfile, "tempdir", str(root)):
        build(root, args.measure_rebuilds)


if __name__ == "__main__":
    main()
