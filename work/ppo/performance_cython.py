"""Compile disposable, unmodified phase 8 modules. Never imported by the game."""

import argparse
from dataclasses import dataclass
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from time import perf_counter
from unittest.mock import patch

from work.ppo import performance_records as records
from work.ppo.performance_profile import MODULES
from work.ppo.probe_environment import OUTPUT, ROOT, digest, new_run
from work.ppo.training_performance import environment, write_json


SOURCES = {"src." + path[:-3].replace("/", "."): ROOT / "src" / path for path in MODULES}
VARIANTS = {path.stem: (name,) for name, path in SOURCES.items()}
VARIANTS.update(all=tuple(SOURCES), python=())
SUFFIX = sysconfig.get_config_var("EXT_SUFFIX")

# Run in a fresh interpreter with the private build directory as cwd.
COMPILE = """
import json, sys
from setuptools import Extension, setup
from Cython.Build import cythonize
modules = [Extension(name, [path]) for name, path in json.loads(sys.argv.pop(1)).items()]
setup(name='phase8', packages=[], ext_modules=cythonize(
    modules, build_dir='generated', annotate=True,
    compiler_directives={'language_level': 3, 'annotation_typing': False},
))
"""


def binary(root, name):
    return root / "lib" / (name.replace(".", "/") + SUFFIX)


def build(root):
    """Time fresh setuptools invocations, including discovery, Cython and linking."""
    sources = {}
    for name, source in SOURCES.items():
        path = Path("stage") / source.relative_to(ROOT / "src")
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, root / path)
        sources[name] = path.as_posix()

    manifest = records.base_manifest(root)
    command = [sys.executable, "-I", "-B", "-c", COMPILE, json.dumps(sources),
               "build_ext", "--build-lib", "lib", "--build-temp", "obj"]
    manifest.update(compile_command=command, staged=sources, rebuilds={})
    write_json(root / "manifest.json", manifest)
    previous = {}
    touched = "src.toroidal"
    for label, expected in (("clean", set(sources)), ("unchanged", set()), ("one", {touched})):
        if label == "one":
            (root / sources[touched]).touch()
        with (root / f"{label}.log").open("wb") as log:
            start = perf_counter()
            subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
            seconds = perf_counter() - start
        stamps = {name: binary(root, name).stat().st_mtime_ns for name in sources}
        changed = [name for name in stamps if previous.get(name) != stamps[name]]
        manifest["rebuilds"][label] = dict(seconds=seconds, rebuilt=changed)
        write_json(root / "manifest.json", manifest)
        print(label, seconds, changed, flush=True)
        if set(changed) != expected:
            raise RuntimeError(f"Unexpected rebuild, inspect {label}.log")
        previous = stamps

    extensions = {}
    for name, path in sources.items():
        source = digest(root / path)
        if source != manifest["source"]["files"][SOURCES[name].relative_to(ROOT).as_posix()]:
            raise RuntimeError(f"Source changed during compilation of {name}")
        generated = root / "generated" / path
        module = binary(root, name)
        extensions[name] = dict(source=source, sha256=digest(module), bytes=module.stat().st_size,
                                c=digest(generated.with_suffix(".c")), html=digest(generated.with_suffix(".html")))
    manifest.update(extensions=extensions, flags_log_sha256=digest(root / "clean.log"))
    write_json(root / "manifest.json", manifest)


@dataclass
class Imports:
    """Picklable, process-local import choices, installed before any game imports."""

    paths: dict
    hashes: dict

    def find_spec(self, fullname, path, target=None):
        if fullname in self.paths:
            return importlib.util.spec_from_file_location(fullname, self.paths[fullname])

    def check(self, modules):
        for name, path in self.paths.items():
            if Path(modules[name].__file__).resolve() != path or digest(path) != self.hashes[name]:
                raise RuntimeError(f"Unexpected module origin or content for {name}")

    def __call__(self, run):
        for name, path in self.paths.items():
            if name in sys.modules or path.resolve() != path or digest(path) != self.hashes[name]:
                raise RuntimeError(f"Already loaded or changed before import: {name}")
        sys.meta_path.insert(0, self)
        try:
            for name in self.paths:
                importlib.import_module(name)
        finally:
            sys.meta_path.remove(self)
        self.check(sys.modules)
        from src import const
        if const.SOURCE_ROOT != ROOT / "src":
            raise RuntimeError("Expected real source assets")
        write_json(run / "imports.json", dict(pid=os.getpid(), sha256=self.hashes,
                                              paths={k: str(v) for k, v in self.paths.items()}))


def imports(build_root, variant):
    if build_root.resolve() != build_root or build_root.parent != OUTPUT:
        raise ValueError("Use a private phase 8 build directory")
    manifest = json.loads((build_root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["abi"] != SUFFIX or manifest["python"] != sys.version:
        raise ValueError("Build interpreter mismatch")
    paths, hashes = {}, {}
    for name, source in SOURCES.items():
        extension = manifest["extensions"][name]
        if digest(source) != extension["source"]:
            raise ValueError(f"Stale build for {name}")
        compiled = name in VARIANTS[variant]
        paths[name] = binary(build_root, name) if compiled else source
        hashes[name] = extension["sha256" if compiled else "source"]
    return Imports(paths, hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    root = new_run(args.run_id)
    with patch.dict(os.environ, environment(root)), patch.object(tempfile, "tempdir", str(root)):
        build(root)


if __name__ == "__main__":
    main()
