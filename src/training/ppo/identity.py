"""Identify the game flown by PPO without importing the learner or Torch."""

from dataclasses import dataclass
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

import src.const as const
from . import native_manifest
from .native_manifest import sha256 as _sha256


WORKER_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
PRECISION = "python-float64/numpy-float32/trajectory-float16"


def digest(value) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _files(root):
    """Reuse directory entry metadata on Windows, including during live checks."""
    with os.scandir(root) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                if entry.name != "__pycache__":
                    yield from _files(entry.path)
            # Explorer writes folder view settings even under asset directories.
            # They are never shipped or read by the simulation.
            elif entry.is_file() and not entry.name.endswith(".pyc") and entry.name.casefold() != "desktop.ini":
                yield entry


def _game_files_stamp(root=None):
    root = Path(root or const.SOURCE_ROOT)
    rows = []
    for entry in _files(root):
        status = entry.stat()
        name = entry.path[len(str(root)) + 1:].replace(os.sep, "/")
        rows.append((name, status.st_size, status.st_mtime_ns))
    return tuple(sorted(rows))


def _tree_digests(root, tree, extra):
    code, assets = {}, {}
    for name, *_ in tree:
        target = code if name.endswith(".py") else assets
        target[name] = _sha256(root / name)
    return digest([code, [(path.name, _sha256(path)) for path in extra]]), digest(assets)


def fingerprint_files(root, extra=()):
    """Digest relative names and bytes, excluding bytecode and Explorer metadata."""
    return digest(_tree_digests(Path(root), _game_files_stamp(root), extra))


def _settings():
    import numpy as np
    import pygame

    return dict(
        backend="python", precision=PRECISION, python=sys.version, abi=sys.implementation.cache_tag,
        platform=sys.platform, machine=platform.machine(), byteorder=sys.byteorder, optimize=sys.flags.optimize,
        numpy=np.__version__, pygame=pygame.version.ver, pygame_ce=bool(getattr(pygame, "IS_CE", False)),
        sdl=list(pygame.get_sdl_version()),
        cpu=sorted(k for k, enabled in np._core._multiarray_umath.__cpu_features__.items() if enabled),
        threads={k: os.environ.get(k, "1") for k in WORKER_THREADS},
        openblas_core=os.environ.get("OPENBLAS_CORETYPE"),
    )


def _dependencies():
    """The numerical and mask implementations, including their Windows DLLs."""
    import numpy as np
    import pygame

    modules = (np._core._multiarray_umath, np.random._generator, np.random._pcg64,
               pygame.base, pygame.mask, pygame.transform, pygame.image)
    files = {m.__name__: Path(m.__file__) for m in modules}
    if sys.platform == "win32":
        base = Path(getattr(sys, "_MEIPASS", sys.base_prefix))
        python = f"python{sys.version_info.major}{sys.version_info.minor}.dll"
        files[python] = base / python
        # Frozen packages may place these libraries at the bundle root.
        for directory in (Path(pygame.__file__).parent, Path(np.__file__).parent.parent / "numpy.libs", base):
            for pattern in ("SDL*.dll", "*openblas*.dll"):
                for path in directory.glob(pattern):
                    files[path.name] = path
    return files


def _overrides():
    """A private benchmark may already have bound code outside the source tree."""
    if getattr(sys, "frozen", False):
        return {}
    from src import toroidal

    names = ("src.training.observation", "src.Battle.collisions", "src.Battle.world",
             "src.toroidal", toroidal.wrapped_delta.__module__, toroidal.wrapped_distance.__module__)
    files = {}
    for name in names:
        module = sys.modules.get(name)
        if module is not None:
            path = Path(module.__file__)
            expected = const.PROJECT_ROOT / (name.replace(".", "/") + ".py")
            if path != expected or not name.startswith("src."):
                files[name] = path
    return files


def _file_stamps(paths):
    files = {}
    for name, path in paths.items():
        status = path.stat()
        files[name] = (path, status.st_size, status.st_mtime_ns)
    return files


def _stamp(diagnostics=None):
    overrides = _overrides()
    dependencies = {**_dependencies(), **overrides}
    frozen = getattr(sys, "frozen", False)
    if frozen:
        dependencies["executable"] = Path(sys.executable)
    files = _file_stamps(dependencies)
    optional = {}
    reason = None
    if os.environ.get("STARAI_PPO_NATIVE") == "0":
        reason = "disabled by STARAI_PPO_NATIVE=0"
    elif sys.platform != "win32":
        reason = "accelerator requires Windows"
    elif overrides:
        reason = "simulation modules overridden"
    else:
        try:
            optional = _file_stamps(native_manifest.files(const.PROJECT_ROOT, frozen))
            if not optional:
                reason = "accelerator DLL or manifest missing or inaccessible"
        except OSError as error:
            reason = f"cannot inspect accelerator files ({error})"
    if reason and diagnostics is not None:
        diagnostics.append(reason)
    return _game_files_stamp(), files | optional, _settings(), sorted(overrides), frozenset(optional)


@dataclass(frozen=True)
class Game:
    fingerprint: str
    assets: str
    simulation: dict
    stamp: tuple
    fallback: str | None = None


def _bind_library(files, binaries):
    from .native import library
    dll = native_manifest.DLL
    blas, = (path for name, (path, *_) in files.items() if "openblas" in name.lower())
    return library(files[dll][0], blas, binaries[dll])


def _accelerator(files, binaries, settings, code, assets, diagnostics=None):
    manifest = native_manifest
    if manifest.MANIFEST not in files:
        return None
    try:
        info = json.loads(files[manifest.MANIFEST][0].read_text(encoding="utf-8"))
        reason = manifest.incompatibility(info, code, assets, binaries, settings, getattr(sys, "frozen", False))
        if reason is None:
            return _bind_library(files, binaries)
    except (ImportError, AttributeError, OSError, TypeError, ValueError) as error:
        reason = f"cannot load accelerator ({error})"
    if diagnostics is not None:
        diagnostics.append(reason)
    return None


@cache
def loaded() -> Game:
    # Take the stamp first so an edit during hashing also invalidates the run.
    diagnostics = []
    stamp = _stamp(diagnostics)
    tree, files, settings, names, optional = stamp
    extra = [files["executable"][0]] if "executable" in files else []
    code, assets = _tree_digests(Path(const.SOURCE_ROOT), tree, extra)
    binaries = {k: _sha256(path) for k, (path, *_) in files.items() if k != "executable" and k not in optional}
    overrides = {k: binaries.pop(k) for k in names}
    simulation = dict(settings, dependencies=binaries, overrides=overrides)
    # Windows can allow stat but deny opening a file. Hash the optional set
    # together so a failed read leaves only the required Python dependencies.
    try:
        binaries.update({k: _sha256(files[k][0]) for k in optional})
    except OSError as error:
        diagnostics.append(f"cannot read accelerator files ({error})")
    else:
        if _accelerator(files, binaries, settings, code, assets, diagnostics) is not None:
            simulation["rollout"] = "hybrid"
    if any(files[name][0].suffix != ".py" for name in names):
        simulation["backend"] = "native"
    return Game(digest([code, assets, simulation]), assets, simulation, stamp,
                diagnostics[0] if diagnostics else None)


def rollout_library():
    game = loaded()
    if game.simulation.get("rollout") != "hybrid":
        return None
    return _bind_library(game.stamp[1], game.simulation["dependencies"])


def game_fingerprint() -> str:
    return loaded().fingerprint


def game_changed() -> bool:
    game = loaded()
    try:
        return _stamp() != game.stamp
    except OSError:
        return True


def require_current():
    if game_changed():
        raise RuntimeError("The game or its simulation dependencies changed. Restart before training again.")


def check_worker(expected):
    actual = game_fingerprint()
    if actual != expected:
        raise RuntimeError(f"Fight worker loaded a different game. Expected {expected}, found {actual}.")
    require_current()
