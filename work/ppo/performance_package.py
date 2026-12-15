"""Scheduled Windows verification against existing dist folders and ZIPs only.

Run as a module from the repository root. The frozen processes get the
measurement scripts, never the checkout's src or the host site-packages.
"""

import argparse
from contextlib import contextmanager
import hashlib
import json
import multiprocessing
from multiprocessing import spawn
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
import traceback
from unittest.mock import patch
import zipfile

from work.ppo import performance_learning as learning, performance_records as records
from work.ppo.probe_environment import ROOT, new_run
from work.ppo.training_performance import THREADS, check_paths, environment, write_json


FLAVORS = {"plain": "StarAI", "cpu": "StarAI_CPUAI", "cuda": "StarAI_Train"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_zip(folder, archive):
    """Compare all archived names and contents without extracting any files."""
    entries = {}
    for path in folder.rglob("*"):
        if path.is_symlink() or path.is_junction():
            raise ValueError(f"Unexpected link {path}")
        name = path.relative_to(folder.parent).as_posix()
        entries[name + ("/" if path.is_dir() else "")] = path
    entries[folder.name + "/"] = folder
    with zipfile.ZipFile(archive) as bundle:
        if len(bundle.namelist()) != len(entries) or set(bundle.namelist()) != entries.keys():
            raise ValueError(f"Missing, duplicate or extra ZIP entries in {archive}")
        sizes = []
        for item in bundle.infolist():
            if item.is_dir():
                continue
            with bundle.open(item) as data:
                if hashlib.file_digest(data, "sha256").hexdigest() != sha256(entries[item.filename]):
                    raise ValueError(f"ZIP content differs for {item.filename}")
            sizes.append(item.file_size)

    return len(sizes), sum(sizes)


def check_modules(internal, modules, device):
    roots = {name.split(".")[0] for name in modules}
    if roots.intersection(("work", "Cython", "pyximport", "numba")) or list((internal / "src").rglob("*.pyd")):
        raise ValueError("Private experiment in release")
    if device == "plain":
        if roots.intersection(("torch", "numpy")) or any((internal / n).exists() for n in ("torch", "numpy", "pilots")):
            raise ValueError("Unexpected AI dependency or pilots")
    elif not {"torch", "numpy", "src.training.ppo.service", "src.training.ppo.trainer"} <= modules.keys():
        raise ValueError("Missing AI import")


def inventory(exe, device):
    from PyInstaller.archive.readers import CArchiveReader

    folder = exe.parent
    archive = folder.with_name(folder.name + "-windows-x64.zip")
    count, size = check_zip(folder, archive)
    internal = folder / "_internal"
    for name in ("LICENSE", "NOTICE.md", "LICENSES", "base_library.zip"):
        if not (internal / name).exists():
            raise ValueError(f"Missing {name}")
    modules = CArchiveReader(str(exe)).open_embedded_archive("PYZ.pyz").toc
    check_modules(internal, modules, device)
    return dict(files=count, bytes=size, exe=sha256(exe), zip_sha256=sha256(archive),
                zip_bytes=archive.stat().st_size, modules=len(modules))


def pilots(exe):
    from src.training import contracts, release_pilots
    from src.training.model_registry import model_paths

    directory = exe.parent / "_internal/pilots/release"
    manifest = directory / release_pilots.MANIFEST_FILE
    selection = read(manifest)
    if any(selection[k] != v for k, v in release_pilots.comparison_identity().items()):
        raise ValueError("Selection does not match source")
    choices = list(selection["coded"])
    files = {manifest}
    for row in selection["pilots"]:
        ship = row["ship"]
        weights, metadata = model_paths(directory, ship)
        info = read(metadata)
        if (sha256(weights) != row["sha256"] or weights.stat().st_size != row["size"]
                or info["ship"] != ship or release_pilots.unreleasable(info) is not None):
            raise ValueError(f"Invalid Default pilot for {ship}")
        choices.append(ship)
        files.update((weights, metadata))
    if sorted(choices) != sorted(contracts.SHIP_TYPE_CATALOG_ORDER) or set(directory.iterdir()) != files:
        raise ValueError("Default choices or files differ from manifest")
    return dict(sha256=sha256(manifest), coded=len(selection["coded"]), pilots=len(selection["pilots"]))


def smoke(exe, root):
    env = {**os.environ, **environment(root)}
    start = perf_counter()
    result = subprocess.run([exe, "--smoke-test", f"--release={exe.stem}"], env=env, cwd=root, timeout=180,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    elapsed = perf_counter() - start
    error = root / "data/smoke-test-error.log"
    if error.exists() or result.returncode:
        raise RuntimeError(error.read_text(encoding="utf-8") if error.exists() else result.returncode)
    return elapsed


@contextmanager
def packaged_pool(root, count):
    """Use the normal packaged initializer. The launcher already imported src.const."""
    from src.training.ppo import trainer

    with trainer.open_pool(count) as pool:
        pid = pool.executor.submit(os.getpid).result(timeout=90)
        game = pool.executor.submit(trainer.game_fingerprint).result(timeout=90)
        if pid == os.getpid() or game != trainer.game_fingerprint():
            raise RuntimeError("Expected an independent worker running the packaged simulation")
        write_json(root.with_suffix(".json"), dict(pid=pid, game=game, count=count))
        yield pool


def packaged_branch(root, branch, args, exe):
    """Run inside the shipped AI executable, through its multiprocessing entry point."""
    try:
        internal = exe.parent / "_internal"
        if Path(sys.executable) != exe or Path(sys._MEIPASS) != internal:
            raise RuntimeError("Unexpected executable")
        check_paths(root)
        from src.training.ppo import learner, trainer
        import numpy
        import pygame

        device, runtime = learner.configure_training()
        torch = trainer.torch_backend.require_torch()
        if device != args.device or bool(torch.version.cuda) != (device == "cuda"):
            raise RuntimeError(f"Wrong Torch build or auto-selected device {runtime}")
        for module in (trainer, learner, torch, numpy, pygame):
            if not Path(module.__file__).is_relative_to(internal):
                raise RuntimeError(f"Unexpected module origin {module.__file__}")
        game = trainer.identity.loaded()
        write_json(root / "runtime.json", dict(
            pid=os.getpid(), executable=str(exe), game=game.fingerprint, runtime=runtime,
            simulation=game.simulation, assets=game.assets, source=trainer._bundled_source_fingerprint(),
            evaluation=trainer.evaluation_fingerprint(learning.SHIP),
        ))
        result = learning.verify_branch(root, branch, args, torch, pool_factory=packaged_pool)
        trainer.identity.require_current()
        write_json(root / "result.json", result)
    except Exception:
        (root / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise


def launch(run, exe, branch, args):
    """Select the frozen spawn protocol for this process alone, then restore it."""
    root = run / branch
    env = environment(root)
    env["PYTHONHASHSEED"] = str(learning.HASH_SEEDS[branch])
    internal = exe.parent / "_internal"
    prepare = spawn.get_preparation_data

    def preparation(name):
        # records.sources copies only work/ppo into this fresh directory.
        data = prepare(name)
        data["sys_path"] = [str(internal / "base_library.zip"), str(internal), str(run / "source")]
        data["dir"] = str(root)
        return data

    def command(**kwargs):
        return [str(exe), "--multiprocessing-fork", *(f"{k}={v!r}" for k, v in kwargs.items())]

    child = multiprocessing.get_context("spawn").Process(target=packaged_branch, args=(root, branch, args, exe))
    original = spawn.get_executable()
    with (patch.dict(os.environ, env), patch.object(spawn, "get_preparation_data", preparation),
          patch.object(spawn, "get_command_line", command)):
        try:
            multiprocessing.set_executable(exe)
            child.start()
        finally:
            multiprocessing.set_executable(original)
    child.join(600)
    if child.is_alive():
        child.terminate()
        child.join()
        raise TimeoutError(branch)
    if child.exitcode:
        log = root / "error.log"
        raise RuntimeError(log.read_text(encoding="utf-8") if log.exists() else f"{branch} exit {child.exitcode}")
    return read(root / "result.json")


def verify(run, args):
    name = FLAVORS[args.device]
    exe = args.dist.resolve() / name / (name + ".exe")
    print(f"Verifying {name}", flush=True)
    manifest = dict(command=sys.orig_argv, source=records.sources(run), hardware=records.hardware(),
                    device=args.device, release=inventory(exe, args.device))
    write_json(run / "manifest.json", manifest)
    summary = [f"# {name}", "", f"ZIP and tree match for {manifest['release']['files']} files."]

    def record(step, **fields):
        with (run / "runs.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(dict(step=step, **fields)) + "\n")
        summary.append(f"{step} {fields}")
        print(summary[-1], flush=True)

    record("smoke", seconds=smoke(exe, run / "smoke"))
    if args.device != "plain":
        check_paths(run)
        from src.training.ppo import trainer

        game = trainer.identity.loaded()
        evaluation = trainer.evaluation_fingerprint(learning.SHIP)
        manifest.update(selection=pilots(exe), simulation=game.simulation, assets=game.assets,
                        game=game.fingerprint, evaluation=evaluation, workers=args.workers,
                        frames=learning.FRAMES, opponents=learning.OPPONENTS, seeds=learning.HASH_SEEDS)
        write_json(run / "manifest.json", manifest)
        continuous = learning.launch(run, "continuous", "continuous", args)
        reference = read(run / "continuous/runtime.json")
        results = []
        mismatch = []
        for branch in ("pause", "restore"):
            results.append(launch(run, exe, branch, args))
            info = read(run / branch / "runtime.json")
            if (info["simulation"] != game.simulation or info["assets"] != game.assets
                    or info["source"] != game.fingerprint or info["game"] == game.fingerprint
                    or info["evaluation"] != evaluation or info["runtime"]["torch"] != reference["torch"]
                    or info["runtime"]["threads"] != reference["threads"]):
                mismatch.append(branch)
            record(branch, game=info["game"], source=info["source"], sha256=sha256(run / branch / "result.json"))
        if mismatch:
            raise RuntimeError(f"Packaged identity mismatch in {mismatch}. Inspect runtime.json for each branch.")
        record("replay", digest=learning.verify_results(run, continuous, *results))
        trainer.identity.require_current()
    if sha256(exe) != manifest["release"]["exe"]:
        raise RuntimeError("Executable changed during verification")
    (run / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=FLAVORS, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dist", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    args.workers = 2
    run = new_run(args.run_id)
    settings = environment(run)
    settings.update(dict.fromkeys(THREADS, "1"))
    with patch.dict(os.environ, settings), patch.object(tempfile, "tempdir", str(run)):
        verify(run, args)


if __name__ == "__main__":
    main()
