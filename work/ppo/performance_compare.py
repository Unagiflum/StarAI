"""Screen isolated modules against a shared Python control in alternating blocks."""

import argparse
from dataclasses import replace
from functools import partial
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import tempfile
from unittest.mock import patch

from work.ppo import performance_cython as cython
from work.ppo import performance_records as records
from work.ppo import training_performance as runner
from work.ppo.performance_learning import paired_times
from work.ppo.performance_profile import INDICES
from work.ppo.probe_environment import OUTPUT, digest, new_run
from work.ppo.training_performance import environment, write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot_source(root, source, reference):
    source = source.resolve(strict=True)
    if source.suffix != ".py" or not (source.is_relative_to(OUTPUT) or source == reference):
        raise ValueError(f"Expected the source {reference.name} or a private Python file")
    root.mkdir(exist_ok=True)
    copy = root / reference.name
    shutil.copyfile(source, copy)
    return copy


def observation_config(root, source):
    """Snapshot just the encoder. Both processes use the same real assets and other modules."""
    name = "src.training.observation"
    paths = dict(cython.SOURCES)
    paths[name] = snapshot_source(root, source, paths[name])
    return cython.Imports(paths, {k: digest(path) for k, path in paths.items()})


ARENA = "src.training.baseline.arena"


class ArenaImports(cython.Imports):
    """Include the private arena in the game key before any pool starts."""

    def __call__(self, run):
        super().__call__(run)
        from src.training.ppo import identity

        if identity.loaded.cache_info().currsize:
            raise RuntimeError("Game identified before arena selection")
        overrides = identity._overrides
        identity._overrides = lambda: {**overrides(), ARENA: self.paths[ARENA]}


def arena_config(root, source):
    copy = snapshot_source(root, source, cython.ROOT / "src/training/baseline/arena.py")
    return ArenaImports({ARENA: copy}, {ARENA: digest(copy)})


def check_copy(profile, pool, directory, frozen):
    """Replay the three trained Yehat flights from phase 7 after the Quick timer."""
    from work.ppo import performance_inputs as inputs

    reference = read(profile / "manifest.json")
    path = directory / "copy.npz"
    shutil.copyfile(profile / "copy.npz", path)
    if digest(path) != reference["copy_file"] or inputs.identity(frozen) != reference["inputs_sha256"]:
        raise ValueError("Changed trained copy or opponents")
    mixed = frozen["panels"]["mixed"]
    panel = dict(mixed, rows=[mixed["rows"][i] for i in INDICES[:3]])
    jobs = [replace(job, pilot_path=str(path)) for job in inputs.replay_jobs(directory.parent / "pilots", panel)]
    results = pool.fly(runner._fly, enumerate(jobs), lambda: False)
    reference_rows = (profile / "runs.jsonl").read_text(encoding="utf-8").splitlines()[-3:]
    rows = []
    for i, ((index, fight, _), raw) in enumerate(zip(results, reference_rows, strict=True)):
        row = records.fight_record(jobs[i], fight)
        expected = json.loads(raw)
        if (i != index or expected["input"] != dict(panel["rows"][i], trained=True)
                or row["digest"] != expected["passes"][0]["digest"]):
            raise RuntimeError(f"Trained replay differs at job {i}")
        rows.append(dict(input=expected["input"], **row))
    write_json(directory / "trained.json", dict(copy=reference["copy"], file=digest(path), jobs=rows))


def arm(root, args, name, configure):
    args.backend = "python" if name in ("python", "reuse", "homing", "candidate") else "cython-" + name
    validate = partial(check_copy, args.profile) if args.panel == "quick" else None
    with patch.object(tempfile, "tempdir", str(root)):
        replay = runner.benchmark(root, args, configure=configure, validate=validate)
    write_json(root / "replay.json", replay)


def spawn(directory, target, *args):
    print(directory.name, flush=True)
    with patch.dict(os.environ, environment(directory)):
        process = multiprocessing.get_context("spawn").Process(target=target, args=(directory, *args))
        process.start()
        process.join()
    if process.exitcode:
        raise RuntimeError(f"{directory.name} failed with {process.exitcode}")


def verify_workers(root, workers):
    directory = root / "repeat-1"
    parent = read(root / "imports.json")
    cold = read(directory / "startup.json")
    pids = {row["pid"] for row in cold["workers"]}
    if len(pids) != workers:
        raise RuntimeError("Missing warmed worker")
    for pid in pids:
        if read(directory / str(pid) / "imports.json") != dict(parent, pid=pid):
            raise RuntimeError(f"Worker {pid} did not load the parent modules")
    return cold["cold_seconds"]


def collect(root, args):
    from work.ppo.performance_inputs import identity

    cold = verify_workers(root, args.workers)
    info = read(root / "manifest.json")
    batches = [json.loads(line) for line in (root / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    if [b["ship"] for b in batches] != info["ships"]:
        raise RuntimeError("Missing or reordered batches")
    replay = read(root / "replay.json")
    # Only the explicit module overrides can differ between arms. Each arm
    # must retain its own complete game fingerprint across all repetitions.
    common = {k: v for k, v in info["simulation"].items() if k not in ("overrides", "backend")}
    signature = identity([info[k] for k in ("source", "packages", "assets_sha256", "inputs_sha256", "jobs")]
                         + [common, replay])
    return dict(signature=signature, game=info["game_and_assets"], replay=replay, cold_seconds=cold,
                seconds=sum(b["seconds"] for b in batches), batches=batches)


def compare(root, args):
    variants = ["python", *args.variants]
    label, private = runner.kernel_build(args)
    if args.world_python or args.homing:
        from work.ppo import performance_native

        configs = {"python": cython.Imports({}, {})}
        if args.world_python:
            configs["reuse"] = performance_native.world_python()
        else:
            configs["homing"] = performance_native.threats_python()
    elif args.observation or args.arena:
        snapshot = observation_config if args.observation else arena_config
        configs = {name: snapshot(root / f"source-{name}", path)
                   for name, path in zip(variants, args.observation or args.arena, strict=True)}
    elif private:
        from work.ppo import performance_native

        kernel = performance_native.KERNELS[label]
        configs = {"python": performance_native.imports(private, False, kernel),
                   label: performance_native.imports(private, True, kernel)}
        if "reuse" in variants:
            configs["reuse"] = performance_native.world_python()
        if "homing" in variants:
            configs["homing"] = performance_native.threats_python()
    else:
        configs = {name: cython.imports(args.build, name) for name in variants}
    configs["python"](root)
    manifest = records.base_manifest(root)
    manifest.update(variants=variants, pairs=args.pairs, panel=args.panel, ship=args.ship, workers=args.workers,
                    fixtures=str(args.fixtures), profile=str(args.profile),
                    module_hashes={k: v.hashes for k, v in configs.items()})
    build = args.build or private
    if build:
        manifest.update(build=str(build), build_sha256=digest(build / "manifest.json"))
    write_json(root / "manifest.json", manifest)
    expected = None
    times, games = [], {}
    with (root / "runs.jsonl").open("x", encoding="utf-8") as log:
        for i in range(args.pairs):
            block = {}
            for name in (variants if i % 2 == 0 else reversed(variants)):
                directory = root / f"{i+1}-{name}"
                spawn(directory, arm, args, name, configs[name])
                row = collect(directory, args)
                log.write(json.dumps(dict(pair=i+1, variant=name, **row)) + "\n")
                log.flush()
                if (games.setdefault(name, row["game"]) != row["game"]
                        or expected is not None and row["signature"] != expected):
                    raise RuntimeError(f"Source, environment, inputs or replay changed at {directory.name}")
                expected = row["signature"]
                block[name] = row["seconds"]
            times.append(block)
    timing = {name: paired_times([(b["python"], b[name]) for b in times]) for name in args.variants}
    write_json(root / "timing.json", timing)
    lines = [f"# {args.panel} · {args.workers} workers", "", f"Matched signature {expected}.",
             *[f"- {name} median time ratio {v['median']:.4f}, 95% interval {v['interval']}."
               for name, v in timing.items()]]
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(*lines, sep="\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", type=Path)
    runner.kernel_options(mode)
    mode.add_argument("--observation", type=Path, nargs=2, metavar=("CONTROL", "CANDIDATE"))
    mode.add_argument("--arena", type=Path, nargs=2, metavar=("CONTROL", "CANDIDATE"))
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--profile", type=Path, help="Phase 7 serial run with the trained copy for Quick")
    parser.add_argument("--panel", choices=("quick", "mixed", "empty"), required=True)
    parser.add_argument("--ship", choices=("Yehat", "Orz", "Slylandro"), help="Mixed batch, defaults to Yehat")
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--workers", type=int)
    variants = [name for name in cython.VARIANTS if name != "python"]
    parser.add_argument("--variants", choices=variants, nargs="+")
    parser.set_defaults(repeats=1, verify=False)
    args = parser.parse_args()
    if not args.build and args.variants:
        parser.error("--variants requires --build")
    args.variants = args.variants or variants
    if args.world_python:
        args.variants = ["reuse"]
    elif args.world:
        args.variants = ["reuse", "world"]
    elif args.homing:
        args.variants = ["homing"]
    elif args.threats:
        args.variants = ["homing", "threats"]
    elif not args.build:
        args.variants = ["candidate" if args.observation or args.arena else runner.kernel_build(args)[0]]
    quick = args.panel == "quick"
    if args.ship and args.panel != "mixed":
        parser.error("--ship selects a batch within Mixed only")
    if not quick and not args.ship:
        args.ship = "Yehat"
    if args.workers is None:
        args.workers = 1 if quick else os.cpu_count() or 1
    if args.workers < 1 or args.pairs < 1 or len(set(args.variants)) != len(args.variants):
        parser.error("Use positive counts and distinct variants")
    if quick and not args.profile:
        parser.error("Quick requires --profile")
    if args.profile:
        args.profile = args.profile.resolve(strict=True)
        if args.profile.parent != OUTPUT:
            parser.error("Expected private profile directory")
    args.fixtures = args.fixtures.resolve(strict=True)
    if args.build:
        args.build = args.build.resolve(strict=True)
    root = new_run(args.run_id)
    with patch.dict(os.environ, environment(root)), patch.object(tempfile, "tempdir", str(root)):
        compare(root, args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
