"""Measure isolated PPO fight batches with frozen inputs and fresh worker pools."""

import argparse
from contextlib import contextmanager
from functools import partial
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import statistics
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch

from work.ppo import performance_records as records
from work.ppo.probe_environment import new_run


THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
FLIGHT_KERNELS = ("geometry", "hypot", "slots", "masks", "sweeps", "world", "threats")


def kernel_options(group):
    for label in FLIGHT_KERNELS:
        group.add_argument("--" + label, type=Path, help=f"Private {label} build from performance_native")
    group.add_argument("--world-python", action="store_true", help="Private Python world methods")
    group.add_argument("--homing", action="store_true", help="Private Python constant-speed homing loop")


def kernel_build(args):
    for label in FLIGHT_KERNELS:
        path = getattr(args, label, None)
        if path is not None:
            return label, path.absolute()
    return "geometry", None


def environment(root):
    if root.resolve() != root:
        raise ValueError("Expected a private absolute directory without links")
    data = root / "data"
    data.mkdir(parents=True)
    return dict(STARAI_DATA_DIR=str(data), TMP=str(root), TEMP=str(root), TMPDIR=str(root),
                SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", PYGAME_HIDE_SUPPORT_PROMPT="1",
                PYTHONDONTWRITEBYTECODE="1")


def check_paths(root):
    from src import const
    from src.training.ppo import schedule

    paths = (schedule.schedule_path(), const.MODELS_PATH, const.GAME_JSON_PATH)
    if const.USER_DATA_ROOT != root / "data" or any(not path.resolve().is_relative_to(root) for path in paths):
        raise RuntimeError("Game imported outside the isolated run")
    if not Path(tempfile.gettempdir()).resolve().is_relative_to(root):
        raise RuntimeError("Temporary files would escape the run")


def _initialize(root, barrier, *args, pause=None, configure=None):
    """The spawned interpreter has not imported the game yet."""
    global _ready
    private = root / str(os.getpid())
    os.environ.update(environment(private))
    tempfile.tempdir = str(private)
    if configure is not None:
        configure(private)
    check_paths(private)
    from src.training.baseline import arena

    arena._worker_init(*args)
    _ready = barrier
    if pause is not None:
        from work.ppo import performance_verify
        performance_verify.pause_events = pause


def _warm(args):
    from src.training.baseline import arena
    from src.training.ppo import rollout

    job, ships = args
    if "torch" in sys.modules or arena._COMPACT_RESOURCES is None:
        raise RuntimeError("Expected a compact NumPy-only worker")
    _ready.wait(timeout=120)
    start = perf_counter()
    resources = arena._match_resources(job.match)
    for ship in ships:
        resources.ship(ship)
    loaded = perf_counter()
    fight = rollout.rollout(job)
    return dict(pid=os.getpid(), ready=start, asset_seconds=loaded - start,
                warmup_seconds=perf_counter() - loaded, samples=len(fight),
                threads={key: os.environ.get(key) for key in THREADS})


def _fly(indexed):
    from src.training.ppo import rollout

    index, job = indexed
    start = perf_counter()
    fight = rollout.rollout(job)
    end = perf_counter()
    return index, fight, dict(pid=os.getpid(), seconds=end - start, end=end, peak_bytes=records.peak_bytes())


def _trace(indexed):
    """Replay a few fights outside the timer, preserving pre-standardization inputs."""
    from src.training.ppo import rollout

    index, job = indexed
    rows = []

    class TracedPilot(rollout.RecordingPilot):
        def decide(self, observation):
            action = super().decide(observation)
            if len(rows) < 16:
                normalized = self.pilot.standardize(observation)
                rows.append(dict(frame=self.simulation.frame_id, raw=list(map(float, observation)),
                                 standardized=normalized.tolist(), action=action,
                                 logits=self.pilot.logits_from_standardized(normalized).tolist()))
            return action

    with patch.object(rollout, "RecordingPilot", TracedPilot):
        fight = rollout.rollout(job)
    start = perf_counter()
    data = pickle.dumps(fight, protocol=pickle.DEFAULT_PROTOCOL)
    pickle.loads(data)
    serialization = perf_counter() - start
    pilot = rollout.load_pilot(job.pilot_path)
    start = perf_counter()
    for row in rows:
        pilot.logits(row["raw"])
    inference = perf_counter() - start
    return dict(index=index, rows=rows, result=records.fight_record(job, fight),
                inference_seconds=inference, pickle_seconds=serialization, pickle_bytes=len(data))


@contextmanager
def workers_for(root, workers, *, barrier=None, pause=None, configure=None):
    from src.training.baseline import arena
    from src.training.ppo import trainer

    # On Windows a sibling creating the shared parent during Path.resolve
    # can make a new worker's private path appear to change under it.
    if root.resolve() != root:
        raise ValueError("Expected a private absolute worker directory without links")
    root.mkdir(parents=True, exist_ok=True)
    init = partial(_initialize, root, barrier, pause=pause, configure=configure)
    # open_pool captures the initializer. Each spawn imports the original arena afresh.
    with patch.object(arena, "_worker_init", init):
        pool = trainer.open_pool(workers)
    with pool:
        yield pool


@contextmanager
def pool_for(root, workers, jobs, *, configure=None):
    ships = sorted({ship for job in jobs for ship in (job.match.ship, job.match.opponent)})
    start = perf_counter()
    with workers_for(root, workers, barrier=multiprocessing.Barrier(workers), configure=configure) as pool:
        warm = pool.fly(_warm, [(jobs[i % len(jobs)], ships) for i in range(workers)], lambda: False)
        yield pool, dict(startup_seconds=max(w.pop("ready") for w in warm) - start,
                         cold_seconds=perf_counter() - start, workers=warm)


def measure(pool, jobs, inputs):
    from work.ppo.performance_inputs import identity

    start = perf_counter()
    results = pool.fly(_fly, enumerate(jobs), lambda: False)
    elapsed = perf_counter() - start
    rows, finishes, peaks = [], {}, {}
    for index, (actual, fight, stats) in enumerate(results):
        if index != actual:
            raise RuntimeError("FightPool changed job order")
        pid = stats["pid"]
        finishes[pid] = max(finishes.get(pid, 0), stats.pop("end") - start)
        peaks[pid] = max(peaks.get(pid, 0), stats["peak_bytes"])
        rows.append(dict(index=index, input=identity(inputs[index]), **records.fight_record(jobs[index], fight),
                         **stats))
    frames = sum(row["frames"] for row in rows)
    samples = sum(row["samples"] for row in rows)
    result = dict(seconds=elapsed, frames=frames, samples=samples, fights=len(rows),
                  fps=frames / elapsed, trainee_decisions_per_second=samples / elapsed,
                  samples_per_second=samples / elapsed, fights_per_second=len(rows) / elapsed,
                  last_worker_delay=max(finishes.values()) - min(finishes.values()),
                  worker_finish_seconds=finishes, worker_peak_bytes=peaks, parent_peak_bytes=records.peak_bytes(),
                  digest=identity([(row["input"], row["digest"]) for row in rows]))
    return result, rows


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def benchmark(run, args, *, configure=None, validate=None):
    if configure is None and getattr(args, "world_python", False):
        from work.ppo.performance_native import world_python

        configure = world_python()
    if configure is None and getattr(args, "homing", False):
        from work.ppo.performance_native import threats_python

        configure = threats_python()
    if configure is not None:
        configure(run)
    elif args.backend in ("auto", "native"):
        from work.ppo import performance_native

        label, build = kernel_build(args)
        kernel = performance_native.KERNELS[label]
        configure, args.fallback_reason = performance_native.select(run, args.backend, build, kernel)
        args.backend = "cython-" + kernel.label if configure else "python"
        if args.fallback_reason:
            print(f"Using Python. {args.fallback_reason}", flush=True)
    check_paths(run)
    from src.training.ppo import trainer
    from work.ppo import performance_inputs as inputs

    ships = inputs.SHIPS[args.panel]
    if args.ship:
        if args.ship not in ships:
            raise ValueError(f"Choose a ship from {ships}")
        ships = (args.ship,)
    fixtures, frozen, selection = inputs.prepare(run, args.fixtures)
    print(f"Fixtures: {fixtures}", flush=True)
    manifest = records.manifest(run, args, fixtures, frozen, selection, ships)
    if configure is not None:
        manifest["module_hashes"] = configure.hashes
        manifest["extension"] = {name: configure.hashes[name] for name, path in configure.paths.items()
                                 if path.suffix != ".py"} or None
    print(f"Backend {args.backend}, {manifest['precision']}, extensions {manifest['extension']}", flush=True)
    panel = manifest["jobs"]
    jobs = inputs.replay_jobs(run / "pilots", panel)
    if args.verify:
        from work.ppo.performance_verify import verify
        verify(run, manifest, jobs, args, configure=configure)
        return
    write_json(run / "manifest.json", manifest)
    summary = [f"# {args.panel} · workers {args.workers}", ""]
    totals, digests = [], []
    with (run / "runs.jsonl").open("x", encoding="utf-8") as log:
        for repeat in range(1, args.repeats + 1):
            directory = run / f"repeat-{repeat}"
            directory.mkdir()
            with pool_for(directory, args.workers, jobs, configure=configure) as (pool, cold):
                write_json(directory / "startup.json", cold)
                batches, traced, trace_inputs = [], [], []
                for ship in ships:
                    batch = [job for job in jobs if job.match.ship == ship]
                    rows = [row for row in panel["rows"] if row["ship"] == ship]
                    result, details = measure(pool, batch, rows)
                    write_json(directory / f"{ship}.json", details)
                    log.write(json.dumps(dict(repeat=repeat, ship=ship, **result)) + "\n")
                    log.flush()
                    batches.append(result)
                    if args.panel == "quick":
                        trace_inputs.append((ship, batch[:3], details[:3]))
                    print(repeat, ship, result["seconds"], result["digest"], flush=True)
                for ship, subset, details in trace_inputs:
                    trace = pool.fly(_trace, enumerate(subset), lambda: False)
                    write_json(directory / f"{ship}-trace.json", trace)
                    for item in trace:
                        if item["result"]["digest"] != details[item["index"]]["digest"]:
                            raise RuntimeError("Traced Quick replay differs from the timed fight")
                        traced.append(inputs.identity(item["rows"]))
                if validate is not None:
                    validate(pool, directory, frozen)
            totals.append(sum(b["seconds"] for b in batches))
            digests.append(inputs.identity([[b["digest"] for b in batches], traced]))
            summary.append(f"- Repeat {repeat} took {totals[-1]:.3f} s after {cold['cold_seconds']:.3f} s "
                           f"startup and warmup. Digest `{digests[-1]}`.")
    summary.append(f"\nMedian {statistics.median(totals):.3f} s. Range {min(totals):.3f}–{max(totals):.3f} s.")
    (run / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    if trainer.game_changed() or len(set(digests)) != 1:
        raise RuntimeError("Game files changed or ordered results did not repeat. Inspect per-job records.")
    return digests[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("quick", "mixed", "empty", "coverage", "long"), required=True)
    parser.add_argument("--verify", action="store_true", help="Compare untimed fresh, warm, reversed and paused replays")
    parser.add_argument("--resume", type=Path, help="Reuse matching completed verification jobs from a private run")
    parser.add_argument("--ship")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--backend", choices=("python", "native", "auto"),
                        help="Default python, or forced native when a private build is given alone")
    kernel_options(parser.add_mutually_exclusive_group())
    args = parser.parse_args()
    if (args.world_python or args.homing) and args.backend not in (None, "python"):
        parser.error("The private Python experiments require the Python backend")
    if args.workers < 1 or args.repeats < 1:
        parser.error("Use positive workers and repeats")
    if args.resume and not args.verify:
        parser.error("--resume is for untimed --verify only")
    if args.fixtures:
        args.fixtures = args.fixtures.resolve(strict=True)
    args.requested_backend = args.backend = args.backend or ("native" if kernel_build(args)[1] else "python")
    run = new_run(args.run_id)
    with patch.dict(os.environ, environment(run)), patch.object(tempfile, "tempdir", str(run)):
        benchmark(run, args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if multiprocessing.get_start_method() != "spawn":
        multiprocessing.set_start_method("spawn", force=True)
    main()
