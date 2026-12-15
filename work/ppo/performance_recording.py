"""Compare list-and-stack recording with a private, horizon-sized observation matrix."""

import argparse
from functools import partial
import gc
import json
import multiprocessing
from multiprocessing.reduction import ForkingPickler
import os
from pathlib import Path
import pickle
import sys
import tempfile
from time import perf_counter
import tracemalloc
from unittest.mock import patch
import weakref

from work.ppo import performance_records as records
from work.ppo import performance_stages as stages
from work.ppo import training_performance as runner
from work.ppo.performance_compare import check_copy, read, spawn
from work.ppo.performance_cython import Imports
from work.ppo.performance_learning import paired_times
from work.ppo.performance_profile import INDICES
from work.ppo.probe_environment import OUTPUT, digest, new_run
from work.ppo.training_performance import write_json


BUFFER = "work.ppo.performance_buffer"
_pending = []  # Process-local weak references for the untimed Long lifetime check.


class BufferImports(Imports):
    def __call__(self, run):
        if (run.resolve() != run or not run.is_relative_to(OUTPUT)
                or os.environ.get("STARAI_DATA_DIR") != str(run / "data")):
            raise ValueError("Use an isolated recording run")
        super().__call__(run)
        from src.training.ppo import identity, rollout

        if identity.loaded.cache_info().currsize or "src.training.ppo.trainer" in sys.modules:
            raise RuntimeError("Select recording before the trainer or game identity loads")
        overrides = identity._overrides
        identity._overrides = lambda: {**overrides(), BUFFER: self.paths[BUFFER]}
        for name in ("RecordingPilot", "CopyRecorder", "rollout", "copy_rollout"):
            setattr(rollout, name, getattr(sys.modules[BUFFER], name))


def candidate():
    path = Path(__file__).with_name("performance_buffer.py").resolve()
    return BufferImports({BUFFER: path}, {BUFFER: digest(path)})


def capture(task):
    """Freeze actual raw observation lists, resets and decisions before either timer."""
    from src.training.ppo import rollout

    job, path = task
    pilot, fly = ((rollout.CopyRecorder, rollout.copy_rollout) if isinstance(job, rollout.CopyJob)
                  else (rollout.RecordingPilot, rollout.rollout))
    decide, reset = pilot.decide, pilot.reset
    events, actions = [], []

    def record(self, observation):
        events.append(observation.copy())
        action = decide(self, observation)
        actions.append(action)
        return action

    def restart(self):
        events.append(None)
        return reset(self)

    with patch.object(pilot, "decide", record), patch.object(pilot, "reset", restart):
        result = fly(job)
    arrays = result if isinstance(result, tuple) else (result.observations, result.actions)
    with path.open("xb") as stream:
        pickle.dump((events, actions), stream)
    return dict(sha256=digest(path), **records.copy_record(*arrays))


def fixed(task):
    """Isolate decide and final assembly, excluding world updates and the bootstrap."""
    from src.training.ppo import rollout

    job, path, expected = task
    if digest(path) != expected["sha256"]:
        raise ValueError("Changed observation trace")
    events, actions = pickle.loads(path.read_bytes())
    fly = rollout.copy_rollout if isinstance(job, rollout.CopyJob) else rollout.rollout
    times = {}

    def replay(match, *, controllers, **kwargs):
        pilot = controllers[1]
        pilot.in_play = True
        chosen = []
        start = perf_counter()
        for row in events:
            if row is None:
                pilot.reset()
            else:
                chosen.append(pilot.decide(row))
        times["decide"] = perf_counter() - start
        if chosen != actions:
            raise RuntimeError("Different action on fixed input")
        if tracemalloc.is_tracing():
            times["blocks"] = len(tracemalloc.take_snapshot().traces)
        times["finish"] = perf_counter()

    def once():
        start = perf_counter()
        result = fly(job)
        end = perf_counter()
        seconds = dict(total=end - start, decide=times["decide"], finish=end - times["finish"])
        arrays = result if isinstance(result, tuple) else (result.observations, result.actions)
        return seconds, arrays

    def verify(arrays):
        if records.copy_record(*arrays)["digest"] != expected["digest"]:
            raise RuntimeError("Changed recorded observations or actions")

    with patch.object(rollout.arena, "run_match", replay):
        verify(once()[1])
        seconds, arrays = once()
        verify(arrays)
        gc.collect()
        tracemalloc.start()
        try:
            _, arrays = once()
            live, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        verify(arrays)
    return dict(seconds=seconds, live_bytes=live, peak_bytes=peak, blocks=times["blocks"], samples=len(actions),
                digest=expected["digest"], worker_peak_bytes=records.peak_bytes())


def fixed_jobs(job):
    from src.training.ppo import rollout, trainer

    return dict(ppo=job, copy=rollout.CopyJob(job.match, job.pilot_path, trainer.COPY_STUDENT_SHARE))


def capture_traces(run, args):
    from work.ppo import performance_inputs as inputs

    _, frozen, _ = inputs.prepare(run, args.fixtures)
    panel = frozen["panels"]["mixed"]
    job = inputs.replay_jobs(run / "pilots", panel)[INDICES[0]]
    with runner.pool_for(run / "capture", 1, [job]) as (pool, _):
        tasks = {k: (v, run / f"{k}.pickle") for k, v in fixed_jobs(job).items()}
        rows = pool.fly(capture, tasks.values(), lambda: False)
    return dict(zip(tasks, rows, strict=True))


def transport(fights, stats):
    """Time local pipe encoding and the two learner concatenations outside Fly."""
    import numpy as np

    sizes = []
    encode = decode = 0.0
    gaps = {}
    for fight, item in zip(fights, stats, strict=True):
        start = perf_counter()
        payload = ForkingPickler.dumps(fight)
        middle = perf_counter()
        restored = ForkingPickler.loads(payload)
        end = perf_counter()
        encode += middle - start
        decode += end - middle
        sizes.append(len(payload))
        del restored, payload
        gaps.setdefault(item["pid"], []).append((item["end"] - item["seconds"], item["end"]))
    # Include scheduling and serialization between successive jobs on each worker.
    waits = []
    for intervals in gaps.values():
        intervals.sort()
        waits.append(sum(b[0] - a[1] for a, b in zip(intervals, intervals[1:])))
    valid = [f for f in fights if len(f)]
    start = perf_counter()
    observations = np.concatenate([f.observations for f in valid])
    actions = np.concatenate([f.actions for f in valid])
    assembly = perf_counter() - start
    if len(observations) != len(actions) or len(actions) != sum(map(len, fights)):
        raise RuntimeError("Incomplete learner batch")
    return dict(pickle_bytes=sizes, encode=encode, decode=decode, assembly=assembly,
                assembled_bytes=observations.nbytes + actions.nbytes, max_gap_sum=max(waits),
                mean_gap_sum=sum(waits) / len(waits))


def track(fight):
    """Watch the allocation behind a trimmed view without keeping the fight alive."""
    import numpy as np

    matrix = fight.observations
    while isinstance(matrix.base, np.ndarray):
        matrix = matrix.base
    _pending.append(weakref.ref(matrix))


def tracked_rollout(job):
    from src.training.ppo import rollout

    fight = rollout.rollout(job)
    track(fight)
    return fight


def memory(worker=None):
    """Sample the current Windows working set between batches as well as the peak."""
    from src.training.ppo import rollout

    gc.collect()
    if worker is not None:
        runner._ready.wait(timeout=120)
    refs = _pending[:]
    _pending.clear()
    if any(ref() is not None for ref in refs):
        raise RuntimeError("Observation allocation retained after batch release")
    row = dict(pid=os.getpid(), released=len(refs), pilots=len(rollout._LOADED))
    if sys.platform == "win32":
        stats = records.working_set()
        return dict(row, peak=stats.peak, current=stats.current)
    return dict(row, peak=records.peak_bytes())


def batch(run, pool, jobs, rows, check_release):
    from src.training.ppo import rollout
    from work.ppo.performance_inputs import identity
    from work.ppo.performance_verify import ordered_scores

    observed = stages.ObservedPool(pool)
    fights = observed.fly(tracked_rollout if check_release else rollout.rollout, jobs, lambda: False)
    _, stats, elapsed, _ = observed.batches[0]
    summary, details = stages.batch_summary(jobs, fights, rows, elapsed, pool.workers, stats)
    for item, fight in zip(details, fights, strict=True):
        if check_release:
            track(fight)
        item.update(net_harm=fight.net_harm, ends=int(fight.ends.sum()),
                    bootstrap=fight.final_observation is not None)
    scores = ordered_scores(rows, details)
    metrics = transport(fights, stats)
    for item, size in zip(details, metrics.pop("pickle_bytes"), strict=True):
        item["pickle_bytes"] = size
    write_json(run / "jobs.json", details)
    signature = identity([summary["digest"], scores, [d["score"] for d in details]])
    return dict(**summary, **metrics, signature=signature, scores=scores,
                bytes=sum(d["pickle_bytes"] for d in details), peak_with_assembly=records.peak_bytes())


def arm(run, args, configure, traces):
    tempfile.tempdir = str(run)
    if args.verify or args.panel == "quick":
        validate = None if args.verify else partial(check_copy, args.profile)
        result = runner.benchmark(run, args, configure=configure, validate=validate)
        rows = [json.loads(line) for line in (run / "runs.jsonl").read_text().splitlines()]
        if args.verify:
            result = rows[0]["digest"]
        times = {} if args.verify else dict(fly=sum(r["seconds"] for r in rows))
        write_json(run / "result.json", dict(replay=result, seconds=times))
        return
    configure(run)
    runner.check_paths(run)
    from src.training.ppo import trainer
    from work.ppo import performance_inputs as inputs
    from work.ppo.performance_workers import audit

    fixtures, frozen, selection = inputs.prepare(run, args.fixtures)
    ships = ("Yehat",) if args.panel == "mixed" else inputs.SHIPS[args.panel]
    manifest = records.manifest(run, args, fixtures, frozen, selection, ships)
    panel = manifest["jobs"]
    if traces:
        panel["rows"] = [panel["rows"][INDICES[0]]]
    manifest.update(module_hashes=configure.hashes, traces=traces, check_release=args.check_release)
    write_json(run / "manifest.json", manifest)
    jobs = inputs.replay_jobs(run / "pilots", panel)
    with runner.pool_for(run / "workers", args.workers, jobs, configure=configure) as (pool, cold):
        write_json(run / "startup.json", cold)
        if traces:
            tasks = [(v, run.parent / f"{k}.pickle", traces[k]) for k, v in fixed_jobs(jobs[0]).items()]
            results = dict(zip(traces, pool.fly(fixed, tasks, lambda: False), strict=True))
            seconds = {f"{k}_{stage}": s for k, v in results.items() for stage, s in v["seconds"].items()}
            replay = inputs.identity([v["digest"] for v in results.values()])
        else:
            results = []
            warmed = {item["pid"] for item in cold["workers"]}
            for i in range(args.repeats):
                directory = run / f"batch-{i+1}"
                directory.mkdir()
                result = batch(directory, pool, jobs, panel["rows"], args.check_release)
                result.update(workers=pool.fly(memory, range(args.workers), lambda: False), parent=memory())
                if {item["pid"] for item in result["workers"]} != warmed:
                    raise RuntimeError("Missing working-set measurement for a warmed worker")
                if args.check_release and (result["parent"]["released"] != len(jobs) or any(
                        w["released"] != result["worker_jobs"].get(w["pid"], 0) for w in result["workers"])):
                    raise RuntimeError("Incomplete Long release check")
                results.append(result)
            if len({r["signature"] for r in results}) != 1:
                raise RuntimeError("Warm repeat changed arrays or scores")
            replay = results[0]["signature"]
            seconds = {k: sum(r[k] for r in results) for k in ("assembly", "encode", "decode")}
            seconds["fly"] = sum(r["seconds"] for r in results)
            audit(directory, 1, pool, cold, manifest, jobs)
        write_json(run / "result.json", dict(seconds=seconds, replay=replay, results=results,
                                             cold_seconds=cold["cold_seconds"]))
    if trainer.game_changed():
        raise RuntimeError("Changed game during recording measurement")


def benchmark(run, args):
    runner.check_paths(run)
    from work.ppo.performance_inputs import identity

    configs = {"python": Imports({}, {}), "buffer": candidate()}
    manifest = records.base_manifest(run)
    traces = capture_traces(run, args) if args.fixed else None
    manifest.update(traces=traces, pairs=args.pairs, panel=args.measurement, workers=args.workers,
                    check_release=args.check_release,
                    repeats=args.repeats, fixtures=str(args.fixtures), module_hashes=configs["buffer"].hashes)
    write_json(run / "manifest.json", manifest)
    expected = None
    games, blocks = {}, []
    with (run / "runs.jsonl").open("x", encoding="utf-8") as log:
        for i in range(args.pairs):
            block = {}
            for name in (configs if i % 2 == 0 else reversed(configs)):
                root = run / f"{i+1}-{name}"
                spawn(root, arm, args, configs[name], traces)
                info = read(root / "manifest.json")
                row = read(root / "result.json")
                common = {k: v for k, v in info["simulation"].items() if k != "overrides"}
                key = identity([info[k] for k in ("source", "hardware", "packages", "inputs_sha256",
                                                  "assets_sha256", "jobs")] + [common, row["replay"]])
                if (expected is not None and expected != key
                        or games.setdefault(name, info["game_and_assets"]) != info["game_and_assets"]):
                    raise RuntimeError(f"Different inputs, environment or ordered results at {root.name}")
                expected = key
                block[name] = row["seconds"]
                log.write(json.dumps(dict(pair=i+1, arm=name, manifest=digest(root / "manifest.json"), **row)) + "\n")
                log.flush()
                print(name, row["seconds"], flush=True)
            blocks.append(block)
    timing = {}
    if len(blocks) > 1 and not args.check_release:
        timing = {k: paired_times([(b["python"][k], b["buffer"][k]) for b in blocks]) for k in blocks[0]["python"]}
    write_json(run / "timing.json", timing)
    lines = [f"# Recording comparison · {args.measurement}", "", f"Matched {expected}.",
             *[f"- {k} median time ratio {v['median']:.4f}, 95% interval {v['interval']}." for k, v in timing.items()]]
    (run / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--profile", type=Path, help="Serial profile with frozen trained copy for Quick")
    parser.add_argument("--panel", required=True, choices=("fixed", "quick", "mixed", "long", "verify"))
    parser.add_argument("--pairs", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--check-release", action="store_true", help="Track matrix lifetime in a separate Long run")
    parser.set_defaults(backend="python", ship=None, resume=None)
    args = parser.parse_args()
    args.measurement = args.panel
    if args.check_release and args.panel != "long":
        parser.error("--check-release requires Long")
    args.fixtures = args.fixtures.resolve(strict=True)
    args.fixed, args.verify = args.panel == "fixed", args.panel == "verify"
    if args.panel == "quick":
        if not args.profile or args.profile.resolve(strict=True).parent != OUTPUT:
            parser.error("Quick requires a private --profile")
    if args.workers is None:
        args.workers = {"fixed": 1, "quick": 1, "verify": 4}.get(args.panel, os.cpu_count() or 1)
    if args.pairs is None:
        args.pairs = 1 if args.panel in ("long", "verify") else 3
    if args.workers < 1 or args.pairs < 1:
        parser.error("Use positive pairs and workers")
    args.repeats = 3 if args.panel == "long" else 1
    args.panel = {"fixed": "mixed", "verify": "quick"}.get(args.panel, args.panel)
    run = new_run(args.run_id)
    with patch.dict(os.environ, runner.environment(run)), patch.object(tempfile, "tempdir", str(run)):
        benchmark(run, args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
