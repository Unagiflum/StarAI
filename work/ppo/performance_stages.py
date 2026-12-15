"""Time worker stages and measure A/A noise and instrumentation cost on frozen jobs."""

import argparse
from dataclasses import dataclass
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
from time import perf_counter, process_time
from unittest.mock import patch

from work.ppo import performance_records as records
from work.ppo.performance_learning import paired_times
from work.ppo.probe_environment import new_run
from work.ppo.training_performance import check_paths, environment, pool_for, write_json


def received(result, stats):
    """Called in the parent as soon as the result comes off the pipe."""
    stats["delivery_seconds"] = perf_counter() - stats["end"]
    return result, stats


@dataclass
class Delivery:
    result: object
    stats: dict

    def __reduce__(self):
        return received, (self.result, self.stats)


def timed_flight(task):
    index, function, job = task
    start = perf_counter()
    cpu = process_time()
    result = function(job)
    end = perf_counter()
    return Delivery(result, dict(index=index, pid=os.getpid(), end=end, seconds=end - start,
                                 cpu_seconds=process_time() - cpu, peak_bytes=records.peak_bytes()))


class ObservedPool:
    """Leave hashing and summaries outside the iterate and evaluation timers."""

    def __init__(self, pool):
        self.pool = pool
        self.batches = []

    def fly(self, function, jobs, should_abort, each=None):
        start = perf_counter()
        tasks = [(i, function, job) for i, job in enumerate(jobs)]
        rows = self.pool.fly(timed_flight, tasks, should_abort, each)
        elapsed = perf_counter() - start
        results, stats = zip(*rows)
        for i, item in enumerate(stats):
            if item["index"] != i:
                raise RuntimeError("Results out of input order")
            item["end"] -= start
        self.batches.append((jobs, stats, elapsed, results))
        return list(results)


def stages(stats, elapsed, workers):
    import numpy as np

    finishes, peaks, cpu, counts = {}, {}, {}, {}
    for item in stats:
        pid = item["pid"]
        finishes[pid] = max(finishes.get(pid, 0), item["end"])
        peaks[pid] = max(peaks.get(pid, 0), item["peak_bytes"])
        cpu[pid] = cpu.get(pid, 0) + item["cpu_seconds"]
        counts[pid] = counts.get(pid, 0) + 1
    return dict(worker_finish_seconds=finishes, worker_peak_bytes=peaks, worker_jobs=counts,
                worker_cpu_seconds=cpu, cpu_fraction=sum(cpu.values()) / (elapsed * workers),
                last_worker_delay=max(finishes.values()) - min(finishes.values()),
                after_last_worker=elapsed - max(finishes.values()),
                job_p95_seconds=float(np.percentile([s["seconds"] for s in stats], 95)),
                delivery_p50_p95=np.percentile([s["delivery_seconds"] for s in stats], [50, 95]).tolist())


def batch_summary(jobs, fights, rows, elapsed, workers, stats=None):
    from src.training.ppo.learner import trainable_samples
    from work.ppo.performance_inputs import identity

    details = [dict(index=i, input=identity(row), **records.fight_record(job, fight))
               for i, (job, fight, row) in enumerate(zip(jobs, fights, rows, strict=True))]
    frames = sum(row["frames"] for row in details)
    decisions = sum(row["samples"] for row in details)
    samples = len(trainable_samples(fights))
    summary = dict(seconds=elapsed, fights=len(details), frames=frames, decisions=decisions, samples=samples,
                   fps=frames / elapsed, fights_per_second=len(details) / elapsed,
                   trainee_decisions_per_second=decisions / elapsed, samples_per_second=samples / elapsed,
                   parent_peak_bytes=records.peak_bytes(), digest=identity([(r["input"], r["digest"]) for r in details]))
    if stats is not None:
        summary.update(stages(stats, elapsed, workers))
        for detail, item in zip(details, stats, strict=True):
            detail.update(item)
    return summary, details


def arm(run, name, args, *, audit=None):
    """Every arm gets its own interpreter, inputs, warmup and worker pool."""
    check_paths(run)
    from src.training.ppo import rollout, trainer
    from work.ppo import performance_inputs as inputs

    fixtures, frozen, selection = inputs.prepare(run, args.fixtures)
    manifest = records.manifest(run, args, fixtures, frozen, selection, (args.ship,))
    manifest.update(arm=name, instrumented=name != "plain")
    write_json(run / "manifest.json", manifest)
    panel = manifest["jobs"]
    jobs = inputs.replay_jobs(run / "pilots", panel)
    with pool_for(run / "workers", args.workers, jobs) as (pool, cold):
        write_json(run / "startup.json", cold)
        observer = ObservedPool(pool) if name != "plain" else pool
        start = perf_counter()
        fights = observer.fly(rollout.rollout, jobs, lambda: False)
        elapsed = perf_counter() - start
        stats = observer.batches[0][1] if name != "plain" else None
        result, details = batch_summary(jobs, fights, panel["rows"], elapsed, args.workers, stats)
        write_json(run / "jobs.json", details)
        write_json(run / "result.json", dict(**result, cold_seconds=cold["cold_seconds"]))
        if audit is not None:
            audit(pool, cold, manifest, jobs)
    if trainer.game_changed():
        raise RuntimeError("Game changed during noise measurement")


def benchmark(run, args):
    check_paths(run)
    from work.ppo.performance_inputs import identity

    manifest = records.base_manifest(run)
    manifest.update(panel=args.panel, ship=args.ship, workers=args.workers, pairs=args.pairs,
                    fixtures=str(args.fixtures), backend=args.backend, arms=["A", "B", "plain"])
    write_json(run / "manifest.json", manifest)
    expected = None
    pairs = []
    with (run / "runs.jsonl").open("x", encoding="utf-8") as log:
        for i in range(args.pairs):
            times = {}
            for name in (("A", "B", "plain") if i % 2 == 0 else ("plain", "B", "A")):
                root = run / f"{i+1}-{name}"
                with patch.dict(os.environ, environment(root)):
                    process = multiprocessing.get_context("spawn").Process(target=arm, args=(root, name, args))
                    process.start()
                    process.join()
                if process.exitcode:
                    raise RuntimeError(f"{root.name} failed with {process.exitcode}")
                info = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
                result = json.loads((root / "result.json").read_text(encoding="utf-8"))
                log.write(json.dumps(dict(pair=i+1, arm=name, **result)) + "\n")
                log.flush()
                signature = identity([info[k] for k in ("source", "packages", "game_and_assets", "inputs_sha256")]
                                     + [result["digest"]])
                if expected is not None and signature != expected:
                    raise RuntimeError(f"Source, inputs or outputs changed in {root.name}")
                expected = signature
                times[name] = result["seconds"]
                print(root.name, times[name], flush=True)
            pairs.append(times)
    timing = dict(noise=paired_times([(p["A"], p["B"]) for p in pairs]),
                  instrumentation=paired_times([(p["plain"], p["A"]) for p in pairs]))
    write_json(run / "timing.json", timing)
    lines = [f"# {args.ship} {args.panel} control, {args.workers} workers", "",
             f"Matched signature {expected}.", *[f"- {k} median ratio {v['median']:.4f}, "
             f"95% interval {v['interval']}." for k, v in timing.items()]]
    (run / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--panel", choices=("quick", "mixed"), default="mixed")
    parser.add_argument("--ship", default="Yehat")
    parser.set_defaults(backend="python", repeats=1)
    args = parser.parse_args()
    if args.workers < 1 or args.pairs < 1:
        parser.error("Positive workers and pairs required")
    args.fixtures = args.fixtures.resolve(strict=True)
    run = new_run(args.run_id)
    with patch.dict(os.environ, environment(run)), patch.object(tempfile, "tempdir", str(run)):
        benchmark(run, args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
