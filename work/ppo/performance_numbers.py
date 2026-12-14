"""Capture real observation reads once, then compare Python encoders on the same values."""

import argparse
from contextlib import ExitStack
from copy import copy
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import tempfile
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from work.ppo import performance_records as records
from work.ppo.performance_compare import observation_config, read
from work.ppo.performance_learning import paired_times
from work.ppo.probe_environment import digest, new_run
from work.ppo.training_performance import check_paths, environment, pool_for, write_json


HELPERS = ("_number", "_vector", "_has_position")


def capture(job):
    from src.training import observation
    from src.training.ppo import rollout

    calls = []
    missing = object()

    def record(index, function):
        def sample(obj, *args):
            key = args[0] if args else "position"
            value = getattr(obj, key, missing)
            fields = {} if value is missing else {key: copy(value)}
            calls.append((index, fields, args))
            return function(obj, *args)
        return sample

    with ExitStack() as stack:
        for index, name in enumerate(HELPERS):
            stack.enter_context(patch.object(observation, name, record(index, getattr(observation, name))))
        fight = rollout.rollout(job)
    return calls, records.fight_record(job, fight)


def measure(run, configure, trace, checksum):
    configure(run)
    check_paths(run)
    from src.training import observation
    from work.ppo.performance_inputs import identity

    if digest(trace) != checksum:
        raise ValueError("Observation trace changed")
    functions = [getattr(observation, name) for name in HELPERS]
    # Only deserialize the trace just created by this run's parent.
    calls = [(functions[i], SimpleNamespace(**fields), args) for i, fields, args in pickle.loads(trace.read_bytes())]
    result = identity([f(obj, *args) for f, obj, args in calls])
    start = perf_counter()
    for _ in range(10):
        for function, obj, args in calls:
            function(obj, *args)
    write_json(run / "result.json", dict(seconds=perf_counter() - start, digest=result, calls=10 * len(calls)))


def benchmark(run, args):
    configs = {k: observation_config(run / k, source)
               for k, source in zip(("A", "B"), args.observation, strict=True)}
    configs["A"](run)
    check_paths(run)
    from work.ppo import performance_inputs as inputs

    fixtures, frozen, selection = inputs.prepare(run, args.fixtures)
    manifest = records.manifest(run, args, fixtures, frozen, selection, ("Yehat",))
    panel = manifest["jobs"]
    panel["rows"] = panel["rows"][:3]
    jobs = inputs.replay_jobs(run / "pilots", panel)
    with pool_for(run / "workers", 1, jobs, configure=configs["A"]) as (pool, cold):
        rows = pool.fly(capture, jobs, lambda: False)
    calls = [call for trace, _ in rows for call in trace]
    trace = run / "trace.pkl"
    trace.write_bytes(pickle.dumps(calls))
    checksum = digest(trace)
    manifest.update(module_hashes={k: v.hashes for k, v in configs.items()}, trace=checksum,
                    counts={name: sum(i == pos for i, _, _ in calls) for pos, name in enumerate(HELPERS)},
                    warmup=cold, jobs_captured=[row for _, row in rows])
    write_json(run / "manifest.json", manifest)
    expected = None
    pairs = []
    with (run / "runs.jsonl").open("x", encoding="utf-8") as log:
        for i in range(3):
            times = {}
            for name in ("AB" if i % 2 == 0 else "BA"):
                root = run / f"{i+1}-{name}"
                with patch.dict(os.environ, environment(root)):
                    process = multiprocessing.get_context("spawn").Process(
                        target=measure, args=(root, configs[name], trace, checksum))
                    process.start()
                    process.join()
                if process.exitcode:
                    raise RuntimeError(f"Failed trace arm {root.name}")
                row = read(root / "result.json")
                log.write(json.dumps(dict(pair=i+1, arm=name, **row)) + "\n")
                if expected is not None and row["digest"] != expected:
                    raise RuntimeError(f"Changed numeric results in {root.name}")
                expected = row["digest"]
                times[name] = row["seconds"]
            pairs.append((times["A"], times["B"]))
    timing = paired_times(pairs)
    write_json(run / "timing.json", timing)
    text = f"Trace {checksum}, {len(calls)} reads, output {expected}, median B/A {timing['median']:.4f}."
    (run / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--observation", type=Path, nargs=2, required=True, metavar=("CONTROL", "CANDIDATE"))
    parser.set_defaults(backend="python", panel="quick", workers=1, repeats=1)
    args = parser.parse_args()
    args.fixtures = args.fixtures.resolve(strict=True)
    run = new_run(args.run_id)
    with patch.dict(os.environ, environment(run)), patch.object(tempfile, "tempdir", str(run)):
        benchmark(run, args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
