"""Untimed, resumable cross-process verification of the frozen fight plan."""

from contextlib import closing
from dataclasses import asdict, dataclass, replace
import json
import multiprocessing
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from src.training.baseline import arena
from src.training.ppo import league, rollout, trainer
from work.ppo import performance_records as records
from work.ppo.performance_inputs import identity
from work.ppo.performance_replay import TRACE_FRAMES, first_difference, trace_frames
from work.ppo.training_performance import THREADS, workers_for, write_json


HASH_SEEDS = (17, 83)
pause_events = None  # Bound in the spawned worker by the private initializer.


@dataclass(frozen=True)
class Case:
    kind: str
    source: int
    job: rollout.RolloutJob | rollout.CopyJob | rollout.EvaluationJob

    def inputs(self, manifest):
        job = self.job
        inputs = asdict(job)
        if self.kind == "deployment":
            match = rollout.with_evaluation_delays(job.match)
        else:
            match = rollout.with_training_delays(job.match)
        inputs["match"] = asdict(match)
        # Convert private paths to content identities, keeping the logical draw separately.
        for item in (inputs, inputs.get("opponent", {})):
            for key in ("pilot_path", "student_path"):
                if item.get(key):
                    item[key] = manifest["pilots"][Path(item[key]).stem]["arrays"]
        return dict(kind=self.kind, source=self.source, job=inputs,
                    input=identity(manifest["jobs"]["rows"][self.source]))


def cases(jobs, rows, panel):
    """Keep the ordinary batch intact. Check other production paths separately."""
    result = [Case("fight", i, job) for i, job in enumerate(jobs)]
    first = jobs[0]
    result.extend([
        Case("taken", 0, replace(first, record_taken=True)),
        Case("copy", 0, rollout.CopyJob(first.match)),
        Case("student", 0, rollout.CopyJob(first.match, first.pilot_path, trainer.COPY_STUDENT_SHARE)),
    ])
    seen = set()
    for i, (job, row) in enumerate(zip(jobs, rows, strict=True)):
        key = (row["controller"], row["ship"] if panel != "coverage" else None)
        if key not in seen:
            seen.add(key)
            result.append(Case("deployment", i, rollout.EvaluationJob(
                job.match, job.pilot_path, opponent=job.opponent, frame_limit=job.frames)))
            result.append(Case("trace", i, job))
    return result


def fly(case):
    job = case.job
    if case.kind in ("copy", "student"):
        arrays = rollout.copy_rollout(job)
        return records.copy_record(*arrays), dict(zip(("observations", "labels"), arrays))
    if case.kind == "deployment":
        row = asdict(rollout.evaluate(job))
        return dict(deployment=row, digest=identity(row)), {}
    fight = rollout.rollout(job)
    record = records.fight_record(job, fight, details=True)
    return dict(**record, net_harm=fight.net_harm), vars(fight)


def replay(case):
    """Expand only a failing case. Attach sample values to their actual decision ticks."""
    with trace_frames(limit=sys.maxsize) as trace:
        record, values = fly(case)
    if values:
        ticks = [row for row in trace if "1" in row["controls"]]
        for name, value in values.items():
            if value is None:
                continue
            if name == "quiet_cost":
                trace[-1][name] = value
            elif name == "final_observation":
                trace[-1][name] = value.tolist()
            else:
                for row, sample in zip(ticks, value, strict=True):
                    row[name] = sample.tolist()
    return dict(trace=trace, **record)


def check_one(task):
    index, case, signature, path, key = task
    if "torch" in sys.modules or arena._COMPACT_RESOURCES is None:
        raise RuntimeError("Expected a compact NumPy-only worker")
    if case.kind == "trace":
        with trace_frames() as trace:
            result, _ = fly(case)
        result["trace"] = trace
    else:
        result, _ = fly(case)
    record = dict(index=index, case=signature, **result)
    # Publish only complete jobs. An interrupted sweep can reuse them with the same manifest.
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(record=record, sha256=identity([key, record])), allow_nan=False),
                    encoding="utf-8")
    temp.replace(path)
    return record


def abandon(job):
    """Hold an active fight at tick one until FightPool's pause reaches the worker."""
    started, stopped = pause_events
    on_step = rollout.RecordingPilot.on_step

    def interrupt(self, sim):
        on_step(self, sim)
        if sim.frame_id == 1:
            started.set()
            if not arena._abandon.wait(timeout=30):
                raise RuntimeError("No pause reached the active worker")

    with patch.object(rollout.RecordingPilot, "on_step", interrupt):
        try:
            rollout.rollout(job)
        except arena.FightAbandoned:
            stopped.set()
            raise
    raise RuntimeError("Fight completed despite pause")


def pause_and_retry(pool, events, task):
    try:
        pool.fly(abandon, [task[1].job], events[0].is_set)
    except trainer.Paused:
        if not events[1].is_set() or pool.abandon.is_set():
            raise RuntimeError("Active fight was not abandoned and cleared")
    else:
        raise RuntimeError("Expected a real pause")
    return pool.fly(check_one, [task], lambda: False)[0]


def ordered_scores(rows, results):
    """Apply the real smoothing rule in input order, independently for each trainee."""
    scores = {}
    for row, result in zip(rows, results[:len(rows)], strict=True):
        table = scores.setdefault(row["ship"], {})
        name = row["opponent_id"]
        league.update_scores(table, [name], [SimpleNamespace(net_harm=result["net_harm"])])
        result["score"] = [name, table[name]]
    return scores


def manifest_key(manifest):
    # Ignore only the run location, invocation spelling and non-repeatable sampler timer.
    data = {k: v for k, v in manifest.items() if k not in ("command", "fixtures", "selection_seconds")}
    return identity([manifest["command"][0], data])


def dispatch(pool, tasks, previous):
    results, remaining = {}, []
    for task in tasks:
        index, _, signature, path, key = task
        cached = previous / path.name if previous else None
        if cached and cached.is_file():
            saved = json.loads(cached.read_text(encoding="utf-8"))
            row = saved["record"]
            if (row["index"] != index or row["case"] != signature
                    or saved["sha256"] != identity([key, row])):
                raise ValueError(f"Invalid verification record for job {index}")
            write_json(path, saved)
            results[index] = row
        else:
            remaining.append(task)
    flown = pool.fly(check_one, remaining, lambda: False)
    for task, row in zip(remaining, flown, strict=True):
        if row["index"] != task[0]:
            raise RuntimeError("FightPool changed job order")
        results[row["index"]] = row
    return [results[i] for i in range(len(tasks))], len(tasks) - len(remaining)


def mismatch(directory, plan, manifest, delta, left, right, seeds, *, configure=None):
    """Save both original records and fresh full diagnostic replays of the first failure."""
    index = delta["job"]
    case = plan[index]
    failure = dict(first=delta, inputs=case.inputs(manifest), expected=left[index], actual=right[index])
    path = directory / "mismatch.json"
    write_json(path, failure)
    expanded = []
    for name, seed in zip(("expected", "actual"), seeds):
        with (
            patch.dict(os.environ, PYTHONHASHSEED=str(seed)),
            workers_for(directory / name, 1, configure=configure) as pool,
        ):
            result = pool.fly(replay, [case], lambda: False)[0]
        (directory / f"{name}.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
        expanded.append(result)
    detail = first_difference([expanded[0]], [expanded[1]])
    if detail:
        detail["job"] = index
        failure["replay"] = detail
    else:
        failure["replay"] = "Did not recur in isolated workers"
    write_json(path, failure)
    raise RuntimeError(f"Replay mismatch {detail or delta}. See {path}")


def passes(run, args, *, configure=None):
    """Start each group with a new interpreter. Keep the first pool for both order checks."""
    groups = [(args.workers, HASH_SEEDS[0], ("fresh", "warm", "reverse")),
              (args.workers, HASH_SEEDS[1], ("hash",))]
    if args.workers != 1:
        groups.append((1, HASH_SEEDS[0], ("serial",)))
    for repeat in range(1, args.repeats + 1):
        for workers, seed, arms in groups:
            pause = (multiprocessing.Event(), multiprocessing.Event()) if workers == 1 else None
            root = run / f"{repeat}-{arms[0]}" / "workers"
            with (
                patch.dict(os.environ, PYTHONHASHSEED=str(seed)),
                workers_for(root, workers, pause=pause, configure=configure) as pool,
            ):
                for arm in arms:
                    yield f"{repeat}-{arm}", pool, seed, pause if arm == arms[-1] else None


def verify(run, manifest, jobs, args, *, configure=None):
    rows = manifest["jobs"]["rows"]
    plan = cases(jobs, rows, args.panel)
    inputs = [case.inputs(manifest) for case in plan]
    manifest["verification"] = dict(hash_seeds=HASH_SEEDS, trace_frames=TRACE_FRAMES, cases=inputs,
                                    threads={k: os.environ.get(k, "1") for k in THREADS})
    write_json(run / "manifest.json", manifest)
    key = manifest_key(manifest)
    if args.resume:
        previous = json.loads((args.resume / "manifest.json").read_text(encoding="utf-8"))
        if manifest_key(previous) != key:
            raise ValueError("Cannot resume a different verification manifest")
    summary = [f"# {args.panel} replay verification", "", f"Manifest identity `{key}`.", ""]
    reference = None
    with (
        (run / "runs.jsonl").open("x", encoding="utf-8") as log,
        closing(passes(run, args, configure=configure)) as groups,
    ):
        for label, pool, seed, pause in groups:
            directory = run / label
            directory.mkdir(exist_ok=True)
            tasks = [(i, case, identity(inputs[i]), directory / f"{i}.json", (key, label))
                     for i, case in enumerate(plan)]
            if label.endswith("-reverse"):
                tasks.reverse()
            cached = args.resume / label if args.resume else None
            results, reused = dispatch(pool, tasks, cached)
            scores = ordered_scores(rows, results)
            if reference is None:
                reference = results
            delta = first_difference(reference, results)
            if delta:
                mismatch(directory, plan, manifest, delta, reference, results, (HASH_SEEDS[0], seed),
                         configure=configure)
            for case, row in zip(plan, results, strict=True):
                if case.kind == "trace" and row["digest"] != results[case.source]["digest"]:
                    raise RuntimeError(f"Instrumentation changed fight {case.source} in {label}")
            if pause:
                task = (0, plan[0], identity(inputs[0]), directory / "retry.json", (key, label))
                retry = pause_and_retry(pool, pause, task)
                ordered_scores(rows[:1], [retry])
                delta = first_difference([reference[0]], [retry])
                if delta:
                    mismatch(directory, plan, manifest, delta, reference, [retry], (HASH_SEEDS[0], seed),
                             configure=configure)

            # Retain a directly comparable E0/E1 digest in addition to the stricter verification digest.
            batches = {ship: identity([(inputs[i]["input"], results[i]["digest"])
                                       for i, row in enumerate(rows) if row["ship"] == ship])
                       for ship in manifest["ships"]}
            record = dict(arm=label, workers=pool.workers, hash_seed=seed, reused=reused, retried=bool(pause),
                          jobs=len(rows), cases=len(plan), digest=identity(results), scores=scores, batches=batches,
                          frames=sum(j.frames for j in jobs), samples=sum(r["samples"] for r in results[:len(rows)]))
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            summary.append(f"- {label}, {pool.workers} workers, seed {seed}, {reused} reused, "
                           f"pause/retry {bool(pause)}, digest `{record['digest']}`.")
            print(label, len(plan), record["digest"], flush=True)
    if trainer.game_changed():
        raise RuntimeError("Game changed during verification")
    (run / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
