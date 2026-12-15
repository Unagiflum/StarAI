"""Measure a restored production iteration, private checks, exploiter and pause."""

import argparse
from contextlib import ExitStack, closing
from dataclasses import asdict
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import tempfile
from time import perf_counter
from unittest.mock import patch

from work.ppo import performance_records as records
from work.ppo.performance_checkpoint import manifest_for, plan_for, restore, timed_method, timer, training
from work.ppo.performance_learning import SHIP, FRAMES, OPPONENTS, RecordedPool, learner_hashes, snapshot
from work.ppo.performance_stages import ObservedPool, batch_summary, stages
from work.ppo.probe_environment import OUTPUT, digest, new_run
from work.ppo.training_performance import environment, pool_for, write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reference_update(run, reference, device, pool):
    """Warm up the learner with the small phase 6 update, independently of Learn."""
    from src.training.ppo import trainer
    from work.ppo.performance_inputs import identity

    tree = run / "reference"
    checkpoint = read(reference / "checkpoint.json")
    restore(reference / "continuous/checkpoint", tree, checkpoint["files"])
    expected = read(reference / "continuous/result.json")["policy"]
    with (
        patch.object(trainer, "SHIP_TYPE_CATALOG_ORDER", OPPONENTS),
        training(run, tree, device) as session,
    ):
        session.fight_frames = FRAMES
        if snapshot(session) != checkpoint["ready"]:
            raise RuntimeError("Small reference checkpoint did not replay")
        observed = RecordedPool(pool)
        stats = session.iterate(observed)
        jobs = [job for job in expected["jobs"] if job["kind"] == "rollout"]
        hashes = learner_hashes(session.learner.state_dict())
        if (identity(observed.rows) != identity(jobs) or asdict(stats) != expected["stats"]
                or any(expected["state"][k] != value for k, value in hashes.items())):
            raise RuntimeError("Small reference update changed")
    return identity([jobs, hashes])


def verify_jobs(session, plan, jobs):
    from src.training.ppo import league, trainer
    from work.ppo.performance_inputs import _row

    names = {str(entry.path(session.pool)): entry.name for entry in session.pool.all_entries()}
    paths = {job.pilot_path for job in jobs}
    if len(paths) != 1 or trainer.PilotWeights.load(paths.pop()).matchup_key(SHIP) != plan["policy"]:
        raise RuntimeError("Wrong learner weights")
    for job, expected in zip(jobs, plan["rows"], strict=True):
        op = job.opponent
        scripted = league.original_name if op.original else league.baseline_name
        name = names[op.pilot_path] if op.pilot_path else scripted(job.match.opponent)
        if (expected != _row(job.match, op, name) or job.frames != plan["frames"]
                or job.pace.to_json() != plan["pace"] or job.record_taken):
            raise RuntimeError(f"Changed job for {job.match}")


def serialization_cost(fights):
    """A local estimate outside wall timing, not a sum of overlapping deliveries."""
    size = 0
    start = perf_counter()
    for fight in fights:
        payload = pickle.dumps(fight, protocol=pickle.DEFAULT_PROTOCOL)
        size += len(payload)
        pickle.loads(payload)
    return dict(bytes=size, roundtrip_seconds=perf_counter() - start)


def iterate(run, session, plan, pool):
    import torch
    from src.training.ppo import league, trainer
    from work.ppo.performance_inputs import identity

    device = session.device
    if plan_for(session) != plan or len(plan["rows"]) != trainer.FIGHTS_PER_ITERATION:
        raise RuntimeError("Restored learner or regenerated draw differs from frozen plan")
    observed = ObservedPool(pool)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = {}
    with (
        timed_method(session, "opponents_for", times, "selection", device),
        timed_method(league, "update_scores", times, "scores", device),
        timed_method(session.learner, "update", times, "update", device),
        timed_method(session, "_save", times, "save", device),
        timer(times, "iterate", device),
    ):
        stats = session.iterate(observed)
    peak = records.peak_bytes()
    gpu_peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
    (jobs, workers, elapsed, fights), = observed.batches
    times["dispatch"] = elapsed
    verify_jobs(session, plan, jobs)
    summary, rows = batch_summary(jobs, fights, plan["rows"], elapsed, pool.workers, workers)
    write_json(run / f"{session.role}-jobs.json", rows)
    state = trainer._read_state(session.state_path)
    hashes = learner_hashes(state["learner"])
    if (stats.policy_updated != (session.role == trainer.ROLE_MAIN)
            or stats.fights != len(rows) or stats.samples != summary["decisions"]
            or state["iteration"] != plan["iteration"] + 1
            or state["opponent_scores"] != session.state["opponent_scores"]
            or hashes != learner_hashes(session.learner.state_dict())
            or hashes["critic"] == plan["hashes"]["critic"]
            or stats.policy_updated != (hashes["policy"] != plan["hashes"]["policy"])):
        raise RuntimeError("Missing update or invalid checkpoint")
    target = dict(fights=summary["digest"], stats=asdict(stats), hashes=hashes, scores=state["opponent_scores"])
    return dict(phase=session.role, seconds=times, batch=summary, output=target, digest=identity(target),
                checkpoint_bytes=session.state_path.stat().st_size, serialization=serialization_cost(fights),
                parent_peak_bytes=peak, gpu_peak_bytes=gpu_peak), jobs


def check(run, session, pool, cached):
    from src.training.ppo import trainer
    from work.ppo.performance_inputs import identity

    # Reopen the same store to test the disk cache. The copy's store stays untouched.
    observed = ObservedPool(pool)
    times = {}
    name = "cached" if cached else "uncached"
    with closing(trainer.PilotChecks(SHIP, store=run / "checks", log=lambda _: None)) as checks:
        with timer(times, "check", session.device):
            path = checks.pilot_file(session.learner.pilot(), name)
            evaluation = checks.evaluate_pilot(observed, path, iteration=session.iteration)
    if len(observed.batches) != (1 if cached else 2):
        raise RuntimeError("Unexpected number of check batches")
    batches = []
    for jobs, workers, elapsed, results in observed.batches:
        rows = [dict(match=asdict(job.match), result=asdict(result)) for job, result in zip(jobs, results, strict=True)]
        kind = "pilot" if jobs[0].pilot_path else "baseline"
        write_json(run / f"{name}-{kind}.json", dict(rows=rows, workers=workers))
        batches.append(dict(kind=kind, seconds=elapsed, fights=len(rows), frames=sum(r.frames for r in results),
                            digest=identity(rows), **stages(workers, elapsed, pool.workers)))
    return dict(phase=name, seconds=times, batches=batches, digest=identity(evaluation))


def pause(pool, jobs):
    """Request a pause between polls while a full set of real fights is in progress."""
    from src.training.ppo import trainer

    request = perf_counter() + 0.250
    seen = None

    def stop():
        nonlocal seen
        if perf_counter() >= request:
            seen = perf_counter()
            return True
        return False

    try:
        pool.fly(trainer.rollout, jobs, stop)
    except trainer.Paused:
        return dict(request_to_return=perf_counter() - request, poll_delay=seen - request,
                    workers=pool.workers, poll_period=trainer.POLL_SECONDS)
    raise RuntimeError("Pause did not interrupt the batch")


def benchmark(run, args, *, audit=None):
    manifest = manifest_for(run, args, "learn")
    from src.training.ppo import trainer
    from work.ppo import performance_inputs as inputs

    source = read(args.input / "manifest.json")
    checkpoint = read(args.input / "checkpoint.json")
    for key in ("runtime", "game_and_assets", "workload", "evaluations"):
        if source[key] != json.loads(json.dumps(manifest[key])):
            raise ValueError(f"Incompatible Learn checkpoint {key}")
    manifest.update(checkpoint=digest(args.input / "checkpoint.json"), generator=digest(args.input / "manifest.json"),
                    pilots=source["pilots"], jobs=checkpoint["ready"], exploiter=checkpoint["exploiter"],
                    reference=digest(args.reference / "checkpoint.json") if args.reference else None)
    write_json(run / "manifest.json", manifest)
    tree = run / "training"
    times = {}
    with timer(times, "restore_files", args.device):
        restore(args.input / "checkpoint", tree, checkpoint["files"])
    summary = [f"# Learn for {args.device}", ""]

    def record(result):
        with (run / "runs.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(result, allow_nan=False) + "\n")
        line = f"- {result['phase']} {result['seconds']} digest {result['digest']}."
        print(line, flush=True)
        summary.append(line)

    with ExitStack() as stack:
        with timer(times, "load_learner", args.device):
            main = stack.enter_context(training(run, tree, args.device))
            main._ensure_learner()
        # Use the actual saved player and opponents to warm assets on every worker.
        path = main._pilot_file(main.learner.pilot(), "warm")
        plan = checkpoint["ready"]
        matches = trainer.training_matches(SHIP, inputs.CATALOG, plan["seeds"])
        warm = [trainer.RolloutJob(m, path, op) for m, (op, _) in zip(matches, main.opponents_for(matches), strict=True)]
        with pool_for(run / "workers", args.workers, warm) as (pool, cold):
            if args.reference:
                with timer(times, "small_reference", args.device):
                    cold["reference_digest"] = reference_update(run, args.reference, args.device, pool)
            write_json(run / "startup.json", cold)
            result, jobs = iterate(run, main, plan, pool)
            record(result)
            if audit is not None:
                audit(pool, cold, manifest, jobs)
            if not args.iteration_only:
                fresh = check(run, main, pool, False)
                record(fresh)
                cached = check(run, main, pool, True)
                record(cached)
                if (fresh["digest"] != cached["digest"]
                        or fresh["batches"][-1]["digest"] != cached["batches"][-1]["digest"]):
                    raise RuntimeError("Cached evaluation changed")
                with training(run, tree, args.device, trainer.ROLE_EXPLOITER) as other:
                    result, _ = iterate(run, other, checkpoint["exploiter"], pool)
                    record(result)
                times["pause"] = pause(pool, jobs)
            start = perf_counter()
        times["shutdown"] = perf_counter() - start
    if trainer.game_changed():
        raise RuntimeError("Game changed during Learn")
    write_json(run / "overhead.json", times)
    summary.append(f"\nAdditional seconds {times}.")
    (run / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Small phase 6 replay for learner warmup")
    parser.add_argument("--iteration-only", action="store_true", help="Repeat the main update without the side panels")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Positive worker count required")
    for key in ("input", "reference"):
        path = getattr(args, key)
        if path:
            path = path.resolve(strict=True)
            if not path.is_relative_to(OUTPUT):
                parser.error("Use private inputs from the performance directory")
            setattr(args, key, path)
    run = new_run(args.run_id)
    with patch.dict(os.environ, environment(run)), patch.object(tempfile, "tempdir", str(run)):
        benchmark(run, args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
