"""Create a private Learn input with the real copy, pool draws and critic warmup."""

import argparse
from contextlib import closing, contextmanager
from dataclasses import asdict
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import tempfile
from time import perf_counter
from unittest.mock import patch

from work.ppo import performance_records as records
from work.ppo.performance_learning import SHIP, canonical, learner_hashes
from work.ppo.probe_environment import digest, new_run
from work.ppo.training_performance import THREADS, check_paths, environment, pool_for, write_json


def file_hashes(tree):
    result = {}
    for path in tree.rglob("*"):
        if path.resolve() != path:
            raise ValueError(f"Unexpected link in checkpoint {path}")
        if path.is_file():
            result[path.relative_to(tree).as_posix()] = digest(path)
    return result


def restore(source, target, files):
    if not files or file_hashes(source) != files:
        raise ValueError("Checkpoint does not match its inventory")
    shutil.copytree(source, target)
    if file_hashes(target) != files:
        raise ValueError("Checkpoint changed during restore")


def training(root, tree, device, role="main"):
    from src.training.model_registry import PilotRepository
    from src.training.ppo import league, schedule, trainer

    repo = PilotRepository(tree / "default", tree / "models")
    pool = league.OpponentPool.beside(repo.user_dir)
    plan = tree / "pilot_training.json"
    for path in (repo.default_dir, repo.user_dir, pool.directory, plan):
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Unsafe training destination {path}")
    if not plan.exists():
        schedule.save_schedule(schedule.Schedule(ships=(SHIP,)).start_run({SHIP: 0}), plan)
    schedule_state = schedule.load_schedule(plan)
    session = trainer.ShipTraining(
        SHIP, device=device, repository=repo, pool=pool, role=role,
        exploiter_run=(schedule_state.starts[SHIP], schedule_state.phases), log=lambda _: None,
    )
    if not session._work.resolve().is_relative_to(root):
        raise ValueError("Unexpected pilot work directory")
    return closing(session)


def plan_for(session):
    """Freeze logical inputs, excluding temporary paths and wall clocks."""
    from src.training.ppo import trainer
    from work.ppo.performance_inputs import _row, identity

    session._ensure_learner()
    state = session.state
    seeds = trainer.iteration_seeds(state["seed_base"], session.iteration, session.role)
    matches = trainer.training_matches(SHIP, trainer.SHIP_TYPE_CATALOG_ORDER, seeds)
    choices = session.opponents_for(matches)
    return dict(role=session.role, iteration=session.iteration, seed_base=state["seed_base"], seeds=seeds,
                frames=session.fight_frames, pace=session.pace.to_json(),
                scores=dict(state["opponent_scores"]), policy=session.learner.pilot().matchup_key(SHIP),
                copy=identity(canonical(state["copy"])), hashes=learner_hashes(session.learner.state_dict()),
                rows=[_row(m, op, name) for m, (op, name) in zip(matches, choices, strict=True)])


def synchronize(device):
    if device == "cuda":
        import torch
        torch.cuda.synchronize()


@contextmanager
def timer(times, key, device):
    synchronize(device)
    start = perf_counter()
    yield
    synchronize(device)
    times[key] = perf_counter() - start


def timed_method(owner, attribute, times, key, device):
    original = getattr(owner, attribute)

    def measured(*args, **kwargs):
        with timer(times, key, device):
            return original(*args, **kwargs)

    return patch.object(owner, attribute, measured)


def manifest_for(run, args, panel):
    check_paths(run)
    from src.training.ppo import learner, trainer

    start = perf_counter()
    _, runtime = learner.configure_training(args.device)
    import torch
    if (args.device == "cuda") != torch.cuda.is_available():
        raise RuntimeError("Use the matching CPU or CUDA interpreter")
    synchronize(args.device)
    loaded = perf_counter() - start
    return dict(**records.base_manifest(run), panel=panel, workers=args.workers, device=args.device,
                backend="python", extension=None, precision="float32 policy and critic, float16 samples",
                runtime=runtime, torch_setup_seconds=loaded, evaluations={SHIP: trainer.evaluation_fingerprint(SHIP)},
                thread_environment={k: os.environ.get(k) for k in THREADS},
                workload=dict(ship=SHIP, frames=trainer.arena.DEFAULT_FRAMES, opponents=trainer.SHIP_TYPE_CATALOG_ORDER,
                              copy_first=trainer.COPY_FIRST_SEEDS, rounds=trainer.COPY_ROUNDS,
                              copy_seeds_per_round=trainer.COPY_SEEDS_PER_ROUND, share=trainer.COPY_STUDENT_SHARE,
                              check_seeds=trainer.EVALUATION_SEEDS, warmup=learner.WARMUP_ITERATIONS))


class PreparationPool:
    """Digest each batch before release. Account for that overhead separately."""

    def __init__(self, pool, run):
        self.pool = pool
        self.run = run
        self.batches = []

    def fly(self, function, jobs, should_abort, each):
        from src.training.ppo import rollout
        from work.ppo.performance_inputs import identity

        start = perf_counter()
        results = self.pool.fly(function, jobs, should_abort, each)
        end = perf_counter()
        rows = []
        for job, result in zip(jobs, results, strict=True):
            if function is rollout.copy_rollout:
                record = records.copy_record(*result)
            elif function is rollout.rollout:
                record = records.fight_record(job, result)
            else:
                record = asdict(result)
            rows.append(dict(match=asdict(job.match), result=record))
        name = f"{len(self.batches)+1}-{function.__name__}"
        write_json(self.run / (name + ".json"), rows)
        batch = dict(batch=name, jobs=len(rows), seconds=end - start, digest=identity(rows),
                     samples=sum(row["result"].get("samples", 0) for row in rows))
        print(name, batch["seconds"], flush=True)
        with (self.run / "runs.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(batch) + "\n")
        self.batches.append(dict(**batch, recording_seconds=perf_counter() - end))
        return results


def prepare(run, args):
    manifest = manifest_for(run, args, "learn-input")
    import torch
    from src.training.ppo import learner, trainer
    from work.ppo import performance_inputs as inputs

    fixtures, frozen, selection = inputs.prepare(run, args.fixtures)
    manifest.update(fixtures=str(fixtures), inputs_sha256=inputs.identity(frozen),
                    pilots=frozen["pilots"], selection_seconds=selection)
    write_json(run / "manifest.json", manifest)
    warm = inputs.replay_jobs(run / "pilots", frozen["panels"]["mixed"])
    tree = run / "checkpoint"
    times, fits, warmups = {}, [], []
    original = learner.fit_copy

    def fit(observations, labels, **kwargs):
        entry = dict(samples=len(labels), seed=kwargs["seed"])
        with timer(entry, "seconds", args.device):
            pilot, loss = original(observations, labels, **kwargs)
        fits.append(dict(**entry, loss=loss, pilot=pilot.matchup_key(SHIP)))
        return pilot, loss

    with training(run, tree, args.device) as main:
        for ship in inputs.CATALOG:
            pilot = trainer.PilotWeights.load(run / "pilots" / f"{ship}.npz")
            main.pool.add(ship, pilot, kind=trainer.ROLE_MAIN, iteration=0)
        with pool_for(run / "workers", args.workers, warm) as (pool, cold):
            write_json(run / "startup.json", cold)
            observed = PreparationPool(pool, run)
            with (
                patch.object(learner, "fit_copy", fit),
                timed_method(main, "evaluate_pilot", times, "copy_check", args.device),
                timed_method(main, "_save", times, "copy_save", args.device),
                timer(times, "make_copy", args.device),
            ):
                if not main.make_copy(observed):
                    raise RuntimeError("Copy was interrupted")
            times["copy_recording"] = sum(b["recording_seconds"] for b in observed.batches)
            if len(fits) != trainer.COPY_ROUNDS:
                raise RuntimeError("Missing copy round")
            for i in range(learner.WARMUP_ITERATIONS):
                plan = plan_for(main)
                stats = main.iterate(observed)
                if stats.policy_updated or stats.fights != trainer.FIGHTS_PER_ITERATION:
                    raise RuntimeError("Unexpected warmup")
                warmups.append(dict(plan=plan, stats=asdict(stats)))
            shutdown = perf_counter()
        times["shutdown"] = perf_counter() - shutdown
        ready = plan_for(main)
        if ready["policy"] != fits[-1]["pilot"]:
            raise RuntimeError("Policy changed before the first policy update")
    with training(run, tree, args.device, trainer.ROLE_EXPLOITER) as exploiter:
        other = plan_for(exploiter)
    if trainer.game_changed():
        raise RuntimeError("Game changed while preparing Learn")
    result = dict(files=file_hashes(tree), ready=ready, exploiter=other, fits=fits,
                  batches=observed.batches, warmups=warmups, seconds=times, parent_peak_bytes=records.peak_bytes(),
                  gpu_peak_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else None)
    write_json(run / "checkpoint.json", result)
    summary = [f"# Learn input for {args.device}", "", f"Ready {inputs.identity(ready)}.",
               f"Copy including diagnostics {times['make_copy']:.3f} s. Recording {times['copy_recording']:.3f} s.",
               *[f"- {b['batch']} took {b['seconds']:.3f} s for {b['jobs']} jobs." for b in observed.batches]]
    (run / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(*summary, sep="\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--fixtures", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Positive worker count required")
    args.fixtures = args.fixtures.resolve(strict=True)
    run = new_run(args.run_id)
    with patch.dict(os.environ, environment(run)), patch.object(tempfile, "tempdir", str(run)):
        prepare(run, args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
