"""Time a complete, panel-bearing turn on a private restored CUDA checkpoint.

Only run in an explicitly confirmed pause. Keep the frozen evaluation rows
and their inputs for untimed comparisons outside the measurement window.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
import shutil
from time import perf_counter
from unittest.mock import patch

from .native_combat import start
from .native_rollout_benchmark import read_checkpoint


def save_checks(root, checks):
    from .native_combat.window import write

    names = {}

    def keep(path):
        if path is None:
            return None
        path = Path(path).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Unexpected model outside private run")
        if path not in names:
            names[path] = f"model-{len(names)}.npz"
            shutil.copyfile(path, root / names[path])
        return names[path]

    blocks = []
    for name, jobs, rows in checks:
        cases = []
        for job, row in zip(jobs, rows, strict=True):
            data = asdict(job)
            data["pilot_path"] = keep(job.pilot_path)
            data["opponent"]["pilot_path"] = keep(job.opponent.pilot_path)
            cases.append(dict(job=data, expected=asdict(row)))
        blocks.append(dict(name=name, cases=cases))
    write(root / "checks.json", blocks)


def run_turn(root, session, pool, iterations, device):
    import torch
    from src.training.ppo import trainer
    from .native_combat.window import write
    from .performance_checkpoint import timer
    from .performance_learning import learner_hashes

    events, checks = [], []
    is_panel = False
    fly = pool.fly
    update, save = session.learner.update, session._save

    def timed(key, function, *args, **kwargs):
        row = dict(stage=key, iteration=session.iteration)
        with timer(row, "seconds", device):
            result = function(*args, **kwargs)
        events.append(row)
        return result, row

    def collect(fn, jobs, *args, **kwargs):
        if fn is trainer.rollout:
            name = "generate"
        elif fn is trainer.evaluate:
            name = "panel" if is_panel else "baseline" if jobs[0].pilot_path is None else "check"
        else:
            raise ValueError(fn)
        result, row = timed(name, fly, fn, jobs, *args, **kwargs)
        row["jobs"] = len(jobs)
        if name == "generate":
            row["samples"] = sum(map(len, result))
        else:
            row["frames"] = sum(x.frames for x in result)
            checks.append((name, jobs, result))
        return result

    def learn(*args, **kwargs):
        return timed("learn", update, *args, **kwargs)[0]

    def checkpoint(*args, **kwargs):
        return timed("save", save, *args, **kwargs)[0]

    first = session.iteration
    summary = {}
    torch.cuda.reset_peak_memory_stats()
    with ExitStack() as stack:
        stack.enter_context(patch.object(pool, "fly", collect))
        stack.enter_context(patch.object(session.learner, "update", learn))
        stack.enter_context(patch.object(session, "_save", checkpoint))
        with timer(summary, "turn", device):
            session.run(pool, target_iterations=first + iterations)
            is_panel = True
            panel = session.end_turn(pool, last=True)
    if panel is None or session.iteration != first + iterations:
        raise AssertionError("Incomplete turn")
    totals = Counter()
    counters = Counter()
    for event in events:
        name = event["stage"]
        totals[name] += event["seconds"]
        counters[name] += event.get("jobs", 1)
    summary.update(times=dict(totals), counts=dict(counters),
                   other=summary["turn"] - sum(totals.values()),
                   samples=sum(x.get("samples", 0) for x in events),
                   gpu_bytes=torch.cuda.max_memory_allocated())
    print(summary, flush=True)
    save_checks(root, checks)
    write(root / "turn.json", dict(
        summary=summary, events=events, learner=learner_hashes(session.learner.state_dict()),
        scores=session.state["opponent_scores"], panel=panel,
        updates=[{k: v for k, v in row.items() if not k.endswith("_seconds")}
                 for row in list(session.state["history"])[-iterations:]]))
    return summary


def compare_vector(root, pool, session):
    """Isolate the extra grouping for unreflected opponents on the initial plan."""
    from .native_combat.fixtures import fight_hash
    from .native_combat.projection import planned_jobs
    from .native_combat.window import write
    from src.training.ppo import native, trainer

    jobs = planned_jobs(session)
    if not native.shared_vector(pool.accelerator):
        raise RuntimeError("No compatible matrix-vector kernel")
    if len(jobs) != 300 or len(native.Batch(pool.accelerator, jobs).indices) != len(jobs):
        raise ValueError("Incomplete native comparison")
    reference = None
    records = []
    for trial in range(5):
        # Warm both paths, then use two measured pairs in each order.
        for enabled in ((False, True) if trial % 2 == 0 else (True, False)):
            with ExitStack() as stack:
                if not enabled:
                    stack.enter_context(patch.object(native, "shared_vector", lambda dll: False))
                start = perf_counter()
                fights = pool.fly(trainer.rollout, jobs, lambda: False)
                seconds = perf_counter() - start
            hashes = list(map(fight_hash, fights))
            del fights
            if reference is None:
                reference = hashes
            if hashes != reference:
                raise AssertionError("Changed fight in paired vector comparison")
            row = dict(pair=trial, vector=enabled, seconds=seconds)
            print(row, flush=True)
            records.append(row)
    write(root / "vector.json", dict(records=records, fights=reference))


def benchmark(root, checkpoint_id, *, vector=False):
    import torch
    from src.training.ppo import identity, learner, trainer, schedule
    from .performance_checkpoint import plan_for, restore, training
    from .native_combat.window import affinity, pin, status, write, inventory

    device = "cuda"
    checkpoint, plan, files = read_checkpoint(checkpoint_id, device)
    workers = pin(affinity())
    torch.set_num_threads(min(8, workers))
    learner.configure_training(device)
    tree = root / "restore"
    restore(checkpoint, tree, files)
    with trainer.open_pool(workers) as pool, training(root, tree, device) as session:
        if pool.accelerator is None or plan_for(session) != plan:
            raise ValueError("Accelerator missing or restored plan changed")
        before = perf_counter()
        processes = inventory(pool, workers)
        startup = perf_counter() - before
        write(root / "setup.json", dict(
            checkpoint=checkpoint_id, files=files, plan=plan, workers=workers, device=device,
            machine=status(), processes=processes, startup=startup, game=identity.game_fingerprint(),
            simulation=identity.loaded().simulation))
        print("Running turn", session.iteration, schedule.DEFAULT_TURN_ITERATIONS, workers, flush=True)
        session.on_update = lambda i: print("Updated", i, flush=True)
        run_turn(root, session, pool, schedule.DEFAULT_TURN_ITERATIONS, device)
        if vector:
            initial = root / "vector-control"
            restore(checkpoint, initial, files)
            with training(root, initial, device) as control:
                if plan_for(control) != plan:
                    raise ValueError("Vector comparison plan changed")
                compare_vector(root, pool, control)
        identity.require_current()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--compare-vector", action="store_true",
                        help="Also replay the initial 300 fights with and without vector grouping")
    parser.add_argument("--training-paused", action="store_true", required=True)
    args = parser.parse_args()
    directory = start()
    print("Private output", directory, flush=True)
    benchmark(directory, args.checkpoint, vector=args.compare_vector)
