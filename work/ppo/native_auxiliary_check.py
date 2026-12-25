"""Untimed differential checks for deployments and copy demonstrations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
from unittest.mock import patch

from .native_combat import start
from .native_roster_check import initialize


def compare(job):
    from src.training.ppo import identity, native, rollout
    import numpy as np

    batch = native.Batch(identity.rollout_library(), [job])
    if not batch.indices:
        raise ValueError(job)
    with batch.running(1):
        actual = batch.fight(job)
    errors = {}
    if isinstance(job, rollout.EvaluationJob):
        expected = rollout.evaluate(job)
        for k, v in asdict(expected).items():
            if getattr(actual, k) != v:
                errors[k] = (v, getattr(actual, k))
        return expected.frames, errors
    expected = rollout.copy_rollout(job)
    for key, a, b in zip(("observations", "labels"), expected, actual, strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            errors[key] = (a.shape, b.shape, str(a.dtype), str(b.dtype))
        elif a.tobytes() != b.tobytes():
            bits = np.dtype(f"u{a.itemsize}")
            pos = tuple(map(int, np.argwhere(a.view(bits) != b.view(bits))[0]))
            errors[key] = (pos, float(a[pos]), float(b[pos]))
    return len(expected[1]), errors


def examples(root, options):
    from src.training.baseline import arena
    from src.training.ppo import native, rollout
    from .native_combat import fixtures

    if options.mode not in ("baseline", "expert"):
        with patch.object(fixtures, "SHIPS", native.SHIPS):
            fixtures.fixtures(root, symmetric=options.mode != "student")
    ships = native.SHIPS
    if options.pair:
        pairs = [options.pair]
    elif options.all:
        pairs = product(ships, repeat=2)
    else:
        pairs = [(a, ships[(i + options.offset) % len(ships)]) for i, a in enumerate(ships)]
    for i, (a, b) in enumerate(pairs):
        for cell in options.cells:
            p, q = arena.CELLS[cell]
            match = arena.ArenaMatch(a, b, options.seed + i + cell, ship_condition=p, opponent_condition=q)
            path = str(root / (a + ".npz"))
            if options.mode in ("expert", "student"):
                yield rollout.CopyJob(match, path if options.mode == "student" else None, options.share)
            else:
                opponent = rollout.BASELINE
                if options.mode == "panel":
                    opponent = rollout.Opponent(str(root / (b + ".npz")), greedy=cell % 2 == 0)
                elif options.mode == "original":
                    opponent = rollout.ORIGINAL
                yield rollout.EvaluationJob(match, None if options.mode == "baseline" else path,
                                            greedy=cell % 2 == 0, opponent=opponent,
                                            frame_limit=options.frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("baseline", "pilot", "panel", "original", "expert", "student"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true")
    group.add_argument("--pair", nargs=2)
    parser.add_argument("--offset", type=int, default=7)
    parser.add_argument("--frames", type=int, default=None, help="Override the deployment cap")
    parser.add_argument("--cells", type=int, nargs="+", default=[0, 3])
    parser.add_argument("--seed", type=int, default=131700)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--share", type=float, default=.5)
    options = parser.parse_args()
    root = start()
    jobs = list(examples(root, options))
    print(root.name, options.mode, len(jobs), flush=True)
    count = errors = 0
    with ProcessPoolExecutor(max_workers=options.workers, initializer=initialize) as executor:
        for i, (job, (n, diff)) in enumerate(zip(jobs, executor.map(compare, jobs), strict=True), 1):
            count += n
            if diff:
                print(job.match.ship, job.match.opponent, job.match.seed, diff, flush=True)
                errors += 1
            if i % 100 == 0:
                print(i, "checked", errors, "failures", flush=True)
    print(len(jobs), "cases", count, "frames or sample rows", errors, "failures")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
