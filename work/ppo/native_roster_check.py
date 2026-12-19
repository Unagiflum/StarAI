"""Untimed checks. Select a set of new hulls, one pairing or the final roster."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
from dataclasses import fields
from itertools import product
from unittest.mock import patch

from .native_combat import compact, start


def initialize():
    compact()
    from src.training.ppo import identity
    if identity.rollout_library() is None:
        raise RuntimeError("Build the current DLL first")


def compare(job, *, trace=True, verbose=False, controller=False):
    import numpy as np
    from src.training.ppo import identity, native, rollout
    from .native_combat import fixtures

    dll = identity.rollout_library()
    errors = {}
    maxima = {}
    batch = native.Batch(dll, [job])
    if not batch.indices:
        raise ValueError(f"Unsupported test {job}")
    with batch.running(1):
        owner = native.Owner(job, batch.pilots, trace=trace)
        if native.external_script(job):
            result = owner.scripted(dll, job)
        else:
            if dll.generate(ct.byref(owner.desc), batch.ptr):
                raise RuntimeError(job)
            result = owner.fight()
    if trace:
        if controller:
            if native.external_script(job) or job.opponent.pilot_path is not None:
                raise ValueError("A native scripted opponent is required")
            # Only change the decision implementation. Keep the same native
            # world so a mismatch can be attributed to the script directly.
            reference = native.Owner(job, batch.pilots, trace=True)
            expected = reference.scripted(dll, job)
            state, controls, raw, logits = reference.trace, reference.applied, reference.raw, reference.logits
        else:
            with patch.multiple(fixtures, KINDS=native.KINDS, STRIDE=native.STRIDE,
                                MAX_OBJECTS=native.CAPACITY):
                expected, state, controls, raw, logits, _ = fixtures.reference(job)
        for name, x, y, tol in (("state", state, owner.trace, 1e-10), ("raw", raw, owner.raw, 1e-10),
                                 ("mask", controls, owner.applied, 0), ("logits", logits, owner.logits, 1e-5)):
            with np.errstate(invalid="ignore"):
                difference = abs(x - y)
                difference[x == y] = 0  # Infinite lifetime on non-expiring objects.
            maxima[name] = float(difference.max())
            if not maxima[name] <= tol:
                bad = ~(difference <= tol)
                pos = tuple(map(int, np.unravel_index(bad.argmax(), bad.shape)))
                errors[name] = (pos, float(x[pos]), float(y[pos]))
        if verbose:
            return job, expected, state, controls, raw, logits, owner
    else:
        expected = rollout.rollout(job)
    if fixtures.fight_hash(expected) != fixtures.fight_hash(result):
        for f in fields(result):
            a, b = getattr(expected, f.name), getattr(result, f.name)
            if isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.shape == b.shape:
                if a.dtype != b.dtype:
                    errors[f.name] = (str(a.dtype), str(b.dtype))
                elif a.tobytes() != b.tobytes():
                    # Numerical equality hides the sign of zero. Report its
                    # index as well as both values when the bytes differ.
                    bits = np.dtype(f"u{a.itemsize}")
                    pos = tuple(map(int, np.argwhere(a.view(bits) != b.view(bits))[0]))
                    errors[f.name] = (pos, float(a[pos]), float(b[pos]))
            elif not np.array_equal(a, b):
                errors[f.name] = "shape or scalar"
        if not errors:
            errors["fight"] = "different hash despite numerically equal values"
    return len(expected.actions), int(expected.ends.sum()), errors, maxima


def check(item):
    return compare(item[0], trace=item[1], controller=item[2])


def jobs(root, protocol, names, modes, cells, frames, seed, pair=None, opponents=None):
    from src.training.baseline import arena
    from src.training.ppo import native, rollout
    from .native_combat import fixtures

    for cell in cells:
        directory = root / str(cell)
        directory.mkdir(exist_ok=True)
        with patch.object(fixtures, "SHIPS", native.SHIPS):
            fixtures.fixtures(directory, symmetric=cell % 2 == 0)
        mine, theirs = arena.CELLS[cell]
        pairs = [pair] if pair else product(native.SHIPS, repeat=2)
        for ship, enemy in pairs:
            if names and not {ship, enemy}.intersection(names):
                continue
            if opponents and enemy not in opponents:
                continue
            match = arena.ArenaMatch(ship, enemy, seed + cell, ship_condition=mine, opponent_condition=theirs)
            for mode in modes:
                choices = (rollout.Opponent(str(directory / f"{enemy}.npz"), greedy=cell == 1),
                           rollout.BASELINE, rollout.ORIGINAL)
                job = rollout.RolloutJob(
                    match, str(directory / f"{ship}.npz"), choices[mode], frames=frames,
                    damage_rewards=rollout.DamageRewards(1.4, 0.25), record_taken=True,
                    pace=rollout.PaceRule(5, on=cell != 2))
                yield job, protocol == "trace"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--new", nargs="+")
    group.add_argument("--opponents", nargs="+")
    group.add_argument("--pair", nargs=2)
    group.add_argument("--all", action="store_true")
    parser.add_argument("--modes", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--cells", nargs="+", type=int, default=[0, 3])
    parser.add_argument("--frames", type=int, default=480)
    parser.add_argument("--seed", type=int, default=131700)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--controller", action="store_true",
                        help="Isolate script differences using the same native combat on both sides")
    args = parser.parse_args()
    root = start()
    if args.controller and 0 in args.modes:
        parser.error("--controller requires --modes 1 and/or 2")
    protocol = "trace" if args.trace or args.controller else "sample"
    cases = [(j, trace, args.controller) for j, trace in jobs(
        root, protocol, args.new, args.modes, args.cells, args.frames, args.seed, args.pair, args.opponents
    )]
    if args.opponents:
        from src.training.ppo import native
        for job, _, _ in cases:
            if native.external_script(job):
                raise ValueError(f"Still using Python for {job.match.opponent}")
    if not cases:
        raise ValueError("Empty selection")
    failures = samples = lives = 0
    maxima = {}
    print(root.name, len(cases), "checks", flush=True)
    with ProcessPoolExecutor(max_workers=min(args.workers, len(cases)), initializer=initialize) as pool:
        results = zip(cases, pool.map(check, cases), strict=True)
        for i, ((job, _, _), (n, ends, errors, errors_max)) in enumerate(results, 1):
            for field, value in errors_max.items():
                maxima[field] = max(maxima.get(field, 0.), value)
            samples += n
            lives += ends
            if errors:
                failures += 1
                mode = 2 if job.opponent.original else int(job.opponent.pilot_path is None)
                print(job.match.ship, job.match.opponent, job.match.seed, mode, errors, flush=True)
            if i % (50 if args.opponents or args.controller else 250) == 0:
                print(i, "checked,", failures, "failures", flush=True)
    if maxima:
        print("Maximum absolute differences", maxima)
    print(len(cases), "fights", len(cases) * args.frames, "frames", samples, "samples", lives,
          "life ends", failures, "failures")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
