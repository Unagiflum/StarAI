"""Replay real observation groups through Python, scalar wrappers and a packed loop."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import multiprocessing
import operator
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from work.ppo import performance_native as native
from work.ppo import performance_records as records
from work.ppo.performance_compare import read, spawn
from work.ppo.performance_learning import paired_times
from work.ppo.probe_environment import digest, new_run
from work.ppo.training_performance import check_paths, environment, pool_for, write_json


ARMS = ("python", "wrapper", "batch")
PASSES = 50


@dataclass(slots=True)
class Target:
    position: tuple
    name: str
    player_sort: float
    index: int


def capture(job):
    from src.training import observation
    from src.training.ppo import rollout

    groups = []
    original = observation._nearest_objects

    def record(origin, objects, count):
        targets = [(tuple(o.position), o.name or type(o.obj).__name__, o.player_sort) for o in objects]
        groups.append((tuple(origin), targets, count))
        return original(origin, objects, count)

    with patch.object(observation, "_nearest_objects", record):
        fight = rollout.rollout(job)
    return groups, records.fight_record(job, fight)


def errors(reference, candidate):
    import numpy as np

    diff = candidate - reference
    changed = np.flatnonzero(diff)
    return dict(changed=len(changed), first=int(changed[0]) if len(changed) else None,
                maximum=float(np.abs(diff).max()), p99=float(np.percentile(np.abs(diff), 99)),
                rms=float(np.sqrt(np.mean(diff ** 2))), bias=float(diff.mean()))


def boundary_checks():
    """Test real spawn and action decisions inside, on and outside their cutoffs."""
    from src import const, toroidal
    from src.Battle import battle_init, computer_control
    from src.Objects.object import PlayerObject
    from src.Objects.Ships.catalog import ABILITY_DEFINITIONS

    body = PlayerObject.__new__(PlayerObject)
    body.planet = SimpleNamespace(position=const.PLANET_POSITION, diameter=200, gravity=1)
    ship = SimpleNamespace(name="Shofixti", position=(0, 0))
    checks = (
        ("ships", (0, 0), const.SHIP_SPAWN_SEPARATION, operator.ge, battle_init.validate_ship_positions),
        ("gravity", const.PLANET_POSITION, const.GRAVITY_RANGE, operator.gt,
         lambda origin, point: battle_init.validate_ship_position(point)),
        ("range", ship.position, ABILITY_DEFINITIONS["ShofixtiA2"].range, operator.le,
         lambda origin, point: computer_control.computer_action2_allowed(ship, SimpleNamespace(position=point))),
    )
    results = {}
    for name, origin, radius, compare, allowed in checks:
        counts = Counter()
        first = None
        for i in range(4096):
            angle = (i + 0.5) * math.pi / 8192
            x = origin[0] + radius * math.cos(angle)
            y = origin[1] + radius * math.sin(angle)
            for adjacent in (math.nextafter(x, -math.inf), x, math.nextafter(x, math.inf)):
                point = (adjacent, y)
                expected = math.hypot(*toroidal.wrapped_delta(origin, point))
                actual = toroidal.wrapped_distance(origin, point)
                counts["inside" if expected < radius else "outside" if expected > radius else "equal"] += 1
                before = compare(expected, radius)
                after = allowed(origin, point)
                if name == "gravity":
                    body.position = point
                    clear = not any(body.get_gravity())
                    counts["reference_vs_physics"] += int(before != clear)
                    counts["selected_vs_physics"] += int(after != clear)
                if before != after:
                    counts["blocked" if before else "admitted"] += 1
                    if first is None:
                        first = dict(point=point, expected=expected, actual=actual, before=before, after=after)
                if not math.isfinite(actual) or abs(actual - expected) > 2 * math.ulp(expected):
                    counts["over_limit"] += 1
        results[name] = dict(radius=radius, counts=counts, first=first)
    return results


def qualifies(trial):
    """A tiny numerical error cannot excuse a changed discrete decision."""
    return (trial["max_ulps"] <= 2 and all(
        row["first"] is None and not row["counts"].get("over_limit")
        for row in trial["boundaries"].values()
    ))


def measure(run, name, configure, trace, checksum):
    configure(run)
    check_paths(run)
    import numpy as np
    from src import toroidal
    from src.training import observation
    from work.ppo.performance_inputs import identity

    if digest(trace) != checksum:
        raise ValueError("Changed geometry trace")
    groups = [(tuple(p), [Target(tuple(q), label, player, i) for i, (q, label, player) in enumerate(targets)], n)
              for p, targets, n in read(trace)]
    pairs = [(p, t.position) for p, targets, _ in groups for t in targets]
    times = {}

    def time_calls(label, function):
        value = function()  # Untimed validation and warmup.
        start = perf_counter()
        for _ in range(PASSES):
            function()
        times[label] = perf_counter() - start
        return value

    diagnostic = {}
    nearest = observation._nearest_objects
    results = {}
    if name == "batch":
        batch = sys.modules[native.GEOMETRY.name].batch

        def pack():
            return np.asarray([a + b for a, b in pairs], dtype=np.float64)

        packed = time_calls("pack", pack)
        for label, distances in (("delta", False), ("distance", True)):
            raw = time_calls(label + "_packed", lambda: batch(packed, distances=distances))
            time_calls(label + "_tolist", raw.tolist)
            results[label] = time_calls(label, lambda: batch(pack(), distances=distances).tolist())
        libc = time_calls("libc_packed", lambda: batch(packed, distances=True, test_libc=True))
        diagnostic = errors(np.asarray(results["distance"]), libc)

        def nearest(origin, objects, count):
            rows = np.asarray([origin + obj.position for obj in objects], dtype=np.float64)
            nearby = list(zip(objects, batch(rows).tolist(), strict=True))
            if len(nearby) > 1:
                nearby.sort(key=observation._slot_order)
                del nearby[count:]
            return nearby
    else:
        for label in ("delta", "distance"):
            function = getattr(toroidal, "wrapped_" + label)
            results[label] = time_calls(label, lambda: [function(a, b) for a, b in pairs])

    selected = time_calls("nearest", lambda: [nearest(p, targets, n) for p, targets, n in groups])
    hashes = {k: hashlib.sha256(np.asarray(v, dtype=np.float64).tobytes()).hexdigest() for k, v in results.items()}
    hashes["nearest"] = identity([[(t.index, d) for t, d in group] for group in selected])
    if name == "hypot":
        reference = np.asarray([math.hypot(*d) for d in results["delta"]])
        actual = np.asarray(results["distance"])
        diagnostic = errors(reference, actual)
        diagnostic.update(max_ulps=float((abs(actual - reference) / np.spacing(reference)).max()),
                          boundaries=boundary_checks(), reference=hashlib.sha256(reference.tobytes()).hexdigest())
    write_json(run / "result.json", dict(seconds=times, hashes=hashes, libc_error=diagnostic,
                                         peak_bytes=records.peak_bytes()))


def benchmark(run, args):
    configs = {name: native.imports(args.build, name != "python") for name in ARMS}
    if args.hypot:
        configs["hypot"] = native.imports(args.hypot, True, native.HYPOT)
    arms = tuple(configs)
    configs["python"](run)
    check_paths(run)
    from work.ppo import performance_inputs as inputs

    fixtures, frozen, selection = inputs.prepare(run, args.fixtures)
    manifest = records.manifest(run, args, fixtures, frozen, selection, ("Yehat",))
    if args.hypot:
        manifest["hypot_build_sha256"] = digest(args.hypot / "manifest.json")
    panel = manifest["jobs"]
    panel["rows"] = panel["rows"][:3]
    jobs = inputs.replay_jobs(run / "pilots", panel)
    with pool_for(run / "workers", 1, jobs, configure=configs["python"]) as (pool, cold):
        rows = pool.fly(capture, jobs, lambda: False)
    groups = [g for calls, _ in rows for g in calls]
    trace = run / "trace.json"
    write_json(trace, groups)
    checksum = digest(trace)
    manifest.update(build_sha256=digest(args.build / "manifest.json"), passes=PASSES, trace=checksum,
                    module_hashes={k: v.hashes for k, v in configs.items()}, precision="float64 geometry",
                    sizes=Counter(len(targets) for _, targets, _ in groups), warmup=cold,
                    jobs_captured=[row for _, row in rows])
    write_json(run / "manifest.json", manifest)
    expected = None
    blocks, trial = [], None
    with (run / "runs.jsonl").open("x", encoding="utf-8") as log:
        for i in range(3):
            block = {}
            for name in (arms if i % 2 == 0 else reversed(arms)):
                directory = run / f"{i+1}-{name}"
                spawn(directory, measure, name, configs[name], trace, checksum)
                row = read(directory / "result.json")
                log.write(json.dumps(dict(pair=i+1, arm=name, **row)) + "\n")
                hashes = row["hashes"].copy()
                if name == "hypot":
                    observed = dict(**row["libc_error"], candidate=hashes["distance"])
                    if trial is not None and trial != observed:
                        raise RuntimeError("C distances or boundary decisions did not repeat")
                    trial = observed
                    hashes["distance"] = trial["reference"]
                if expected is not None and hashes != expected:
                    raise RuntimeError(f"Geometry or selection changed at {directory.name}")
                expected = hashes
                block[name] = row["seconds"]
            blocks.append(block)
    timing = {name: {k: paired_times([(b["python"][k], b[name][k]) for b in blocks])
                     for k in expected} for name in arms[1:]}
    write_json(run / "timing.json", timing)
    lines = [f"Trace {checksum}, {len(groups)} groups, {PASSES} passes.",
             *[f"- {name} {k} median time ratio {v['median']:.4f}."
               for name, fields in timing.items() for k, v in fields.items()]]
    if trial:
        write_json(run / "hypot.json", dict(qualified=qualifies(trial), **trial))
        lines.append(f"C distance eligible {qualifies(trial)}. Maximum ULP error {trial['max_ulps']}.")
    (run / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(*lines, sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--hypot", type=Path, help="Also screen the private C distance against actual thresholds")
    parser.set_defaults(panel="quick", backend="python", workers=1, repeats=1)
    args = parser.parse_args()
    args.fixtures = args.fixtures.resolve(strict=True)
    args.build = args.build.resolve(strict=True)
    if args.hypot:
        args.hypot = args.hypot.absolute()
    run = new_run(args.run_id)
    with patch.dict(os.environ, environment(run)), patch.object(tempfile, "tempdir", str(run)):
        benchmark(run, args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
