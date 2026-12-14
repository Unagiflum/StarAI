"""Phase 15. Compare private cell masks on fixed frames and audit real dispatches."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from work.ppo import performance_native as native
from work.ppo import performance_profile as profile
from work.ppo import performance_records as records
from work.ppo.performance_compare import read, spawn
from work.ppo.performance_learning import paired_times
from work.ppo.probe_environment import ROOT, digest, new_run
from work.ppo.training_performance import check_paths, environment, pool_for, write_json


SEED = 131700
PASSES = 500
ITERATIONS = 31


def audit(task):
    """Record the actual physical candidates. CollisionMetrics would force buckets."""
    from src.Battle import collisions as c
    from src.training.ppo import rollout
    from work.ppo.performance_inputs import identity

    job, mode = task
    frame, phases, dispatch = c._handle_collision_frame, c._run_collision_phases, c._dispatch_collision_pair
    counts = Counter()
    candidates, contacts, order = [], [], {}

    def observe(objects, **kwargs):
        counts["frames"] += 1
        order.clear()
        order.update((id(obj), i) for i, obj in enumerate(objects))
        if mode == "brute":
            kwargs["broad_phase"] = c.BROAD_PHASE_BRUTE_FORCE
        return frame(objects, **kwargs)

    def physical(*args, **kwargs):
        index = kwargs["spatial_index"]
        counts["masked" if isinstance(index, c._PhysicalCellMasks) else mode] += 1
        return phases(*args, **kwargs)

    def record(first, second, context):
        pair = counts["frames"], order[id(first)], order[id(second)]
        candidates.append(pair)
        outcome = dispatch(first, second, context)
        if outcome.handled:
            contacts.append((*pair, outcome.name))
        return outcome

    def count(function):
        def wrapper(*args, **kwargs):
            counts[function.__name__] += 1
            return function(*args, **kwargs)
        return wrapper

    with ExitStack() as stack:
        for owner, name in ((c.responses, "solid_sweep_overlap"), (c.responses, "projectile_impact"),
                            (c, "laser_hit_info")):
            stack.enter_context(patch.object(owner, name, count(getattr(owner, name))))
        stack.enter_context(patch.object(c, "_handle_collision_frame", observe))
        stack.enter_context(patch.object(c, "_run_collision_phases", physical))
        stack.enter_context(patch.object(c, "_dispatch_collision_pair", record))
        result = records.fight_record(job, rollout.rollout(job))
    counts.update(candidates=len(candidates), contacts=len(contacts))
    return dict(fight=result, contacts=contacts, counts=counts, ordered_pairs=identity(candidates))


def flights(run, configure, pilots, panel, mode):
    configure(run)
    check_paths(run)
    from work.ppo.performance_inputs import replay_jobs

    jobs = replay_jobs(pilots, panel)
    with pool_for(run / "workers", 1, jobs, configure=configure) as (pool, cold):
        rows = pool.fly(audit, [(job, mode) for job in jobs], lambda: False)
    write_json(run / "startup.json", cold)
    write_json(run / "jobs.json", rows)


def components(scene):
    """Time independent stages with fresh frame caches and inert responses."""
    from src.Battle import collisions as c, collision_spatial_index as grid

    frame = c.World(scene).collision_snapshot()
    groups = dict(ships=[], planets=[], asteroids=[], special_objects=[], projectiles=frame.colliding_projectiles)

    def extract():
        with c.pair_geometry_cache():
            for obj in scene:
                grid.collision_extents(obj)

    def build():
        with c.pair_geometry_cache():
            return c._PhysicalCellMasks.from_groups(groups, frame.spatial_categories)

    index = build()

    def scan():
        c._run_collision_phases(groups, [], spatial_index=index)

    def combined():
        c._run_collision_phases(groups, [], spatial_index=build())

    def measure(function):
        function()
        start = perf_counter()
        for _ in range(PASSES):
            function()
        return (perf_counter() - start) / PASSES

    ignored = (c.CollisionOutcome.IGNORED, False)
    with patch.object(c, "_dispatch_and_refresh", lambda *args: ignored):
        return dict(extents=measure(extract), build=measure(build), scan=measure(scan), combined=measure(combined))


def fixed(run, configure):
    configure(run)
    check_paths(run)
    import benchmark_collision as bench
    from src.training.baseline import arena

    arena.request_current_process_below_normal_priority()
    arena.request_current_process_high_qos()
    args = SimpleNamespace(seed=SEED, warmups=2, iterations=ITERATIONS)
    results = {}
    with (patch.object(bench.BattleEffect, "from_blast", lambda *args, **kw: SimpleNamespace(effect=True)),
          patch.object(bench.BattleEffect, "play_boom", lambda damage: None)):
        for distribution in ("sparse", "dense"):
            scene = bench.build_scene("projectiles", 22, distribution, SEED)
            for obj in scene:
                obj.omnidirectional = True
                obj.masks = [bench.pygame.mask.Mask((12, 12), fill=True)]
            times = components(scene)
            cases = {}
            for n in (21, 22, 23):
                # benchmark_case's post-timing metrics select buckets. Only use its timers.
                case = bench.benchmark_case(args, "projectiles", n, distribution, "spatial")
                cases[n] = {k: case[k] for k in ("median_ms", "p95_ms")}
            results[distribution] = dict(seconds=times, frames=cases)
    write_json(run / "fixed.json", dict(results=results, peak_bytes=records.peak_bytes()))


def validate(rows):
    if rows["python"] != rows["masks"]:
        raise RuntimeError("Candidate order, contacts, exact calls or trajectory changed")
    for i, (actual, brute) in enumerate(zip(rows["masks"], rows["brute"], strict=True)):
        if actual["contacts"] != brute["contacts"] or actual["fight"] != brute["fight"]:
            raise RuntimeError(f"Brute-force difference at job {i}")


def benchmark(run, args):
    configs = {name: native.imports(args.build, name == "masks", native.MASKS) for name in ("python", "masks")}
    configs["python"](run)
    check_paths(run)
    from work.ppo import performance_inputs as inputs

    fixtures, frozen, selection = inputs.prepare(run, args.fixtures)
    manifest = records.manifest(run, args, fixtures, frozen, selection, inputs.SHIPS["mixed"])
    panel = manifest["jobs"]
    panel["rows"] = profile.select(panel["rows"])
    manifest.update(seed=SEED, passes=PASSES, iterations=ITERATIONS, warmups=2, pairs=3,
                    benchmark_sha256=digest(ROOT / "benchmark_collision.py"),
                    build_sha256=digest(args.build / "manifest.json"),
                    module_hashes={k: v.hashes for k, v in configs.items()})
    write_json(run / "manifest.json", manifest)
    blocks = []
    with (run / "runs.jsonl").open("x", encoding="utf-8") as log:
        for i in range(3):
            block = {}
            for name in (configs if i % 2 == 0 else reversed(configs)):
                directory = run / f"{i+1}-{name}"
                spawn(directory, fixed, configs[name])
                row = read(directory / "fixed.json")
                log.write(json.dumps(dict(pair=i+1, arm=name, **row)) + "\n")
                block[name] = row["results"]
            blocks.append(block)
    times = {}
    lines = ["# Small-frame selection", ""]
    for kind, result in blocks[0]["python"].items():
        for key in result["seconds"]:
            label = f"{kind} {key}"
            times[label] = paired_times([(b["python"][kind]["seconds"][key], b["masks"][kind]["seconds"][key])
                                         for b in blocks])
            lines.append(f"- {label} median time ratio {times[label]['median']:.4f}.")
    write_json(run / "timing.json", times)
    rows = {}
    for name in ("python", "masks", "brute"):
        root = run / name
        spawn(root, flights, configs.get(name, configs["python"]), run / "pilots", panel,
              "brute" if name == "brute" else "bucket")
        rows[name] = read(root / "jobs.json")
        totals = sum((Counter(r["counts"]) for r in rows[name]), Counter())
        lines.append(f"- {name} totals {dict(totals)}.")
    validate(rows)
    (run / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(*lines, sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.set_defaults(panel="mixed", backend="python", workers=1, repeats=1)
    args = parser.parse_args()
    args.fixtures = args.fixtures.resolve(strict=True)
    args.build = args.build.resolve(strict=True)
    run = new_run(args.run_id)
    with patch.dict(os.environ, environment(run)), patch.object(tempfile, "tempdir", str(run)):
        benchmark(run, args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
