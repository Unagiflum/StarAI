"""Phase 16. Compare both first-contact positions and impacts on identical paths."""

import argparse
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import tempfile
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from work.ppo import performance_native as native
from work.ppo import performance_records as records
from work.ppo.performance_compare import read, spawn
from work.ppo.performance_learning import paired_times
from work.ppo.probe_environment import digest, new_run
from work.ppo.training_performance import check_paths, environment, write_json


SEED = 131700
PASSES = 5


def cases(size, count=4096):
    """Freeze previous/current positions, logical size, canvas kind and mobility."""
    def body(start, end, kind="none"):
        return start, end, (10, 10), kind, True

    for kind in ("none", "full", "padded", "empty"):
        moving = body((0, 0), (100, 0), kind)
        for y in (0, math.nextafter(10, 0), 10, math.nextafter(10, math.inf)):
            yield moving, body((50, y), (50, y), kind)
        yield moving, moving
        yield body((0, 0), (0, 0), kind), body((0, 0), (0, 0), kind)
        yield body((size-50, 50), (50, size-50), kind), body((0, 0), (0, 0), kind)
        yield body((0, 0), (size/2, 0), kind), body((size/2, 0), (0, 0), kind)

    rng = random.Random(SEED)
    for i in range(count):
        # Bias toward seams and potential hits. Include misses and distinct
        # mask sizes, moving targets and immovable bodies with stale history.
        origin = [rng.uniform(0, size) if i % 2 else rng.uniform(-50, 50) for _ in range(2)]
        pair = []
        for side in (-1, 1):
            speed = [rng.uniform(-120, 120), rng.uniform(-60, 60)]
            shift = rng.choice((0, 0.5, rng.uniform(-35, 35)))
            start = [(origin[j] + shift - speed[j] / 2) % size for j in range(2)]
            end = [(start[j] + speed[j]) % size for j in range(2)]
            dims = rng.choice(((4, 6), (11, 17), (20, 20), (42, 22)))
            kind = rng.choice(("none", "full", "padded", "empty"))
            pair.append((start, end, dims, kind, side < 0 or i % 3 != 0))
        yield pair


def make_body(spec):
    import pygame

    previous, current, dims, kind, movable = spec
    mask = None
    if kind == "padded":
        mask = pygame.Mask((dims[0] + 7, dims[1] + 4))
        mask.draw(pygame.Mask(dims, fill=True), (3, 2))
    elif kind != "none":
        mask = pygame.Mask(dims, fill=kind == "full")
    return SimpleNamespace(position=list(current), previous_position=list(previous), size=list(dims),
                           can_move=movable, get_collision_mask=lambda: mask)


def fixed(run, configure, source, expected):
    configure(run)
    check_paths(run)
    from src.Battle import collision_geometry as g, collision_responses
    from src.training.baseline import arena
    from work.ppo.performance_inputs import identity

    arena.request_current_process_below_normal_priority()
    arena.request_current_process_high_qos()
    if digest(source) != expected or collision_responses.swept_overlap_positions is not g.swept_overlap_positions:
        raise RuntimeError("Different inputs or mixed sweep bindings")
    pairs = [(make_body(a), make_body(b)) for a, b in read(source)]
    outputs = []
    for a, b in pairs:
        first, second = g.swept_overlap_positions(a, b)
        impact = None if first is None else g.estimated_impact_at_positions(a, b, first, second)
        outputs.append((first, second, impact))
    write_json(run / "contacts.json", outputs)

    def exercise():
        with g.pair_geometry_cache():
            for a, b in pairs:
                g.swept_overlap_positions(a, b)

    exercise()
    start = perf_counter()
    for _ in range(PASSES):
        exercise()
    elapsed = perf_counter() - start
    write_json(run / "fixed.json", dict(seconds=elapsed / PASSES, contacts=identity(outputs),
                                        hits=sum(row[0] is not None for row in outputs),
                                        peak_bytes=records.peak_bytes()))


def benchmark(run, build):
    configs = {key: native.imports(build, key == "sweeps", native.SWEEPS) for key in ("python", "sweeps")}
    configs["python"](run)
    check_paths(run)
    from src import const

    paths = list(cases(const.ARENA_SIZE))
    source = run / "cases.json"
    write_json(source, paths)
    manifest = records.base_manifest(run)
    manifest.update(seed=SEED, cases=len(paths), input_sha256=digest(source), passes=PASSES, pairs=3,
                    build_sha256=digest(build / "manifest.json"),
                    module_hashes={k: v.hashes for k, v in configs.items()})
    write_json(run / "manifest.json", manifest)
    pairs = []
    expected = None
    with (run / "runs.jsonl").open("x", encoding="utf-8") as log:
        for i in range(manifest["pairs"]):
            times = {}
            for name in (configs if i % 2 == 0 else reversed(configs)):
                root = run / f"{i+1}-{name}"
                spawn(root, fixed, configs[name], source, manifest["input_sha256"])
                row = read(root / "fixed.json")
                log.write(json.dumps(dict(pair=i+1, arm=name, **row)) + "\n")
                if expected is None:
                    expected = row["contacts"]
                if row["contacts"] != expected:
                    raise RuntimeError(f"First contact or impact changed in {root.name}/contacts.json")
                times[name] = row["seconds"]
            pairs.append((times["python"], times["sweeps"]))
    timing = paired_times(pairs)
    write_json(run / "timing.json", timing)
    summary = (f"# Swept overlap\n\n{row['hits']} hits in {len(paths)} cases. Digest {expected}.\n"
               f"Median time ratio {timing['median']:.4f}, 95% interval {timing['interval']}.\n")
    (run / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--build", type=Path, required=True)
    args = parser.parse_args()
    run = new_run(args.run_id)
    with patch.dict(os.environ, environment(run)), patch.object(tempfile, "tempdir", str(run)):
        benchmark(run, args.build.resolve(strict=True))


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
