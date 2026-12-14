"""Phase 17. Measure World methods on identical lists without simulating motion."""

import argparse
from dataclasses import fields
import gc
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
from time import perf_counter
import tracemalloc
from unittest.mock import patch

from work.ppo import performance_native as native
from work.ppo import performance_records as records
from work.ppo.performance_compare import read, spawn
from work.ppo.performance_learning import paired_times
from work.ppo.probe_environment import digest, new_run
from work.ppo.training_performance import check_paths, environment, write_json


PASSES = {8: 12000, 22: 6000, 150: 1000}


def scene(size):
    from src.Battle.world import Ability, Asteroid, Planet, SpaceShip, World
    from src.collision_capabilities import AreaDamageCapabilities, CollisionCapabilities, CollisionRole

    roles = ["ship", "ship", "planet"] + ["asteroid"] * 5
    extras = ["projectile", "special_object", "projectile", "laser", "area"]
    roles.extend(extras[i % len(extras)] for i in range(size - len(roles)))
    classes = dict(ship=SpaceShip, planet=Planet, asteroid=Asteroid)
    objects = []
    for i, role in enumerate(roles):
        cls = classes.get(role, Ability)
        obj = cls.__new__(cls)
        obj.type = role
        obj.current_hp = 1
        obj.currently_alive = True
        obj.can_collide = i % 7 != 3
        obj.area_damage_pending = i % 2 == 0
        obj.collision_capabilities = CollisionCapabilities(CollisionRole[role.upper()])
        obj.area_damage_capabilities = AreaDamageCapabilities(emits=role == "area")
        obj.update = lambda: True
        objects.append(obj)
    return World(objects)


def describe(snapshot):
    """Canonicalize every group, keeping repeated entries and dictionary order."""
    indices = {id(obj): i for i, obj in enumerate(snapshot.objects)}
    result = {field.name: [indices[id(obj)] for obj in getattr(snapshot, field.name)]
              for field in fields(snapshot) if field.name != "spatial_categories"}
    result["spatial_categories"] = [(indices[key], sorted(value))
                                    for key, value in snapshot.spatial_categories.items()]
    return result


def measure(function, passes):
    function()
    start = perf_counter()
    for _ in range(passes):
        function()
    seconds = (perf_counter() - start) / passes

    # Empty freelists before the allocation probe. Hold any returned snapshot.
    gc.collect()
    tracemalloc.start()
    try:
        result = function()
        live, peak = tracemalloc.get_traced_memory()
        blocks = len(tracemalloc.take_snapshot().traces)
    finally:
        tracemalloc.stop()
    return dict(seconds=seconds, live_bytes=live, peak_bytes=peak, blocks=blocks)


def fixed(run, configure):
    configure(run)
    check_paths(run)
    from src.training.baseline import arena
    from work.ppo.performance_inputs import identity

    arena.request_current_process_below_normal_priority()
    arena.request_current_process_high_qos()
    groups, results = {}, {}
    for size, passes in PASSES.items():
        world = scene(size)
        held = world.frame_snapshot(include_collision=False)
        operations = dict(tracking=lambda: world.frame_snapshot(include_collision=False),
                          collision=world.collision_snapshot,
                          update=lambda: world.update_objects(frame_snapshot=held),
                          cleanup=world.remove_dead_collision_objects)
        results[size] = {name: measure(function, passes) for name, function in operations.items()}
        if held.objects != world.objects:
            raise RuntimeError("Changed fixed world")
        groups[size] = [describe(held), describe(world.collision_snapshot()), describe(world.frame_snapshot())]
    write_json(run / "groups.json", groups)
    write_json(run / "fixed.json", dict(results=results, groups=identity(groups), peak_bytes=records.peak_bytes()))


def benchmark(run, build):
    configs = dict(python=native.imports(build, False, native.WORLD), reuse=native.world_python(),
                   world=native.imports(build, True, native.WORLD))
    configs["python"](run)
    check_paths(run)
    manifest = records.base_manifest(run)
    manifest.update(passes=PASSES, pairs=3, build_sha256=digest(build / "manifest.json"),
                    module_hashes={k: v.hashes for k, v in configs.items()})
    write_json(run / "manifest.json", manifest)
    blocks = []
    expected = None
    with (run / "runs.jsonl").open("x", encoding="utf-8") as log:
        for i in range(manifest["pairs"]):
            block = {}
            for name in (configs if i % 2 == 0 else reversed(configs)):
                directory = run / f"{i+1}-{name}"
                spawn(directory, fixed, configs[name])
                row = read(directory / "fixed.json")
                log.write(json.dumps(dict(pair=i+1, arm=name, **row)) + "\n")
                if expected is None:
                    expected = row["groups"]
                if row["groups"] != expected:
                    raise RuntimeError(f"World groups changed in {directory.name}/groups.json")
                block[name] = row["results"]
            blocks.append(block)
    times = {}
    lines = ["# World bookkeeping", "", f"Group digest {expected}.", ""]
    for size, stages in blocks[0]["python"].items():
        for stage in stages:
            for arm in ("reuse", "world"):
                label = f"{size} {stage} {arm}"
                timing = paired_times([(b["python"][size][stage]["seconds"], b[arm][size][stage]["seconds"])
                                       for b in blocks])
                times[label] = timing
                lines.append(f"- {label} median time ratio {timing['median']:.4f}.")
    write_json(run / "timing.json", times)
    (run / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(*lines, sep="\n")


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
