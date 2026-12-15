"""Serial PPO worker diagnostics. Replay the same flights for each instrument."""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import tempfile
from time import perf_counter
from unittest.mock import patch

from work.ppo import performance_records as records
from work.ppo.performance_checkpoint import restore
from work.ppo.performance_learning import SHIP
from work.ppo.probe_environment import OUTPUT, ROOT, digest, new_run
from work.ppo.training_performance import check_paths, environment, pool_for, write_json


# Frozen Mixed indices. Each trainee faces Coded, Original and neural opponents.
INDICES = (37, 154, 60, 445, 384, 337, 694, 664, 746)
MODULES = ("training/observation.py", "Battle/collisions.py", "Battle/world.py", "toroidal.py")
SAMPLE_CALLS = (100, 300, 500, 700, 900, 1100)


def category(path, name):
    name = name.rsplit(".", 1)[-1]
    if path == "src/training/observation.py":
        if name in ("build_observation_context", "_object_snapshot", "_context_for_viewer", "_held_back",
                    "_entry_frame", "_enemy_side", "_world_frame", "_observed_velocity", "_has_position",
                    "_is_asteroid", "_is_planet", "_is_syreen_crew", "_is_positional_ability", "_object_alive"):
            return "observation context"
        return "observation encoding"
    if path == "src/toroidal.py":
        return "wrapped geometry"
    if path == "src/Battle/world.py":
        return "world bookkeeping"
    if path.startswith("src/Objects/"):
        return "objects"
    if path == "src/Battle/collision_geometry.py":
        return "exact geometry"
    if path in ("src/Battle/collision_physics.py", "src/Battle/collision_responses.py",
                "src/Battle/collision_dispatch.py", "src/Battle/area_dispatch.py", "src/Battle/laser_dispatch.py"):
        return "dispatch and responses"
    if path in ("src/Battle/collisions.py", "src/Battle/collision_spatial_index.py"):
        if name in ("_dispatch_collision_pair", "_apply_laser_impact", "_spawn_replacement_asteroids"):
            return "dispatch and responses"
        return "collision candidates and phases"
    if path in ("src/training/baseline/deployment.py", "src/training/harm.py", "src/training/event_ledger.py"):
        return "harm and pressure"
    if path == "src/training/baseline/arena.py":
        return "arena"
    if path.startswith("src/training/baseline/"):
        return "Coded and shared views"
    if path.startswith("src/training/original/"):
        return "Original"
    if path == "src/training/pilot_network.py" or (path == "src/training/ppo/rollout.py" and name == "act"):
        return "neural inference"
    if path == "src/training/ppo/rollout.py":
        return "rollout and recording"
    return "other game" if path.startswith("src/") else "runtime and libraries"


def exclusive(stats):
    """Assign every self time once. Never sum inclusive times across the call graph."""
    from src.training import observation
    from src.training.baseline import arena

    prefix = ROOT.as_posix() + "/"
    sources = {observation.__file__: "src/training/observation.py", arena.__file__: "src/training/baseline/arena.py"}
    rows = []
    for (filename, line, name), (_, calls, seconds, _, _) in stats.items():
        path = sources.get(filename) or filename.replace("\\", "/").removeprefix(prefix)
        rows.append(dict(path=path, line=line, name=name, group=category(path, name),
                         calls=calls, seconds=seconds))
    return sorted(rows, key=lambda r: -r["seconds"])


def ranked(rows):
    totals, calls = Counter(), Counter()
    for item in rows:
        totals[item["group"]] += item["seconds"]
        calls[item["group"]] += item["calls"]
    total = sum(totals.values())
    result = []
    for group, seconds in totals.most_common():
        share = seconds / total
        result.append(dict(group=group, seconds=seconds, calls=calls[group], share=share,
                           speedup_at_2x=1 / (1 - share / 2),
                           speed_for_2pct=share / (share - 0.02) if share > 0.02 else None))
    return result


def functions(rows):
    """Sum across flights, keeping identically named functions at distinct sites."""
    combined = {}
    for row in rows:
        key = row["path"], row["line"], row["name"]
        item = combined.setdefault(key, {**row, "calls": 0, "seconds": 0.0})
        item["calls"] += row["calls"]
        item["seconds"] += row["seconds"]
    return sorted(combined.values(), key=lambda r: -r["seconds"])


def profile(job, root):
    import cProfile
    import pstats
    from src.training.ppo import rollout

    profiler = cProfile.Profile()
    fight = profiler.runcall(rollout.rollout, job)
    profiler.dump_stats(str(root / "worker.prof"))
    rows = exclusive(pstats.Stats(profiler).stats)
    write_json(root / "functions.json", rows)
    return fight, dict(costs=ranked(rows))


def inference(job):
    """Time NumPy products in place without changing the array layout or action draws."""
    import numpy as np
    from src.training.ppo import rollout

    load = rollout.load_pilot
    standardize = rollout.PilotWeights.standardize
    seconds, calls = Counter(), Counter()

    class Weight(np.ndarray):
        def __rmatmul__(self, left):
            weight = self.view(np.ndarray)
            start = perf_counter()
            result = left @ weight
            seconds["matmul"] += perf_counter() - start
            calls["matmul"] += 1
            return result

    def pilot(path):
        original = load(path)
        if original is None:
            return None
        layers = tuple((w.view(Weight), b) for w, b in original.layers)
        return replace(original, layers=layers)

    def measure(self, observation):
        start = perf_counter()
        result = standardize(self, observation)
        seconds["standardize"] += perf_counter() - start
        calls["standardize"] += 1
        return result

    with (patch.object(rollout, "load_pilot", pilot),
          patch.object(rollout.PilotWeights, "standardize", measure)):
        fight = rollout.rollout(job)
    if not calls["matmul"] or not calls["standardize"]:
        raise RuntimeError("Missing worker inference timings")
    return fight, dict(inference_seconds=seconds, inference_calls=calls)


def allocations(job, root):
    import gc
    import tracemalloc
    from src.training.ppo import rollout

    gc.collect()
    tracemalloc.start()
    try:
        fight = rollout.rollout(job)
        live, peak = tracemalloc.get_traced_memory()
        snapshot = tracemalloc.take_snapshot()
    finally:
        tracemalloc.stop()
    sites = [dict(site=str(item.traceback), blocks=item.count, bytes=item.size)
             for item in snapshot.statistics("lineno")]
    write_json(root / "live.json", sites)
    return fight, dict(live_bytes=live, peak_bytes=peak, live_blocks=sum(s["blocks"] for s in sites))


def call_allocations(job):
    """Trace selected calls from entry until their returned values are still live."""
    import tracemalloc
    from src.Battle import collisions, world
    from src.training import observation, pilot_network
    from src.training.ppo import rollout

    samples = []

    def sampling(function):
        calls = 0

        def measure(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls not in SAMPLE_CALLS or tracemalloc.is_tracing():
                return function(*args, **kwargs)
            tracemalloc.start()
            try:
                result = function(*args, **kwargs)
                live, peak = tracemalloc.get_traced_memory()
                snapshot = tracemalloc.take_snapshot()
            finally:
                tracemalloc.stop()
            samples.append(dict(function=function.__qualname__, call=calls, live_bytes=live,
                                peak_bytes=peak, live_blocks=len(snapshot.traces)))
            return result

        return measure

    with ExitStack() as stack:
        for owner, method in ((observation, "build_observation_context"), (observation, "encode_observation"),
                              (world.World, "collision_snapshot"), (collisions._PhysicalCellMasks, "from_groups"),
                              (pilot_network.PilotWeights, "logits_from_standardized")):
            stack.enter_context(patch.object(owner, method, sampling(getattr(owner, method))))
        fight = rollout.rollout(job)
    return fight, dict(snapshots=samples)


def density(job):
    """Observe actual mask selection. Passing CollisionMetrics would disable it."""
    from src.Battle import collisions
    from src.training.ppo import rollout

    frame, phases = collisions._handle_collision_frame, collisions._run_collision_phases
    kind = None
    counts = Counter()
    seconds = Counter()

    def record_phases(*args, **kwargs):
        nonlocal kind
        kind = "mask" if isinstance(kwargs["spatial_index"], collisions._PhysicalCellMasks) else "grid"
        return phases(*args, **kwargs)

    def record_frame(objects, **kwargs):
        nonlocal kind
        kind = None
        size = len(objects)
        start = perf_counter()
        result = frame(objects, **kwargs)
        elapsed = perf_counter() - start
        if kind is None:
            raise RuntimeError("Missing collision phase")
        counts[size, kind] += 1
        seconds[size, kind] += elapsed
        return result

    with (
        patch.object(collisions, "_handle_collision_frame", record_frame),
        patch.object(collisions, "_run_collision_phases", record_phases),
    ):
        fight = rollout.rollout(job)
    return fight, dict(objects=[dict(size=n, path=k, frames=count, seconds=seconds[n, k])
                                for (n, k), count in sorted(counts.items())])


def observe(task):
    from src.training.ppo import rollout

    job, root, mode = task
    start = perf_counter()
    if mode == "plain":
        fight, data = rollout.rollout(job), {}
    elif mode == "density":
        fight, data = density(job)
    elif mode == "profile":
        fight, data = profile(job, root)
    elif mode == "inference":
        fight, data = inference(job)
    elif mode == "allocations":
        fight, data = allocations(job, root)
    elif mode == "calls":
        fight, data = call_allocations(job)
    else:
        raise ValueError(mode)
    return dict(mode=mode, seconds=perf_counter() - start, pid=os.getpid(),
                **records.fight_record(job, fight), **data)


def select(rows):
    selected = [rows[i] for i in INDICES]
    for start, ship in zip((0, 3, 6), ("Yehat", "Orz", "Slylandro"), strict=True):
        if [(r["ship"], r["controller"]) for r in selected[start:start+3]] != [
                (ship, k) for k in ("coded", "original", "neural")]:
            raise ValueError("Unexpected Mixed order")
    return selected


def reuse_copy(profile, destination, inputs_hash):
    """Use frozen pilot bytes across state versions without loading an old learner."""
    from src.training.pilot_network import PilotWeights

    source = json.loads((profile / "manifest.json").read_text(encoding="utf-8"))
    if source["inputs_sha256"] != inputs_hash:
        raise ValueError("Different profile opponents")
    shutil.copyfile(profile / "copy.npz", destination)
    if (digest(destination) != source["copy_file"]
            or PilotWeights.load(destination).matchup_key(SHIP) != source["copy"]):
        raise ValueError("Changed trained copy")
    return source["copy"], source["checkpoint"]


def benchmark(run, args):
    configure = None
    if args.observation:
        from work.ppo.performance_compare import observation_config

        configure = observation_config(run, args.observation)
        configure(run)
    check_paths(run)
    from src.Battle import collisions
    from src.training.ppo import trainer
    from work.ppo import performance_inputs as inputs

    fixtures, frozen, selection = inputs.prepare(run, args.fixtures)
    manifest = records.manifest(run, args, fixtures, frozen, selection, inputs.SHIPS["mixed"])
    if configure is not None:
        manifest["module_hashes"] = configure.hashes
    panel = manifest["jobs"]
    panel["rows"] = select(panel["rows"])
    jobs = inputs.replay_jobs(run / "pilots", panel)
    # Keep all E0 opponent bytes. Change only the player for the three extra flights.
    path = run / "copy.npz"
    if args.copy_from:
        policy, checkpoint_hash = reuse_copy(args.copy_from, path, manifest["inputs_sha256"])
    else:
        checkpoint = json.loads((args.input / "checkpoint.json").read_text(encoding="utf-8"))
        tree = run / "training"
        restore(args.input / "checkpoint", tree, checkpoint["files"])
        model, _ = trainer.model_paths(tree / "models", SHIP)
        state = trainer._read_state(trainer.pilot_training_state_path(model))
        copy = trainer.pilot_from_arrays(state["copy"])
        policy = copy.matchup_key(SHIP)
        if policy != checkpoint["ready"]["policy"]:
            raise RuntimeError("Unexpected trained copy")
        copy.save(path)
        checkpoint_hash = digest(args.input / "checkpoint.json")
    jobs.extend(replace(job, pilot_path=str(path)) for job in jobs[:3])
    panel["rows"].extend({**row, "trained": True} for row in panel["rows"][:3])
    manifest.update(panel="profile", indices=INDICES, copy=policy, copy_file=digest(path),
                    checkpoint=checkpoint_hash, mask_limit=collisions._CELL_MASK_MAX_OBJECTS)
    write_json(run / "manifest.json", manifest)
    all_rows, results = [], []
    by_group = {}
    with (
        pool_for(run / "workers", 1, jobs, configure=configure) as (pool, cold),
        (run / "runs.jsonl").open("x", encoding="utf-8") as log,
    ):
        write_json(run / "startup.json", cold)
        for i, job in enumerate(jobs):
            root = run / f"job-{i}"
            root.mkdir()
            modes = ("plain", "density", "profile", "allocations", "calls", "inference")
            passes = pool.fly(observe, [(job, root, m) for m in modes], lambda: False)
            if len({(p["pid"], p["digest"]) for p in passes}) != 1:
                raise RuntimeError(f"Instrumented job {i} differs from serial replay")
            result = dict(index=i, input=panel["rows"][i], passes=passes)
            log.write(json.dumps(result) + "\n")
            log.flush()
            results.append(result)
            rows = json.loads((root / "functions.json").read_text(encoding="utf-8"))
            all_rows.extend(rows)
            player = "trained Yehat" if result["input"].get("trained") else job.match.ship
            for label in (player, result["input"]["controller"]):
                by_group.setdefault(label, []).extend(rows)
            print(i, job.match.ship, job.match.opponent, passes[0]["digest"][:16], flush=True)
    if trainer.game_changed() or not all(any(r["path"] == "src/" + p for r in all_rows) for p in MODULES):
        raise RuntimeError("Changed game or missing module in serial profile")
    costs = ranked(all_rows)
    inference_totals = {"inference_seconds": Counter(), "inference_calls": Counter()}
    for row in results:
        for entry in row["passes"]:
            if entry["mode"] == "inference":
                for key, totals in inference_totals.items():
                    totals.update(entry[key])
    write_json(run / "inference.json", inference_totals)
    write_json(run / "costs.json", costs)
    write_json(run / "functions.json", functions(all_rows))
    write_json(run / "breakdown.json", {label: ranked(rows) for label, rows in by_group.items()})
    signature = inputs.identity([(row["input"], row["passes"][0]["digest"]) for row in results])
    lines = ["# Serial worker profile", "", f"Replay {signature}.", "",
             *[f"- {r['group']} {r['share']:.2%} exclusive, {r['calls']} calls." for r in costs]]
    (run / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(*lines, sep="\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path)
    source.add_argument("--copy-from", type=Path, help="Private serial profile with an exported trained copy")
    parser.add_argument("--observation", type=Path, help="Private Python encoder source to profile")
    parser.set_defaults(panel="mixed", backend="python", repeats=1, workers=1)
    args = parser.parse_args()
    args.fixtures = args.fixtures.resolve(strict=True)
    if not (args.copy_from or args.input).resolve(strict=True).is_relative_to(OUTPUT):
        parser.error("Expected a private profile or Learn input directory")
    run = new_run(args.run_id)
    with patch.dict(os.environ, environment(run)), patch.object(tempfile, "tempdir", str(run)):
        benchmark(run, args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
