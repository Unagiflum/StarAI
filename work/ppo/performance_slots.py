"""Replay both viewers' filtered object groups and measure the complete slot conversion."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch

from work.ppo import performance_native as native
from work.ppo import performance_profile as profile
from work.ppo import performance_records as records
from work.ppo.performance_compare import read, spawn
from work.ppo.performance_learning import paired_times
from work.ppo.probe_environment import digest, new_run
from work.ppo.training_performance import check_paths, environment, pool_for, write_json


PASSES = 6


@dataclass(slots=True)
class Target:
    name: str
    player_sort: float
    position: tuple
    velocity: tuple
    own: tuple


def capture(job):
    """Record after masking and delay. Retain each list through the caller's history update."""
    from src.training import observation as obs
    from src.training.ppo import rollout

    trace = []
    write = obs._write_object_slots

    def record(viewer, enemy, context, values):
        write(viewer, enemy, context, values)
        groups = obs._classify_object_slots(viewer, enemy, context.observed_objects)
        targets = [[(o.name or type(o.obj).__name__, o.player_sort, o.position, o.velocity,
                     obs._object_slot_own(o.obj)) for o in groups[name]] for name, _ in obs.OBJECT_SLOT_GROUPS]
        trace.append(dict(player=viewer.player, position=obs._vector(viewer, "position"),
                          velocity=obs._vector(viewer, "velocity"), rotation=obs._rotation_degrees(viewer),
                          groups=targets, raw=values))

    with patch.object(obs, "_write_object_slots", record):
        fight = rollout.rollout(job)
    if len({id(row["raw"]) for row in trace}) != len(trace):
        raise RuntimeError("Shared observation lists")
    return trace, records.fight_record(job, fight)


def frames(trace):
    from src.training import contracts

    for row in trace:
        groups = []
        offset = 0
        for (_, limit), group in zip(contracts.OBJECT_SLOT_GROUPS, row["groups"], strict=True):
            if group:
                objects = [Target(name, player, tuple(p), tuple(v), tuple(own)) for name, player, p, v, own in group]
                groups.append((offset, limit, objects))
            offset += limit * contracts.OBJECT_SLOT_SIZE
        yield tuple(row["position"]), tuple(row["velocity"]), row["rotation"], groups, row["raw"]


def measure(run, configure, trace, checksum, pilot_path, pilot_digest):
    configure(run)
    check_paths(run)
    import numpy as np
    from src.training import contracts, observation as obs
    from src.training.pilot_network import PilotWeights

    if digest(trace) != checksum or digest(pilot_path) != pilot_digest:
        raise ValueError("Changed observation trace or pilot")
    pilot = PilotWeights.load(pilot_path)
    samples = list(frames(read(trace)))
    width = contracts.OBJECT_SLOT_SIZE
    start, end = contracts.OBJECT_SLOT_OFFSET, contracts.CONTEXT_OFFSET
    ext = sys.modules.get(native.SLOTS.name)
    nearest = ext.nearest if ext else obs._nearest_objects

    def rank(frame):
        return [(offset, nearest(frame[0], group, count)) for offset, count, group in frame[3]]

    def pack(ranked):
        return [(offset + i * width, delta, item.velocity, item.own)
                for offset, selected in ranked for i, (item, delta) in enumerate(selected)]

    def encode(frame, full=False):
        _, velocity, rotation, _, raw = frame
        axes = obs._ship_axes(math.radians(rotation))
        scale = obs._velocity_scale()
        values = [0.0] * len(raw)
        values[:start] = raw[:start]
        values[end:] = raw[end:]
        ranked = rank(frame)
        if ext:
            rows = pack(ranked)
            block = ext.project(rows, velocity, rotation, axes, scale)
            if full:
                values[start:end] = block.tolist()
            else:
                ext.export_rows(rows, block, values)
        else:
            for offset, selected in ranked:
                index = start + offset
                for item, delta in selected:
                    values[index:index+width] = obs._encode_object_slot(
                        item, delta, velocity, rotation, axes, scale, item.own)
                    index += width
        return values

    # Verify the unrounded list, including signed zero and every unused field.
    raw_hash, normalized_hash = hashlib.sha256(), hashlib.sha256()
    for i, frame in enumerate(samples):
        values = encode(frame)
        actual = np.asarray(values, dtype=np.float64)
        expected = np.asarray(frame[-1], dtype=np.float64)
        if actual.tobytes() != expected.tobytes():
            field = np.flatnonzero(actual.view(np.uint64) != expected.view(np.uint64))[0]
            raise RuntimeError(f"Observation {i} differs at {contracts.OBSERVATION_FIELD_NAMES[field]}")
        if ext and np.asarray(encode(frame, full=True), dtype=np.float64).tobytes() != expected.tobytes():
            raise RuntimeError(f"Contiguous output differs at observation {i}")
        raw_hash.update(actual.tobytes())
        normalized_hash.update(pilot.standardize(values).tobytes())

    times = {}

    def time_calls(label, function, items):
        for item in items:
            function(item)
        before = perf_counter()
        for _ in range(PASSES):
            for item in items:
                function(item)
        times[label] = (perf_counter() - before) / (PASSES * len(items))

    time_calls("encode", encode, samples)
    time_calls("standardize", pilot.standardize, [f[-1] for f in samples])
    time_calls("combined", lambda f: pilot.standardize(encode(f)), samples)
    time_calls("rank", rank, samples)
    if ext:
        time_calls("full", lambda f: pilot.standardize(encode(f, full=True)), samples)
        ranked = [rank(f) for f in samples]
        time_calls("pack", pack, ranked)
        packed = [(pack(r), v, a, obs._ship_axes(math.radians(a)), obs._velocity_scale())
                  for r, (_, v, a, _, _) in zip(ranked, samples, strict=True)]
        time_calls("project", lambda p: ext.project(*p), packed)
        blocks = [ext.project(*p) for p in packed]
        time_calls("tolist", np.ndarray.tolist, blocks)
        output = [0.0] * contracts.OBSERVATION_INPUT_SIZE
        time_calls("export", lambda p: ext.export_rows(p[0], p[1], output),
                   [(p[0], b) for p, b in zip(packed, blocks, strict=True)])
    write_json(run / "result.json", dict(seconds_per_observation=times, peak_bytes=records.peak_bytes(),
                                         raw=raw_hash.hexdigest(), standardized=normalized_hash.hexdigest()))


def diagnose(task):
    """Profile and sample allocations separately from the fixed-input timer."""
    job, root = task
    from src.training import observation as obs, original
    from src.training.ppo import rollout

    flight, _ = profile.profile(job, root)
    sampled, allocations = profile.call_allocations(job)
    seconds = Counter()
    calls = Counter()

    def timed(func, name):
        def wrapped(*args, **kwargs):
            start = perf_counter()
            result = func(*args, **kwargs)
            seconds[name] += perf_counter() - start
            calls[name] += 1
            return result
        return wrapped

    encode = timed(obs.encode_observation, "encode")
    with (patch.object(obs, "encode_observation", encode), patch.object(original, "encode_observation", encode),
          patch.object(obs, "_write_object_slots", timed(obs._write_object_slots, "slots"))):
        measured = rollout.rollout(job)
    trace, record = capture(job)
    if any(records.fight_record(job, result) != record for result in (flight, sampled, measured)):
        raise RuntimeError("Instrumented trajectory changed")
    write_json(root / "diagnostics.json", dict(fight=record, seconds=seconds, calls=calls, **allocations))
    return trace, record


def flights(run, configure, pilots, panel):
    configure(run)
    check_paths(run)
    # Unpickling a RolloutJob would import the encoder before private selection.
    from work.ppo.performance_inputs import replay_jobs

    jobs = replay_jobs(pilots, panel)
    tasks = []
    for i, job in enumerate(jobs):
        root = run / f"job-{i}"
        root.mkdir()
        tasks.append((job, root))
    with pool_for(run / "workers", 1, jobs, configure=configure) as (pool, cold):
        rows = pool.fly(diagnose, tasks, lambda: False)
    write_json(run / "startup.json", cold)
    write_json(run / "jobs.json", [record for _, record in rows])
    trace = [frame for frames, _ in rows for frame in frames]
    (run / "trace.json").write_text(json.dumps(trace, allow_nan=False), encoding="utf-8")


def benchmark(run, args):
    configs = {name: native.imports(args.build, name == "slots", native.SLOTS) for name in ("python", "slots")}
    configs["python"](run)
    check_paths(run)
    from src.training.contracts import OBJECT_SLOT_COUNT
    from work.ppo import performance_inputs as inputs

    fixtures, frozen, selection = inputs.prepare(run, args.fixtures)
    manifest = records.manifest(run, args, fixtures, frozen, selection, ("Yehat",))
    panel = manifest["jobs"]
    panel["rows"] = panel["rows"][:3]
    pilot = run / "pilots/Yehat.npz"
    manifest.update(build_sha256=digest(args.build / "manifest.json"), passes=PASSES,
                    module_hashes={k: v.hashes for k, v in configs.items()}, fixture=pilot.name)
    for name, config in configs.items():
        spawn(run / name, flights, config, pilot.parent, panel)
    for file in ("trace.json", "jobs.json"):
        if digest(run / "python" / file) != digest(run / "slots" / file):
            raise RuntimeError(f"Different real flight {file}")
    trace = run / "python/trace.json"
    checksum = digest(trace)
    rows = read(trace)
    sizes = Counter(sum(min(limit, len(group)) for _, limit, group in f[3]) for f in frames(rows))
    manifest.update(trace=checksum, viewers=Counter(row["player"] for row in rows), occupied=sizes,
                    empty=sum((OBJECT_SLOT_COUNT - k) * v for k, v in sizes.items()),
                    trajectories=read(run / "python/jobs.json"))
    write_json(run / "manifest.json", manifest)
    blocks = []
    expected = None
    with (run / "runs.jsonl").open("x", encoding="utf-8") as log:
        for i in range(3):
            block = {}
            for name in (configs if i % 2 == 0 else reversed(configs)):
                directory = run / f"{i+1}-{name}"
                spawn(directory, measure, configs[name], trace, checksum, pilot, manifest["pilots"]["Yehat"]["file"])
                row = read(directory / "result.json")
                log.write(json.dumps(dict(pair=i+1, arm=name, **row)) + "\n")
                signature = row["raw"], row["standardized"]
                if expected is not None and signature != expected:
                    raise RuntimeError(f"Different observation at {directory.name}")
                expected = signature
                block[name] = row["seconds_per_observation"]
            blocks.append(block)
    timing = {k: paired_times([(b["python"][k], b["slots"][k]) for b in blocks])
              for k in blocks[0]["python"]}
    write_json(run / "timing.json", timing)
    lines = [f"Trace {checksum}, {len(rows)} observations per pass.",
             *[f"- {k} median time ratio {v['median']:.4f}, 95% interval {v['interval']}."
               for k, v in timing.items()]]
    (run / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(*lines, sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.set_defaults(panel="quick", backend="python", workers=1, repeats=1)
    args = parser.parse_args()
    args.fixtures = args.fixtures.resolve(strict=True)
    args.build = args.build.resolve(strict=True)
    run = new_run(args.run_id)
    with patch.dict(os.environ, environment(run)), patch.object(tempfile, "tempdir", str(run)):
        benchmark(run, args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
