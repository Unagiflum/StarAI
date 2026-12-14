"""Compare slot projection costs on a frozen phase 12 trace in disposable processes."""

import argparse
import ctypes
import hashlib
from importlib import metadata
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
from time import perf_counter, sleep
from unittest.mock import patch

from work.ppo import performance_native as native, performance_records as records
from work.ppo.performance_compare import read, spawn
from work.ppo.performance_geometry import errors
from work.ppo.performance_learning import paired_times
from work.ppo.performance_slots import Target, frames
from work.ppo.probe_environment import digest, new_run
from work.ppo.training_performance import THREADS, check_paths, environment, write_json


SEED = 131700
PASSES = 6
SWEEP_PASSES = 64
ARMS = ("python", "cython", "numpy", "numba")


def example(count, variant):
    """Spread objects over the real groups, including holes, stable ties and range boundaries."""
    from src import const
    from src.training import contracts as c

    if not 0 <= count <= c.OBJECT_SLOT_COUNT:
        raise ValueError("Invalid slot count")
    rng = random.Random(SEED + variant)
    half = const.ARENA_SIZE / 2
    points = [(0.0, -0.0), (half, -half), (math.nextafter(half, math.inf), -half),
              (-half, math.nextafter(-half, -math.inf)), (1e-12, 0.0),
              (math.nextafter(20.0, 0.0), 0.0), (20.0, 0.0), (math.nextafter(20.0, math.inf), 0.0)]
    groups = []
    offset = 0
    for _, limit in c.OBJECT_SLOT_GROUPS:
        groups.append((offset, limit, []))
        offset += limit * c.OBJECT_SLOT_SIZE
    order = [i for j in range(max(g[1] for g in groups))
             for i, (_, limit, _) in enumerate(groups) if j < limit]
    for j, i in enumerate(order[:count]):
        position = points[j] if j < len(points) else (rng.uniform(-half, half), rng.uniform(-half, half))
        if len(groups[i][2]) == 1:
            position = groups[i][2][0].position
        own = (1.0, 0.5, -0.0, -0.2, j / 50.0)
        speed = (rng.uniform(-30, 30), rng.uniform(-30, 30))
        groups[i][2].append(Target("tie", 2.0, position, speed, own))
    rotation = (-0.0, 5.625, 355.0, -450.0)[variant % 4]
    return ((0.0, 0.0), (-0.0, 4.25), rotation, [g for g in groups if g[2]],
            [0.0] * c.OBSERVATION_INPUT_SIZE)


def compare(reference, actual):
    """Check the complete raw list and report errors only over occupied rows."""
    import numpy as np
    from src.training import contracts as c

    if (actual.ndim != 2 or not len(actual) or actual.shape[1] != c.OBSERVATION_INPUT_SIZE
            or actual.shape != reference.shape or actual.dtype != np.float64 or reference.dtype != np.float64
            or not np.isfinite(actual).all() or not np.isfinite(reference).all()):
        raise ValueError("Non-finite or malformed observation")
    slots = slice(c.OBJECT_SLOT_OFFSET, c.CONTEXT_OFFSET)
    width = c.OBJECT_SLOT_SIZE
    left = reference[:, slots].reshape(-1, width)
    right = actual[:, slots].reshape(-1, width)
    used = left[:, 0] == 1.0
    # No arithmetic change is allowed in empty slots, shared fields or non-slot inputs.
    fixed = np.ones(reference.shape, dtype=bool)
    fixed[:, slots] = np.broadcast_to(~used[:, None], left.shape).reshape(len(actual), -1)
    for index in (0, 1, 2, 10, 11, 12):
        fixed[:, c.OBJECT_SLOT_OFFSET+index:c.CONTEXT_OFFSET:width] = True
    if reference[fixed].tobytes() != actual[fixed].tobytes():
        raise ValueError("A copied input or an empty slot changed")
    if not np.allclose(actual, reference, atol=1e-14, rtol=1e-14):
        raise ValueError("Projection exceeds the float64 screen limit")
    changed = np.argwhere(reference.view(np.uint64) != actual.view(np.uint64))
    first = None
    if len(changed):
        i, j = map(int, changed[0])
        first = dict(frame=i, field=c.OBSERVATION_FIELD_NAMES[j],
                     reference=float(reference[i, j]), actual=float(actual[i, j]))
    fields = {}
    if used.any():
        fields = {name: errors(left[used, j], right[used, j]) for j, name in enumerate(c.OBJECT_SLOT_FIELDS)}
    return dict(occupied=int(used.sum()), first=first, changed_values=len(changed), fields=fields)


def validate(writer, samples, pilot):
    import numpy as np

    raw = [writer.encode(frame) for frame in samples]
    expected = [frame[-1] for frame in samples]
    actual = np.asarray(raw, dtype=np.float64)
    result = compare(np.asarray(expected, dtype=np.float64), actual)
    normalized = np.asarray([pilot.standardize(values) for values in raw])
    if normalized.dtype != np.float32 or normalized.tobytes() != pilot.standardize(expected).tobytes():
        raise ValueError("Changed standardized input")
    result.update(raw=hashlib.sha256(actual.tobytes()).hexdigest(),
                  standardized=hashlib.sha256(normalized.tobytes()).hexdigest())
    return result


def time_calls(call, items, passes=PASSES):
    for item in items:
        call(item)
    start = perf_counter()
    for _ in range(passes):
        for item in items:
            call(item)
    return (perf_counter() - start) / (len(items) * passes)


def measure(writer, pilot, samples):
    from work.ppo.performance_projection import Packed, rank

    def select(frame):
        return rank(frame, writer.nearest)

    def combined(frame):
        return pilot.standardize(writer.encode(frame))

    times = dict(encode=time_calls(writer.encode, samples), combined=time_calls(combined, samples),
                 rank=time_calls(select, samples))
    ranked = [select(frame) for frame in samples]
    values = [0.0] * len(samples[0][-1])
    times["write"] = time_calls(lambda p: writer.write(values, *p), ranked)
    if isinstance(writer, Packed):
        times["pack"] = time_calls(writer.pack, [p[0] for p in ranked])
        # Detach inputs and results for component timers. The combined path reuses both.
        packed = [(writer.pack(r).copy(), *args) for r, *args in ranked]
        times["project"] = time_calls(lambda p: writer.project(*p), packed)
        outputs = [(r[0], p[0], writer.project(*p).copy()) for r, p in zip(ranked, packed, strict=True)]
        times["export"] = time_calls(lambda p: writer.export(values, *p), outputs)
    return times


def start_worker(root, arm, configure, cached):
    start = perf_counter()
    configure(root)
    check_paths(root)
    from src.training import windows_qos as qos
    from work.ppo import performance_projection as projection

    priority = qos.request_current_process_below_normal_priority()
    high = qos.request_current_process_high_qos()
    sample = example(12, 0)
    ready = perf_counter()
    if arm == "python":
        writer = projection.Python()
    elif arm == "cython":
        writer = projection.Cython(sys.modules[native.SLOTS.name])
    elif arm == "numpy":
        writer = projection.Arrays(projection.vectorized)
    elif arm == "numba":
        import numba

        kernel = numba.njit(cache=True, parallel=False, fastmath=False)(projection.serial)
        writer = projection.Arrays(kernel)
    else:
        raise ValueError(arm)
    loaded = perf_counter()
    values = writer.encode(sample)
    done = perf_counter()
    result = dict(pid=os.getpid(), setup=ready-start, load=loaded-ready, first=done-loaded, ready=done,
                  priority=priority, high_qos=high, peak_bytes=records.peak_bytes(),
                  digest=hashlib.sha256(json.dumps(values, allow_nan=False).encode()).hexdigest())
    if arm == "numba":
        stats = kernel.stats
        hits, misses = sum(stats.cache_hits.values()), sum(stats.cache_misses.values())
        if (hits, misses) != ((1, 0) if cached else (0, 1)) or not kernel.nopython_signatures:
            raise RuntimeError("Unexpected JIT compilation or cache behavior")
        if not Path(stats.cache_path).resolve().is_relative_to(root / "cache"):
            raise RuntimeError("JIT cache outside the private worker directory")
        result.update(hits=hits, misses=misses, signature=str(kernel.nopython_signatures))
    return writer, result


def screen(root, arm, configure, trace, trace_sha, pilot_path, pilot_sha):
    writer, startup = start_worker(root, arm, configure, cached=arm == "numba")
    from src.training.contracts import OBJECT_SLOT_COUNT
    from src.training.pilot_network import PilotWeights
    from work.ppo.performance_projection import Python

    if digest(trace) != trace_sha or digest(pilot_path) != pilot_sha:
        raise ValueError("Changed observation trace or pilot")
    pilot = PilotWeights.load(pilot_path)
    samples = list(frames(read(trace)))
    sweep = [[example(count, i) for i in range(8)] for count in range(OBJECT_SLOT_COUNT + 1)]
    reference = Python()
    edges = [(*f[:-1], reference.encode(f)) for group in sweep for f in group]
    checks = dict(trace=validate(writer, samples, pilot), sweep=validate(writer, edges, pilot))
    typical = measure(writer, pilot, samples)
    sizes = [time_calls(writer.encode, group, SWEEP_PASSES) for group in sweep]
    dense = time_calls(lambda frame: pilot.standardize(writer.encode(frame)), sweep[-1], SWEEP_PASSES)
    write_json(root / "result.json", dict(startup=startup, checks=checks, seconds=typical, sizes=sizes,
                                         dense_combined=dense, peak_bytes=records.peak_bytes()))


def prepare_cache(root, seed=None):
    cache = root / "cache"
    if cache.resolve() != cache:
        raise ValueError("Expected a private JIT cache")
    if seed is not None:
        shutil.copytree(seed, cache)
    return {"NUMBA_CACHE_DIR": str(cache)}


def startup(root, arm, configure, cached, barrier):
    try:
        writer, result = start_worker(root, arm, configure, cached)
        write_json(root / "startup.json", result)
        # Keep the writer and compiled code resident until the last worker is ready.
        barrier.wait(timeout=120)
    except BaseException:
        barrier.abort()
        raise


def working_set(processes):
    """Sum current Windows working sets. Shared pages may appear in several processes."""
    if sys.platform != "win32":
        return 0
    total = 0
    for process in processes:
        # PROCESS_MEMORY_COUNTERS on Windows x64 starts with two DWORDs, then
        # peak and current working set sizes followed by six other SIZE_Ts.
        counters = (ctypes.c_uint64 * 9)()
        if not ctypes.windll.psapi.GetProcessMemoryInfo(
                ctypes.c_void_p(process.sentinel), ctypes.byref(counters), ctypes.sizeof(counters)):
            raise ctypes.WinError()
        total += counters[2]
    return total


def launch(root, arm, configure, count, seed=None):
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(count + 1)
    group = []
    for i in range(count):
        private = root / str(i)
        env = environment(private)
        env.update(prepare_cache(private, seed))
        args = (private, arm, configure, seed is not None, barrier)
        group.append((ctx.Process(target=startup, args=args), env))
    processes = []
    peak = 0
    start = perf_counter()
    try:
        for process, env in group:
            with patch.dict(os.environ, env):
                process.start()
            processes.append(process)
        while barrier.n_waiting != count:
            if barrier.broken or perf_counter() - start > 120 or any(p.exitcode is not None for p in processes):
                raise RuntimeError(f"Startup failed at {root.name}")
            peak = max(peak, working_set(processes))
            sleep(0.01)
        peak = max(peak, working_set(processes))
        barrier.wait(timeout=120)
    except BaseException:
        barrier.abort()
        raise
    finally:
        for process in processes:
            process.join()
    if any(p.exitcode for p in processes):
        raise RuntimeError(f"Worker failed at {root.name}")
    rows = [read(root / str(i) / "startup.json") for i in range(count)]
    result = dict(workers=rows, seconds=max(r["ready"] for r in rows) - start,
                  sampled_peak_bytes=peak if sys.platform == "win32" else None)
    write_json(root / "result.json", result)
    print(root.name, result["seconds"], peak, flush=True)
    return result


def summarize(blocks, arm):
    def ratio(field):
        return paired_times([(field(b["python"]), field(b[arm])) for b in blocks])

    result = {key: ratio(lambda r: r["seconds"][key]) for key in blocks[0]["python"]["seconds"]}
    result["dense_combined"] = ratio(lambda r: r["dense_combined"])
    sizes = [ratio(lambda r: r["sizes"][i]) for i in range(len(blocks[0]["python"]["sizes"]))]
    # Report the first sustained crossover, keeping the full curve for isolated wins.
    result["break_even"] = next((i for i in range(len(sizes))
                                 if all(s["median"] < 1 for s in sizes[i:])), None)
    result["sizes"] = sizes
    return result


def benchmark(run, args):
    import numpy as np
    from src.training.ppo import identity

    configs = {arm: native.imports(args.build, arm == "cython", native.SLOTS) for arm in ARMS}
    configs["python"](run)
    check_paths(run)
    origin = read(args.capture / "manifest.json")
    if identity.game_fingerprint() != origin["game_and_assets"]:
        raise ValueError("Trace recorded under a different game")
    trace = args.capture / "python/trace.json"
    pilot = args.capture / "pilots/Yehat.npz"
    inputs = trace, origin["trace"], pilot, origin["pilots"]["Yehat"]["file"]
    manifest = dict(command=[sys.executable, *sys.orig_argv[1:]], source=records.sources(run),
                    hardware=records.hardware(), packages={d.name: d.version for d in metadata.distributions()},
                    python=sys.version, abi=native.cython.SUFFIX, numpy=np.show_config(mode="dicts"),
                    module_hashes={k: v.hashes for k, v in configs.items()},
                    build=digest(args.build / "manifest.json"), capture=digest(args.capture / "manifest.json"),
                    passes=PASSES, sweep_passes=SWEEP_PASSES, seed=SEED, pairs=3, workers=args.workers,
                    precision="float64 projection, float32 standardization", device="cpu",
                    numba=dict(cache=True, fastmath=False, parallel=False, threads=1))
    for key in ("game_and_assets", "assets_sha256", "simulation", "settings", "pilots", "trace",
                "inputs_sha256", "jobs", "evaluations", "trajectories", "viewers", "occupied", "empty"):
        manifest[key] = origin[key]
    write_json(run / "manifest.json", manifest)
    cold = launch(run / "cold", "numba", configs["numba"], 1)
    seed = run / "cold/0/cache"
    starts = {arm: launch(run / ("start-" + arm), arm, config, args.workers)
              for arm, config in configs.items()}
    cached = launch(run / "start-cached", "numba", configs["numba"], args.workers, seed)
    blocks = []
    with (run / "runs.jsonl").open("x", encoding="utf-8") as log:
        for i in range(manifest["pairs"]):
            block = {}
            for arm in (ARMS if i % 2 == 0 else reversed(ARMS)):
                directory = run / f"{i+1}-{arm}"
                with patch.dict(os.environ, prepare_cache(directory, seed if arm == "numba" else None)):
                    spawn(directory, screen, arm, configs[arm], *inputs)
                row = read(directory / "result.json")
                log.write(json.dumps(dict(pair=i+1, arm=arm, **row), allow_nan=False) + "\n")
                log.flush()
                workers = starts[arm]["workers"]
                if arm == "numba":
                    workers = workers + cold["workers"] + cached["workers"]
                if any(w["digest"] != row["startup"]["digest"] for w in workers):
                    raise RuntimeError(f"Different startup results in {arm}")
                if blocks and blocks[0][arm]["checks"] != row["checks"]:
                    raise RuntimeError(f"Non-repeating projection in {arm}")
                if arm in ("python", "cython") and any(c["changed_values"] for c in row["checks"].values()):
                    raise RuntimeError(f"Reference drift in {arm}")
                block[arm] = row
            blocks.append(block)
    timings = {arm: summarize(blocks, arm) for arm in ARMS[1:]}
    write_json(run / "timing.json", timings)
    lines = [f"Trace {origin['trace']}, {args.workers} concurrent starts.",
             *[f"- {arm} combined time ratio {r['combined']['median']:.4f}, "
               f"95% interval {r['combined']['interval']}, sustained crossover {r['break_even']}."
               for arm, r in timings.items()]]
    (run / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(*lines, sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Provide at least one worker")
    args.build = args.build.resolve(strict=True)
    args.capture = args.capture.resolve(strict=True)
    run = new_run(args.run_id)
    env = dict(environment(run), NUMBA_NUM_THREADS="1", **dict.fromkeys(THREADS, "1"))
    with patch.dict(os.environ, env), patch.object(tempfile, "tempdir", str(run)):
        benchmark(run, args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
