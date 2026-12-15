"""Compare Windows fight pools on frozen Mixed jobs or restored Learn iterations."""

import argparse
import ctypes
from functools import partial
import json
import multiprocessing
import os
from pathlib import Path
from statistics import median
import sys
import tempfile
from unittest.mock import patch

from work.ppo import performance_learn as learn
from work.ppo import performance_records as records
from work.ppo import performance_stages as stages
from work.ppo import training_performance as runner
from work.ppo.performance_compare import read, spawn
from work.ppo.performance_learning import SHIP, paired_times
from work.ppo.probe_environment import OUTPUT, digest, new_run


def counts(hardware):
    logical = hardware["logical"]
    physical = len(hardware["core_masks"])
    if not 1 <= physical <= logical:
        raise ValueError("Inconsistent CPU topology")
    middle = (physical + logical) // 2
    if middle == physical:
        middle = max(1, physical // 2)
    return sorted({1, physical, middle, logical}, reverse=True)


def probe(_):
    """Query the NumPy DLL already in use, after flying and outside any timer."""
    import numpy as np
    from src.training import windows_qos

    # Reuse the warmup barrier so one fast process cannot answer for a peer.
    runner._ready.wait(timeout=120)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetModuleHandleW.restype = ctypes.c_void_p
    library, = (Path(np.__file__).parent.parent / "numpy.libs").glob("*openblas*.dll")
    handle = kernel.GetModuleHandleW(str(library))
    if not handle:
        raise RuntimeError("Expected NumPy's loaded OpenBLAS DLL")
    blas = ctypes.CDLL(str(library), handle=handle)
    priority = kernel.GetPriorityClass(ctypes.c_void_p(-1))
    return dict(pid=os.getpid(), blas=blas.scipy_openblas_get_num_threads64_(),
                below_normal=priority == windows_qos._BELOW_NORMAL_PRIORITY_CLASS,
                torch="torch" in sys.modules, cuda=bool(kernel.GetModuleHandleW("nvcuda.dll")),
                threads={key: os.environ.get(key) for key in runner.THREADS})


def validate(cold, probes, workers, blas, learner_before, learner_after):
    warmed = {w["pid"] for w in cold["workers"]}
    if len(warmed) != workers or len(probes) != workers or warmed != {p["pid"] for p in probes}:
        raise RuntimeError("Did not observe every warmed worker")
    if learner_after != learner_before:
        raise RuntimeError("Learner thread count changed when starting the fight pool")
    expected = dict.fromkeys(runner.THREADS, "1")
    expected["OPENBLAS_NUM_THREADS"] = str(blas)
    for p in probes:
        if (p["blas"] != blas or p["threads"] != expected or p["torch"] or p["cuda"]
                or not p["below_normal"]):
            raise RuntimeError(f"Unexpected fight worker configuration {p}")


def audit(root, blas, pool, cold, manifest, jobs):
    import torch
    from src.training.ppo import rollout

    probes = pool.fly(probe, range(pool.workers), lambda: False)
    threads = torch.get_num_threads()
    runner.write_json(root / "threads.json", dict(workers=probes, learner=threads))
    validate(cold, probes, pool.workers, blas, manifest["torch_threads"], threads)
    pause = learn.pause(pool, jobs)
    progress = []
    retry, = pool.fly(rollout.rollout, jobs[:1], lambda: False, progress.append)
    path = "main-jobs.json" if manifest["panel"] == "learn" else "jobs.json"
    expected = read(root / path)[0]["digest"]
    if progress != [1] or records.fight_record(jobs[0], retry)["digest"] != expected:
        raise RuntimeError("Progress or result changed after cancellation")
    runner.write_json(root / "pause.json", dict(**pause, retry=expected))


def arm(root, args, workers, blas):
    args.workers = workers
    # In the control let open_pool set its own defaults after loading Torch.
    overrides = {"OPENBLAS_NUM_THREADS": str(blas)} if blas != 1 else {}
    with patch.object(tempfile, "tempdir", str(root)), patch.dict(os.environ, overrides):
        inspect = partial(audit, root, blas)
        if args.input:
            learn.benchmark(root, args, audit=inspect)
        else:
            stages.arm(root, "instrumented", args, audit=inspect)


def collect(root, info):
    cold = read(root / "startup.json")
    if info["panel"] == "learn":
        result = read(root / "runs.jsonl")  # iteration-only writes a single record
        batch, times = result["batch"], result["seconds"]
    else:
        batch = result = read(root / "result.json")
        times = dict(dispatch=batch["seconds"])
    if set(map(int, batch["worker_jobs"])) != {w["pid"] for w in cold["workers"]}:
        raise RuntimeError("Timed jobs did not cover the whole pool")
    return dict(game=info["game_and_assets"], replay=result["digest"], seconds=times,
                batch=batch, cold_seconds=cold["cold_seconds"], pause=read(root / "pause.json"),
                parent_peak_bytes=result["parent_peak_bytes"], gpu_peak_bytes=result.get("gpu_peak_bytes"),
                manifest=digest(root / "manifest.json"))


def summarize(root, variants, blocks, signature):
    control, *others = variants
    timing = {name: {key: paired_times([(b[control]["seconds"][key], b[name]["seconds"][key]) for b in blocks])
                     for key in ("dispatch", "iterate", "update") if key in blocks[0][control]["seconds"]}
              for name in others}
    runner.write_json(root / "timing.json", timing)
    lines = [f"# Worker comparison against {control}", "", f"Matched signature {signature}.", "",
             "Median seconds and maximum peak MiB.", "",
             "| Pool | Cold | Fly | Busy | P95 | Tail | Pause | Update | Iterate | Parent | Worker |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in variants:
        rows = [b[name] for b in blocks]
        batches = [r["batch"] for r in rows]
        cells = [name, f"{median(r['cold_seconds'] for r in rows):.3f}",
                 f"{median(b['seconds'] for b in batches):.3f}", f"{median(b['cpu_fraction'] for b in batches):.1%}",
                 f"{median(b['job_p95_seconds'] for b in batches):.3f}",
                 f"{median(b['last_worker_delay'] for b in batches):.3f}",
                 f"{median(r['pause']['request_to_return'] for r in rows):.3f}"]
        for key in ("update", "iterate"):
            cells.append(f"{median(r['seconds'][key] for r in rows):.3f}" if key in rows[0]["seconds"] else "—")
        cells.extend([f"{max(r['parent_peak_bytes'] for r in rows) / 2**20:.1f}",
                      f"{max(max(b['worker_peak_bytes'].values()) for b in batches) / 2**20:.1f}"])
        lines.append("| " + " | ".join(cells) + " |")
    for name, times in timing.items():
        t = times["dispatch"]
        lines.append(f"\n{name} median dispatch ratio {t['median']:.4f}, 95% interval {t['interval']}.")
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def compare(root, args):
    runner.check_paths(root)
    from work.ppo.performance_inputs import identity

    manifest = records.base_manifest(root)
    topology = counts(manifest["hardware"])
    widths = args.counts or topology
    if len(set(widths)) != len(widths) or not all(1 <= w <= topology[0] for w in widths):
        raise ValueError("Use distinct worker counts within the logical CPU count")
    if args.compare_blas and (args.input or len(widths) != 1):
        raise ValueError("Compare BLAS on Mixed at a single worker count")
    variants = {f"{w}w-{b}t": (w, b) for w in widths for b in ((1, 2) if args.compare_blas else (1,))}
    manifest.update(panel="learn" if args.input else "mixed", variants=variants, pairs=args.pairs,
                    topology_counts=topology, device=args.device, backend="python", ship=SHIP)
    runner.write_json(root / "manifest.json", manifest)
    blocks, games = [], {}
    expected = None
    with (root / "runs.jsonl").open("x", encoding="utf-8") as log:
        for i in range(args.pairs):
            block = {}
            for name in (variants if i % 2 == 0 else reversed(variants)):
                workers, blas = variants[name]
                directory = root / f"{i+1}-{name}"
                spawn(directory, arm, args, workers, blas)
                info = read(directory / "manifest.json")
                row = collect(directory, info)
                simulation = dict(info["simulation"])
                threads = dict(simulation.pop("threads"))
                if int(threads.pop("OPENBLAS_NUM_THREADS")) != blas:
                    raise RuntimeError(f"Wrong BLAS setting in {directory.name}")
                signature = identity([info[k] for k in ("source", "packages", "assets_sha256", "hardware",
                                                         "torch_threads", "pilots", "jobs")]
                                     + [simulation, threads, info.get("checkpoint"), info.get("reference"),
                                        row["replay"]])
                log.write(json.dumps(dict(pair=i+1, variant=name, **row)) + "\n")
                log.flush()
                if (games.setdefault(blas, row["game"]) != row["game"]
                        or expected is not None and expected != signature):
                    raise RuntimeError(f"Source, machine, inputs or ordered results changed in {directory.name}")
                expected = signature
                block[name] = row
                print(name, row["seconds"], flush=True)
            blocks.append(block)
    summarize(root, variants, blocks, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    panel = parser.add_mutually_exclusive_group(required=True)
    panel.add_argument("--fixtures", type=Path, help="Frozen Mixed fixtures")
    panel.add_argument("--input", type=Path, help="Prepared Learn checkpoint")
    parser.add_argument("--reference", type=Path, help="Small learner warmup for Learn")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--counts", nargs="+", type=int, help="First count is the control")
    parser.add_argument("--compare-blas", action="store_true")
    parser.set_defaults(panel="mixed", ship=SHIP, backend="python", repeats=1, iteration_only=True)
    args = parser.parse_args()
    if sys.platform != "win32" or args.pairs < 1:
        parser.error("Use Windows and positive pairs")
    if args.fixtures and (args.device != "cpu" or args.reference):
        parser.error("Mixed uses CPU fight workers only")
    for key in ("fixtures", "input", "reference"):
        path = getattr(args, key)
        if path:
            path = path.resolve(strict=True)
            if not path.is_relative_to(OUTPUT):
                parser.error("Use private performance inputs")
            setattr(args, key, path)
    root = new_run(args.run_id)
    with patch.dict(os.environ, runner.environment(root)), patch.object(tempfile, "tempdir", str(root)):
        compare(root, args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
