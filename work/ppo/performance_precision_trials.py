"""Compare typed precision modes on frozen observation, movement and control inputs."""

import argparse
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from work.ppo import performance_native as native, performance_records as records
from work.ppo.performance_arrays import example, time_calls
from work.ppo.performance_compare import read, spawn
from work.ppo.performance_learning import paired_times
from work.ppo.performance_slots import frames
from work.ppo.probe_environment import digest, new_run
from work.ppo.training_performance import THREADS, check_paths, environment, pool_for, write_json

PAIRS = 3
PASSES = 50


def capture(job):
    """Save actual pre-step inputs and unrounded outputs without changing the simulation."""
    import numpy as np
    from src.Objects.object import PlayerObject
    from src.training.ppo import rollout
    from work.ppo.performance_precision import movement_input, movement_step

    move = PlayerObject.apply_verlet
    rows = []

    def record(body):
        if type(body).get_gravity is not PlayerObject.get_gravity:
            raise RuntimeError("Unsupported gravity override")
        rows.append((*movement_input(body), *movement_step(body, move)))

    with patch.object(PlayerObject, "apply_verlet", record):
        fight = rollout.rollout(job)
    return np.asarray(rows, np.float64), records.fight_record(job, fight)


def screen(root, config, mode, inputs):
    config(root)
    check_paths(root)
    import numpy as np
    from src.training import contracts as c, windows_qos as qos
    from src.training.pilot_network import PilotWeights
    from work.ppo import performance_precision as p
    from work.ppo.performance_projection import Python

    priority = qos.request_current_process_below_normal_priority()
    high = qos.request_current_process_high_qos()
    if any(digest(path) != sha for path, sha in inputs.items()):
        raise ValueError("Input changed")
    trace, weights, movement = inputs
    samples = list(frames(read(trace)))
    pilot = PilotWeights.load(weights)
    reference = Python()
    writer = reference
    if mode != "python":
        extension = sys.modules[native.PRECISION.name]
        writer = p.Projection(extension, mode)
    times = dict(encode=time_calls(writer.encode, samples),
                 combined=time_calls(lambda f: pilot.standardize(writer.encode(f)), samples))
    result = {}
    if mode == "python":
        if any(np.array(f[-1], np.float64).tobytes() != np.array(writer.encode(f)).tobytes() for f in samples):
            raise RuntimeError("Changed Python control")
    else:
        sweep = [example(count, variant) for count in range(c.OBJECT_SLOT_COUNT + 1) for variant in range(8)]
        edges = [(*f[:-1], reference.encode(f)) for f in sweep]
        for name, group in (("trace", samples), ("sweep", edges)):
            packed, expected, stored, report = p.slot_report(writer, group, pilot)
            buf = p.Buffer(extension, mode, len(packed))
            buf.inputs[:] = packed
            actual = buf.compute(len(packed))
            if actual.astype(np.float64).tobytes() != stored.tobytes():
                raise RuntimeError("Packed projection differs from exported lists")
            report["raw"] = p.compare(expected, buf.raw, c.OBJECT_SLOT_FIELDS)
            result[name] = report
            if name == "trace":
                times["project"] = time_calls(buf.compute, [len(packed)], PASSES)
        rows = np.load(movement, allow_pickle=False)
        boundaries = p.boundaries()
        for name, source, expected in (("motion", rows[:, :8], rows[:, 8:]),
                                       ("boundaries", boundaries, p.integrate(boundaries, 1)[0])):
            buf = p.Buffer(extension, mode, len(source), motion=True)
            buf.inputs[:] = source
            actual = buf.compute(len(source))
            result[name] = dict(raw=p.compare(expected, buf.raw, p.MOTION, motion=True),
                                stored=p.compare(expected, actual, p.MOTION, motion=True))
            if name == "motion":
                times["move"] = time_calls(buf.compute, [len(source)], PASSES)
            else:
                result[name].update(inputs=source, expected=expected.tolist(), actual=actual.tolist())
        result["drift"] = p.drift(extension, mode)
        if mode == "double" and (result["motion"]["stored"]["changed"] or
                                 result["boundaries"]["stored"]["changed"] or
                                 any(r["changed"] for r in result["drift"])):
            raise ValueError("Wide motion differs from Python")
    write_json(root / "result.json", dict(seconds=times, checks=result, priority=priority, high_qos=high,
                                         peak_bytes=records.peak_bytes()))


def benchmark(run, args):
    import numpy as np

    python = native.imports(args.build, False, native.PRECISION)
    compiled = native.imports(args.build, True, native.PRECISION)
    python(run)
    check_paths(run)
    from work.ppo import performance_inputs as inputs, performance_precision as p

    fixtures, frozen, selection = inputs.prepare(run, args.fixtures)
    manifest = records.manifest(run, args, fixtures, frozen, selection, ("Yehat", "Orz"))
    origin = read(args.capture / "manifest.json")
    trace = args.capture / "python/trace.json"
    if any(manifest[k] != origin[k] for k in ("game_and_assets", "inputs_sha256", "pilots")):
        raise RuntimeError("Different game or pilots from the phase 12 trace")
    jobs = inputs.replay_jobs(run / "pilots", manifest["jobs"])
    with pool_for(run / "workers", 1, jobs, configure=python) as (pool, cold):
        rows = pool.fly(capture, jobs, lambda: False)
    if [r for _, r in rows[:3]] != origin["trajectories"]:
        raise RuntimeError("Movement capture changed the observation fights")
    movement = run / "motion.npy"
    data = np.concatenate([a for a, _ in rows])
    np.save(movement, data, allow_pickle=False)
    parameters = {trace: origin["trace"], run / "pilots/Yehat.npz": manifest["pilots"]["Yehat"]["file"],
                  movement: digest(movement)}
    manifest.update(build=digest(args.build / "manifest.json"), extension=compiled.hashes, pairs=PAIRS,
                    capture=digest(args.capture / "manifest.json"), trace=origin["trace"], warmup=cold,
                    motion=digest(movement), steps=len(data), motion_per_job=[len(a) for a, _ in rows],
                    limits=p.LIMITS, ticks=p.TICKS, trajectories=[r for _, r in rows],
                    modes={k: [t.__name__ for t in v] for k, v in p.MODES.items()},
                    packed_passes=PASSES, observations=sum(origin["viewers"].values()))
    write_json(run / "manifest.json", manifest)
    order = ("python", *p.MODES)
    blocks = []
    with (run / "runs.jsonl").open("x", encoding="utf-8") as log:
        for i in range(PAIRS):
            block = {}
            for mode in (order if i % 2 == 0 else reversed(order)):
                root = run / f"{i+1}-{mode}"
                spawn(root, screen, python if mode == "python" else compiled, mode, parameters)
                row = read(root / "result.json")
                if blocks and blocks[0][mode]["checks"] != row["checks"]:
                    raise RuntimeError(f"Non-repeating results in {mode}")
                block[mode] = row
                log.write(json.dumps(dict(pair=i+1, mode=mode, **row), allow_nan=False) + "\n")
                log.flush()
            blocks.append(block)
    timing = {}
    lines = [f"{len(data)} movement rows and {manifest['observations']} observation frames per pass."]
    for mode in p.MODES:
        timing[mode] = {}
        for field in blocks[0][mode]["seconds"]:
            control = "python" if field in ("encode", "combined") else "double"
            result = paired_times([(b[control]["seconds"][field], b[mode]["seconds"][field]) for b in blocks])
            timing[mode][field] = result
            lines.append(f"- {mode} {field} time ratio to {control} {result['median']:.4f} {result['interval']}")
    write_json(run / "timing.json", timing)
    (run / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(*lines, sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.set_defaults(panel="quick", backend="python", workers=1, repeats=1)
    args = parser.parse_args()
    args.build = args.build.resolve(strict=True)
    args.capture = args.capture.resolve(strict=True)
    args.fixtures = args.fixtures.resolve(strict=True)
    run = new_run(args.run_id)
    with (patch.dict(os.environ, dict(environment(run), **dict.fromkeys(THREADS, "1"))),
          patch.object(tempfile, "tempdir", str(run))):
        benchmark(run, args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
