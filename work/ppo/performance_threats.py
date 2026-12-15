"""Phase 18. Replay frozen Coded decisions and moves, then time real copy flights."""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import struct
import tempfile
from time import perf_counter
from unittest.mock import patch

from work.ppo import performance_native as native
from work.ppo import performance_records as records
from work.ppo import training_performance as runner
from work.ppo.performance_compare import read, spawn
from work.ppo.performance_learning import paired_times
from work.ppo.probe_environment import digest, new_run


MATCHUPS = (("Orz", "KzerZa"), ("Chenjesu", "Orz"), ("Earthling", "Chenjesu"), ("KzerZa", "Androsynth"))
STAGES = ("prediction", "decision", "copy")


def jobs():
    from src.training.ppo import rollout

    return [rollout.CopyJob(rollout.training_matches(ship, [enemy], [131700])[0])
            for ship, enemy in MATCHUPS]


def capture(item):
    """Keep both pilots' raw observations and the actual ordered move proposals."""
    from src.training.baseline import engine
    from src.training.baseline.controller import BaselineController
    from src.training.ppo import rollout

    job, path = item
    actors, events, actions, moves, outcomes = {}, [], [], [], []
    decide, reset, judge = BaselineController.decide, BaselineController.reset, engine.judge_move

    def record(pilot, observation):
        index = actors.setdefault(pilot, len(actors))
        events.append((index, tuple(observation)))
        action = decide(pilot, observation)
        actions.append((action, pilot.memory.sides.get("evade"), pilot.memory.sides.get("evade_heading")))
        return action

    def restart(pilot):
        events.append((actors.setdefault(pilot, len(actors)), None))
        reset(pilot)

    def proposal(tracks, path, reach, **kwargs):
        moves.append((tracks, path, reach, kwargs))
        outcome = judge(tracks, path, reach, **kwargs)
        outcomes.append(outcome)
        return outcome

    with (patch.object(BaselineController, "decide", record), patch.object(BaselineController, "reset", restart),
          patch.object(engine, "judge_move", proposal)):
        result = records.copy_record(*rollout.copy_rollout(job))
    pilots = [pilot.ship_name for pilot in actors]
    with path.open("xb") as stream:
        pickle.dump((pilots, events, actions, moves, outcomes), stream, protocol=pickle.HIGHEST_PROTOCOL)
    return dict(sha256=digest(path), copy=result, decisions=len(actions), resets=len(events) - len(actions),
                proposals=len(moves), dodges=sum(kind is not None for _, kind, _ in actions))


def predictions(calls, trace=None):
    """Include list creation, conversion, cache hits and contact in the timed pass."""
    from src.training.baseline.threats import first_contact, threat_path

    for track, path, planet, reach in calls:
        xs, ys = threat_path(track, path, planet=planet)
        frame, gap = first_contact(xs, ys, path, reach)
        if trace is not None:
            trace.update(struct.pack("<iid", len(xs), -1 if frame is None else frame, gap))
            for axis in (xs, ys):
                trace.update(struct.pack(f"<{len(axis)}d", *axis))


def decisions(pilots, events, trace=None):
    from src.training.baseline.controller import BaselineController

    actors = [BaselineController(ship) for ship in pilots]
    for index, observation in events:
        pilot = actors[index]
        if observation is None:
            pilot.reset()
            continue
        action = pilot.decide(observation)
        if trace is not None:
            trace.append((action, pilot.memory.sides.get("evade"), pilot.memory.sides.get("evade_heading")))


def fixed(item):
    from src.training.baseline import threats

    path, expected = item
    # Only unpickle the immutable fixture generated in this run by the control.
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Changed move fixture")
    pilots, events, actions, moves, outcomes = pickle.loads(data)
    calls = [(track, path, kwargs["planet"], track.contact(reach))
             for tracks, path, reach, kwargs in moves for track in tracks]
    unique = {id(track): track for track, *_ in calls}

    def clear_paths():
        # Preserve reuse across proposals, never across replays.
        for track in unique.values():
            track.fixed_path = None

    clear_paths()
    trace = hashlib.sha256()
    predictions(calls, trace)
    clear_paths()
    for i, ((tracks, move, reach, kwargs), expected_move) in enumerate(zip(moves, outcomes, strict=True)):
        if threats.judge_move(tracks, move, reach, **kwargs) != expected_move:
            raise RuntimeError(f"Changed outcome at proposal {i}")
    chosen = []
    decisions(pilots, events, chosen)
    if chosen != actions:
        raise RuntimeError("Changed action or dodge memory on fixed observations")
    clear_paths()
    start = perf_counter()
    predictions(calls)
    middle = perf_counter()
    decisions(pilots, events)
    end = perf_counter()
    counts = Counter("curved" if t.speeds else "straight" if not t.homing else
                     "gravity" if t.inertial and planet else "homing" for t, _, planet, _ in calls)
    return dict(prediction=middle - start, decision=end - middle, paths=trace.hexdigest(),
                calls=len(calls), counts=counts, tracks=len(unique), peak_bytes=records.peak_bytes())


def arm(run, configure, fixtures):
    configure(run)
    runner.check_paths(run)
    from src.training.ppo import rollout, trainer

    plan = jobs()
    start = perf_counter()
    with runner.workers_for(run, 1, configure=configure) as pool:
        pool.fly(rollout.copy_rollout, plan[:1], lambda: False)
        cold = perf_counter() - start
        rows = pool.fly(fixed, fixtures, lambda: False)
        start = perf_counter()
        arrays = pool.fly(rollout.copy_rollout, plan, lambda: False)
        elapsed = perf_counter() - start
    for row, pair in zip(rows, arrays, strict=True):
        row["copy"] = records.copy_record(*pair)
    if trainer.game_changed():
        raise RuntimeError("Changed game during copy flights")
    runner.write_json(run / "results.json", dict(
        jobs=rows, cold_seconds=cold, parent_peak_bytes=records.peak_bytes(), game=trainer.game_fingerprint(),
        seconds=dict(copy=elapsed, **{k: sum(row[k] for row in rows) for k in STAGES[:2]})))


def benchmark(run, build):
    configs = dict(python=native.imports(build, False, native.THREATS), homing=native.threats_python(),
                   threats=native.imports(build, True, native.THREATS))
    configs["python"](run)
    runner.check_paths(run)
    from src.training.ppo import rollout

    manifest = records.base_manifest(run)
    plan = jobs()
    paths = [run / f"moves-{i}.pickle" for i in range(len(plan))]
    with runner.workers_for(run / "capture", 1, configure=configs["python"]) as pool:
        frozen = pool.fly(capture, list(zip(plan, paths)), lambda: False)
    fixtures = [(path, row["sha256"]) for path, row in zip(paths, frozen, strict=True)]
    manifest.update(pairs=3, workers=1, frames=rollout.arena.DEFAULT_FRAMES, fixtures=frozen,
                    jobs=[asdict(rollout.with_training_delays(job.match)) for job in plan],
                    build_sha256=digest(build / "manifest.json"), module_hashes={k: v.hashes for k, v in configs.items()})
    runner.write_json(run / "manifest.json", manifest)
    blocks, games = [], {}
    expected = None
    with (run / "runs.jsonl").open("x", encoding="utf-8") as log:
        for i in range(manifest["pairs"]):
            block = {}
            for name in (configs if i % 2 == 0 else reversed(configs)):
                directory = run / f"{i+1}-{name}"
                spawn(directory, arm, configs[name], fixtures)
                row = read(directory / "results.json")
                log.write(json.dumps(dict(pair=i+1, arm=name, **row)) + "\n")
                log.flush()
                if games.setdefault(name, row["game"]) != row["game"]:
                    raise RuntimeError("Game changed across pairs")
                actual = [job["paths"] for job in row["jobs"]]
                if expected is not None and expected != actual:
                    raise RuntimeError(f"Changed path or contact in {directory.name}")
                expected = actual
                for job, ref in zip(row["jobs"], frozen, strict=True):
                    if job["copy"] != ref["copy"]:
                        raise RuntimeError(f"Changed copy observations or labels in {directory.name}")
                block[name] = row["seconds"]
            blocks.append(block)
    timing = {}
    lines = ["# Coded predictions", "", f"Prediction digests {expected}", ""]
    for stage in STAGES:
        for name in ("homing", "threats"):
            key = f"{stage} {name}"
            timing[key] = paired_times([(b["python"][stage], b[name][stage]) for b in blocks])
            lines.append(f"- {key} median time ratio {timing[key]['median']:.4f}.")
    runner.write_json(run / "timing.json", timing)
    (run / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(*lines, sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--build", type=Path, required=True)
    args = parser.parse_args()
    run = new_run(args.run_id)
    with patch.dict(os.environ, runner.environment(run)), patch.object(tempfile, "tempdir", str(run)):
        benchmark(run, args.build.resolve(strict=True))


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
