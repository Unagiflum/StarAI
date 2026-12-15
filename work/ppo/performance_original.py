"""Profile Original and compare arena gameplay with decorative thrust markers counted separately."""

import argparse
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from work.ppo import performance_profile as profile
from work.ppo import performance_records as records
from work.ppo import training_performance as runner
from work.ppo.performance_compare import arena_config, read, spawn
from work.ppo.probe_environment import new_run


# Mixed Orz, Pkunk and Yehat exercise marine thrust, private draws and shield memory.
# Keep two neural opponents for independent comparisons with light and heavy thrust.
INDICES = (154, 163, 280, 60, 337)


def decision_state(pilot, action):
    from work.ppo.performance_replay import rng_state

    memory = pilot.memory
    return (action, rng_state(pilot.random), memory.shield_age, float(memory.burst_range).hex(), memory.saw_ticks)


def replay(ship, seed, events):
    """Replay the exact observations, resetting memory without reseeding on replacement."""
    from src.training.original import OriginalController

    pilot = OriginalController.for_player(ship, seed, 2)
    for i, (values, expected) in enumerate(events):
        action = pilot.reset() if values is None else pilot.decide(values)
        if decision_state(pilot, action) != expected:
            raise RuntimeError(f"Changed Original decision, memory or stream at event {i}")


def diagnose(task):
    from src.training.contracts import PERCEPTION_DELAY_INDEX
    from src.training.original import OriginalController
    from src.training.ppo import rollout
    from work.ppo.performance_inputs import identity
    from work.ppo.performance_replay import trace_frames

    job, root = task
    root.mkdir()
    events, markers = [], []
    decide, reset = OriginalController.decide, OriginalController.reset

    def record(pilot, values):
        if values[PERCEPTION_DELAY_INDEX] != 0:
            raise RuntimeError("Original did not receive immediate observations")
        action = decide(pilot, values)
        events.append((tuple(values), decision_state(pilot, action)))
        return action

    def restart(pilot):
        reset(pilot)
        events.append((None, decision_state(pilot, None)))

    with (trace_frames(limit=job.frames, marker_counts=markers) as frames,
          patch.object(OriginalController, "decide", record), patch.object(OriginalController, "reset", restart)):
        fight = records.fight_record(job, rollout.rollout(job))
    if len(frames) != job.frames + 1 or bool(events) != job.opponent.original:
        raise RuntimeError("Incomplete arena trace")
    if events:
        replay(job.match.opponent, rollout.battle_key(job.match), events)
    ticks = [identity(frame) for frame in frames]
    runner.write_json(root / "ticks.json", ticks)
    runner.write_json(root / "original.json", events)
    actions = [state for values, state in events if values is not None]
    return dict(fight=fight, ticks=identity(ticks), original=identity(events), decisions=len(actions),
                resets=len(events) - len(actions), shield_frames=sum(state[2] > 0 for state in actions),
                rng_changes=sum(a[1][1] != b[1][1] for a, b in zip(events, events[1:])),
                contacts=sum(len(row["contacts"]) for row in frames),
                ledger=sum(len(row["ledger"]) for row in frames),
                active=sum("1" in row["controls"] for row in frames),
                markers=sum(markers), peak_markers=max(markers), peak_bytes=records.peak_bytes())


def arm(run, configure, args):
    configure(run)
    runner.check_paths(run)
    from src.training.ppo import trainer
    from work.ppo import performance_inputs as inputs

    fixtures, frozen, selection = inputs.prepare(run, args.fixtures)
    manifest = records.manifest(run, args, fixtures, frozen, selection, inputs.SHIPS["mixed"])
    panel = manifest["jobs"]
    panel["rows"] = [panel["rows"][i] for i in INDICES]
    manifest.update(indices=INDICES, module_hashes=configure.hashes)
    runner.write_json(run / "manifest.json", manifest)
    jobs = inputs.replay_jobs(run / "pilots", panel)
    with runner.pool_for(run / "workers", 1, jobs, configure=configure) as (pool, cold):
        runner.write_json(run / "startup.json", cold)
        tasks = [(job, run / f"job-{i}") for i, job in zip(INDICES, jobs, strict=True)]
        rows = pool.fly(diagnose, tasks, lambda: False)
        # Never profile the trace hooks or the independent decision replay.
        profiles = pool.fly(profile.observe, [(*task, "profile") for task in tasks], lambda: False)
    if trainer.game_changed() or any(r["fight"]["digest"] != p["digest"]
                                     for r, p in zip(rows, profiles, strict=True)):
        raise RuntimeError("Changed game or instrumented fight")
    runner.write_json(run / "results.json", rows)
    runner.write_json(run / "profiles.json", profiles)


def benchmark(run, args):
    configs = {name: arena_config(run / f"source-{name}", path)
               for name, path in zip(("control", "candidate"), args.arena, strict=True)}
    manifest = records.base_manifest(run)
    manifest.update(indices=INDICES, module_hashes={k: v.hashes for k, v in configs.items()})
    runner.write_json(run / "manifest.json", manifest)
    results = []
    with (run / "runs.jsonl").open("x", encoding="utf-8") as log:
        for name, configure in configs.items():
            root = run / name
            spawn(root, arm, configure, args)
            info = read(root / "manifest.json")
            rows = read(root / "results.json")
            for i, row in zip(INDICES, rows, strict=True):
                log.write(json.dumps(dict(arm=name, index=i, **row)) + "\n")
            results.append((info["inputs_sha256"], info["jobs"], rows))
    control, candidate = results
    if control[:2] != candidate[:2]:
        raise RuntimeError("Different frozen inputs")
    for i, a, b in zip(INDICES, control[2], candidate[2], strict=True):
        if a["ticks"] != b["ticks"]:
            ticks = [read(run / name / f"job-{i}" / "ticks.json") for name in configs]
            first = next(j for j, (x, y) in enumerate(zip(*ticks, strict=True)) if x != y)
            raise RuntimeError(f"Gameplay differs in Mixed job {i} at tick {first}")
        if a["original"] != b["original"] or a["fight"] != b["fight"]:
            raise RuntimeError(f"Original or PPO recording differs in Mixed job {i}")
    counts = [sum(r["markers"] for r in rows) for _, _, rows in results]
    if not counts[0] or counts[1]:
        raise RuntimeError(f"Expected markers only in control, got {counts}")
    summary = f"Matched {len(INDICES)} fights and {sum(r['decisions'] for r in control[2])} Original decisions. "
    summary += f"Thrust marker counts by frame summed to {counts}."
    (run / "summary.md").write_text(summary + "\n", encoding="utf-8")
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--arena", type=Path, nargs=2, required=True, metavar=("CONTROL", "CANDIDATE"))
    parser.set_defaults(panel="mixed", backend="python", repeats=1, workers=1)
    args = parser.parse_args()
    args.fixtures = args.fixtures.resolve(strict=True)
    run = new_run(args.run_id)
    with patch.dict(os.environ, runner.environment(run)), patch.object(tempfile, "tempdir", str(run)):
        benchmark(run, args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
