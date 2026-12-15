"""Test whether a Coded matchup shift persists across independent PPO permutations."""

import argparse
from dataclasses import asdict, replace
import multiprocessing
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from work.ppo import performance_checkpoint as checkpoint
from work.ppo import performance_learn as learn
from work.ppo import performance_records as records
from work.ppo import performance_update as update
from work.ppo import training_performance as runner
from work.ppo.performance_compare import read
from work.ppo.performance_learning import SHIP, learner_hashes
from work.ppo.performance_teacher_flights import paired_fights, summarize
from work.ppo.probe_environment import OUTPUT, digest, new_run


def compare(root, args):
    from src.training.ppo import learner, trainer
    from work.ppo import performance_inputs as inputs

    manifest = checkpoint.manifest_for(root, args, "permutations")
    base = args.input
    control = args.comparison / "1-direct"
    info = read(control / "manifest.json")
    frozen = read(base / "checkpoint.json")
    if (digest(base / "checkpoint.json") != info["checkpoint"]
            or any(manifest[k] != info[k] for k in ("runtime", "hardware", "game_and_assets"))):
        raise ValueError("Use matching CPU inputs and game")
    tree = root / "training"
    checkpoint.restore(base / "checkpoint", tree, frozen["files"])
    challenges, rows = [], []
    for panel in args.panels:
        data = read(panel / "manifest.json")
        if data["direct"]["source"] != digest(control / "manifest.json"):
            raise ValueError("Unexpected source for follow-up fights")
        plan = data["direct"]["plan"]
        for job, row in zip(inputs.replay_jobs(root, plan), plan["rows"], strict=True):
            if row["controller"] == "coded":
                if job.pace.to_json() != plan["pace"]:
                    raise ValueError("Unexpected Coded pace rule")
                challenges.append(job)
                rows.append(row)
    if not challenges:
        raise ValueError("No Coded matchups in the supplied panels")
    method = update.cached_update(root)
    if digest(root / "cached_update.py") != read(args.comparison / "1-cache/method.json")["source"]:
        raise ValueError("Different cache implementation")
    manifest.update(checkpoint=info["checkpoint"], comparison=digest(control / "manifest.json"),
                    panels=[digest(p / "manifest.json") for p in args.panels], orders=args.orders,
                    implementation=digest(root / "cached_update.py"), challenges=len(challenges))
    runner.write_json(root / "manifest.json", manifest)
    with (checkpoint.training(root, tree, "cpu") as session,
          runner.workers_for(root / "workers", args.workers) as pool):
        plan = checkpoint.plan_for(session)
        if inputs.identity(plan) != inputs.identity(frozen["ready"]):
            raise ValueError("Changed training plan")
        path = session._pilot_file(session.learner.pilot(), "start")
        matches = trainer.training_matches(SHIP, trainer.SHIP_TYPE_CATALOG_ORDER, plan["seeds"])
        jobs = [trainer.RolloutJob(m, path, op, session.pace, session.fight_frames)
                for m, (op, _) in zip(matches, session.opponents_for(matches), strict=True)]
        learn.verify_jobs(session, frozen["ready"], jobs)
        fights = pool.fly(trainer.rollout, jobs, lambda: False)
        expected = read(control / "main-jobs.json")
        if any(records.fight_record(j, f)["digest"] != row["digest"]
               for j, f, row in zip(jobs, fights, expected, strict=True)):
            raise RuntimeError("Training inputs changed")
        print("Verified", len(fights), "fights,", len(challenges), "Coded challenges", flush=True)

        for i in range(1, args.orders + 1):
            seed = learner.stream_seed("teacher sensitivity", session.learner.seed, plan["iteration"], i)
            paths, reports = [], {}
            for name, function in (("direct", learner.PPOLearner.update), ("cache", method)):
                state = trainer._read_state(session.state_path)
                model = learner.PPOLearner(trainer.pilot_from_arrays(state["copy"]), device="cpu")
                model.load_state_dict(state["learner"])
                if learner_hashes(model.state_dict()) != plan["hashes"]:
                    raise RuntimeError("Different initial learner")
                rng = model.torch.Generator().manual_seed(seed)
                stats = function(model, fights, plan["iteration"], generator=rng)
                reports[name] = dict(stats=asdict(stats), hashes=learner_hashes(model.state_dict()),
                                     stream=rng.get_state().tolist())
                paths.append(session._pilot_file(model.pilot(), f"{i}-{name}"))
                print(i, name, stats.approximate_kl, flush=True)
            for key in ("teacher", "critic", "critic_optimizer"):
                if reports["direct"]["hashes"][key] != reports["cache"]["hashes"][key]:
                    raise RuntimeError("Different critic or teacher")
            if reports["direct"]["stream"] != reports["cache"]["stream"]:
                raise RuntimeError("Different permutation stream")
            pairs = [tuple(replace(job, pilot_path=path) for path in paths) for job in challenges]
            results = pool.fly(paired_fights, pairs, lambda: False)
            summary = summarize(rows, results)
            runner.write_json(root / f"order-{i}.json", dict(seed=seed, reports=reports, results=results,
                                                            summary=summary))
            print(i, "net harm change per fight", summary["net_change"], flush=True)
    if trainer.game_changed():
        raise RuntimeError("Game changed during comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--panels", type=Path, required=True, nargs="+")
    parser.add_argument("--orders", type=int, default=3)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.set_defaults(device="cpu")
    args = parser.parse_args()
    if args.orders < 1 or args.workers < 1:
        parser.error("Use positive orders and workers")
    args.input = args.input.resolve(strict=True)
    args.comparison = args.comparison.resolve(strict=True)
    args.panels = [p.resolve(strict=True) for p in args.panels]
    if not all(p.is_relative_to(OUTPUT) for p in (args.input, args.comparison, *args.panels)):
        parser.error("Use private performance inputs")
    root = new_run(args.run_id)
    with patch.dict(os.environ, runner.environment(root)), patch.object(tempfile, "tempdir", str(root)):
        compare(root, args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
