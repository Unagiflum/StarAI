"""Untimed evaluation replay against the results saved by native_turn_benchmark."""
import argparse
from collections import Counter
from dataclasses import asdict
import json

from .native_combat import directory, start


def load_checks(root):
    from src.training.baseline import arena
    from src.training.ppo import rollout

    def model(filename):
        if filename is None:
            return None
        path = root / filename
        if path.parent != root or path.resolve() != path or path.suffix != ".npz":
            raise ValueError("Expected a private turn pilot")
        return str(path)

    for block in json.loads((root / "checks.json").read_text(encoding="utf8")):
        jobs, answers = [], []
        for case in block["cases"]:
            data = case["job"]
            data["match"]["opponent_successors"] = tuple(data["match"]["opponent_successors"])
            data["match"] = arena.ArenaMatch(**data["match"])
            data["pilot_path"] = model(data["pilot_path"])
            data["opponent"]["pilot_path"] = model(data["opponent"]["pilot_path"])
            data["opponent"] = rollout.Opponent(**data["opponent"])
            jobs.append(rollout.EvaluationJob(**data))
            answers.append(case["expected"])
        yield block["name"], jobs, answers


def compare_turns(control, candidate):
    """Compare workloads and decisions before reporting speed ratios."""
    from .performance_replay import difference

    def read(root, name):
        return json.loads((root / name).read_text(encoding="utf8"))

    def outcomes(root):
        setup = read(root, "setup.json")
        turn = read(root, "turn.json")
        return dict(inputs={k: setup[k] for k in ("checkpoint", "files", "plan", "workers", "device")},
                    events=[{k: v for k, v in event.items() if k != "seconds"} for event in turn["events"]],
                    updates=turn["updates"], scores=turn["scores"], learner=turn["learner"],
                    panel=turn["panel"], checks=read(root, "checks.json"))

    diff = difference(outcomes(control), outcomes(candidate))
    if diff:
        raise ValueError(diff)
    print("Inputs, counts, updates, scores, learner state, evaluations and panel matched.")
    before, after = [read(root, "turn.json")["summary"] for root in (control, candidate)]
    for key in ("turn", *before["times"]):
        x, y = [s["turn"] if key == "turn" else s["times"][key] for s in (before, after)]
        print(key, f"{x:.3f} -> {y:.3f} seconds, {x / y:.3f}x")
    if (candidate / "vector.json").is_file():
        rows = read(candidate, "vector.json")["records"]
        pairs = {}
        for row in rows:
            if row["pair"]:
                pairs.setdefault(row["pair"], {})[row["vector"]] = row["seconds"]
        x = sum(pair[False] for pair in pairs.values())
        y = sum(pair[True] for pair in pairs.values())
        print("Vector grouping", len(pairs), "pairs", f"{x / y:.3f}x")


def replay(root, workers):
    from src.training.ppo import native, trainer

    errors, maximum = Counter(), {}
    with trainer.open_pool(workers) as pool:
        if pool.accelerator is None:
            raise RuntimeError("Missing native library")
        for name, jobs, answers in load_checks(root):
            batch = native.Batch(pool.accelerator, jobs)
            if len(batch.indices) != len(jobs):
                raise ValueError(f"Only {len(batch.indices)} of {len(jobs)} evaluations supported")
            results = pool.fly(trainer.evaluate, jobs, lambda: False)
            for i, (job, expected, actual) in enumerate(zip(jobs, answers, results, strict=True)):
                differences = {}
                for key, value in asdict(actual).items():
                    if expected[key] == value:
                        continue
                    differences[key] = (expected[key], value)
                    errors[key] += 1
                    if isinstance(value, (int, float)):
                        maximum[key] = max(maximum.get(key, 0.), abs(expected[key] - value))
                if differences:
                    print(name, i, job.match.opponent, job.match.seed, differences, flush=True)
            print(name, len(results), "evaluations", sum(r.frames for r in results), "frames", flush=True)
    print("Field differences", dict(errors), "maximum absolute differences", maximum)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--against", help="Compare two completed runs instead of simulating evaluations")
    options = parser.parse_args()
    start()
    if options.against:
        compare_turns(directory(options.against), directory(options.run))
    else:
        replay(directory(options.run), options.workers)
