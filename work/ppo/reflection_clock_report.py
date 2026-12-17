"""Compare the policies available at each elapsed training time in the Yehat trial."""

import argparse
from bisect import bisect_right
import csv
from dataclasses import asdict
from pathlib import Path

import numpy as np

from src.persistence import atomic_write_json, read_json
from src.training.baseline import arena
from src.training.ppo import rollout
from work.ppo.enforced_reflection import ARMS
from work.ppo.stage6 import compare


def load(directory):
    run = read_json(directory / "settings.json")
    history = read_json(directory / "updates.json")
    times, scores = {}, {}
    reference = None
    for arm in ARMS:
        updates = [row for row in history if row["arm"] == arm]
        if [u["step"] for u in updates] != list(range(1, run["steps"] + 1)):
            raise ValueError(f"Incomplete {arm} history")
        times[arm] = [0.] + [u["elapsed"] for u in updates]
        panels = {}
        scores[arm] = []
        for i, key in enumerate([run["copy"]] + [u["raw_key"] for u in updates]):
            if key not in panels:
                data = read_json(directory / f"{arm}_{i}.json")
                if (data["arm"], data["step"], data["raw_key"]) != (arm, i, key):
                    raise ValueError(f"Wrong policy for {arm} at {i}")
                rows = [rollout.Evaluation(**r) for r in data["rows"]]
                if reference is None:
                    reference = rows
                # Validate the pairing and full opponent, strength and seed coverage.
                compare(reference, rows, run["evaluation"])
                panels[key] = [r.dealt for r in rows]
            scores[arm].append(panels[key])
        scores[arm] = np.array(scores[arm])
    return times, scores


def difference(a, b):
    return asdict(arena.paired_difference(a.tolist(), b.tolist()))


def compare_clock(times, scores):
    """Integrate the last completed policy per start up to the first finish."""
    stop = min(times[a][-1] for a in ARMS)
    events = {t for a in ARMS for t in times[a] if t <= stop}
    budgets = sorted(events.union(range(0, int(stop) + 1, 30)))
    indices = {a: [bisect_right(times[a], t) - 1 for t in budgets] for a in ARMS}
    paired = []
    for j, t in enumerate(budgets):
        steps = {a: indices[a][j] for a in ARMS}
        delta = difference(*(scores[a][steps[a]] for a in ARMS))
        paired.append(dict(seconds=t, **steps, **delta))
    # Repeated observations of the same start are correlated. Average over time
    # per start before computing the paired interval across starts.
    averages = [np.average(scores[a][indices[a][:-1]], axis=0, weights=np.diff(budgets))
                for a in ARMS]
    final = difference(*(scores[a][-1] for a in ARMS))
    return dict(shared_seconds=stop, average=difference(*averages), at_stop=paired[-1],
                at_finish=final, matched=paired)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        labels = dict(control="ordinary_iteration", enforced="enforced_iteration",
                      count="paired_starts", base_mean="ordinary_harm", other_mean="enforced_harm",
                      mean="enforced_minus_ordinary", low="low_95", high="high_95")
        writer.writerow({k: labels.get(k, k) for k in rows[0]})
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    times, scores = load(directory)
    result = compare_clock(times, scores)
    iterations = [dict(iteration=i, ordinary_seconds=t, enforced_seconds=u,
                       **difference(scores["control"][i], scores["enforced"][i]))
                  for i, (t, u) in enumerate(zip(times["control"], times["enforced"], strict=True))]
    write_csv(directory / "iterations.csv", iterations)
    write_csv(directory / "matched.csv", result["matched"])
    for name in ("average", "at_stop", "at_finish"):
        print(name, result[name])
    atomic_write_json(directory / "comparison.json", dict(**result, iterations=iterations))


if __name__ == "__main__":
    main()
