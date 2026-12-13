"""Compare two complete coded fleet surveys from deployment_checkpoints.

python -m work.ppo.deployment_report control.csv trial.csv paired.csv
"""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import src.const as const
from src.training.baseline import arena, deployment, deployment_survey
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER


def metrics(rows):
    summary = deployment.summarise(rows)
    return dict(
        dealt=summary.harm, taken=summary.harm_taken, kills=summary.kills,
        survived=sum(r.survived_cap for r in rows),
        pressure_frames=summary.pressure_frames, active_s=summary.active_seconds,
        quiet_p90_s=summary.p90_gap_seconds, progress_p90_s=summary.p90_progress_gap_seconds,
        over_15s=summary.over_limit, over_30s=summary.over_progress,
        empty=sum(r.empty for r in rows), early=sum(r.early_empty_loss for r in rows),
        empty_survivors=sum(r.empty and r.survived_cap for r in rows),
    )


def comparison(old, trial):
    """Pair within cell by seed. Require repeated starts before estimating variance."""
    old, trial = map(deployment.by_cell, (old, trial))
    if any(len(rows) < 2 for rows in old.values()):
        raise ValueError("Need at least two seeds per cell.")
    left = [r for rows in old.values() for r in rows]
    right = [r for rows in trial.values() for r in rows]
    fields = dict(pairs=len(left))
    for name, value in (
        ("dealt", lambda r: r.deployment_harm),
        ("taken", lambda r: r.harm_taken),
        ("early", lambda r: int(r.early_empty_loss)),
    ):
        delta = deployment.pooled_difference(left, right, value=value)
        if len(old) == 1:
            delta = arena.paired_difference([value(r) for r in left], [value(r) for r in right])
        fields.update({name + "_delta": delta.mean, name + "_low": delta.low, name + "_high": delta.high})
    for prefix, rows in (("old_", left), ("trial_", right)):
        fields.update({prefix + k: v for k, v in metrics(rows).items()})
    return fields


def index_fleet(path):
    by_match = defaultdict(list)
    seeds = set()
    for r in deployment_survey.read_rows(path):
        if r.variant != arena.DEFAULT_VARIANT:
            raise ValueError("Expected only default coded controllers.")
        seeds.add(r.seed)
        by_match[r.ship, r.opponent, r.frame_limit].append(r)
    if len(seeds) < 2 or max(seeds) - min(seeds) + 1 != len(seeds):
        raise ValueError("Expected a contiguous block of at least two seeds.")
    limits = (arena.DEFAULT_FRAMES, deployment.CONFIRMATION_FRAMES)
    ships = SHIP_TYPE_CATALOG_ORDER
    if set(by_match) != {(s, o, n) for s in ships for o in ships for n in limits}:
        raise ValueError("Expected every ordered matchup and both horizons.")
    starts = sorted((c, s) for c in deployment.CELL_ORDER for s in seeds)
    for key, rows in by_match.items():
        rows.sort(key=lambda r: (r.cell, r.seed))
        if [(r.cell, r.seed) for r in rows] != starts:
            raise ValueError(f"Missing or duplicate start in {key}.")
    return by_match


def continuation(short, long):
    """Count changes after the screen among survivors. Keep both caps separate."""
    survivors = [(a, b) for a, b in zip(short, long) if a.survived_cap]
    return dict(
        empty_then_scored=sum(a.empty and not b.empty for a, b in survivors),
        no_further_gain=sum(b.deployment_harm <= a.deployment_harm + deployment.HARM_EPSILON
                            for a, b in survivors),
        stayed_empty=sum(a.empty and b.empty and b.survived_cap for a, b in survivors),
    )


def fleet_rows(old, trial):
    for key in sorted(old):
        ship, opponent, limit = key
        for cell in ("all", *deployment.CELL_ORDER):
            a, b = ([r for r in survey[key] if cell == "all" or r.cell == cell] for survey in (old, trial))
            record = dict(
                ship=ship, opponent=opponent, seconds=limit // const.FPS, harm_version=a[0].harm_version,
                first_seed=min(r.seed for r in a), last_seed=max(r.seed for r in a), cell=cell,
                **comparison(a, b),
            )
            for prefix, survey, rows in (("old_", old, a), ("trial_", trial, b)):
                short = survey[ship, opponent, arena.DEFAULT_FRAMES]
                starts = [r for r in short if cell == "all" or r.cell == cell]
                for name, value in continuation(starts, rows).items():
                    record[prefix + name] = value if limit == deployment.CONFIRMATION_FRAMES else ""
            yield record


def write_report(path, records):
    with path.open("x", encoding="utf-8", newline="") as out:
        writer = None
        for row in records:
            if writer is None:
                writer = csv.DictWriter(out, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "integrated", "report"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    old, trial = index_fleet(args.baseline), index_fleet(args.integrated)
    write_report(args.report, fleet_rows(old, trial))


if __name__ == "__main__":
    main()
