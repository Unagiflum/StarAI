"""Survey every ship's current rules against every opponent by deployment.

Run from the repository root::

    python -m src.training.baseline.deployment_survey --csv survey.csv --dry-run
    python -m src.training.baseline.deployment_survey --csv survey.csv
    python -m src.training.baseline.deployment_survey --csv survey.csv --report summary.csv

Per pairing it flies the current rule (``current``) and, where the ship holds
a per-opponent override, its defaults without it (``defaults``). Every
setting flies ``--seeds`` seeds in all four cells for the full 1,200 frames,
so both scores are known. Cells whose deployments are short then fly more
seeds, the same for every setting of the pairing, stopped at the
deployment's end (``deployment.seeds_for_cell``). Results are appended to
the CSV as they arrive, and a rerun skips fights already in it.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, fields, replace
from functools import partial
import math
from pathlib import Path
import time

import src.const as const
from src.training.baseline import arena, deployment
from src.training.baseline.behaviours import ship_behaviour
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER
from src.training.harm import HARM_VERSION
from src.training.windows_qos import request_current_process_below_normal_priority

# Flown without an entry, the current rule must use the default variant name.
CURRENT = arena.DEFAULT_VARIANT
DEFAULTS = "defaults"
FIRST_SEED = 12000
BASE_SEEDS = 5
# Fights per second measured on the user's Windows machine with 20 workers.
FIGHTS_PER_SECOND = 2.9


def settings(ship: str, opponent: str) -> dict:
    """The settings flown for one pairing: the current rule and, with an
    override against this opponent, the ship's defaults."""

    group = {CURRENT: None}
    base = ship_behaviour(ship)
    if opponent in (base.opponents or {}):
        group[DEFAULTS] = replace(base, opponents={})
    return group


def pairings(ships, opponents):
    return [(ship, opponent) for ship in ships for opponent in opponents]


def base_jobs(pairs, first_seed, seeds):
    jobs = []
    for ship, opponent in pairs:
        for name, entry in settings(ship, opponent).items():
            for seed in range(first_seed, first_seed + seeds):
                for mine, theirs in arena.CELLS:
                    jobs.append((arena.ArenaMatch(ship, opponent, seed, name, mine, theirs, entry), True))
    return jobs


def extra_jobs(rows, pairs, first_seed, seeds):
    """Short cells' extra seeds, planned from the base rows."""

    by_pair = {}
    for row in rows:
        if first_seed <= row.seed < first_seed + seeds:
            by_pair.setdefault((row.ship, row.opponent), []).append(row)
    conditions = {code: cell for cell, code in arena.CELL_CODES.items()}
    jobs = []
    for ship, opponent in pairs:
        counts = deployment.cell_seed_counts(by_pair.get((ship, opponent), ()), seeds)
        for name, entry in settings(ship, opponent).items():
            for code, count in counts.items():
                mine, theirs = conditions[code]
                for seed in range(first_seed + seeds, first_seed + count):
                    jobs.append((arena.ArenaMatch(ship, opponent, seed, name, mine, theirs, entry), False))
    return jobs


def job_key(job, frames=None):
    match, _ = job
    limit = deployment.deployment_frames(match.ship) if frames is None else frames
    return (match.ship, match.opponent, match.variant, match.seed,
            arena.CELL_CODES[(match.ship_condition, match.opponent_condition)], limit)


def row_key(row):
    return (row.ship, row.opponent, row.variant, row.seed, row.cell, row.frame_limit)


_CONVERT = {"int": int, "float": float, "bool": lambda text: text == "True", "str": str}


def read_rows(path: Path) -> list[deployment.DeploymentResult]:
    if not path.exists():
        return []
    types = {f.name: _CONVERT[f.type if isinstance(f.type, str) else f.type.__name__]
             for f in fields(deployment.DeploymentResult)}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(types):
            raise ValueError(f"Incompatible deployment CSV {path}. Use a new file for harm {HARM_VERSION}.")
        rows = [
            deployment.DeploymentResult(**{name: types[name](value) for name, value in row.items()})
            for row in reader
        ]
    if any(row.harm_version != HARM_VERSION for row in rows):
        raise ValueError(f"Stale deployment CSV {path}. Use a new file for harm {HARM_VERSION}.")
    return rows


def fly(jobs, path: Path, workers: int, done: set, *, frames=None):
    todo = [job for job in jobs if job_key(job, frames) not in done]
    if not todo:
        return []
    new_file = not path.exists()
    started = time.perf_counter()
    rows = []
    with path.open("a", newline="", encoding="utf-8") as out, ProcessPoolExecutor(
        max_workers=workers, initializer=arena._worker_init,
        initargs=(arena.DEFAULT_PERCEPTION_DELAY,),
    ) as pool:
        writer = csv.DictWriter(out, fieldnames=[f.name for f in fields(deployment.DeploymentResult)])
        if new_file:
            writer.writeheader()
        measure = partial(deployment.measure_job, frames=frames)
        for n, row in enumerate(pool.map(measure, todo, chunksize=1), 1):
            rows.append(row)
            done.add(row_key(row))
            writer.writerow(asdict(row))
            if n % 200 == 0 or n == len(todo):
                out.flush()
                elapsed = time.perf_counter() - started
                print(f"{n}/{len(todo)} fights  {elapsed / 60:.1f} min, "
                      f"~{elapsed * (len(todo) - n) / n / 60:.0f} min left", flush=True)
    return rows


# ----- report ------------------------------------------------------------

SUMMARY_FIELDS = (
    "ship", "opponent", "override", "harm", "SS", "SW", "WS", "WW",
    "harm_version", "frame_limit", "harm_taken", "active_s", "pressure_frames",
    "p90_progress_gap_s", "over_progress", "empty", "early_empty_loss", "empty_survivor",
    "p90_gap_s", "over_pace", "no_threat", "alive_at_cap", "seconds", "kills",
    "legacy_harm", "replacement_share", "deployments", "rebirths", "lingering",
    "defaults_harm", "defaults_p90_gap_s", "defaults_outcome", "defaults_cells",
    "defaults_pooled", "legacy_lead", "flags",
)


def flags_for(summary: deployment.Summary, verdict=None, legacy_lead=0) -> list[str]:
    flags = []
    if summary.p90_gap_seconds * const.FPS > deployment.PACE_LIMIT:
        flags.append("pace")
    if summary.p90_progress_gap_seconds * const.FPS > deployment.PROGRESS_LIMIT:
        flags.append("progress")
    hard = [summary.cell_harm.get(c, 0.0) for c in deployment.HARD_CELLS]
    if all(h < deployment.NEAR_ZERO_HARM for h in hard):
        flags.append("hard_zero")
    if any(
        summary.cell_harm.get(c, 0.0) < deployment.NEAR_ZERO_HARM
        and summary.cell_seconds.get(c, 0.0) * const.FPS < deployment.PACE_LIMIT
        for c in deployment.HARD_CELLS
    ):
        flags.append("fast_death")
    if (
        not math.isnan(summary.legacy_harm)
        and summary.legacy_harm > deployment.NEAR_ZERO_HARM
        and summary.legacy_harm >= 2.0 * summary.harm
    ):
        flags.append("replacements")
    if verdict is not None:
        if verdict.outcome == "better":
            flags.append("defaults_better" + ("_respawn_choice" if legacy_lead <= 0 else ""))
        elif verdict.outcome == "mixed":
            flags.append("defaults_mixed")
    if summary.lingering:
        flags.append("lingering")
    return flags


def _legacy_lead(current, defaults):
    """+1 when the current rule is clearly ahead of the defaults on the
    respawn score over their shared full-length fights, -1 behind."""

    pairs = {}
    for row in current:
        if row.full_fight:
            pairs[(row.seed, row.cell)] = [row, None]
    for row in defaults:
        if row.full_fight and (row.seed, row.cell) in pairs:
            pairs[(row.seed, row.cell)][1] = row
    both = [(a, b) for a, b in pairs.values() if b is not None]
    if not both:
        return 0
    delta = arena.paired_difference([b.legacy_harm for _, b in both], [a.legacy_harm for a, _ in both])
    return delta.lead


def diagnostics(summary: deployment.Summary) -> dict:
    """Shared columns for paired rule screens and fleet surveys."""

    return {
        "harm_version": HARM_VERSION,
        "frame_limit": summary.frame_limit,
        "harm_taken": round(summary.harm_taken, 4),
        "active_s": round(summary.active_seconds, 2),
        "pressure_frames": round(summary.pressure_frames, 2),
        "p90_progress_gap_s": round(summary.p90_progress_gap_seconds, 2),
        "over_progress": round(summary.over_progress, 3),
        "empty": round(summary.empty, 3),
        "early_empty_loss": round(summary.early_empty_loss, 3),
        "empty_survivor": round(summary.empty_survivor, 3),
    }


def summary_rows(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row.ship, row.opponent), {}).setdefault(row.variant, []).append(row)
    out = []
    for (ship, opponent), variants in grouped.items():
        current = variants.get(CURRENT)
        if not current:
            continue
        summary = deployment.summarise(current)
        record = {
            **diagnostics(summary),
            "ship": ship, "opponent": opponent, "override": DEFAULTS in variants,
            "harm": round(summary.harm, 4),
            **{c: round(summary.cell_harm.get(c, math.nan), 4) for c in deployment.CELL_ORDER},
            "p90_gap_s": round(summary.p90_gap_seconds, 2),
            "over_pace": round(summary.over_limit, 3), "no_threat": round(summary.no_threat, 3),
            "alive_at_cap": round(summary.alive_at_cap, 3), "seconds": round(summary.seconds, 2),
            "kills": round(summary.kills, 3), "legacy_harm": round(summary.legacy_harm, 4),
            "replacement_share": (
                round(1.0 - summary.harm / summary.legacy_harm, 3)
                if summary.legacy_harm and not math.isnan(summary.legacy_harm) else math.nan
            ),
            "deployments": summary.deployments, "rebirths": summary.rebirths,
            "lingering": summary.lingering,
        }
        verdict, lead = None, 0
        defaults = variants.get(DEFAULTS)
        if defaults:
            verdict = deployment.compare(current, defaults)
            lead = _legacy_lead(current, defaults)
            other = deployment.summarise(defaults)
            record.update({
                "defaults_harm": round(other.harm, 4),
                "defaults_p90_gap_s": round(other.p90_gap_seconds, 2),
                "defaults_outcome": verdict.outcome,
                "defaults_cells": " ".join(f"{c.cell}{'+' if c.lead > 0 else '-'}"
                                           for c in verdict.cells if c.lead),
                "defaults_pooled": verdict.pooled.text(),
                "legacy_lead": lead,
            })
        record["flags"] = " ".join(flags_for(summary, verdict, lead))
        out.append(record)
    return out


def write_summary(records, path: Path):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for record in records:
            writer.writerow({name: record.get(name, "") for name in SUMMARY_FIELDS})


def print_summary(records):
    flagged = [r for r in records if r["flags"]]
    print(f"\n{len(records)} pairings, {len(flagged)} flagged")
    counts = {}
    for record in flagged:
        for flag in record["flags"].split():
            counts[flag] = counts.get(flag, 0) + 1
    for flag, count in sorted(counts.items(), key=lambda item: -item[1]):
        print(f"  {flag:32} {count}")


def estimate(jobs):
    """The base fights' run time. A short cell's extra seeds observe about
    as many deployment frames as its base fights flew, so they add at most
    the cost of that cell's base fights: at most double, and less where
    deployments are long."""

    minutes = len(jobs) / FIGHTS_PER_SECOND / 60
    return (f"{len(jobs)} full-length fights, about {minutes:.0f} min at {FIGHTS_PER_SECOND} fights/s; "
            f"short-cell seeds add at most as much again, stopped at each deployment's end")


def _ships(text):
    if not text or text == "all":
        return list(SHIP_TYPE_CATALOG_ORDER)
    names = [name.strip() for name in text.split(",") if name.strip()]
    unknown = [name for name in names if name not in SHIP_TYPE_CATALOG_ORDER]
    if unknown:
        raise SystemExit(f"Unknown ships: {', '.join(unknown)}")
    return names


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src.training.baseline.deployment_survey",
                                     description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ships", default="all")
    parser.add_argument("--opponents", default="all")
    parser.add_argument("--first", type=int, default=FIRST_SEED)
    parser.add_argument("--seeds", type=int, default=BASE_SEEDS)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--csv", type=Path, required=True, help="Fight rows, appended and resumed.")
    parser.add_argument("--report", type=Path, help="Write the per-pairing summary here.")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and the estimate only.")
    parser.add_argument("--no-extra", action="store_true", help="Skip the short-cell seeds.")
    args = parser.parse_args(argv)
    request_current_process_below_normal_priority()
    pairs = pairings(_ships(args.ships), _ships(args.opponents))
    jobs = base_jobs(pairs, args.first, args.seeds)
    print(f"{len(pairs)} pairings: {estimate(jobs)}", flush=True)
    if args.dry_run:
        return 0
    rows = read_rows(args.csv)
    done = {row_key(row) for row in rows}
    rows += fly(jobs, args.csv, args.workers, done)
    if not args.no_extra:
        extra = extra_jobs(rows, pairs, args.first, args.seeds)
        print(f"Short cells: {len(extra)} extra fights, stopped at the deployment's end", flush=True)
        rows += fly(extra, args.csv, args.workers, done)
    wanted = set(pairs)
    records = summary_rows([r for r in rows if (r.ship, r.opponent) in wanted
                            and r.frame_limit == deployment.deployment_frames(r.ship)])
    print_summary(records)
    if args.report:
        write_summary(records, args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
