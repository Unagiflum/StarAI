"""Paired screen of one ship's rule against one opponent, by deployment.

Run from the repository root::

    python -m src.training.baseline.deployment_screen SHIP OPPONENT --block K

Every challenger is a change to the ship's rule against this opponent only
(``candidates``), so a promotion is one per-opponent override. Selection
flies every setting on ``SELECTION_SEEDS`` seeds of block K in all four
cells, and confirmation flies the incumbent and the selected challenger on
``CONFIRMATION_SEEDS`` fresh seeds of the same block. Each phase adds the
short-cell seeds of ``deployment.seeds_for_cell``, shared by every setting
it flies. Fights stop at the deployment's end, so no respawn score is
kept. ``deployment.decide`` judges both phases: a challenger is promoted
only if it is promoted on both.

Block K uses seeds from ``100000 + 1000 K``: selection from the start,
confirmation from 200 on, so no two screens share a seed.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

import src.const as const
from src.training.baseline import arena, deployment
from src.training.baseline import deployment_survey as survey
from src.training.baseline.behaviours import FIRE_AIMED, Band, ship_behaviour
from src.training.baseline.ship_specs import weapon_spec
from src.training.windows_qos import request_current_process_below_normal_priority

INCUMBENT = arena.DEFAULT_VARIANT
DEFAULTS = "defaults"
SELECTION_SEEDS = 20
CONFIRMATION_SEEDS = 100
BLOCK_BASE = 100000
BLOCK_SIZE = 1000
CONFIRMATION_OFFSET = 200
# Each phase's seeds, extra seeds included, stay inside its part of a block.
assert SELECTION_SEEDS * deployment.MAX_SEED_FACTOR <= CONFIRMATION_OFFSET
assert CONFIRMATION_OFFSET + CONFIRMATION_SEEDS * deployment.MAX_SEED_FACTOR <= BLOCK_SIZE


def block_seeds(block: int) -> tuple[int, int]:
    start = BLOCK_BASE + BLOCK_SIZE * int(block)
    return start, start + CONFIRMATION_OFFSET


def _scaled(band: Band, factor: float) -> Band:
    far = None if band.far is None else band.far * factor
    return replace(band, near=band.near * factor, far=far)


def candidates(ship: str, opponent: str) -> dict[str, tuple[object, dict | None]]:
    """name -> (entry flown, change to the rule against this opponent).

    The change is the dict of fields to set in the ship's override against
    the opponent; None for the incumbent, and ``{}`` for the defaults,
    which drop the override.
    """

    base = ship_behaviour(ship)
    current = replace(ship_behaviour(ship, opponent), opponents={})
    group: dict[str, tuple[object, dict | None]] = {INCUMBENT: (None, None)}

    def add(name, **changes):
        entry = replace(current, **changes)
        # A setting that flies like one already listed adds nothing.
        if entry != current and all(entry != other for other, _ in group.values()):
            group[name] = (entry, changes)

    defaults = replace(base, opponents={})
    if opponent in (base.opponents or {}) and defaults != current:
        group[DEFAULTS] = (defaults, {})
    reach = weapon_spec(ship, 1).range
    band = current.band
    if band is not None:
        add("no_band", band=None)
        add("nearer", band=_scaled(band, 0.7))
        add("farther", band=_scaled(band, 1.3))
        if band.near > 0:
            add("close_in", band=Band(0.0, band.near))
    else:
        if base.band is not None:
            add("base_band", band=base.band)
        if reach > 0:
            add("close_in", band=Band(0.0, 0.8 * reach))
            add("reach_band", band=Band(0.5 * reach, 0.9 * reach))
    weapon = current.weapons[0] if current.weapons else None
    if weapon is not None and weapon.kind == FIRE_AIMED and weapon.tolerance:
        add("wide_aim", weapons=(replace(weapon, tolerance=2 * weapon.tolerance), *current.weapons[1:]))
    if weapon is not None and weapon.reserve > 0:
        add("no_reserve", weapons=(replace(weapon, reserve=0.0), *current.weapons[1:]))
    if not current.run_from_threats:
        add("run_from_threats", run_from_threats=True)
    if current.recharge_battery is not None:
        add("no_recharge", recharge_battery=None, recharge_resume=None)
    if opponent == "Chmmr" and current.satellite_band is not None:
        add("no_satellite_band", satellite_band=None)
    return group


def _jobs(ship, opponent, group, names, first, seeds, counts=None):
    conditions = {code: cell for cell, code in arena.CELL_CODES.items()}
    jobs = []
    for name in names:
        entry = group[name][0]
        if counts is None:
            plan = [(cell, range(first, first + seeds)) for cell in arena.CELLS]
        else:
            plan = [(conditions[code], range(first + seeds, first + count)) for code, count in counts.items()]
        for (mine, theirs), seed_range in plan:
            for seed in seed_range:
                jobs.append((arena.ArenaMatch(ship, opponent, seed, name, mine, theirs, entry), False))
    return jobs


def fly_phase(ship, opponent, group, names, first, seeds, path, workers, done):
    """Base seeds, then the short cells' extra seeds; return rows by name.
    A phase's seeds run from ``first`` to ``first + seeds`` times
    ``MAX_SEED_FACTOR``, inside its part of the block."""

    span = seeds * deployment.MAX_SEED_FACTOR

    def phase_rows():
        return [r for r in survey.read_rows(path) if r.variant in names and first <= r.seed < first + span]

    survey.fly(_jobs(ship, opponent, group, names, first, seeds), path, workers, done)
    rows = phase_rows()
    base = [r for r in rows if r.seed < first + seeds]
    counts = deployment.cell_seed_counts(base, seeds)
    survey.fly(_jobs(ship, opponent, group, names, first, seeds, counts), path, workers, done)
    rows = phase_rows()
    limit = {code: first + count for code, count in counts.items()}
    by_name = {name: [] for name in names}
    for row in rows:
        if row.seed < limit.get(row.cell, first + seeds):
            by_name[row.variant].append(row)
    return by_name


def describe(summary: deployment.Summary) -> dict:
    return {
        "harm": round(summary.harm, 4),
        "cells": {c: round(v, 4) for c, v in summary.cell_harm.items()},
        "p90_gap_s": round(summary.p90_gap_seconds, 2),
        "over_10s": round(summary.over_limit, 3),
        "no_threat": round(summary.no_threat, 3),
        "alive_at_cap": round(summary.alive_at_cap, 3),
        "seconds": round(summary.seconds, 2),
        "kills": round(summary.kills, 3),
        "deployments": summary.deployments,
    }


def judge(by_name):
    incumbent = by_name[INCUMBENT]
    table = {}
    for name, rows in by_name.items():
        record = describe(deployment.summarise(rows))
        if name != INCUMBENT:
            verdict = deployment.compare(incumbent, rows)
            record.update({
                "decision": deployment.decide(incumbent, rows),
                "outcome": verdict.outcome,
                "ahead": list(verdict.ahead),
                "behind": list(verdict.behind),
                "pooled": verdict.pooled.text(),
            })
        table[name] = record
    return table


def _print(title, table):
    print(f"\n{title}")
    for name, r in table.items():
        cells = " ".join(f"{c} {v:.3f}" for c, v in r["cells"].items())
        extra = ""
        if "decision" in r:
            extra = f"  {r['decision']:8} {r['outcome']:6} +{','.join(r['ahead']) or '-'} -{','.join(r['behind']) or '-'}  {r['pooled']}"
        print(f"  {name:18} H {r['harm']:.4f}  [{cells}]  P90 {r['p90_gap_s']:5.2f}s  "
              f"over10 {r['over_10s']:.2f}  n {r['deployments']}{extra}", flush=True)


def screen(ship, opponent, block, out_dir: Path, workers=20, names=None):
    group = candidates(ship, opponent)
    names = list(names or group)
    select_first, confirm_first = block_seeds(block)
    stem = out_dir / f"{ship}_vs_{opponent}_b{block}"
    path = stem.with_suffix(".csv")
    done = {survey.row_key(r) for r in survey.read_rows(path)}
    selection = judge(fly_phase(ship, opponent, group, names, select_first, SELECTION_SEEDS,
                                path, workers, done))
    _print(f"Selection {ship} vs {opponent}, seeds {select_first}+", selection)
    eligible = [n for n, r in selection.items() if r.get("decision") == "promote"]
    review = [n for n, r in selection.items() if r.get("decision") == "review"]
    chosen = max(eligible, key=lambda n: selection[n]["harm"], default=None)
    report = {
        "ship": ship, "opponent": opponent, "block": block,
        "selection_first_seed": select_first, "confirmation_first_seed": confirm_first,
        "changes": {n: _change_text(c) for n, (_, c) in group.items()},
        "selection": selection, "selected": chosen, "review": review,
        "incumbent_misses_pace": selection[INCUMBENT]["p90_gap_s"] * const.FPS > deployment.PACE_LIMIT,
        "all_miss_pace": all(r["p90_gap_s"] * const.FPS > deployment.PACE_LIMIT for r in selection.values()),
        "result": "keep",
    }
    if chosen is not None:
        confirmation = judge(fly_phase(ship, opponent, group, [INCUMBENT, chosen], confirm_first,
                                       CONFIRMATION_SEEDS, path, workers, done))
        _print(f"Confirmation {ship} vs {opponent}, seeds {confirm_first}+", confirmation)
        report["confirmation"] = confirmation
        decision = confirmation[chosen]["decision"]
        report["result"] = "promote" if decision == "promote" else ("review" if decision == "review" else "keep")
    elif review:
        report["result"] = "review"
    print(f"Result: {report['result']}" + (f" {chosen}" if chosen else ""), flush=True)
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def confirm_only(ship, opponent, block, name, out_dir: Path, workers=20):
    """Fly the incumbent and ``name`` on block K's confirmation seeds alone,
    for evidence on a challenger that selection kept, such as one that
    gains harm but misses the pace limit. Nothing is promoted."""

    group = candidates(ship, opponent)
    _, confirm_first = block_seeds(block)
    stem = out_dir / f"{ship}_vs_{opponent}_b{block}_confirm_{name}"
    path = stem.with_suffix(".csv")
    done = {survey.row_key(r) for r in survey.read_rows(path)}
    table = judge(fly_phase(ship, opponent, group, [INCUMBENT, name], confirm_first,
                            CONFIRMATION_SEEDS, path, workers, done))
    _print(f"Confirmation only {ship} vs {opponent}: {name}, seeds {confirm_first}+", table)
    report = {"ship": ship, "opponent": opponent, "block": block, "challenger": name,
              "change": _change_text(group[name][1]), "confirmation": table}
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _change_text(change):
    if change is None:
        return "incumbent"
    if not change:
        return "drop the override"
    return ", ".join(f"{k}={v!r}" for k, v in change.items())


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src.training.baseline.deployment_screen",
                                     description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ship")
    parser.add_argument("opponent")
    parser.add_argument("--block", type=int, required=True)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--variants", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--confirm", help="Only confirm this challenger against the incumbent.")
    args = parser.parse_args(argv)
    request_current_process_below_normal_priority()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.confirm:
        confirm_only(args.ship, args.opponent, args.block, args.confirm, args.out, args.workers)
    else:
        screen(args.ship, args.opponent, args.block, args.out, args.workers, args.variants)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
