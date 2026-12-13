"""Paired screen of one ship's rule against one opponent, by deployment.

Run from the repository root::

    python -m src.training.baseline.deployment_screen SHIP OPPONENT --block K

Every challenger is a change to the ship's rule against this opponent only
(``candidates``), so a promotion is one per-opponent override. Selection
flies every setting on ``SELECTION_SEEDS`` seeds of block K in all four
cells for 50 seconds. Confirmation flies the incumbent and the selected
challenger for up to 100 seconds on ``CONFIRMATION_SEEDS`` fresh seeds of
the same block. Each phase adds the
short-cell seeds of ``deployment.seeds_for_cell``, shared by every setting
it flies. Fights stop at the deployment's end, so no respawn score is
kept. ``deployment.decide`` judges both phases: a challenger is promoted
only if it is promoted on both.

Block K uses seeds from ``100000 + 1000 K``: selection from the start,
confirmation from 200 on, so no two screens share a seed.

``pair_settle`` screens from a setting other than the table's
(``current``), against an opponent flying a setting of its own
(``opponent_entry``). A mirror compares both pilots against the incumbent
first and checks the proposed replacement as opponent separately.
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
from src.training.baseline.behaviours import BAND_INSIDE_CHASE, FIRE_AIMED, Band, ShipBehaviour, ship_behaviour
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


# Specials with alternatives to screen: special -> {challenger: special}.
# The Mycon's crew-level regeneration rules: offered against any of its
# other regeneration rules, so also where one of those was promoted.
MYCON_LEVEL_CHALLENGERS = {
    "retreat_regenerate_below_8": "mycon_retreat_regenerate_below_8",
    "retreat_regenerate_firing_below_8": "mycon_retreat_regenerate_firing_below_8",
    "retreat_regenerate_firing_below_12": "mycon_retreat_regenerate_firing_below_12",
    "save_regenerate_out_of_reach_below_8": "mycon_save_regenerate_out_of_reach_below_8",
    "save_regenerate_out_of_reach_below_12": "mycon_save_regenerate_out_of_reach_below_12",
}
MYCON_LOSS_CHALLENGERS = {
    "save_regenerate": "mycon_save_regenerate",
    "save_regenerate_8": "mycon_save_regenerate_8",
    "save_regenerate_out_of_reach": "mycon_save_regenerate_out_of_reach",
    "retreat_regenerate": "mycon_retreat_regenerate",
    "retreat_regenerate_firing": "mycon_retreat_regenerate_firing",
}
SPECIAL_CHALLENGERS = {
    "mycon_regenerate": {**MYCON_LOSS_CHALLENGERS, **MYCON_LEVEL_CHALLENGERS},
    **{special: MYCON_LEVEL_CHALLENGERS for special in MYCON_LOSS_CHALLENGERS.values()},
}


def block_seeds(block: int) -> tuple[int, int]:
    start = BLOCK_BASE + BLOCK_SIZE * int(block)
    return start, start + CONFIRMATION_OFFSET


def _scaled(band: Band, factor: float) -> Band:
    far = None if band.far is None else band.far * factor
    return replace(band, near=band.near * factor, far=far)


def candidates(ship: str, opponent: str, current: ShipBehaviour | None = None) -> dict[str, tuple[object, dict | None]]:
    """name -> (entry flown, change to the rule against this opponent).

    The change is the dict of fields to set in the ship's override against
    the opponent; None for the incumbent, and ``{}`` for the defaults,
    which drop the override. Challengers are changes to ``current``, by
    default the table's rule against the opponent.
    """

    base = ship_behaviour(ship)
    if current is None:
        current = replace(ship_behaviour(ship, opponent), opponents={})
    group: dict[str, tuple[object, dict | None]] = {INCUMBENT: (None, None)}

    def add(name, **changes):
        entry = replace(current, **changes)
        # A setting that flies like one already listed adds nothing.
        if entry != current and all(entry != other for other, _ in group.values()):
            group[name] = (entry, changes)

    defaults = replace(base, opponents={})
    if defaults != current:
        group[DEFAULTS] = (defaults, {})
    reach = weapon_spec(ship, 1).range
    band = current.band
    if band is not None:
        add("no_band", band=None)
        add("nearer", band=_scaled(band, 0.7))
        add("farther", band=_scaled(band, 1.3))
        if band.near > 0:
            add("close_in", band=Band(0.0, band.near))
        if band.inside != BAND_INSIDE_CHASE:
            add("chase_inside", band=replace(band, inside=BAND_INSIDE_CHASE))
        if band.back_off:
            add("predictive", band=replace(band, approach_speed=60.0, run_offset=180.0, back_off=False))
        else:
            add("back_off", band=replace(band, approach_speed=math.inf, run_offset=110.0, back_off=True))
        if not band.intercept:
            add("intercept", band=replace(band, intercept=True))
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
    if current.evade and not current.dodge_unseen:
        add("dodge_unseen", dodge_unseen=True)
    if current.recharge_battery is not None:
        add("no_recharge", recharge_battery=None, recharge_resume=None)
    for special, alternatives in SPECIAL_CHALLENGERS.items():
        if special in current.specials:
            for name, other in alternatives.items():
                add(name, specials=tuple(other if s == special else s for s in current.specials))
    if opponent == "Chmmr" and current.satellite_band is not None:
        add("no_satellite_band", satellite_band=None)
    return group


def _jobs(ship, opponent, group, names, first, seeds, counts=None, opponent_entry=None):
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
                jobs.append((arena.ArenaMatch(ship, opponent, seed, name, mine, theirs, entry, opponent_entry), False))
    return jobs


def fly_phase(ship, opponent, group, names, first, seeds, path, workers, done, opponent_entry=None,
              *, frames=None):
    """Base seeds, then the short cells' extra seeds; return rows by name.
    A phase's seeds run from ``first`` to ``first + seeds`` times
    ``MAX_SEED_FACTOR``, inside its part of the block."""

    span = seeds * deployment.MAX_SEED_FACTOR
    limit = deployment.deployment_frames(ship) if frames is None else frames

    def phase_rows():
        return [r for r in survey.read_rows(path)
                if r.ship == ship and r.opponent == opponent and r.variant in names
                and r.frame_limit == limit and first <= r.seed < first + span]

    survey.fly(_jobs(ship, opponent, group, names, first, seeds, None, opponent_entry),
               path, workers, done, frames=limit)
    rows = phase_rows()
    base = [r for r in rows if r.seed < first + seeds]
    counts = deployment.cell_seed_counts(base, seeds, frame_limit=limit)
    survey.fly(_jobs(ship, opponent, group, names, first, seeds, counts, opponent_entry),
               path, workers, done, frames=limit)
    rows = phase_rows()
    stop_seeds = {code: first + count for code, count in counts.items()}
    by_name = {name: [] for name in names}
    for row in rows:
        if row.seed < stop_seeds.get(row.cell, first + seeds):
            by_name[row.variant].append(row)
    return by_name


def describe(summary: deployment.Summary) -> dict:
    return {
        **survey.diagnostics(summary),
        "harm": round(summary.harm, 4),
        "cells": {c: round(v, 4) for c, v in summary.cell_harm.items()},
        "p90_gap_s": round(summary.p90_gap_seconds, 2),
        "over_pace": round(summary.over_limit, 3),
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
                "cell_differences": {cell.cell: cell.harm.text() for cell in verdict.cells},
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
              f"progress gap {r['p90_progress_gap_s']:5.2f}s  empty {r['empty']:.1%}  "
              f"early losses {r['early_empty_loss']:.1%}  n {r['deployments']}{extra}", flush=True)


def screen(ship, opponent, block, out_dir: Path, workers=20, names=None, *,
           current: ShipBehaviour | None = None, opponent_entry: ShipBehaviour | None = None, mirror=False):
    group = candidates(ship, opponent, current)
    if current is not None:
        group[INCUMBENT] = (current, None)
    names = list(names or group)
    # Changing both sides together can turn an opponent regression into
    # an apparent improvement. Use a fixed opponent for every paired test.
    mirror = mirror or ship == opponent
    fixed_opponent = current if mirror else opponent_entry
    select_first, confirm_first = block_seeds(block)
    stem = out_dir / f"{ship}_vs_{opponent}_b{block}"
    path = stem.with_suffix(".csv")
    done = {survey.row_key(r) for r in survey.read_rows(path)}
    selection = judge(fly_phase(ship, opponent, group, names, select_first, SELECTION_SEEDS,
                                path, workers, done, opponent_entry=fixed_opponent))
    _print(f"Selection {ship} vs {opponent}, seeds {select_first}+", selection)
    eligible = [n for n, r in selection.items() if r.get("decision") == "promote"]
    review = [n for n, r in selection.items() if r.get("decision") == "review"]
    chosen = max(eligible, key=lambda n: selection[n]["harm"], default=None)
    report = {
        "ship": ship, "opponent": opponent, "block": block,
        "selection_first_seed": select_first, "confirmation_first_seed": confirm_first,
        "changes": {n: _change_text(c) for n, (_, c) in group.items()},
        "selection": selection, "selected": chosen, "review": review,
        "incumbent_misses_pace": selection[INCUMBENT]["p90_gap_s"] * const.FPS > deployment.pace_limit(ship),
        "all_miss_pace": all(r["p90_gap_s"] * const.FPS > deployment.pace_limit(ship) for r in selection.values()),
        "result": "keep",
    }
    if chosen is not None:
        confirmation = judge(fly_phase(ship, opponent, group, [INCUMBENT, chosen], confirm_first,
                                       CONFIRMATION_SEEDS, path, workers, done,
                                       frames=deployment.CONFIRMATION_FRAMES, opponent_entry=fixed_opponent))
        _print(f"Confirmation {ship} vs {opponent}, seeds {confirm_first}+", confirmation)
        report["confirmation"] = confirmation
        decision = confirmation[chosen]["decision"]
        if mirror and decision == "promote":
            reply_path = out_dir / f"{stem.name}_reply_{chosen}.csv"
            reply_done = {survey.row_key(r) for r in survey.read_rows(reply_path)}
            reply = judge(fly_phase(
                ship, opponent, group, [INCUMBENT, chosen], confirm_first, CONFIRMATION_SEEDS,
                reply_path, workers, reply_done, opponent_entry=group[chosen][0],
                frames=deployment.CONFIRMATION_FRAMES,
            ))
            _print(f"Mirror against {chosen}, seeds {confirm_first}+", reply)
            report["mirror_reply"] = reply
            if reply[chosen]["decision"] != "promote":
                decision = "review"
        report["result"] = decision
        if decision == "review":
            review.append(chosen)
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
                            CONFIRMATION_SEEDS, path, workers, done, frames=deployment.CONFIRMATION_FRAMES))
    _print(f"Confirmation only {ship} vs {opponent}: {name}, seeds {confirm_first}+", table)
    report = {"ship": ship, "opponent": opponent, "block": block, "challenger": name,
              "change": _change_text(group[name][1]), "confirmation": table}
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def fly_profile(ship, opponent, entry, opponent_entry, block, out_dir: Path, workers=20, tag="profile"):
    """Fly ``entry`` against ``opponent_entry`` on block K's confirmation
    seeds; return the summary. Pair settling flies every pair of settings
    in a cycle on the same block to choose between them."""

    _, confirm_first = block_seeds(block)
    group = {INCUMBENT: (entry, None)}
    stem = out_dir / f"{ship}_vs_{opponent}_b{block}_{tag}"
    path = stem.with_suffix(".csv")
    done = {survey.row_key(r) for r in survey.read_rows(path)}
    rows = fly_phase(ship, opponent, group, [INCUMBENT], confirm_first, CONFIRMATION_SEEDS, path, workers, done,
                     opponent_entry=opponent_entry, frames=deployment.CONFIRMATION_FRAMES)[INCUMBENT]
    return describe(deployment.summarise(rows))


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
