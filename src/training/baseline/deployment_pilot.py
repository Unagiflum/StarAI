"""Paired fleet-deployment pilot: Orz vs Chmmr and Spathi vs Utwig.

Run from the repository root with python -m src.training.baseline.deployment_pilot.
Both scores come from the same battle. The measurement itself, for every
ship and opponent, is in ``deployment``; this module keeps the pilot's
settings, its pooled selection rule and the names the follow-up screens use.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, replace
import statistics

import src.const as const
from src.training.baseline import arena
from src.training.baseline.behaviours import Band, ship_behaviour
from src.training.baseline.deployment import (  # noqa: F401  (names used by work/measurements)
    PACE_LIMIT,
    PRESSURE_LOOKAHEAD,
    Deployment,
    DeploymentResult as PilotResult,
    Pace,
    measure,
    on_intercept,
    p90_gap,
    threatens,
)


SEED_BLOCKS = {"selection": range(20), "confirmation": range(1000, 1020)}


def pilot_settings():
    orz = ship_behaviour("Orz", "Chmmr")
    spathi = ship_behaviour("Spathi", "Utwig")
    return {
        ("Orz", "Chmmr"): {
            "default": None,
            "base_band": replace(ship_behaviour("Orz"), opponents={}),
            "far_band": replace(orz, opponents={}, satellite_band=None, band=Band(1550, 1800)),
            "dash": replace(orz, opponents={}, specials=("orz_chmmr_dash", *orz.specials)),
        },
        ("Spathi", "Utwig"): {
            "default": None,
            "base_band": replace(ship_behaviour("Spathi"), opponents={}),
            "old_standoff": replace(spathi, opponents={}, specials=(), band=Band(900, 1300, approach_speed=60)),
            "approach": None,
        },
    }


def fleet_difference(base, group):
    if [(r.seed, r.cell) for r in base] != [(r.seed, r.cell) for r in group]:
        raise ValueError("A paired comparison requires the same ordered seeds and cells.")
    return arena.paired_difference([r.deployment_harm for r in base], [r.deployment_harm for r in group])


def eligible_challenger(base, group):
    delta = fleet_difference(base, group)
    required_lead = 1 if p90_gap(base) <= PACE_LIMIT else 0
    return p90_gap(group) <= PACE_LIMIT and delta.other_mean > 0 and delta.lead >= required_lead


def report(rows):
    selected = {}
    for block, seeds in SEED_BLOCKS.items():
        for (ship, opponent), settings in pilot_settings().items():
            print(f"\n{block}  {ship} vs {opponent}")
            print("variant       n  old harm  old score  fleet harm    paired fleet difference [95% CI]"
                  "   p90 gap   no threat   at cap")
            by_name = {
                name: sorted(
                    (r for r in rows if r.ship == ship and r.variant == name and r.seed in seeds),
                    key=lambda r: (r.seed, r.cell),
                )
                for name in settings
            }
            base = by_name["default"]
            for name, group in by_name.items():
                delta = fleet_difference(base, group)
                print(
                    f"{name:12s} {len(group):3d}  {statistics.fmean(r.legacy_harm for r in group):8.3f}"
                    f"  {statistics.fmean(r.legacy_score for r in group):9.3f}  {delta.other_mean:10.3f}"
                    f"    {delta.text():30s}  {p90_gap(group) / const.FPS:6.2f}s"
                    f"     {statistics.fmean(r.pressure_frames == 0 for r in group):6.1%}"
                    f"   {statistics.fmean(r.survived_cap for r in group):6.1%}"
                )
            if block == "selection":
                challengers = [
                    name for name, group in by_name.items()
                    if name != "default" and eligible_challenger(base, group)
                ]
                selected[ship] = max(
                    challengers, key=lambda name: statistics.fmean(r.deployment_harm for r in by_name[name]),
                    default="default",
                )
                print(f"Selection: {selected[ship]}")
            else:
                name = selected[ship]
                winner = name if name != "default" and eligible_challenger(base, by_name[name]) else "default"
                note = " (pace target missed)" if p90_gap(by_name[winner]) > PACE_LIMIT else ""
                print(f"Confirmation: {winner}{note}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=arena.DEFAULT_WORKERS)
    parser.add_argument("--csv", help="Write one row per flown setting, seed and cell.")
    args = parser.parse_args()
    candidates = pilot_settings()
    matches = [
        arena.ArenaMatch(ship, opponent, seed, name, mine, theirs, entry)
        for seeds in SEED_BLOCKS.values()
        for seed in seeds
        for (ship, opponent), settings in candidates.items()
        for name, entry in settings.items()
        for mine, theirs in arena.CELLS
    ]
    settings = (arena.DEFAULT_SHIP_DIRECTIONS, arena.DEFAULT_PERCEPTION_DELAY)
    rows = []
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=arena._worker_init, initargs=settings,
    ) as pool:
        for row in pool.map(measure, matches, chunksize=1):
            rows.append(row)
            if len(rows) % 80 == 0:
                print(f"{len(rows)}/{len(matches)} fights", flush=True)
    report(rows)
    if args.csv:
        with open(args.csv, "w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(asdict(rows[0])))
            writer.writeheader()
            writer.writerows(asdict(row) for row in rows)


if __name__ == "__main__":
    main()
