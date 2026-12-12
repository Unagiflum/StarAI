"""Measure fresh fleet picks against every coded opponent, offline.

Run python -m work.ppo.fleet_matchups --output scores.json from the checkout.
Use --source coded default user to include older pilots without saved
matchups. The output contains only scores, keyed by ship and pilot weights.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import re
import statistics

import src.const as const
from src.training.baseline import arena
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER as SHIPS
from src.training.harm import HARM_VERSION
from src.training.model_registry import PilotRepository
from src.training.ppo import rollout, trainer


def measure(args):
    ship, opponent, pilot = args
    matches = arena.build_matches(
        [ship], [opponent], trainer.EVALUATION_SEEDS,
        cells=[(arena.STRONG, condition) for condition in arena.CONDITIONS],
    )
    results = [
        rollout.evaluate_with_weights(rollout.EvaluationJob(match, None), pilot)
        for match in matches
    ]
    return opponent, [
        round(statistics.fmean(row.net for row in results if row.cell == cell), 5)
        for cell in ("SS", "SW")
    ]


def measure_source(pool, source, repository):
    jobs, keys = [], {}
    for ship in SHIPS:
        pilot, key = None, ship
        if source != "coded":
            stored = repository.pilot(ship, source)
            if not stored.exists:
                continue
            pilot = trainer.flyable_pilot(stored)
            key = pilot.matchup_key(ship)
        keys[ship] = key
        jobs.extend((ship, opponent, pilot) for opponent in SHIPS)
    rows = {}
    for (ship, _, _), (opponent, pair) in zip(jobs, pool.map(measure, jobs)):
        row = rows.setdefault(keys[ship], {})
        row[opponent] = pair
        if len(row) == len(SHIPS):
            print(source, ship, flush=True)
    return rows


def write_table(output, coded, pilots):
    """One named opponent and its two means per line for review."""
    data = {
        "harm": HARM_VERSION,
        "seeds": list(trainer.EVALUATION_SEEDS),
        "coded": coded,
        "pilots": pilots,
    }
    # Keep the numeric pairs together without changing the JSON schema.
    text = json.dumps(data, indent=2, allow_nan=False)
    text = re.sub(r"\[\s+([-\d.e+]+),\s+([-\d.e+]+)\s+\]", r"[\1, \2]", text)
    output.write_text(text + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", nargs="+", choices=("coded", "default", "user"), default=["coded"])
    parser.add_argument("--workers", type=int, default=arena.DEFAULT_WORKERS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repository = PilotRepository(const.DEFAULT_PILOTS_PATH, const.MODELS_PATH)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    coded, pilots = {}, {}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=arena._worker_init) as pool:
        for source in args.source:
            rows = measure_source(pool, source, repository)
            (coded if source == "coded" else pilots).update(rows)
    write_table(args.output, coded, pilots)


if __name__ == "__main__":
    main()
