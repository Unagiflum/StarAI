"""Record 50 s and 100 s deployment outcomes on the same coded flights.

From the repo root, run on each revision with the same seed block:
python -m work.ppo.deployment_checkpoints flights.csv --first 70000 --seeds 2
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields, replace
import argparse
import csv
import math
from pathlib import Path
import random
import time

from src.training.baseline import arena, deployment
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER
from src.training.harm import HARM_DAMAGE_ENEMY, HARM_DAMAGE_TAKEN, HARM_KILL_ENEMY, HARM_OWN_DEATH


def measure_both(match):
    """Sample the live ledger without acting on the first checkpoint."""
    tracker = deployment.Deployment()
    screen = None

    def observe(_simulation):
        nonlocal screen
        if tracker.frames != arena.DEFAULT_FRAMES:
            return
        totals = tracker.harm.totals
        screen = deployment.DeploymentResult(
            ship=match.ship, opponent=match.opponent, variant=match.variant,
            seed=match.seed, cell=arena.CELL_CODES[match.ship_condition, match.opponent_condition],
            legacy_harm=math.nan, legacy_score=math.nan, full_fight=False,
            deployment_harm=totals[HARM_DAMAGE_ENEMY] + totals[HARM_KILL_ENEMY],
            harm_taken=totals[HARM_DAMAGE_TAKEN] + totals[HARM_OWN_DEATH],
            deployment_kills=tracker.kills, frames=tracker.frames, active_frames=tracker.pace.active,
            pressure_frames=tracker.pace.pressure, longest_gap=tracker.pace.longest,
            longest_without_progress=tracker.pace.longest_without_progress,
            survived_cap=not tracker.lost, rebirths=tracker.rebirths, lingering=tracker.lingering,
            attempts=tracker.attempts, frame_limit=arena.DEFAULT_FRAMES,
        )

    final = deployment.measure(
        match, full=False, frames=deployment.CONFIRMATION_FRAMES, tracker=tracker, on_step=observe,
    )
    if screen is None:
        screen = replace(final, frame_limit=arena.DEFAULT_FRAMES)
    return screen, final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--seeds", type=int, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.seeds < 2:
        parser.error("Use at least two seeds for paired comparisons.")
    ships = SHIP_TYPE_CATALOG_ORDER
    jobs = arena.build_matches(ships, ships, range(args.first, args.first + args.seeds))
    random.Random(42).shuffle(jobs)
    started = time.monotonic()
    with args.output.open("x", encoding="utf-8", newline="") as out, ProcessPoolExecutor(
        args.workers, initializer=arena._worker_init, initargs=(arena.DEFAULT_PERCEPTION_DELAY, None, True),
    ) as pool:
        writer = csv.DictWriter(out, fieldnames=[f.name for f in fields(deployment.DeploymentResult)])
        writer.writeheader()
        for i, pair in enumerate(pool.map(measure_both, jobs), 1):
            writer.writerows(map(asdict, pair))
            if i % 100 == 0 or i == len(jobs):
                out.flush()
                print(f"{i}/{len(jobs)} in {time.monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
