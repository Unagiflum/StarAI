"""Measure what the training reward's quiet cost would charge the baselines
(spec D11, ``rollout.QUIET_COST_PER_SECOND``).

Flies every ship's baseline as a training fight (drawn delays, 50 s,
rebirths, replacements after a death) against every baseline, in every
starting cell, and counts each fight's seconds in play past the pace limit
without pressure: the seconds the cost would charge. Also times a few
fights with and without the pressure watch, which training fights now run.

    python work/ppo/quiet_cost.py [--seeds 1] [--out quiet_cost.json]

Runs below normal priority, like the arena. The 2026-12-05 run (one seed,
2,500 fights, 6.5 minutes on 24 threads) set the cost: see the spec's D11.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import src.const as const  # noqa: E402
from src.training.baseline import arena, deployment  # noqa: E402
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER  # noqa: E402
from src.training.ppo.rollout import QUIET_COST_PER_SECOND, with_training_delays  # noqa: E402
from src.training.windows_qos import request_current_process_below_normal_priority  # noqa: E402


def fly(match: arena.ArenaMatch) -> dict:
    """One baseline training fight: seconds past the pace limit, quiet."""

    match = with_training_delays(match)
    watch = deployment.PressureWatch(1)
    past = [0]

    def step(simulation):
        watch.on_step(simulation)
        if watch.quiet_frame and watch.pace.quiet > deployment.PACE_LIMIT:
            past[0] += 1

    arena.run_match(match, on_step=step, rebirth=True)
    return {
        "ship": match.ship,
        "opponent": match.opponent,
        "cell": arena.CELL_CODES[(match.ship_condition, match.opponent_condition)],
        "past_seconds": past[0] / const.FPS,
        "longest_seconds": watch.pace.longest / const.FPS,
    }


def time_fights(count: int = 6) -> tuple[float, float]:
    """Seconds per fight without and with the pressure watch."""

    matches = [with_training_delays(m) for m in arena.build_matches(["Yehat", "Vux", "Mycon"], ["Spathi", "Chmmr"], [7])][:count]
    began = time.perf_counter()
    for match in matches:
        arena.run_match(match, rebirth=True)
    plain = (time.perf_counter() - began) / len(matches)
    began = time.perf_counter()
    for match in matches:
        arena.run_match(match, rebirth=True, on_step=deployment.PressureWatch(1).on_step)
    watched = (time.perf_counter() - began) / len(matches)
    return plain, watched


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    request_current_process_below_normal_priority()
    arena.apply_arena_settings()

    plain, watched = time_fights()
    print(f"seconds per fight: {plain:.2f} without the watch, {watched:.2f} with it "
          f"({watched / plain - 1:+.1%})", flush=True)

    seeds = [200_000 + k for k in range(args.seeds)]
    matches = arena.build_matches(list(SHIP_TYPE_CATALOG_ORDER), list(SHIP_TYPE_CATALOG_ORDER), seeds)
    began = time.time()
    with ProcessPoolExecutor(max_workers=arena.DEFAULT_WORKERS, initializer=arena._worker_init) as pool:
        rows = list(pool.map(fly, matches, chunksize=4))
    print(f"{len(rows)} fights in {time.time() - began:.0f}s", flush=True)

    print(f"\ncost per fight at {QUIET_COST_PER_SECOND} per second past {deployment.PACE_LIMIT / const.FPS:.0f}s:")
    print(f"{'ship':<12}{'mean cost':>10}{'fights over':>13}{'mean s past':>13}{'max s past':>12}")
    summary = {}
    for ship in SHIP_TYPE_CATALOG_ORDER:
        mine = [row["past_seconds"] for row in rows if row["ship"] == ship]
        over = sum(1 for value in mine if value > 0) / len(mine)
        cost = QUIET_COST_PER_SECOND * statistics.fmean(mine)
        summary[ship] = {"mean_cost": cost, "share_over": over, "mean_past": statistics.fmean(mine), "max_past": max(mine)}
        print(f"{ship:<12}{cost:>10.3f}{over:>13.1%}{statistics.fmean(mine):>13.2f}{max(mine):>12.1f}")
    every = [row["past_seconds"] for row in rows]
    print(f"{'all':<12}{QUIET_COST_PER_SECOND * statistics.fmean(every):>10.3f}"
          f"{sum(1 for v in every if v > 0) / len(every):>13.1%}{statistics.fmean(every):>13.2f}{max(every):>12.1f}")
    if args.out:
        args.out.write_text(json.dumps({"plain": plain, "watched": watched, "summary": summary, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
