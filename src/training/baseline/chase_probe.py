"""Diagnose two failure modes seen in play, from fight geometry alone.

1. **Straight chase under fire**: the evaluated ship takes a hit from a
   straight (non-homing) enemy shot after a second of flying a near
   straight line toward the opponent. Reported as such hits against all
   straight-shot hits, next to the share of active frames spent chasing
   straight, so a ship hit there more than its time there would suggest
   stands out.
2. **Parallel chase**: both ships fly the same way at a similar speed, a
   steady distance apart, around the wrapped arena. Reported as the frames
   in such runs lasting at least ``PARALLEL_MIN_FRAMES``.

Run from the repository root::

    python -m src.training.baseline.chase_probe --csv probe.csv
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass, fields
import math
from pathlib import Path

import src.const as const
from src.toroidal import wrapped_delta
from src.training.baseline import arena
from src.training.baseline.deployment import root_owner
from src.training.baseline.ship_specs import ship_spec
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER
from src.training.event_ledger import EVENT_CREW_CHANGED
from src.training.windows_qos import request_current_process_below_normal_priority

HISTORY_FRAMES = const.FPS
STRAIGHT_TURN_DEGREES = 22.5
CHASE_CONE_DEGREES = 45.0
MOVING_SPEED_FRACTION = 0.5
PARALLEL_COSINE = 0.95
PARALLEL_SPEED_RATIO = 0.85
PARALLEL_MIN_SEPARATION = 600.0
PARALLEL_SEPARATION_DRIFT = 0.2
PARALLEL_MIN_FRAMES = 5 * const.FPS


def _bearing(dx, dy):
    return math.degrees(math.atan2(dx, -dy))


def _angle(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


@dataclass(frozen=True)
class ProbeResult:
    ship: str
    opponent: str
    seed: int
    cell: str
    active_frames: int
    chasing_straight_frames: int
    straight_hits: int
    chasing_straight_hits: int
    parallel_frames: int
    parallel_runs: int


class Probe:
    def __init__(self):
        self.history = deque(maxlen=HISTORY_FRAMES)
        self.active = 0
        self.chasing_frames = 0
        self.straight_hits = 0
        self.chasing_hits = 0
        self.parallel_frames = 0
        self.parallel_runs = 0
        self._run = []
        self._offset = 0

    def _chasing_straight(self):
        if len(self.history) < HISTORY_FRAMES:
            return False
        headings = [h for h, _, _ in self.history]
        if any(not moving or not toward for _, moving, toward in self.history):
            return False
        return max(_angle(h, headings[0]) for h in headings) <= STRAIGHT_TURN_DEGREES

    def _close_run(self):
        if len(self._run) >= PARALLEL_MIN_FRAMES:
            self.parallel_frames += len(self._run)
            self.parallel_runs += 1
        self._run = []

    def on_step(self, simulation):
        ship, enemy = simulation.player1, simulation.player2
        events = simulation.training_event_ledger.events
        new_events, self._offset = events[self._offset:], len(events)
        in_play = (
            ship.currently_alive and enemy.currently_alive
            and not simulation.training_ship_absent(1) and not simulation.training_ship_absent(2)
        )
        if not in_play:
            self.history.clear()
            self._close_run()
            return
        self.active += 1
        chasing = self._chasing_straight()
        self.chasing_frames += chasing
        for event in new_events:
            source = event.obj
            if (
                event.event_type == EVENT_CREW_CHANGED and event.target is ship and event.magnitude < 0
                and getattr(source, "type", None) == "projectile" and not getattr(source, "tracking", False)
                and root_owner(source) is enemy
            ):
                self.straight_hits += 1
                self.chasing_hits += chasing
        vx, vy = ship.velocity
        ex, ey = enemy.velocity
        speed, enemy_speed = math.hypot(vx, vy), math.hypot(ex, ey)
        top = ship_spec(ship.name).max_thrust or 1.0
        enemy_top = ship_spec(enemy.name).max_thrust or 1.0
        dx, dy = wrapped_delta(ship.position, enemy.position)
        heading = _bearing(vx, vy) if speed else 0.0
        self.history.append((heading, speed >= MOVING_SPEED_FRACTION * top,
                             speed > 0 and _angle(heading, _bearing(dx, dy)) <= CHASE_CONE_DEGREES))
        separation = math.hypot(dx, dy)
        parallel = (
            speed >= MOVING_SPEED_FRACTION * top and enemy_speed >= MOVING_SPEED_FRACTION * enemy_top
            and (vx * ex + vy * ey) / (speed * enemy_speed) >= PARALLEL_COSINE
            and min(speed, enemy_speed) / max(speed, enemy_speed) >= PARALLEL_SPEED_RATIO
            and separation >= PARALLEL_MIN_SEPARATION
        )
        if parallel and self._run:
            start = self._run[0]
            if abs(separation - start) > PARALLEL_SEPARATION_DRIFT * start:
                self._close_run()
        if parallel:
            self._run.append(separation)
        else:
            self._close_run()


def probe(match):
    observer = Probe()
    result = arena.run_match(match, on_step=observer.on_step, rebirth=True)
    observer._close_run()
    return ProbeResult(
        match.ship, match.opponent, match.seed, result.cell, observer.active,
        observer.chasing_frames, observer.straight_hits, observer.chasing_hits,
        observer.parallel_frames, observer.parallel_runs,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src.training.baseline.chase_probe", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--first", type=int, default=13000)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args(argv)
    request_current_process_below_normal_priority()
    matches = [
        arena.ArenaMatch(ship, opponent, seed, arena.DEFAULT_VARIANT, mine, theirs)
        for ship in SHIP_TYPE_CATALOG_ORDER for opponent in SHIP_TYPE_CATALOG_ORDER
        for seed in range(args.first, args.first + args.seeds) for mine, theirs in arena.CELLS
    ]
    with args.csv.open("x", newline="", encoding="utf-8") as out, ProcessPoolExecutor(
        max_workers=args.workers, initializer=arena._worker_init,
        initargs=(arena.DEFAULT_SHIP_DIRECTIONS, arena.DEFAULT_PERCEPTION_DELAY),
    ) as pool:
        writer = csv.DictWriter(out, fieldnames=[f.name for f in fields(ProbeResult)])
        writer.writeheader()
        for n, row in enumerate(pool.map(probe, matches, chunksize=1), 1):
            writer.writerow(asdict(row))
            if n % 500 == 0 or n == len(matches):
                out.flush()
                print(f"{n}/{len(matches)} fights", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
