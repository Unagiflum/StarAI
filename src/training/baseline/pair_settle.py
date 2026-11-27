"""Settle one pairing at a time. Launch from the repository root as
python -m src.training.baseline.pair_settle --out DIR --first-block K SHIP:OPPONENT ...

Each ship's rule against one opponent touches only the fights between the
two, so a pairing can be settled on its own. Its two sides take turns: a
``deployment_screen`` of one side, flown against the other side's current
setting, then the other. A promoted challenger becomes that side's setting
for the rest of the pairing. The pairing is settled once both sides keep
their setting in a row.

- **Mirrors** fly every setting on both sides, because the table gives a
  ship one rule against its own kind. The best setting is screened again
  from the new incumbent until it keeps.
- **Cycles and the cap.** A side gets at most ``MAX_ROUNDS`` screens. If a
  pair of settings recurs, or a side reaches the cap, every pair of
  settings in the cycle (or every one visited) is flown on the same fresh
  seeds. Of the pairs in which each side meets its pace limit, the one
  with the most harm dealt by both sides wins (user decision,
  2026-11-27). If none meets it, the quickest pace wins (the slower
  side's P90), then the most harm.

Nothing is written to the behaviour table: each pairing's report (``*_pair.json``)
lists the settings it settled on, as fields that differ from the table,
for promotion by hand. Pairing N of a run uses seed blocks from
``first_block + BLOCKS_PER_PAIR * N``, so a rerun after an interruption
reuses the fights already flown, and a pairing whose report exists is skipped.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, fields, replace
import json
from pathlib import Path
import traceback
from typing import Callable

from src import const
from src.training.baseline import deployment
from src.training.baseline import deployment_screen as screen
from src.training.baseline.behaviours import ShipBehaviour, ship_behaviour
from src.training.windows_qos import request_current_process_below_normal_priority

MAX_ROUNDS = 4
# Screens of both sides, then one block for the cycle's pace check.
BLOCKS_PER_PAIR = 2 * MAX_ROUNDS + 2

SETTLED = "settled"
CYCLE = "cycle"
CAP = "cap"


def table_entry(ship: str, opponent: str) -> ShipBehaviour:
    return replace(ship_behaviour(ship, opponent), opponents={})


def entry_changes(ship: str, opponent: str, entry: ShipBehaviour) -> dict[str, str]:
    """Fields of ``entry`` that differ from the table's rule, as text."""

    table = table_entry(ship, opponent)
    return {
        f.name: repr(getattr(entry, f.name))
        for f in fields(entry)
        if getattr(entry, f.name) != getattr(table, f.name)
    }


@dataclass
class PairState:
    ship: str
    opponent: str
    entries: dict[str, ShipBehaviour]
    steps: list[dict] = field(default_factory=list)
    status: str = ""
    profiles: list[dict] = field(default_factory=list)

    @property
    def mirror(self) -> bool:
        return self.ship == self.opponent

    def key(self) -> tuple[str, str]:
        return tuple(repr(self.entries[name]) for name in (self.ship, self.opponent))


def _record(state: PairState, ship: str, opponent: str, block: int, report: dict) -> None:
    state.steps.append({
        "ship": ship, "opponent": opponent, "block": block,
        "result": report["result"], "selected": report.get("selected"),
        "review": report.get("review", []),
    })


def settle(
    ship: str,
    opponent: str,
    first_block: int,
    out_dir: Path,
    workers: int = 20,
    *,
    screen_fn: Callable = screen.screen,
    profile_fn: Callable = screen.fly_profile,
) -> PairState:
    """Screen the two sides in turn until both keep, a cycle or the cap."""

    blocks = iter(range(first_block, first_block + BLOCKS_PER_PAIR))
    state = PairState(ship, opponent, {ship: table_entry(ship, opponent), opponent: table_entry(opponent, ship)})
    if state.mirror:
        state.status = CAP
        for _ in range(MAX_ROUNDS):
            block = next(blocks)
            current = state.entries[ship]
            report = screen_fn(ship, ship, block, out_dir, workers, current=current, mirror=True)
            _record(state, ship, ship, block, report)
            if report["result"] != "promote":
                state.status = SETTLED
                break
            state.entries[ship] = screen.candidates(ship, ship, current)[report["selected"]][0]
        return state

    history = [dict(state.entries)]
    seen = {state.key(): 0}
    screens = {ship: 0, opponent: 0}
    keeps = 0
    side, other = ship, opponent
    while keeps < 2:
        if screens[side] >= MAX_ROUNDS:
            state.status = CAP
            _pick_profile(state, history, next(blocks), out_dir, workers, profile_fn)
            return state
        block = next(blocks)
        current = state.entries[side]
        report = screen_fn(side, other, block, out_dir, workers, current=current,
                           opponent_entry=state.entries[other])
        _record(state, side, other, block, report)
        screens[side] += 1
        if report["result"] == "promote":
            state.entries[side] = screen.candidates(side, other, current)[report["selected"]][0]
            keeps = 0
            key = state.key()
            if key in seen:
                state.status = CYCLE
                _pick_profile(state, history[seen[key]:], next(blocks), out_dir, workers, profile_fn)
                return state
            seen[key] = len(history)
            history.append(dict(state.entries))
        else:
            keeps += 1
        side, other = other, side
    state.status = SETTLED
    return state


def _pick_profile(state: PairState, profiles: list[dict], block: int, out_dir: Path, workers: int,
                  profile_fn: Callable) -> None:
    """Fly each pair of settings on the same seeds; keep the most harm dealt
    by both sides among the pairs within both sides' pace limits, or if none
    is, the quickest pace, then the most harm."""

    ship, opponent = state.ship, state.opponent
    scored = []
    for index, entries in enumerate(profiles):
        mine = profile_fn(ship, opponent, entries[ship], entries[opponent], block, out_dir, workers, f"profile{index}")
        theirs = profile_fn(opponent, ship, entries[opponent], entries[ship], block, out_dir, workers, f"profile{index}")
        pace = max(mine["p90_gap_s"], theirs["p90_gap_s"])
        harm = mine["harm"] + theirs["harm"]
        state.profiles.append({
            "index": index, "pace_s": pace, "harm": round(harm, 4),
            "changes": {ship: entry_changes(ship, opponent, entries[ship]),
                        opponent: entry_changes(opponent, ship, entries[opponent])},
            "ship": mine, "opponent": theirs,
        })
        within = (mine["p90_gap_s"] * const.FPS <= deployment.pace_limit(ship)
                  and theirs["p90_gap_s"] * const.FPS <= deployment.pace_limit(opponent))
        scored.append((within, pace, harm, index))
    within = [s for s in scored if s[0]]
    if within:
        best = max(within, key=lambda s: (s[2], -s[1]))[3]
    else:
        best = min(scored, key=lambda s: (s[1], -s[2]))[3]
    state.entries = dict(profiles[best])
    state.profiles.append({"chosen": best})


def report_for(state: PairState) -> dict:
    sides = [state.ship] if state.mirror else [state.ship, state.opponent]
    return {
        "pair": [state.ship, state.opponent],
        "status": state.status,
        "steps": state.steps,
        "profiles": state.profiles,
        "changes": {
            side: entry_changes(side, state.opponent if side == state.ship else state.ship, state.entries[side])
            for side in sides
        },
    }


def pair_path(out_dir: Path, ship: str, opponent: str) -> Path:
    return out_dir / f"{ship}_vs_{opponent}_pair.json"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src.training.baseline.pair_settle", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pairs", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first-block", type=int, required=True)
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args(argv)
    request_current_process_below_normal_priority()
    args.out.mkdir(parents=True, exist_ok=True)
    pairs = [tuple(text.strip().split(":")) for text in args.pairs]
    seen = set()
    for ship, opponent in pairs:
        if frozenset((ship, opponent)) in seen:
            parser.error(f"{ship}:{opponent} is listed twice (a pairing covers both sides)")
        seen.add(frozenset((ship, opponent)))
    for index, (ship, opponent) in enumerate(pairs):
        path = pair_path(args.out, ship, opponent)
        if path.exists():
            continue
        first = args.first_block + BLOCKS_PER_PAIR * index
        print(f"\n=== Pairing {ship} and {opponent}, blocks {first}+ ===", flush=True)
        try:
            state = settle(ship, opponent, first, args.out, args.workers)
        except Exception:
            print(f"FAILED {ship}:{opponent}\n{traceback.format_exc()}", flush=True)
            continue
        report = report_for(state)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"pair": f"{ship}:{opponent}", "status": state.status,
                          "screens": len(state.steps), "changes": report["changes"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
