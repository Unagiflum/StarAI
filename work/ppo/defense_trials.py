"""Run independent, paired defense experiments without touching the teacher or cached results."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from src import const
from src.Objects.Ships.catalog import SHIP_DEFINITIONS
from src.training import event_ledger as events
from src.training.baseline import arena, deployment
from src.training.baseline.controller import BaselineController
from src.training.contracts import OBSERVATION_SCHEMA_VERSION
from src.training.harm import HARM_VERSION
from work.ppo import challenge, shield_trials


class Watch:
    """Evaluation only. Observe the original hull even on its final step."""

    def __init__(self, pilot):
        self.pilot = pilot
        self.tracker = deployment.Deployment()
        self.counts = Counter()
        self.offset = 0

    def step(self, sim):
        ledger = sim.training_event_ledger.events
        frame = ledger[self.offset:]
        self.offset = len(ledger)
        ship = self.tracker.ship
        for event in frame:
            if event.target is not ship:
                continue
            if event.event_type == events.EVENT_ACTION_USED:
                self.counts[event.action] += 1
            if event.event_type == events.EVENT_CREW_CHANGED and event.magnitude < 0:
                if type(event.obj).__name__ == "Planet":
                    self.counts["planet_hits"] += 1
                    self.counts["planet_crew"] -= event.magnitude
        self.measure(ship, frame)


def fly(job):
    match, seconds, roster, key, directory, make_pilot, observer = job
    pilot = make_pilot(match.ship, match.variant)
    opponents = set()
    if roster == "rotate":
        # Take only the deterministic order. Retain the paired opening,
        # including both strength cells, battery and delays.
        lineup = challenge.challenge_match(match.ship, match.opponent, match.seed, "partial")
        match = replace(match, opponent_successors=lineup.opponent_successors)

    def opponent(name):
        opponents.add(name)
        if roster == "user":
            return shield_trials.neural(match, directory, key)
        if roster in ("coded", "rotate"):
            return BaselineController(name)
        return make_pilot(name, roster)

    watch = observer(pilot)
    result = deployment.measure(
        match, full=False, frames=seconds * const.FPS, controllers={1: pilot}, opponent_factory=opponent,
        tracker=watch.tracker, on_step=watch.step,
    )
    if roster == "rotate":
        watch.counts["new_types"] = len(opponents) - 1
    return result, watch.counts


def panel_row(rows, base):
    data = shield_trials.report(rows, base)
    n = len(rows)
    row = dict(n=n, dealt=data["harm"], taken=data["harm_taken"])
    for name in ("dealt", "taken", "early"):
        diff = data[name + "_delta"]
        for field in ("mean", "low", "high"):
            row[name + "_" + field] = diff[field]
    row.update(
        kills=round(data["kills"] * n), survived=round(data["alive_at_cap"] * n),
        rebirths=data["rebirths"], active_s=data["active_frames"] / const.FPS,
        pressure_s=data["pressure_frames"] * n / const.FPS,
        quiet_p90_s=data["p90_gap_seconds"], progress_p90_s=data["p90_progress_gap_seconds"],
        quiet_over15=round(data["over_limit"] * n), progress_over30=round(data["over_progress"] * n),
        empty=round(data["empty"] * n), empty_survived=round(data["empty_survivor"] * n),
        early=round(data["early_empty_loss"] * n),
    )
    for cell in data["cells"]:
        prefix = cell["cell"] + "_"
        row[prefix + "dealt"] = cell["harm"]["other_mean"]
        for field in ("low", "high"):
            row[prefix + field] = cell["harm"][field]
    row["gate"] = data["decision"]
    row.update(data["totals"])
    return row


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--seeds", type=int, default=2, help="Per strength cell")
    p.add_argument("--seconds", type=int, choices=(50, 100), default=50)
    p.add_argument("--workers", type=int, default=arena.DEFAULT_WORKERS)
    p.add_argument("--rosters", nargs="+", default=["coded", "user"])
    p.add_argument("--variants", nargs="+", help="First rule is the reference")
    p.add_argument("--profile", choices=("standard", "fast", "low", "one", "limpet", "delay0", "delay10"),
                   default="standard")
    p.add_argument("--output", type=Path, required=True)
    return p


def match_for(args, ship, opponent, seed, variant, mine, theirs):
    starts = None
    if args.profile in ("low", "one", "limpet"):
        def crew(cell):
            return 1 if cell == arena.STRONG else arena.WEAK_CREW_FRACTION
        battery = .25 if args.profile == "low" else 1
        if args.profile == "one":
            battery = 1 / SHIP_DEFINITIONS[ship].start_energy
        starts = (arena.ChallengeStart(crew(mine), battery, int(args.profile == "limpet")),
                  arena.ChallengeStart(crew(theirs), 1))
    return arena.ArenaMatch(ship, opponent, seed, variant, mine, theirs, challenge_starts=starts,
                            speed_start="ship" if args.profile == "fast" else "standard")


def run(args, pairs, make_pilot, observer, sources):
    """Each pair supplies both frozen policies and its own reference rule."""
    if args.output.exists() or args.seeds < 2 or len(set(args.rosters)) != len(args.rosters):
        raise ValueError("Use a fresh file, distinct rosters and at least two seeds per cell.")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    from src.training.ppo.trainer import game_fingerprint

    files = (__file__, shield_trials.__file__, *sources)
    if "rotate" in args.rosters:
        files += (challenge.__file__,)
    trial = hashlib.sha256(b"".join(Path(f).read_bytes() for f in files)).hexdigest()
    delay = {"delay0": 0, "delay10": 10}.get(args.profile, arena.DEFAULT_PERCEPTION_DELAY)
    identity = dict(game=game_fingerprint()[:12], trial=trial[:12], profile=args.profile,
                    schema=OBSERVATION_SCHEMA_VERSION, harm_version=HARM_VERSION,
                    delay=delay)
    names = {opponent for _, opponent, _ in pairs} if "user" in args.rosters else set()
    panel = []
    with TemporaryDirectory() as temp:
        directory = Path(temp)
        keys = shield_trials.freeze(directory, names)
        with ProcessPoolExecutor(args.workers, initializer=arena._worker_init,
                                 initargs=(delay, None, True)) as pool:
            for ship, opponent, variants in pairs:
                if not variants or len(set(variants)) != len(variants):
                    raise ValueError("Use distinct variants.")
                for roster in args.rosters:
                    key = keys[opponent] if roster == "user" else roster
                    jobs = [
                        (match_for(args, ship, opponent, seed, variant, mine, theirs),
                         args.seconds, roster, key, directory, make_pilot, observer)
                        for seed in range(args.first, args.first + args.seeds)
                        for mine, theirs in arena.CELLS for variant in variants
                    ]
                    groups = defaultdict(list)
                    for result, counts in pool.map(fly, jobs):
                        groups[result.variant].append((result, counts))
                    base = [r for r, _ in groups[variants[0]]]
                    for variant in variants:
                        row = panel_row(groups[variant], base)
                        panel.append(dict(ship=ship, opponent=opponent, roster=roster, seconds=args.seconds,
                                          first=args.first, seeds=args.seeds, reference=variants[0],
                                          rule=variant, **row, **identity, pilot=key.split("-")[-1][:12]))
                        print(ship, opponent, roster, variant, round(row["dealt"], 3),
                              row["survived"], row["gate"], flush=True)
    fields = list(dict.fromkeys(k for row in panel for k in row))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, restval=0, lineterminator="\n")
        writer.writeheader()
        for row in panel:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
