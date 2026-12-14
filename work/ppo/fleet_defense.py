"""Stage 15. Resume a paired deployment panel with the same command and cache."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter, perf_counter_ns

from src.Objects.Ships.catalog import SHIP_DEFINITIONS
from src.training import event_ledger as events
from src.training.baseline import arena, deployment
from src.training.baseline.controller import BaselineController
from src.training.contracts import OBSERVATION_SCHEMA_VERSION, action_for_index
from src.training.harm import HARM_VERSION
from work.ppo import challenge, defense_trials as trials, shield_trials


def pilot(ship, rule):
    if rule == "control":
        return BaselineController(ship)
    from work.ppo.coordination import Coordinated
    if rule == "joint":
        return Coordinated(ship)
    raise ValueError(rule)


class Watch(trials.Watch):
    """Measure the evaluated controller alone and the actions the hull executes."""

    def __init__(self, controller):
        super().__init__(controller)
        decide = controller.decide

        def timed(observation):
            start = perf_counter_ns()
            index = decide(observation)
            self.counts["decision_ns"] += perf_counter_ns() - start
            self.counts["decisions"] += 1
            action = action_for_index(index)
            self.moving = action.thrust or action.turn_left or action.turn_right
            return index

        self.moving = False
        controller.decide = timed

    def measure(self, ship, frame):
        c = self.counts
        if self.tracker.frames:
            choice = getattr(self.pilot, "choice", None)
            if choice:
                c["choose_" + choice] += 1
        for e in frame:
            if e.target is not ship:
                continue
            if e.event_type == events.EVENT_ACTION_USED and self.moving:
                c["moving_" + e.action] += 1
            elif e.event_type == events.EVENT_BATTERY_CHANGED:
                c["spent" if e.magnitude < 0 else "gained"] += abs(e.magnitude)
            elif e.event_type == events.EVENT_CREW_CHANGED and e.magnitude < 0:
                if e.ability_name == "DruugeA2":
                    c["furnace"] -= e.magnitude
                elif type(e.obj).__name__ != "Planet":
                    c["crew_" + (e.ability_name or type(e.obj).__name__)] -= e.magnitude
            elif e.event_type == events.EVENT_DEBUFF_APPLIED:
                c[e.metadata["debuff_type"]] += 1


def fly(job):
    start = perf_counter_ns()
    result, counts = trials.fly(job)
    counts["elapsed_ns"] = perf_counter_ns() - start
    counts["frames"] = result.frames
    counts["credible"] = result.attempts
    return result, counts


def fingerprint(joint):
    files = [__file__, trials.__file__, shield_trials.__file__, challenge.__file__]
    if joint:
        files.append(Path(__file__).with_name("coordination.py"))
    return hashlib.sha256(b"".join(Path(f).read_bytes() for f in files)).hexdigest()


def cache_key(match, identity):
    return json.dumps([identity, match.ship, match.opponent, match.variant, match.seed,
                       match.ship_condition, match.opponent_condition], sort_keys=True)


def run_jobs(db, jobs, workers, delay):
    db.execute("CREATE TABLE IF NOT EXISTS starts (key TEXT PRIMARY KEY, data TEXT)")
    missing = {}
    results = {}
    for key, job in jobs.items():
        row = db.execute("SELECT data FROM starts WHERE key=?", (key,)).fetchone()
        if row is None:
            missing[key] = job
        else:
            result, counts = json.loads(row[0])
            results[key] = deployment.DeploymentResult(**result), Counter(counts)
    print(f"{len(results)} cached, {len(missing)} to fly", flush=True)
    start = perf_counter()
    with ProcessPoolExecutor(workers, initializer=arena._worker_init,
                             initargs=(delay, None, True)) as pool:
        for i, (key, pair) in enumerate(zip(missing, pool.map(fly, missing.values())), 1):
            results[key] = pair
            result, counts = pair
            db.execute("INSERT INTO starts VALUES (?, ?)", (key, json.dumps([asdict(result), counts])))
            if i % 16 == 0 or i == len(missing):
                db.commit()
            if i % 128 == 0 or i == len(missing):
                elapsed = perf_counter() - start
                print(f"{i}/{len(missing)} in {elapsed:.1f}s, ETA {elapsed * (len(missing)/i - 1):.0f}s",
                      result.ship, result.opponent, flush=True)
    return results


def panel(args, pairs, directory, db):
    from src.training.ppo.trainer import game_fingerprint

    delay = {"delay0": 0, "delay10": 10}.get(args.profile, arena.DEFAULT_PERCEPTION_DELAY)
    game = game_fingerprint()
    names = {enemy for _, enemy in pairs} if "user" in args.rosters else set()
    keys = shield_trials.freeze(directory, names)
    variants = args.variants or ["control", "joint"]
    digests = {False: fingerprint(False)}
    if "joint" in variants or "joint" in args.rosters:
        digests[True] = fingerprint(True)
    groups = defaultdict(dict)
    jobs = {}
    for ship, enemy in pairs:
        for roster in args.rosters:
            key = keys[enemy] if roster == "user" else roster
            for variant in variants:
                identity = dict(game=game, trial=digests["joint" in (variant, roster)], roster=roster,
                                pilot=key, seconds=args.seconds, profile=args.profile, delay=delay,
                                schema=OBSERVATION_SCHEMA_VERSION, harm_version=HARM_VERSION)
                starts = []
                for seed in range(args.first, args.first + args.seeds):
                    for mine, theirs in arena.CELLS:
                        match = trials.match_for(args, ship, enemy, seed, variant, mine, theirs)
                        token = cache_key(match, identity)
                        jobs[token] = match, args.seconds, roster, key, directory, pilot, Watch
                        starts.append(token)
                groups[ship, enemy, roster][variant] = identity, starts
    results = run_jobs(db, jobs, args.workers, delay)
    for (ship, enemy, roster), rules in groups.items():
        base = [results[token][0] for token in rules[variants[0]][1]]
        for rule, (identity, starts) in rules.items():
            row = trials.panel_row([results[token] for token in starts], base)
            row["decision_us"] = row["decision_ns"] / row["decisions"] / 1000
            row["frames_per_s"] = row["frames"] * 1e9 / row["elapsed_ns"]
            yield dict(ship=ship, opponent=enemy, **identity, first=args.first, seeds=args.seeds,
                       reference=variants[0], rule=rule, **row)


def main():
    parser = trials.parser(__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--pairs", nargs="+", help="Ship/Opponent, default all ordered pairs")
    args = parser.parse_args()
    names = sorted(SHIP_DEFINITIONS)
    pairs = [(s, o) for s in names for o in names]
    if args.pairs:
        selected = {tuple(p.split("/")) for p in args.pairs}
        if not selected <= set(pairs):
            parser.error("Use exact Ship/Opponent names")
        pairs = sorted(selected)
    if (args.seeds < 2 or args.output.exists()
            or not set(args.rosters) <= {"coded", "user", "joint", "rotate"}
            or not set(args.variants or []) <= {"control", "joint"}):
        parser.error("Use a fresh output path, known rules and rosters and at least two seeds.")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    with TemporaryDirectory() as temp, sqlite3.connect(args.cache) as db:
        rows = list(panel(args, pairs, Path(temp), db))
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, restval=0, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    main()
