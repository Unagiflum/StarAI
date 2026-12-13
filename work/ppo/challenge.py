"""Paired, read-only pilot challenges. Run python -m work.ppo.challenge --help."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import random
from statistics import fmean
from tempfile import TemporaryDirectory
import time

import src.const as const
from src.training.baseline import arena, deployment
from src.training.baseline.controller import BaselineController
from src.training.contracts import OBSERVATION_SCHEMA_VERSION, SHIP_TYPE_CATALOG_ORDER as SHIPS
from src.training.harm import HARM_VERSION
from src.training.model_registry import PilotRepository
from src.training.ppo import rollout


Start = arena.ChallengeStart
PROFILES = {
    "partial": (Start(.65, .5), Start(.65, .5), 5, 5),
    "impaired": (Start(.5, .25, 2), Start(.8, .75), const.PERCEPTION_DELAY_MAX_FRAMES, 0),
    "advantage": (Start(.8, .75), Start(.5, .25, 2), 0, const.PERCEPTION_DELAY_MAX_FRAMES),
}
FRAMES = 100 * const.FPS


def challenge_match(ship, opponent, seed, profile, *, speed_start="standard"):
    """Use a separate stream for the roster so it cannot change opening geometry."""
    mine, theirs, delay, other_delay = PROFILES[profile]
    successors = [name for name in SHIPS if name != opponent]
    random.Random(f"challenge|{ship}|{opponent}|{seed}").shuffle(successors)
    return arena.ArenaMatch(
        ship, opponent, seed, ship_perception_delay=delay, opponent_perception_delay=other_delay,
        challenge_starts=(mine, theirs), opponent_successors=tuple(successors),
        speed_start=speed_start,
    )


def freeze(directory, repository, ship, control, candidate, rosters):
    """Resolve each pilot once in the parent. Only numpy files go to workers."""
    from src.training.ppo.trainer import flyable_pilot

    keys = {}
    for source in dict.fromkeys((control, candidate, *rosters)):
        keys[source] = {}
        for name in SHIPS if source in rosters else (ship,):
            key = "coded"
            if source != "coded":
                stored = repository.pilot(name, source)
                if stored.exists:
                    pilot = flyable_pilot(stored)
                    key = pilot.matchup_key(name)
                    pilot.save(directory / (key + ".npz"))
                elif name == ship and source in (control, candidate):
                    raise ValueError(f"No {source} pilot for {ship}")
            keys[source][name] = key
    return keys


@dataclass(frozen=True)
class Flight:
    result: deployment.DeploymentResult
    opponents: tuple[str, ...]


@dataclass(frozen=True)
class Pair:
    roster: str
    profile: str
    control: Flight
    candidate: Flight


def fly(match, directory, own, roster):
    """Give the controller only its own hull and current observation."""
    flown = []

    def controller(name, key):
        if key == "coded":
            return BaselineController(name)
        weights = rollout.load_pilot(str(directory / (key + ".npz")))
        return rollout.PilotController(weights, seed=rollout.battle_key(match), greedy=True)

    def opponent(name):
        flown.append(name)
        return controller(name, roster[name])

    result = deployment.measure(
        match, full=False, frames=FRAMES, controllers={1: controller(match.ship, own)},
        opponent_factory=opponent,
    )
    return Flight(result, tuple(flown))


def compare(job):
    match, directory, control, candidate, roster, profile, opponents = job
    if match.speed_start != "standard":
        # Eligibility can depend on placement (a stationary Vux ambush).
        # Keep such starts out of both pilots' high-speed statistics.
        simulation, _ = arena.new_arena_battle(match)
        if simulation.high_speed_player is None:
            return None
    return Pair(
        roster, profile,
        fly(match, directory, control, opponents),
        fly(match, directory, candidate, opponents),
    )


def stats(pairs):
    # A given seed and opening opponent share geometry across profiles and
    # rosters. Average those repeats before estimating paired uncertainty.
    groups = defaultdict(list)
    for p in pairs:
        b, c = p.control.result, p.candidate.result
        groups[b.opponent, b.seed].append((b.deployment_harm, c.deployment_harm))
    means = [tuple(map(fmean, zip(*group))) for group in groups.values()]
    gain = asdict(arena.paired_difference(*zip(*means)))
    if len(means) < 2:
        gain.update(low=None, high=None)

    def metrics(flights):
        summary = asdict(deployment.summarise([f.result for f in flights]))
        # SS is a placeholder for these custom starts. Respawn scores are
        # undefined on deployments stopped at a permanent loss.
        for field in ("legacy_harm", "cell_harm", "cell_pressure", "cell_seconds"):
            del summary[field]
        summary["met_successor"] = fmean(len(f.opponents) > 1 for f in flights)
        return summary

    return {
        "paired_output": gain,
        "control": metrics([p.control for p in pairs]),
        "candidate": metrics([p.candidate for p in pairs]),
    }


def report(pairs):
    def grouped(label):
        groups = defaultdict(list)
        for pair in pairs:
            groups[label(pair)].append(pair)
        return {key: stats(group) for key, group in groups.items()}

    def row(flight):
        r = flight.result
        return dict(
            opponents=flight.opponents, dealt=r.deployment_harm, taken=r.harm_taken,
            kills=r.deployment_kills, survived=r.survived_cap, frames=r.frames,
            active=r.active_frames, pressure=r.pressure_frames,
            quiet_gap=r.longest_gap, progress_gap=r.longest_without_progress,
        )

    return {
        "overall": stats(pairs),
        "by_roster": grouped(lambda p: p.roster),
        "by_profile": grouped(lambda p: p.profile),
        "by_opponent": grouped(lambda p: p.control.result.opponent),
        "starts": [
            dict(roster=p.roster, profile=p.profile, seed=p.control.result.seed,
                 control=row(p.control), candidate=row(p.candidate)) for p in pairs
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ship", choices=SHIPS)
    sources = ("coded", "default", "user")
    parser.add_argument("--candidate", choices=sources, default="user")
    parser.add_argument("--control", choices=sources, default="coded")
    parser.add_argument("--rosters", nargs="+", choices=sources, default=sources)
    parser.add_argument("--default-dir", type=Path, default=const.DEFAULT_PILOTS_PATH,
                        help="Archived pilot directory for the default roster")
    parser.add_argument("--user-dir", type=Path, default=const.MODELS_PATH,
                        help="Updated pilot directory for the user roster")
    parser.add_argument("--seeds", type=int, nargs="+", default=[50100, 50101])
    parser.add_argument("--high-speed", choices=("ship", "opponent"), default="standard",
                        help="Force this side to start fast and omit ineligible openings.")
    parser.add_argument("--workers", type=int, default=arena.DEFAULT_WORKERS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file.")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.rosters)) != len(args.rosters):
        parser.error("Use distinct seeds and rosters.")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    repository = PilotRepository(args.default_dir, args.user_dir)
    started = time.monotonic()
    with TemporaryDirectory() as directory:
        root = Path(directory)
        keys = freeze(root, repository, args.ship, args.control, args.candidate, args.rosters)
        jobs = [
            (challenge_match(args.ship, opponent, seed, profile, speed_start=args.high_speed), root,
             keys[args.control][args.ship], keys[args.candidate][args.ship],
             roster, profile, keys[roster])
            for opponent in SHIPS for seed in args.seeds
            for profile in PROFILES for roster in args.rosters
        ]
        with ProcessPoolExecutor(
            args.workers, initializer=arena._worker_init, initargs=(arena.DEFAULT_PERCEPTION_DELAY, None, True)
        ) as pool:
            pairs = [pair for pair in pool.map(compare, jobs) if pair is not None]
    if not pairs:
        parser.error("No eligible openings for this high-speed challenge.")
    data = report(pairs)
    data.update(
        ship=args.ship, control=args.control, candidate=args.candidate, pilots=keys,
        speed_start=args.high_speed, skipped_pairs=len(jobs) - len(pairs),
        profiles={key: [asdict(a), asdict(b), da, db] for key, (a, b, da, db) in PROFILES.items()},
        harm_version=HARM_VERSION, observation_schema=OBSERVATION_SCHEMA_VERSION,
        workers=args.workers, elapsed_seconds=time.monotonic() - started,
    )
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(data, file, allow_nan=False, indent=2)
        file.write("\n")
    print(json.dumps(data["overall"], indent=2))


if __name__ == "__main__":
    main()
