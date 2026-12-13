"""Queue paired coded and mixed PPO runs, then check transfer to held-out pilots."""

import argparse
from collections import defaultdict
from dataclasses import asdict
from functools import partial
import hashlib
import os
import random

import src.const as const
from src.persistence import atomic_write_json, file_lock, read_json
from src.training import torch_backend
from src.training.pilot_network import PilotWeights
from src.training.ppo import league, rollout, trainer
from work.ppo import challenge, stage6, stage6_continue as continuation


ROOT = stage6.ROOT / "transfer"
SHIPS = ("Umgah", "Yehat")
QUEUE = [(ship, target) for target in (60, 100) for ship in SHIPS]
BRANCHES = ("control", "mixed")
COMPARISONS = (
    ("coded", (*BRANCHES, "installed")),
    ("installed", BRANCHES),
    ("control", ("mixed",)),
)


def freeze_pool(root, rosters):
    """Keep three distinct main snapshots per ship, excluding every evaluation key."""
    directory = root / "pool"
    path = directory / "keys.json"
    excluded = {key for roster in rosters.values() for key in roster.values()}
    if "coded" in rosters["user"].values():
        raise ValueError("The held-out User roster needs a learned pilot for every ship")
    if path.exists():
        keys = read_json(path)
    else:
        directory.mkdir(parents=True, exist_ok=True)
        pool = league.OpponentPool.beside(const.MODELS_PATH)
        keys = {}
        for ship in stage6.SHIP_TYPE_CATALOG_ORDER:
            keys[ship] = []
            for entry in reversed(pool.entries(ship)):
                if entry.kind != league.MAIN:
                    continue
                pilot = PilotWeights.load(entry.path(pool))
                key = pilot.matchup_key(ship)
                if key in excluded or key in keys[ship]:
                    continue
                pilot.save(directory / (key + ".npz"))
                keys[ship].append(key)
                if len(keys[ship]) == 3:
                    break
    for ship in stage6.SHIP_TYPE_CATALOG_ORDER:
        chosen = keys[ship]
        if len(chosen) != 3 or len(set(chosen)) != 3 or excluded.intersection(chosen):
            raise ValueError(f"Need three distinct training pilots outside the evaluation rosters for {ship}")
        for key in chosen:
            if PilotWeights.load(directory / (key + ".npz")).matchup_key(ship) != key:
                raise ValueError(f"Changed training pilot for {ship}")
    if not path.exists():
        atomic_write_json(path, keys)
    return keys


def opponents_for(name, matches, *, keys, directory):
    """For each opponent, pick two of four cells per seed and fly each snapshot twice."""
    draw = [rollout.BASELINE] * len(matches)
    if name == "control":
        return draw
    if name != "mixed":
        raise ValueError(name)
    starts = defaultdict(lambda: defaultdict(list))
    for i, match in enumerate(matches):
        starts[match.opponent][match.seed].append(i)
    for ship, seeds in starts.items():
        rng = random.Random(rollout.stable_seed("transfer", matches[0].ship, ship, sorted(seeds)))
        chosen = [i for cells in seeds.values() for i in rng.sample(cells, 2)]
        rng.shuffle(chosen)
        for i, key in zip(chosen, keys[ship] * 2, strict=True):
            draw[i] = rollout.Opponent(str(directory / (key + ".npz")), greedy=False)
    return draw


def directory_for(ship, target):
    return ROOT / f"{ship}-{target}"


def copy_path(ship):
    return stage6.ROOT / ship / "copy" / f"{ship}-01.ppo.pth"


def initial_state(ship):
    """Use the untrained post-copy learner, including the original critic."""
    source = stage6.ROOT / ship
    if read_json(source / "run.json") != stage6.manifest(ship):
        raise ValueError(f"The source game or copy experiment changed for {ship}")
    state = trainer._read_state(copy_path(ship))
    copy = PilotWeights.load(source / "copy.npz")
    if (state["ship"] != ship or state["iteration"] != 0 or state["stage"] != trainer.STAGE_PPO
            or trainer.pilot_from_arrays(state["copy"]).matchup_key(ship) != copy.matchup_key(ship)
            or any(state["learner"][opt]["state"] for opt in ("policy_optimizer", "critic_optimizer"))):
        raise ValueError(f"Expected an iteration-zero copy for {ship}")
    return state


def manifest(ship, target, rosters, keys):
    parent = copy_path(ship) if target == 60 else directory_for(ship, 60) / "training.pth"
    panel = {60: 81000, 100: 82000}[target]
    run = stage6.manifest(ship)
    run.update(
        reference="274fbe4b", parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
        trials={name: stage6.TRIALS["control"] for name in BRANCHES},
        roster={"control": "coded", "mixed": "two of four cells per seed, each snapshot twice"},
        training_pool=keys, training_seeds=[list(range(base, base + 3))
                                           for base in range(320000, 320000 + 10 * target, 10)],
        held_out=list(range(panel, panel + 4)), rotating=[panel + 100, panel + 101],
        rosters=rosters, primary_roster="user",
        profiles={name: [asdict(a), asdict(b), da, db]
                  for name, (a, b, da, db) in challenge.PROFILES.items()},
    )
    return run


def run_ship(pool, ship, target, device, rosters, keys):
    directory = directory_for(ship, target)
    stage6.pause_if_requested(directory)
    initial = initial_state(ship)
    parent, previous = None, {}
    comparisons = COMPARISONS
    if target == 100:
        parent, _, previous = continuation.load_parent(
            directory_for(ship, 60), ship, device, expected=manifest(ship, 60, rosters, keys)
        )
        comparisons += (("coded", tuple(previous)),)
        comparisons += tuple((name + "60", (name,)) for name in BRANCHES)
    run = manifest(ship, target, rosters, keys)
    stage6.check_run(directory, ship, run=run)
    pilots = stage6.train(
        pool, directory, ship, initial, device, run=run, parent=parent,
        opponents_for=partial(opponents_for, keys=keys, directory=ROOT / "pool"),
    )
    pilots.pop("copy")
    pilots.update(previous)
    pilots["installed"] = PilotWeights.load(ROOT / "rosters" / (rosters["user"][ship] + ".npz"))
    fixed = stage6.evaluate(pool, directory, ship, pilots, run=run, comparisons_to_run=comparisons)
    atomic_write_json(directory / "report.json", fixed)
    stage6.pause_if_requested(directory)
    rotation = continuation.rotating_panel(pool, directory, ship, pilots, run, comparisons)
    gains = rotation["comparisons"]["mixed_vs_control"]
    primary = gains["by_roster"][run["primary_roster"]]["paired_output"]
    stage6.log(f"{ship} at {target}, mixed vs control on unseen User pilots "
               f"{primary['mean']:+.3f} [{primary['low']:+.3f}, {primary['high']:+.3f}]")
    return dict(user=primary, rotating=gains["overall"]["paired_output"],
                fixed=fixed["comparisons"]["mixed_vs_control"]["dealt"])


def run_queue(pool, device, rosters, keys):
    """Recheck saved identities and reuse completed work when resuming."""
    jobs = [dict(ship=ship, target=target, status="queued") for ship, target in QUEUE]
    path = ROOT / "queue.json"
    for job in jobs:
        job["status"] = "running"
        atomic_write_json(path, jobs)
        try:
            job["mixed_vs_control"] = run_ship(pool, job["ship"], job["target"], device, rosters, keys)
        except trainer.Paused:
            job["status"] = "paused"
            raise
        except Exception:
            job["status"] = "failed"
            raise
        else:
            job["status"] = "complete"
        finally:
            atomic_write_json(path, jobs)
    stage6.log("Transfer queue complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=18)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive worker count")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    with file_lock(ROOT / "screen.lock", wait=0) as acquired:
        if not acquired:
            parser.error("The transfer queue is already running")
        device = "cuda" if torch_backend.require_torch().cuda.is_available() else "cpu"
        stage6.log(f"Transfer queue PID {os.getpid()}, {args.workers} workers, {device}, {ROOT}")
        rosters = continuation.copy_rosters(ROOT)
        keys = freeze_pool(ROOT, rosters)
        with trainer.open_pool(args.workers) as pool:
            run_queue(pool, device, rosters, keys)


if __name__ == "__main__":
    try:
        main()
    except trainer.Paused:
        stage6.log("Paused. Remove the PAUSE file and repeat the command to resume.")
