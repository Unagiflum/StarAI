"""Continue discounts to 30, compare quiet costs at 60, or extend selected controls to 100."""

import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import os
import time

import src.const as const
from src.persistence import atomic_copy_file, atomic_write_json, file_lock, read_json
from src.training import torch_backend
from src.training.model_registry import PilotRepository
from src.training.pilot_network import PilotWeights
from src.training.ppo import trainer
from work.ppo import challenge, stage6


TARGET = 30
BRANCHES = ("control", "long")
FIXED = (77000, 77001, 77002, 77003)
ROTATING = (77100, 77101)
ROSTERS = ("coded", "default", "user")
ROOT = stage6.ROOT / "round30"
QUIET_ROOT = stage6.ROOT / "round60"
FINAL_ROOT = stage6.ROOT / "round100"
QUIET_SHIPS = ("Umgah", "Yehat")
QUIET_BRANCHES = ("control", "reduced")
QUIET_COMPARISONS = (
    ("coded", (*QUIET_BRANCHES, "installed", "control30")),
    ("installed", QUIET_BRANCHES),
    ("control30", QUIET_BRANCHES),
    ("control", ("reduced",)),
)
HUNDRED_COMPARISONS = (
    ("coded", ("control", "control60", "installed")),
    ("installed", ("control", "control60")),
    ("control60", ("control",)),
)
COMPARISONS = (
    ("coded", (*BRANCHES, "installed")),
    ("installed", BRANCHES),
    ("control", ("long",)),
)


def frozen_rosters(root):
    """Snapshot once for all four ships, even across process restarts."""
    directory = root / "rosters"
    path = directory / "keys.json"
    if path.exists():
        keys = read_json(path)
    else:
        directory.mkdir(parents=True, exist_ok=True)
        repo = PilotRepository(const.DEFAULT_PILOTS_PATH, const.MODELS_PATH)
        keys = challenge.freeze(directory, repo, stage6.SHIPS[0], "coded", "coded", ROSTERS)
        atomic_write_json(path, keys)
    for roster in ROSTERS:
        for ship in stage6.SHIP_TYPE_CATALOG_ORDER:
            key = keys[roster][ship]
            if key == "coded":
                if roster == "user" and ship in stage6.SHIPS:
                    raise ValueError(f"Missing installed reference for {ship}")
                continue
            if PilotWeights.load(directory / (key + ".npz")).matchup_key(ship) != key:
                raise ValueError(f"Changed {roster} opponent for {ship}")
    return keys


def load_parent(source, ship, device, *, expected=None):
    """Verify the completed screen and the actual weights that flew its checks."""
    path = source / "training.pth"
    saved = torch_backend.require_torch().load(path, map_location="cpu", weights_only=True)
    copy = PilotWeights.load(stage6.ROOT / ship / "copy.npz")
    run = stage6.manifest(ship) if expected is None else expected
    iterations = len(run["training_seeds"])
    identity = dict(run=run, copy=copy.matchup_key(ship), device=device)
    if (saved["identity"] != identity or read_json(source / "run.json") != identity["run"]
            or saved["history"] != read_json(source / "history.json")
            or [r["iteration"] for r in saved["history"]] != list(range(1, iterations + 1))):
        raise ValueError(f"Expected a matching, completed iteration {iterations} checkpoint for {ship}")
    model = stage6.learner.PPOLearner(copy, device="cpu")
    old = {}
    for name in (BRANCHES if expected is None else run["trials"]):
        state = saved["models"][name]
        model.load_state_dict(state)
        pilot = model.pilot()
        panel = read_json(source / (name + ".json"))
        if (panel["run"] != identity["run"] or panel["pilot"] != pilot.matchup_key(ship)
                or not state["policy_optimizer"]["state"] or not state["critic_optimizer"]["state"]
                or PilotWeights.from_network(model.teacher).matchup_key(ship) != identity["copy"]):
            raise ValueError(f"Unverified iteration {iterations} {name} for {ship}")
        old[f"{name}{iterations}"] = pilot
    return saved, copy, old


def continuation(ship, source, rosters):
    run = stage6.manifest(ship)
    run.update(
        parent_sha256=hashlib.sha256((source / "training.pth").read_bytes()).hexdigest(),
        trials={name: stage6.TRIALS[name] for name in BRANCHES},
        training_seeds=[stage6.training_seeds(i) for i in range(TARGET)],
        held_out=list(FIXED), rotating=list(ROTATING), rosters=rosters,
        profiles={name: [asdict(a), asdict(b), da, db]
                  for name, (a, b, da, db) in challenge.PROFILES.items()},
    )
    return run


def quiet_trial(ship, source, rosters):
    run = continuation(ship, source, rosters)
    run.update(
        trials={name: stage6.TRIALS["control"] for name in QUIET_BRANCHES},
        training_seeds=[stage6.training_seeds(i) for i in range(60)],
        held_out=list(range(78000, 78004)), rotating=[78100, 78101],
        pace_overrides={"reduced": dict(run["pace"], cost_per_10_seconds=0.05)},
    )
    return run


def hundred_trial(ship, source, rosters):
    run = continuation(ship, source, rosters)
    run.update(
        trials={"control": stage6.TRIALS["control"]},
        training_seeds=[stage6.training_seeds(i) for i in range(100)],
        held_out=list(range(79000, 79004)), rotating=[79100, 79101],
    )
    return run


def fork_control(saved):
    """Adam can retain CPU tensor references, particularly its step counters."""
    state = saved["models"]["control"]
    return dict(saved, models={"control": state, "reduced": deepcopy(state)})


def copy_rosters(root):
    """Use the original frozen opponents, regardless of subsequent installations."""
    source = ROOT / "rosters"
    target = root / "rosters"
    keys = read_json(source / "keys.json")
    if not (target / "keys.json").exists():
        for key in {k for roster in keys.values() for k in roster.values()} - {"coded"}:
            atomic_copy_file(source / (key + ".npz"), target / (key + ".npz"))
        atomic_write_json(target / "keys.json", keys)
    if frozen_rosters(root) != keys:
        raise ValueError("The continuation must use the original frozen rosters")
    return keys


def fly_start(job):
    match, directory, candidates, roster = job
    return {name: challenge.fly(match, directory, key, roster) for name, key in candidates.items()}


def rotating_panel(pool, directory, ship, pilots, run, comparisons_to_run=COMPARISONS):
    """One flight per pilot and start. Group repeated geometries as in the challenge."""
    snapshot = directory.parent / "rosters"
    candidates = {"coded": "coded"}
    names = dict.fromkeys(name for _, trials in comparisons_to_run for name in trials)
    for name in names:
        key = pilots[name].matchup_key(ship)
        candidates[name] = key
        pilots[name].save(snapshot / (key + ".npz"))
    path = directory / "rotation.json"
    if path.exists():
        saved = read_json(path)
        if saved["run"] != run or saved["candidates"] != candidates:
            raise ValueError(f"Incompatible rotation report for {ship}")
        return saved
    starts = [(roster, profile, challenge.challenge_match(ship, opponent, seed, profile))
              for opponent in stage6.SHIP_TYPE_CATALOG_ORDER for seed in run["rotating"]
              for profile in challenge.PROFILES for roster in ROSTERS]
    jobs = [(match, snapshot, candidates, run["rosters"][roster]) for roster, _, match in starts]
    stage6.log(f"{ship} flying {len(candidates)} pilots on {len(starts)} rotating starts each")
    began = time.monotonic()
    flights = list(pool.map(fly_start, jobs))
    comparisons = {}
    for base, trials in comparisons_to_run:
        for trial in trials:
            pairs = [challenge.Pair(roster, profile, row[base], row[trial])
                     for (roster, profile, _), row in zip(starts, flights, strict=True)]
            result = challenge.report(pairs)
            comparisons[f"{trial}_vs_{base}"] = result
            gain = result["overall"]["paired_output"]
            stage6.log(f"{ship} rotating {trial} vs {base} harm {gain['mean']:+.3f} "
                       f"[{gain['low']:+.3f}, {gain['high']:+.3f}]")
    report = dict(run=run, candidates=candidates, comparisons=comparisons,
                  starts=len(starts), seconds=time.monotonic() - began)
    atomic_write_json(path, report)
    return report


def run_ship(pool, ship, device, rosters, *, target=30):
    directory = {30: ROOT, 60: QUIET_ROOT, 100: FINAL_ROOT}[target] / ship
    stage6.pause_if_requested(directory)
    if target == 100:
        expected = quiet_trial(ship, ROOT / ship, rosters)
        saved, copy, original = load_parent(QUIET_ROOT / ship, ship, device, expected=expected)
        old = {"control60": original["control60"]}
        run = hundred_trial(ship, QUIET_ROOT / ship, rosters)
        fixed_pairs = rotating_pairs = HUNDRED_COMPARISONS
    elif target == 60:
        expected = continuation(ship, stage6.ROOT / ship, rosters)
        saved, copy, original = load_parent(ROOT / ship, ship, device, expected=expected)
        saved = fork_control(saved)
        old = {"control30": original["control30"]}
        run = quiet_trial(ship, ROOT / ship, rosters)
        fixed_pairs = rotating_pairs = QUIET_COMPARISONS
    else:
        saved, copy, old = load_parent(stage6.ROOT / ship, ship, device)
        run = continuation(ship, stage6.ROOT / ship, rosters)
        rotating_pairs = COMPARISONS
        fixed_pairs = (*COMPARISONS, *((name + "10", (name,)) for name in BRANCHES))
    stage6.check_run(directory, ship, run=run)
    pilots = stage6.train(pool, directory, ship, {"copy": trainer.pilot_arrays(copy)}, device,
                          run=run, parent=saved)
    pilots.pop("copy")
    pilots.update(old)
    pilots["installed"] = PilotWeights.load(directory.parent / "rosters" / (rosters["user"][ship] + ".npz"))
    fixed = stage6.evaluate(pool, directory, ship, pilots, run=run, comparisons_to_run=fixed_pairs)
    atomic_write_json(directory / "report.json", fixed)
    stage6.pause_if_requested(directory)
    rotating_panel(pool, directory, ship, pilots, run, rotating_pairs)
    stage6.log(f"{ship} finished both panels")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=18)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--quiet", action="store_true", help="Continue selected controls from 30 to 60")
    options.add_argument("--hundred", nargs="+", choices=QUIET_SHIPS,
                         help="Continue the named standard controls from 60 to 100")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive worker count")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    device = "cuda" if torch_backend.require_torch().cuda.is_available() else "cpu"
    if args.hundred:
        target, root, ships = 100, FINAL_ROOT, args.hundred
    elif args.quiet:
        target, root, ships = 60, QUIET_ROOT, QUIET_SHIPS
    else:
        target, root, ships = 30, ROOT, stage6.SHIPS
    with file_lock(root / "screen.lock", wait=0) as acquired:
        if not acquired:
            parser.error("The continuation is already running")
        stage6.log(f"Stage 6 continuation PID {os.getpid()}, {args.workers} workers, {device}, {root}")
        rosters = frozen_rosters(ROOT) if target == 30 else copy_rosters(root)
        with trainer.open_pool(args.workers) as pool:
            for ship in ships:
                run_ship(pool, ship, device, rosters, target=target)
        stage6.log(f"Finished {len(ships)} ship(s) at iteration {target}")


if __name__ == "__main__":
    try:
        main()
    except trainer.Paused:
        stage6.log("Paused. Remove the PAUSE file and repeat the command to resume.")
