"""Run or resume the four-ship PPO screen with python -m work.ppo.stage6."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import src.const as const
from src.persistence import atomic_write_json, file_lock, read_json
from src.training import torch_backend
from src.training.baseline import arena, deployment
from src.training.contracts import OBSERVATION_SCHEMA_VERSION, SHIP_TYPE_CATALOG_ORDER
from src.training.harm import HARM_VERSION
from src.training.model_registry import PilotRepository
from src.training.ppo import learner, rollout, trainer
from src.training.ppo.pace import DEFAULT_PACE, PaceRule


ROOT = Path(__file__).resolve().parents[1] / "measurements" / "ppo" / "stage6"
SHIPS = ("Umgah", "Yehat", "Mycon", "ZoqFotPik")
ITERATIONS = 10
HELD_OUT = (76100, 76101, 76102, 76103)
TRIALS = {
    "control": dict(own_loss=1.0, gamma=learner.GAMMA),
    "quarter": dict(own_loss=0.25, gamma=learner.GAMMA),
    "zero": dict(own_loss=0.0, gamma=learner.GAMMA),
    "long": dict(own_loss=1.0, gamma=0.9995),
}


def log(message):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def pause_if_requested(directory):
    if (directory.parent / "PAUSE").exists():
        raise trainer.Paused()


def training_seeds(iteration):
    start = trainer.TRAINING_SEED_BASE + 10 * iteration
    return list(range(start, start + trainer.SEEDS_PER_ITERATION))


def manifest(ship):
    return dict(
        ship=ship, reference="0c9ab155", source=trainer.game_fingerprint(),
        schema=OBSERVATION_SCHEMA_VERSION, harm=HARM_VERSION, trials=TRIALS,
        opponents=list(SHIP_TYPE_CATALOG_ORDER), cells=list(deployment.CELL_ORDER),
        roster="coded", objective=trainer.CHECK_OBJECTIVE, pace=DEFAULT_PACE.to_json(),
        training_seeds=[training_seeds(i) for i in range(ITERATIONS)],
        training_delay=list(rollout.DELAY_RANGE), training_frames=arena.DEFAULT_FRAMES,
        held_out=list(HELD_OUT), evaluation_delay=rollout.EVALUATION_DELAY,
        evaluation_frames=deployment.CONFIRMATION_FRAMES,
    )


def check_run(directory, ship, *, run=None):
    identity = manifest(ship) if run is None else run
    path = directory / "run.json"
    if path.exists():
        if read_json(path) != identity:
            raise ValueError(f"Different game or experiment in {directory}. Choose a new run.")
    elif directory.exists() and any(directory.iterdir()):
        raise ValueError(f"Missing run identity in {directory}")
    else:
        atomic_write_json(path, identity)


def prepare(pool, directory, ship):
    """Use the game's four copy rounds and routine copy check in an isolated repository."""
    check_run(directory, ship)
    repo = PilotRepository(directory / "unused", directory / "copy")
    training = trainer.ShipTraining(ship, repository=repo, log=log)
    try:
        if training.stage == trainer.STAGE_COPY:
            log(f"{ship} starting a fresh copy on {training.device}")
            training.make_copy(pool)
        if training.iteration != 0 or training.stage != trainer.STAGE_PPO:
            raise ValueError(f"Expected the original copy for {ship}")
        return training.state
    finally:
        training.close()


def batches(ship, policies, pace, opponents):
    """Share flights only when the policy, cost and entire opponent draw agree."""
    groups = defaultdict(list)
    for name, policy in policies.items():
        groups[policy.matchup_key(ship), pace[name], opponents[name]].append(name)
    return list(groups.values())


def train(pool, directory, ship, initial, device, *, run=None, parent=None, opponents_for=None):
    torch = torch_backend.require_torch()
    copy = trainer.pilot_from_arrays(initial["copy"])
    run = manifest(ship) if run is None else run
    trials = run["trials"]
    pace = {name: PaceRule(**run.get("pace_overrides", {}).get(name, run["pace"])) for name in trials}
    schedule = run["training_seeds"]
    identity = dict(run=run, copy=copy.matchup_key(ship), device=device)
    path = directory / "training.pth"
    saved = parent
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError(f"Incompatible checkpoint for {ship}")
    history = list(saved["history"]) if saved else []
    if (len(history) > len(schedule)
            or [r["iteration"] for r in history] != list(range(1, len(history) + 1))
            or (parent and history[:len(parent["history"])] != parent["history"])):
        raise ValueError(f"Invalid checkpoint history for {ship}")
    models = {}
    for name in trials:
        model = learner.PPOLearner(copy, device=device)
        model.load_state_dict(saved["models"][name] if saved else initial["learner"])
        models[name] = model
    log(f"{ship} on {device}, {len(history)}/{len(schedule)} iterations complete")
    for i in range(len(history), len(schedule)):
        pause_if_requested(directory)
        matches = rollout.training_matches(ship, SHIP_TYPE_CATALOG_ORDER, schedule[i])
        seed = rollout.stable_seed("stage6", ship, schedule[i])
        record = dict(iteration=i + 1, minibatch_seed=seed, batches=[], updates={})
        policies = {name: model.pilot() for name, model in models.items()}
        opponents = {
            name: tuple(opponents_for(name, matches)) if opponents_for else (rollout.BASELINE,) * len(matches)
            for name in policies
        }
        for names in batches(ship, policies, pace, opponents):
            began = time.monotonic()
            draw = opponents[names[0]]
            # Workers cache by filename. Never reuse a path for a different policy.
            with TemporaryDirectory(dir=directory) as work:
                policy = Path(work) / "policy.npz"
                policies[names[0]].save(policy)
                jobs = [rollout.RolloutJob(m, str(policy), opponent=opp, pace=pace[names[0]],
                                           record_taken=True)
                        for m, opp in zip(matches, draw, strict=True)]
                fights = list(pool.map(rollout.rollout, jobs))
            elapsed = time.monotonic() - began
            batch = dict(trials=names, seconds=elapsed, fights=len(fights))
            if opponents_for:
                batch["opponent_keys"] = [Path(o.pilot_path).stem if o.pilot_path else "coded" for o in draw]
            record["batches"].append(batch)
            for name in names:
                began = time.monotonic()
                generator = torch.Generator(device=device).manual_seed(seed)
                stats = models[name].update(fights, i, generator=generator, **trials[name])
                record["updates"][name] = dict(
                    **asdict(stats), seconds=time.monotonic() - began,
                    learning_reward=sum(float(f.learning_rewards(trials[name]["own_loss"]).sum())
                                        for f in fights),
                )
                log(f"{ship} {name} {i+1}/{len(schedule)} samples {stats.samples}, "
                    f"policy updated {stats.policy_updated}, KL {stats.approximate_kl:.5f}")
            del fights
        history.append(record)
        # Commit all branches together so a restart cannot skip a comparison.
        trainer._write_state(path, dict(identity=identity, history=history,
                                        models={k: v.state_dict() for k, v in models.items()}))
        atomic_write_json(directory / "history.json", history)
        log(f"{ship} saved iteration {i+1} after {len(record['batches'])} flight batches")
    return {"copy": copy, **{name: model.pilot() for name, model in models.items()}}


def compare(base, trial, seeds=HELD_OUT):
    """Paired 95% intervals on a balanced panel. Subgroups are diagnostic."""
    def keys(rows):
        return [(r.opponent, r.cell, r.seed) for r in rows]

    if keys(base) != keys(trial) or len(set(keys(base))) != len(base):
        raise ValueError("Expected identical, unique starts in both panels")

    def change(pairs, value):
        return asdict(arena.paired_difference(
            [value(a) for a, _ in pairs], [value(b) for _, b in pairs]
        ))

    def early(r):
        return int(not r.survived_cap and r.dealt <= deployment.HARM_EPSILON
                   and r.active_frames <= deployment.PACE_LIMIT)

    pairs = list(zip(base, trial))
    cells = defaultdict(list)
    for a, b in pairs:
        cells[a.opponent, a.cell].append((a, b))
    expected = {(opponent, cell) for opponent in SHIP_TYPE_CATALOG_ORDER for cell in deployment.CELL_ORDER}
    if set(cells) != expected or any({a.seed for a, _ in rows} != set(seeds) for rows in cells.values()):
        raise ValueError("Incomplete held-out panel")
    return dict(
        dealt=change(pairs, lambda r: r.dealt), taken=change(pairs, lambda r: r.taken),
        early_empty_loss=change(pairs, early),
        by_opponent={
            opponent: change([(a, b) for a, b in pairs if a.opponent == opponent], lambda r: r.dealt)
            for opponent in SHIP_TYPE_CATALOG_ORDER
        },
        by_cell=[
            dict(opponent=opp, cell=cell, dealt=change(rows, lambda r: r.dealt),
                 early_empty_loss=change(rows, early))
            for (opp, cell), rows in cells.items()
        ],
    )


def evaluate(pool, directory, ship, pilots, *, run=None, comparisons_to_run=None):
    run = manifest(ship) if run is None else run
    matches = rollout.training_matches(ship, SHIP_TYPE_CATALOG_ORDER, run["held_out"])
    panels, summaries = {}, {}
    for name, pilot in {"coded": None, **pilots}.items():
        pause_if_requested(directory)
        key = pilot.matchup_key(ship) if pilot else "coded"
        path = directory / f"{name}.json"
        if path.exists():
            panel = read_json(path)
            if panel["pilot"] != key or panel["run"] != run:
                raise ValueError(f"Stale evaluation at {path}")
            rows = [rollout.Evaluation(**r) for r in panel["rows"]]
        else:
            log(f"{ship} evaluating {name} on {len(matches)} held-out starts")
            began = time.monotonic()
            weights = None
            if pilot:
                weights = directory / f"{name}.npz"
                pilot.save(weights)
            jobs = [rollout.EvaluationJob(m, str(weights) if weights else None,
                                          frame_limit=deployment.CONFIRMATION_FRAMES) for m in matches]
            rows = list(pool.map(rollout.evaluate, jobs))
            panel = dict(pilot=key, run=run, seconds=time.monotonic() - began,
                         rows=[asdict(r) for r in rows])
            atomic_write_json(path, panel)
        panels[name] = rows
        summaries[name] = dict(**trainer.summarize(rows), seconds=panel["seconds"],
                               quiet_p90=deployment.p90_gap(rows) / const.FPS,
                               over_quiet=deployment.cell_share(rows, lambda r: r.longest_gap > deployment.PACE_LIMIT))
    comparisons = {}
    if comparisons_to_run is None:
        comparisons_to_run = (("coded", pilots), ("copy", TRIALS), ("control", TRIALS))
    for control, trials in comparisons_to_run:
        for trial in trials:
            if trial == control:
                continue
            result = compare(panels[control], panels[trial], run["held_out"])
            comparisons[f"{trial}_vs_{control}"] = result
            gain = result["dealt"]
            log(f"{ship} {trial} vs {control} harm {gain['mean']:+.3f} "
                f"[{gain['low']:+.3f}, {gain['high']:+.3f}]")
    return dict(run=run, summaries=summaries, comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--ships", nargs="+", choices=SHIPS, default=SHIPS)
    parser.add_argument("--run", help="Optional new experiment name under the stage6 folder")
    args = parser.parse_args()
    if args.workers < 1 or (args.run is not None and not args.run.isalnum()):
        parser.error("Use a positive worker count and an alphanumeric run name")
    root = ROOT if args.run is None else ROOT / ("run-" + args.run)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    device = "cuda" if torch_backend.require_torch().cuda.is_available() else "cpu"
    with file_lock(root / "screen.lock", wait=0) as acquired:
        if not acquired:
            parser.error("This screen is already running")
        log(f"Stage 6 PID {os.getpid()}, {args.workers} workers, {device}, {root}")
        with trainer.open_pool(args.workers) as pool:
            for ship in args.ships:
                directory = root / ship
                pause_if_requested(directory)
                initial = prepare(pool, directory, ship)
                pilots = train(pool, directory, ship, initial, device)
                report = evaluate(pool, directory, ship, pilots)
                atomic_write_json(directory / "report.json", report)
                log(f"{ship} finished")
        log("Stage 6 screen complete")


if __name__ == "__main__":
    try:
        main()
    except trainer.Paused:
        log("Paused. Remove the PAUSE file and repeat the command to resume.")
