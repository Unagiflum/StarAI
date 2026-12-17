"""Time ordinary and symmetry-enforced PPO iterations on Yehat (D21)."""

import argparse
from pathlib import Path
import shutil
import time

from src.persistence import atomic_write_json, read_json
from src.training.baseline import arena
from src.training.pilot_network import PilotWeights
from src.training.ppo import learner, trainer
from work.ppo import enforced_reflection as screen
from work.ppo import reflection_trials as trials
from work.ppo.stage6 import log


SHIP = "Yehat"
STEPS = 40
SEEDS = (78913, 78914)


def path(directory, arm, step):
    return directory / f"{arm}_{step}_raw.npz"


def restore(source, directory, models):
    """Continue both clocks and learner states, leaving the original run intact."""
    previous = read_json(source / "settings.json")
    target = read_json(directory / "settings.json")
    step = previous["steps"]
    if not 0 < step < target["steps"] or previous != dict(target, steps=step):
        raise ValueError("Expected a shorter run with identical settings")
    history = read_json(source / "updates.json")
    elapsed = {}
    for arm, model in models.items():
        rows = [r for r in history if r["arm"] == arm]
        if [r["step"] for r in rows] != list(range(1, step + 1)):
            raise ValueError(f"Incomplete {arm} history")
        state = model.torch.load(source / f"{arm}_learner.pt", map_location="cpu", weights_only=True)
        if (state["arm"], state["step"], state["model"]["seed"]) != (arm, step, model.seed):
            raise ValueError(f"Wrong {arm} checkpoint")
        model.load_state_dict(state["model"])
        key = model.pilot().matchup_key(SHIP)
        if (key != rows[-1]["raw_key"] or key != PilotWeights.load(path(source, arm, step)).matchup_key(SHIP)
                or PilotWeights.from_network(model.teacher).matchup_key(SHIP) != previous["copy"]):
            raise ValueError(f"Mismatched {arm} policy or teacher")
        elapsed[arm] = rows[-1]["elapsed"]
    for arm in models:
        for i in range(step + 1):
            shutil.copyfile(path(source, arm, i), path(directory, arm, i))
            panel = source / f"{arm}_{i}.json"
            if panel.exists():
                shutil.copyfile(panel, directory / panel.name)
    log(f"Restored iteration {step} with clocks {elapsed}")
    return step, history, elapsed


def train(pool, directory, copy, device, steps=STEPS, resume_from=None):
    """Time one arm at a time. Export the new policy before stopping its clock."""
    models = {arm: screen.make_learner(copy, SHIP, device, arm) for arm in screen.ARMS}
    if resume_from is None:
        first, history, elapsed = 0, [], dict.fromkeys(screen.ARMS, 0.)
        for arm in screen.ARMS:
            copy.save(path(directory, arm, 0))
    else:
        first, history, elapsed = restore(resume_from, directory, models)
    for i in range(first, steps):
        roster = trials.draw(SHIP, i)
        for arm in (screen.ARMS if i % 2 == 0 else screen.ARMS[::-1]):
            start = time.monotonic()
            row = screen.update(pool, models[arm], arm, i, path(directory, arm, i), roster)
            policy = models[arm].pilot()
            policy.save(path(directory, arm, i+1))
            seconds = time.monotonic() - start
            elapsed[arm] += seconds
            history.append(dict(**row, wall=seconds, elapsed=elapsed[arm], raw_key=policy.matchup_key(SHIP)))
            atomic_write_json(directory / "updates.json", history)
            log(f"{SHIP} {arm} {i+1}/{steps}: {seconds:.2f}s, cumulative {elapsed[arm]:.2f}s")
    for arm, model in models.items():
        trainer._write_state(directory / f"{arm}_learner.pt",
                             dict(arm=arm, step=steps, model=model.state_dict()))


def evaluate(pool, directory, sample, steps=STEPS):
    """Check each distinct policy. During critic warmup the initial score still applies."""
    keys = {arm: {} for arm in screen.ARMS}
    for step in range(steps + 1):
        for arm in (screen.ARMS if step % 2 == 0 else screen.ARMS[::-1]):
            weights = path(directory, arm, step)
            pilot = PilotWeights.load(weights)
            key = pilot.matchup_key(SHIP)
            if key in keys[arm]:
                continue
            keys[arm][key] = step
            record = directory / f"{arm}_{step}.json"
            if record.exists():
                if read_json(record)["raw_key"] != key:
                    raise ValueError(f"Policy mismatch in {record}")
                continue
            screen.check(pool, directory, SHIP, arm, step, weights,
                         screen.flying_policy(pilot, arm), sample, seeds=SEEDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=22)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--steps", type=int, default=STEPS, help="Total completed iterations per arm")
    parser.add_argument("--resume-from", type=Path, help="Completed shorter run to extend")
    args = parser.parse_args()
    device, runtime = learner.configure_training()
    with trainer.open_pool(args.workers) as pool:
        game = trainer.game_fingerprint()
        name = SHIP if args.steps == STEPS else f"{SHIP}_{args.steps}"
        directory = args.directory or trials.ROOT / "clock" / game[:16] / name
        copy = (PilotWeights.load(path(args.resume_from, "control", 0)) if args.resume_from
                else screen.starting_copy(pool, SHIP, device, runtime))
        settings = dict(ship=SHIP, game=game, runtime=runtime, workers=pool.workers, steps=args.steps,
                        frames=trials.FRAMES, check_frames=arena.DEFAULT_FRAMES,
                        evaluation=list(SEEDS), probe=screen.PROBE_SEED, copy=copy.matchup_key(SHIP))
        log(f"Clock comparison in {directory}, {settings}")
        manifest = directory / "settings.json"
        if manifest.exists() and read_json(manifest) != settings:
            raise ValueError(f"Different run settings in {directory}")
        atomic_write_json(manifest, settings)
        # Bring up the fight workers before starting either clock.
        sample = trials.stack(pool.map(trials.probe, trials.matches(SHIP, screen.PROBE_SEED)))
        if not all((directory / f"{a}_learner.pt").exists() for a in screen.ARMS):
            train(pool, directory, copy, device, args.steps, args.resume_from)
        evaluate(pool, directory, sample, args.steps)


if __name__ == "__main__":
    main()
