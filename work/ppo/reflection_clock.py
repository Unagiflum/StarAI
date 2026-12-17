"""Time 40 ordinary and symmetry-enforced PPO iterations on Yehat (D21)."""

import argparse
from pathlib import Path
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


def train(pool, directory, copy, device):
    """Time one arm at a time. Export the new policy before stopping its clock."""
    models = {arm: screen.make_learner(copy, SHIP, device, arm) for arm in screen.ARMS}
    elapsed = dict.fromkeys(screen.ARMS, 0.)
    history = []
    for arm in screen.ARMS:
        copy.save(path(directory, arm, 0))
    for i in range(STEPS):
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
            log(f"{SHIP} {arm} {i+1}/{STEPS}: {seconds:.2f}s, cumulative {elapsed[arm]:.2f}s")
    for arm, model in models.items():
        trainer._write_state(directory / f"{arm}_learner.pt",
                             dict(arm=arm, step=STEPS, model=model.state_dict()))


def evaluate(pool, directory, sample):
    """Check each distinct policy. During critic warmup the initial score still applies."""
    keys = {arm: {} for arm in screen.ARMS}
    for step in range(STEPS + 1):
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
    args = parser.parse_args()
    device, runtime = learner.configure_training()
    with trainer.open_pool(args.workers) as pool:
        game = trainer.game_fingerprint()
        directory = args.directory or trials.ROOT / "clock" / game[:16] / SHIP
        copy = screen.starting_copy(pool, SHIP, device, runtime)
        settings = dict(ship=SHIP, game=game, runtime=runtime, workers=pool.workers, steps=STEPS,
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
            train(pool, directory, copy, device)
        evaluate(pool, directory, sample)


if __name__ == "__main__":
    main()
