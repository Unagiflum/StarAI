"""Paired four-hull screen for copy augmentation and PPO symmetry (D21)."""

import argparse
from dataclasses import asdict
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import time

import numpy as np

from src import const
from src.persistence import atomic_write_json, read_json
from src.training.baseline import arena, deployment
from src.training.contracts import ACTION_INDEX_TABLE, SHIP_TYPE_CATALOG_ORDER
from src.training.ppo import learner, league, reflection, rollout, trainer
from work.ppo.reflection_benchmark import ROOT, SEEDS, SHIPS, panel
from work.ppo.stage6 import compare, log


ITERATIONS = 6
FRAMES = 20 * const.FPS
COPY_SEEDS = (0, 10)
PENALTY = 0.05
TURNS = np.array([int(a.turn_right) - int(a.turn_left) for a in ACTION_INDEX_TABLE])


def probe(match):
    """Sample unseen coded decisions, including held controls, in every starting cell."""
    recorder = rollout.CopyRecorder(match.ship, None, 0, match.seed)
    arena.run_match(rollout.with_evaluation_delays(match), frames=FRAMES, controllers={1: recorder},
                    on_step=deployment.PressureWatch(1).on_step)
    return np.array(recorder.observations[::4]), np.array(recorder.labels[::4])


def diagnostics(pilot, sample):
    observations, labels = sample
    reflected = observations[:, reflection.COLUMNS] * reflection.SIGNS
    a = pilot.logits(observations).argmax(1)
    b = pilot.logits(reflected).argmax(1)
    return dict(rows=len(a), agreement=float((a == labels).mean()),
                disagreement=float((a != reflection.ACTIONS[b]).mean()),
                steering=float((TURNS[a] != -TURNS[b]).mean()),
                bias=float((TURNS[a] + TURNS[b]).mean() / 2))


def matches(ship, seed):
    return rollout.training_matches(ship, SHIP_TYPE_CATALOG_ORDER, [seed])


def stack(parts):
    return tuple(np.concatenate(values) for values in zip(*parts, strict=True))


def copy_pair(pool, ship, device, directory):
    start = time.monotonic()
    common = stack(pool.map(rollout.copy_rollout, [rollout.CopyJob(m) for m in matches(ship, COPY_SEEDS[0])]))
    common_time = time.monotonic() - start
    copies = {}
    for name, mirror in (("control", False), ("mirror", True)):
        data = common
        times = dict(fly=common_time, fit=0.)
        for i, seed in enumerate(COPY_SEEDS):
            if i:
                start = time.monotonic()
                jobs = [rollout.CopyJob(m, str(path), trainer.COPY_STUDENT_SHARE) for m in matches(ship, seed)]
                data = stack((data, stack(pool.map(rollout.copy_rollout, jobs))))
                times["fly"] += time.monotonic() - start
            start = time.monotonic()
            pilot, loss = learner.fit_copy(*data, device=device, mirror=mirror,
                seed=learner.stream_seed("copy", ship, trainer.TRAINING_SEED_BASE, i))
            times["fit"] += time.monotonic() - start
            path = directory / f"{name}_round{i}.npz"
            pilot.save(path)
            log(f"{ship} {name} round {i+1}: {len(data[1])} rows, loss {loss:.4f}, {times}")
        copies[name] = pilot
        atomic_write_json(directory / f"{name}_times.json", times)
    return copies


def draw(ship, i):
    base = trainer.TRAINING_SEED_BASE
    seed = trainer.iteration_seeds(base, i, trainer.ROLE_MAIN)[0]
    games = matches(ship, seed)
    rng = random.Random(rollout.stable_seed("opponents", ship, trainer.ROLE_MAIN, base, i))
    opponents = league.choose_opponents(games, None, {}, rng)
    return [(m, o) for m, (o, _) in zip(games, opponents, strict=True)]


def train(pool, ship, device, directory, copies):
    seed = learner.stream_seed(trainer.ROLE_MAIN, ship, trainer.TRAINING_SEED_BASE, None)
    models = {k: learner.PPOLearner(v, device=device, seed=seed)
              for k, v in {**copies, "penalty": copies["mirror"]}.items()}
    history = []
    for i in range(ITERATIONS):
        roster = draw(ship, i)
        groups = {}
        for name, model in models.items():
            policy = model.pilot()
            groups.setdefault(policy.matchup_key(ship), []).append(name)
        for names in groups.values():
            start = time.monotonic()
            # A path is the cache key in the worker, so never reuse one.
            with TemporaryDirectory(dir=directory) as work:
                path = Path(work) / "policy.npz"
                models[names[0]].pilot().save(path)
                jobs = [rollout.RolloutJob(m, str(path), opponent=o, frames=FRAMES) for m, o in roster]
                fights = list(pool.map(rollout.rollout, jobs))
            fly = time.monotonic() - start
            for name in names:
                start = time.monotonic()
                stats = models[name].update(fights, i, symmetry=PENALTY if name == "penalty" else 0.)
                history.append(dict(iteration=i, trial=name, fly=fly, update=time.monotonic() - start,
                                    **asdict(stats)))
            log(f"{ship} {i+1}/{ITERATIONS} {names}: {stats.samples} rows, fly {fly:.1f}s")
        atomic_write_json(directory / "updates.json", history)
    return {name: model.pilot() for name, model in models.items()}


def screen(pool, ship, device, directory):
    directory.mkdir(parents=True)
    copies = copy_pair(pool, ship, device, directory)
    sample = stack(pool.map(probe, matches(ship, 78902)))
    policies = {"control_copy": copies["control"], "mirror_copy": copies["mirror"]}
    policies.update(train(pool, ship, device, directory, copies))
    diagnostics_by_name = {name: diagnostics(p, sample) for name, p in policies.items()}
    atomic_write_json(directory / "diagnostics.json", diagnostics_by_name)
    log(f"{ship} {diagnostics_by_name}")
    for name, policy in policies.items():
        policy.save(directory / f"{name}.npz")
    panels = {name: panel(pool, directory, ship, name, p) for name, p in policies.items()}
    for base, other in (("control_copy", "mirror_copy"), ("control", "mirror"), ("mirror", "penalty")):
        delta = compare(panels[base], panels[other], SEEDS)
        atomic_write_json(directory / f"{other}_vs_{base}.json", delta)
        log(f"{ship} {other} vs {base}: {delta['dealt']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=22)
    parser.add_argument("--ships", choices=SHIPS, nargs="+", default=SHIPS)
    args = parser.parse_args()
    device, runtime = learner.configure_training()
    with trainer.open_pool(args.workers) as pool:
        root = ROOT / "trials" / trainer.game_fingerprint()[:16]
        run = dict(runtime=runtime, game=trainer.game_fingerprint(), iterations=ITERATIONS,
                   copy_seeds=list(COPY_SEEDS), evaluation=list(SEEDS), penalty=PENALTY,
                   frames=FRAMES, check_frames=arena.DEFAULT_FRAMES, workers=pool.workers)
        manifest = root / "settings.json"
        if manifest.exists() and read_json(manifest) != run:
            raise ValueError(f"Different trial settings in {root}")
        atomic_write_json(manifest, run)
        log(f"Screen in {root}, {run}")
        for ship in args.ships:
            screen(pool, ship, device, root / ship)


if __name__ == "__main__":
    main()
