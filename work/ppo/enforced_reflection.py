"""Four-ship PPO screen with left/right symmetry in the policy and critic (D21)."""

import argparse
from dataclasses import asdict
import time

import numpy as np

from src.persistence import atomic_write_json, read_json
from src.training.baseline import arena
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER
from src.training.pilot_network import PilotWeights
from src.training.ppo import learner, reflection, rollout, trainer
from work.ppo import reflection_trials as trials
from work.ppo.stage6 import compare, log


ARMS = ("control", "enforced")
CHECKS = (0, 5, 10)
SEEDS = (78910, 78911)
PROBE_SEED = 78912


class EnforcedPilot(PilotWeights):
    """NumPy equivalent of the learner's policy, including for sampled actions."""

    def logits_from_standardized(self, standardized):
        x = np.asarray(standardized, dtype=np.float32)
        flipped = x[..., reflection.COLUMNS] * reflection.SIGNS
        a, b = super().logits_from_standardized(np.stack((x, flipped)))
        return (a + b[..., reflection.ACTIONS]) * 0.5


def flying_policy(weights, arm):
    if arm == "control":
        return weights
    if arm != "enforced":
        raise ValueError(arm)
    return EnforcedPilot(weights.mean, weights.scale, weights.layers)


def make_learner(copy, ship, device, arm):
    seed = learner.stream_seed(trainer.ROLE_MAIN, ship, trainer.TRAINING_SEED_BASE, None)
    model = learner.PPOLearner(copy, device=device, seed=seed)
    if arm == "control":
        return model
    if arm != "enforced":
        raise ValueError(arm)
    torch = model.torch
    transform = reflection.Reflection(torch, device)
    if not transform.compatible(torch, model.policy):
        raise ValueError("Enforced reflection needs symmetric copy normalization")

    class Average(torch.nn.Sequential):
        """Reuse the layers and optimizer parameters, including their state keys."""

        def __init__(self, layers, *, actions):
            super().__init__(*layers)
            self.actions = actions
            self.train(layers.training)

        def forward(self, x):
            both = torch.cat((x, transform.observations(x)))
            a, b = super().forward(both).chunk(2)
            if self.actions:
                b = b.index_select(1, transform.actions)
            return (a + b) * 0.5

    # All uses of these networks see the same projection, including the
    # pre-update probabilities, frozen copy and end-of-fight bootstrap.
    model.policy.layers = Average(model.policy.layers, actions=True)
    model.teacher.layers = Average(model.teacher.layers, actions=True)
    model.critic = Average(model.critic, actions=False)
    return model


def train_fight(task):
    """The normal recording path with a supplied policy and scripted opponent."""
    job, arm = task
    if job.opponent.pilot_path is not None:
        raise ValueError("This screen uses an empty opponent pool")
    match = rollout.with_training_delays(job.match)
    key = rollout.battle_key(match)
    weights = flying_policy(rollout.load_pilot(job.pilot_path), arm)
    pilot = rollout.RecordingPilot(weights, seed=key, pace=job.pace, record_taken=job.record_taken)
    controllers = {1: pilot}
    opponent = job.opponent.controller(key, match.opponent)
    if opponent is not None:
        controllers[2] = opponent
    arena.run_match(match, frames=job.frames, controllers=controllers, on_step=pilot.on_step, rebirth=True)
    return pilot.fight()


def evaluate(task):
    job, arm = task
    return rollout.evaluate_with_weights(job, flying_policy(rollout.load_pilot(job.pilot_path), arm))


def starting_copy(pool, ship, device, runtime):
    """Reuse the paired copy timing run when available, or reproduce its fit."""
    directory = trials.ROOT / "paired"
    path = directory / f"{ship}_paired.npz"
    seed = learner.stream_seed("copy", ship, trainer.TRAINING_SEED_BASE, 0)
    if path.exists():
        meta = read_json(directory / f"{ship}.json")
        if (meta["ship"], meta["seed"], meta["runtime"], meta["game"]) == (
                ship, seed, runtime, trainer.game_fingerprint()):
            return PilotWeights.load(path)
    jobs = [rollout.CopyJob(m) for m in trials.matches(ship, 0)]
    data = trials.stack(pool.map(rollout.copy_rollout, jobs))
    return learner.fit_copy(*data, device=device, seed=seed, mirror=True)[0]


def check(pool, directory, ship, arm, step, path, policy, sample, *, seeds=SEEDS):
    diag = trials.diagnostics(policy, sample)
    matches = rollout.training_matches(ship, SHIP_TYPE_CATALOG_ORDER, seeds)
    tasks = [(rollout.EvaluationJob(m, str(path), frame_limit=arena.DEFAULT_FRAMES), arm)
             for m in matches]
    start = time.monotonic()
    rows = list(pool.map(evaluate, tasks))
    result = dict(arm=arm, step=step, ship=ship, raw_key=policy.matchup_key(ship),
                  seconds=time.monotonic() - start, diagnostics=diag, summary=trainer.summarize(rows),
                  rows=[asdict(r) for r in rows])
    atomic_write_json(directory / f"{arm}_{step}.json", result)
    log(f"{ship} check {step} {arm}: {len(rows)} deployments, dealt {result['summary']['dealt']:.4f}, "
        f"steering disagreement {diag['steering']:.2%}, bias {diag['bias']:+.2%}, {result['seconds']:.1f}s")
    return rows


def update(pool, model, arm, step, path, roster):
    jobs = [(rollout.RolloutJob(m, str(path), opponent=o, frames=trials.FRAMES), arm)
            for m, o in roster]
    start = time.monotonic()
    fights = list(pool.map(train_fight, jobs))
    fly = time.monotonic() - start
    cuda = model.torch.cuda if model.device == "cuda" else None
    if cuda:
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
    start = time.monotonic()
    stats = model.update(fights, step)
    if cuda:
        cuda.synchronize()
    return dict(step=step + 1, arm=arm, fly=fly, update=time.monotonic() - start,
                peak_mib=cuda.max_memory_allocated() / 2**20 if cuda else None, **asdict(stats))


def screen(pool, directory, ship, device, runtime):
    directory.mkdir(parents=True)
    copy = starting_copy(pool, ship, device, runtime)
    log(f"{ship} shared paired copy {copy.matchup_key(ship)}")
    models = {arm: make_learner(copy, ship, device, arm) for arm in ARMS}
    sample = trials.stack(pool.map(trials.probe, trials.matches(ship, PROBE_SEED)))
    history = []
    for step in range(CHECKS[-1] + 1):
        # Alternate which arm goes first, including at each check.
        order = ARMS if (step + trials.SHIPS.index(ship)) % 2 == 0 else ARMS[::-1]
        panels = {}
        paths = {}
        for arm in order:
            # Each worker caches by path. Never overwrite a previous policy.
            raw = models[arm].pilot()
            paths[arm] = directory / f"{arm}_{step}_raw.npz"
            raw.save(paths[arm])
            if step in CHECKS:
                panels[arm] = check(pool, directory, ship, arm, step, paths[arm],
                                    flying_policy(raw, arm), sample)
        if panels:
            delta = compare(panels["control"], panels["enforced"], SEEDS)
            atomic_write_json(directory / f"paired_{step}.json", delta)
            log(f"{ship} {step} enforced minus control: {delta['dealt']}")
        if step == CHECKS[-1]:
            break
        roster = trials.draw(ship, step)
        for arm in order:
            row = update(pool, models[arm], arm, step, paths[arm], roster)
            history.append(row)
            atomic_write_json(directory / "updates.json", history)
            log(f"{ship} {step+1}/{CHECKS[-1]} {arm}: {row['samples']} rows, "
                f"fly {row['fly']:.2f}s, update {row['update']:.2f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=22)
    parser.add_argument("--ships", choices=trials.SHIPS, nargs="+", default=trials.SHIPS)
    args = parser.parse_args()
    device, runtime = learner.configure_training()
    with trainer.open_pool(args.workers) as pool:
        game = trainer.game_fingerprint()
        root = trials.ROOT / "enforced" / game[:16]
        run = dict(runtime=runtime, game=game, checks=list(CHECKS), copy_seed=0,
                   evaluation=list(SEEDS), probe=PROBE_SEED, frames=trials.FRAMES,
                   check_frames=arena.DEFAULT_FRAMES, workers=pool.workers)
        manifest = root / "settings.json"
        if manifest.exists() and read_json(manifest) != run:
            raise ValueError(f"Different screen settings in {root}")
        atomic_write_json(manifest, run)
        log(f"Screen in {root}, {run}")
        for ship in args.ships:
            screen(pool, root / ship, ship, device, runtime)


if __name__ == "__main__":
    main()
