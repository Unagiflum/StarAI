"""Short, paired PPO training runs on the private D21 copies. No application data."""
import argparse
from copy import deepcopy
from dataclasses import asdict, replace
import json
import random

from .bf16_math import mode
from .native_combat import ROOT, start

SHIPS = ("Yehat", "Vux", "Pkunk", "Chmmr")
COPIES = ROOT / "work" / "measurements" / "ppo" / "reflection" / "paired"
CHECKS = (151700, 151701, 151702, 151703)
STREAMS = (100000, 101000)
FRAMES = 480


def copy_for(ship):
    from src.training.pilot_network import PilotWeights

    path = COPIES / (ship + "_paired.npz")
    if path.resolve() != path or ship not in SHIPS:
        raise ValueError(path)
    return replace(PilotWeights.load(path), enforce_symmetry=True)


def roster(ship, base, step):
    from src.training.ppo import league, rollout, trainer
    seed = trainer.iteration_seeds(base, step, trainer.ROLE_MAIN)[0]
    matches = rollout.training_matches(ship, trainer.SHIP_TYPE_CATALOG_ORDER, [seed])
    rng = random.Random(rollout.stable_seed("opponents", ship, trainer.ROLE_MAIN, base, step))
    opponents = league.choose_opponents(matches, None, {}, rng)
    return [(m, o) for m, (o, _) in zip(matches, opponents, strict=True)]


def panel(pool, root, ship, pilot, label, greedy):
    from src.training.ppo import rollout, trainer
    from .native_combat.window import write

    path = root / (label + ".npz")
    pilot.save(path)
    matches = rollout.training_matches(ship, trainer.SHIP_TYPE_CATALOG_ORDER, CHECKS)
    jobs = [rollout.EvaluationJob(match, str(path), greedy=greedy, frame_limit=1200) for match in matches]
    results = pool.fly(rollout.evaluate, jobs, lambda: False)
    if len(results) != len(matches):
        raise ValueError("Incomplete held-out panel")
    write(root / (label + ".json"), [asdict(row) for row in results])
    return trainer.summarize(results)


def train(pool, root, ship, base, arms, updates):
    from src.training.ppo import learner, rollout, trainer
    from .bf16_study import signature
    from .native_combat.window import append
    from .performance_learning import learner_hashes

    copy = copy_for(ship)
    seed = learner.stream_seed(trainer.ROLE_MAIN, ship, base, None)

    def new_model(state=None):
        model = learner.PPOLearner(copy, device="cuda", seed=seed)
        if state is not None:
            model.load_state_dict(deepcopy(state))
        return model

    root.mkdir()
    models = {"control": new_model()}
    warmup = learner.WARMUP_ITERATIONS
    history = {name: [] for name in arms}
    for step in range(warmup + updates):
        if step == warmup:
            state = models["control"].state_dict()
            for name in arms[1:]:
                models[name] = new_model(state)
        matches = roster(ship, base, step)
        # Share flights only while the exported policy is identical. After
        # divergence each network sees its own controls, rewards and GAE.
        shared = {}
        order = list(models)
        if step % 2:
            order.reverse()
        for arm in order:
            model = models[arm]
            pilot = model.pilot()
            key = pilot.matchup_key(ship)
            if key not in shared:
                path = root / f"{step}-{arm}.npz"
                pilot.save(path)
                jobs = [rollout.RolloutJob(m, str(path), opponent=o, frames=FRAMES) for m, o in matches]
                shared[key] = pool.fly(rollout.rollout, jobs, lambda: False)
            fights = shared[key]
            if len(fights) != len(matches):
                raise AssertionError("Incomplete training plan")
            check = ship == SHIPS[0] and base == STREAMS[0] and step == warmup + updates // 2
            if check:
                restored = new_model(model.state_dict())
            with mode(model, arm):
                result = model.update(fights, step)
            record = signature(model, result)
            if check:
                with mode(restored, arm):
                    repeated = restored.update(fights, step)
                if record != signature(restored, repeated):
                    raise AssertionError(("Restart drift", arm, step))
            entry = dict(ship=ship, base=base, arm=arm, step=step, policy=key, restart=check, **record)
            append(root / "history.jsonl", entry)
            history[arm].append(entry)
        if step == warmup and len(shared) != 1:
            raise AssertionError("First-update policy changed between arms")
    result = {}
    for arm, model in models.items():
        policy = model.pilot()
        active = history[arm][-updates:]
        result[arm] = dict(
            greedy=panel(pool, root, ship, policy, arm + "-greedy", True),
            sampled=panel(pool, root, ship, policy, arm + "-sampled", False),
            hashes=learner_hashes(model.state_dict()),
            samples=sum(r["stats"]["samples"] for r in active),
            kl=[r["stats"]["approximate_kl"] for r in active],
            policy_steps=active[-1]["steps"]["policy_optimizer"])
    return result


def compare(runs, field, scoring):
    """Keep each ship and its paired training streams together when resampling."""
    import numpy as np

    ships = sorted(runs)
    arms = list(next(iter(runs[ships[0]].values())))
    values = np.array([[[block[arm][scoring][field] for arm in arms]
                        for block in runs[ship].values()] for ship in ships])
    n, streams = values.shape[:2]
    rng = np.random.default_rng(131700)
    s = rng.integers(n, size=(10000, n, 1))
    b = rng.integers(streams, size=(10000, n, streams))
    draws = values[s, b].mean((1, 2))
    result = {}
    for i, arm in enumerate(arms):
        delta = values[:, :, i] - values[:, :, 0]
        result[arm] = dict(mean=float(values[:, :, i].mean()), difference=float(delta.mean()),
                           interval=np.quantile(draws[:, i] - draws[:, 0], [.025, .975]).tolist(),
                           positive=int((delta > 0).sum()),
                           by_ship=dict(zip(ships, delta.mean(1).tolist(), strict=True)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-paused", action="store_true", required=True)
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument("--arms", nargs="+", choices=("autocast", "backward", "critic", "split"),
                        default=["autocast", "backward", "critic"])
    args = parser.parse_args()
    if len(set(args.arms)) != len(args.arms) or args.updates < 1:
        parser.error("Expected distinct variants and a positive update count")
    root = start()
    print(root.name, flush=True)
    import torch
    from src.training.ppo import identity, learner, trainer
    from .native_combat.window import affinity, pin, write

    workers = pin(affinity())
    torch.set_num_threads(min(8, workers))
    _, runtime = learner.configure_training("cuda")
    arms = ["control", *args.arms]
    write(root / "manifest.json", dict(game=identity.game_fingerprint(), runtime=runtime, arms=arms,
                                      streams=STREAMS, checks=CHECKS, frames=FRAMES, workers=workers,
                                      copies={ship: copy_for(ship).matchup_key(ship) for ship in SHIPS},
                                      updates=args.updates))
    runs = {}
    with trainer.open_pool(workers) as pool:
        if pool.accelerator is None:
            raise RuntimeError("Native accelerator missing")
        for ship in SHIPS:
            runs[ship] = {}
            for base in STREAMS:
                result = train(pool, root / f"{ship}-{base}", ship, base, arms, args.updates)
                runs[ship][base] = result
                print(ship, base, {a: round(r["greedy"]["dealt"], 4) for a, r in result.items()}, flush=True)
                write(root / "runs.json", runs)
    identity.require_current()
    report = {scoring: {field: compare(runs, field, scoring)
                        for field in ("dealt", "net", "taken", "early_empty_loss", "kills", "empty")}
              for scoring in ("greedy", "sampled")}
    write(root / "summary.json", report)
    print(report["greedy"]["dealt"], flush=True)


if __name__ == "__main__":
    main()
