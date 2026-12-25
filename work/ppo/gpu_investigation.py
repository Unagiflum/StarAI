"""Private GPU learner study. Run timing and profiling only in a confirmed pause."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
import json
import sys

from .native_combat import start, directory
from .native_rollout_benchmark import read_checkpoint


@contextmanager
def setup(root, checkpoint_id):
    import torch
    from src.training.ppo import identity, learner
    from .performance_checkpoint import plan_for, restore, training
    from .native_combat.window import affinity, pin, status, write

    workers = pin(affinity())
    torch.set_num_threads(min(8, workers))
    device, runtime = learner.configure_training("cuda")
    checkpoint, plan, files = read_checkpoint(checkpoint_id, device)
    tree = root / "restore"
    restore(checkpoint, tree, files)
    with training(root, tree, device) as session:
        if plan_for(session) != plan:
            raise ValueError("Private checkpoint plan changed")
        write(root / "manifest.json", dict(
            checkpoint=checkpoint_id, plan=plan, files=files, machine=status(), workers=workers,
            runtime=runtime, python=sys.version, game=identity.game_fingerprint(),
            simulation=identity.loaded().simulation))
        yield session, workers


def records(fights):
    from .native_combat.fixtures import fight_hash
    return [fight_hash(f) for f in fights]


def profile(root, session, workers):
    from src.training.ppo import trainer, learner
    from .native_combat.projection import planned_jobs
    from .native_combat.window import write
    from .performance_update import profile_update
    from .performance_learning import learner_hashes

    with trainer.open_pool(workers) as pool:
        if pool.accelerator is None:
            raise ValueError("Missing production accelerator")
        jobs = planned_jobs(session)
        fights = pool.fly(trainer.rollout, jobs, lambda: False)
    if len(fights) != 300:
        raise ValueError("Expected the complete plan")
    save_fights(root, fights)
    print("Frozen", len(fights), sum(map(len, fights)), flush=True)
    model = session.learner
    initial = deepcopy(model.state_dict())
    stats = model.update(fights, session.iteration)
    expected = learner_hashes(model.state_dict())
    write(root / "control.json", dict(stats=asdict(stats), hashes=expected))
    model.load_state_dict(deepcopy(initial))
    actual = profile_update(learner.PPOLearner.update, model, fights, session.iteration, root / "profile.json")
    if actual != stats or learner_hashes(model.state_dict()) != expected:
        raise ValueError("Update profiling changed the result")
    print((root / "profile.json").read_text(), flush=True)


def save_fights(root, fights):
    import numpy as np

    hashes = records(fights)
    # Numeric arrays only. No unpickling data outside the private checkpoint.
    finals = [f.final_observation for f in fights if f.final_observation is not None]
    if any(f.weighted is not None or f.taken is not None for f in fights):
        raise ValueError("Unexpected reward mode")
    np.savez(root / "samples.npz", sizes=[len(f) for f in fights],
             final=[f.final_observation is not None for f in fights],
             bootstrap=np.stack(finals) if finals else fights[0].observations[:0],
             quiet=[f.quiet_cost for f in fights],
             **{k: np.concatenate([getattr(f, k) for f in fights])
                for k in ("observations", "actions", "rewards", "ends")})
    (root / "hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf8")


def load_fights(source):
    import numpy as np
    from src.training.ppo import rollout

    with np.load(source / "samples.npz", allow_pickle=False) as data:
        pieces = [np.split(data[name], data["sizes"].cumsum()[:-1])
                  for name in ("observations", "actions", "rewards", "ends")]
        bootstrap = iter(data["bootstrap"])
        fights = [rollout.Fight(obs, actions, rewards, ends, float(cost), next(bootstrap) if has else None)
                  for obs, actions, rewards, ends, cost, has in zip(*pieces, data["quiet"], data["final"], strict=True)]
    if records(fights) != json.loads((source / "hashes.json").read_text()):
        raise ValueError("Frozen fight mismatch")
    return fights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-paused", action="store_true", required=True)
    parser.add_argument("--checkpoint", required=True)
    command = parser.add_mutually_exclusive_group()
    command.add_argument("--source")
    command.add_argument("--cache-turn", action="store_true")
    parser.add_argument("--rounds", type=int, default=4)
    arms = ["control", "graph", "cache", "tf32", "bf16"]
    parser.add_argument("--arms", nargs="+", choices=arms, default=arms)
    args = parser.parse_args()
    if args.source and (args.rounds < 1 or "control" not in args.arms or len(set(args.arms)) != len(args.arms)):
        parser.error("Use positive rounds and distinct arms including control")
    root = start()
    print(root.name, flush=True)
    if args.cache_turn:
        from unittest.mock import patch
        from src.training.ppo import learner
        from .gpu_variants import make_method
        from .native_turn_benchmark import benchmark

        method = make_method(root, learner, "cache")
        with patch.object(learner.PPOLearner, "update", method):
            benchmark(root, args.checkpoint)
        return
    with setup(root, args.checkpoint) as (current, workers):
        if args.source:
            from .gpu_variants import benchmark
            source = directory(args.source)
            saved = json.loads((source / "manifest.json").read_text())
            now = json.loads((root / "manifest.json").read_text())
            for key in ("checkpoint", "plan", "files", "workers", "runtime", "game"):
                if saved[key] != now[key]:
                    raise ValueError(f"Changed {key}")
            benchmark(root, source, current, load_fights(source), args.arms, args.rounds)
        else:
            profile(root, current, workers)


if __name__ == "__main__":
    main()
