"""Untimed differential checks for the optional production rollout backend."""
import argparse
import ctypes as ct
from dataclasses import replace
from itertools import product
from unittest.mock import patch

from .native_combat import compact, start


def matrix(root, dll, frames, seed, cells):
    import numpy as np
    from src.training.baseline import arena
    from src.training.ppo import native, rollout
    from .native_combat import fixtures

    maximum = dict(state=0, raw=0, logits=0)
    count = failures = lives = samples = 0
    for cell in cells:
        directory = root / str(cell)
        directory.mkdir(exist_ok=True)
        with patch.object(fixtures, "SHIPS", native.SHIPS):
            fixtures.fixtures(directory, symmetric=cell % 2 == 0)
        jobs = []
        for ship, enemy in product(native.SHIPS, repeat=2):
            mine, theirs = arena.CELLS[cell]
            match = arena.ArenaMatch(ship, enemy, seed + cell,
                                     ship_condition=mine, opponent_condition=theirs)
            choices = [rollout.Opponent(str(directory / f"{enemy}.npz"), greedy=cell == 1)]
            if (ship, enemy) == ("Yehat", "Earthling"):
                choices.extend((rollout.BASELINE, rollout.ORIGINAL))
            for opponent in choices:
                jobs.append(rollout.RolloutJob(
                    match, str(directory / f"{ship}.npz"), opponent, frames=frames,
                    damage_rewards=rollout.DamageRewards(1.4, 0.25), record_taken=True,
                    pace=rollout.PaceRule(5, on=cell != 2)))
        batch = native.Batch(dll, jobs)
        with batch.running(1), patch.multiple(fixtures, KINDS=native.KINDS, STRIDE=native.STRIDE,
                                               MAX_OBJECTS=native.CAPACITY):
            for j in jobs:
                o = native.Owner(j, batch.pilots, trace=True)
                if dll.generate(ct.byref(o.desc), batch.ptr):
                    raise RuntimeError(j)
                expected, trace, actions, raw, logits, _ = fixtures.reference(j)
                actual = o.fight()
                count += 1
                samples += len(actual.actions)
                lives += int(actual.ends.sum())
                errors = {}
                if fixtures.fight_hash(expected) != fixtures.fight_hash(actual):
                    errors["sample"] = "changed"
                if not np.array_equal(actions, o.applied):
                    errors["action"] = np.argwhere(actions != o.applied)[0].tolist()
                for name, x, y in (("raw", raw, o.raw), ("logits", logits, o.logits), ("state", trace, o.trace)):
                    with np.errstate(invalid="ignore"):
                        error = abs(x - y)
                        error[x == y] = 0
                    maximum[name] = max(maximum[name], float(error.max()))
                    bad = ~(error <= (1e-5 if name == "logits" else 1e-10))
                    if bad.any():
                        pos = tuple(map(int, np.argwhere(bad)[0]))
                        errors[name] = (pos, float(x[pos]), float(y[pos]))
                if errors:
                    print("Mismatch", j.match.ship, j.match.opponent, j.match.seed, cell, o.desc.mode,
                          errors, flush=True)
                    failures += 1
            print("Cell", cell, "checked", len(jobs), flush=True)
    print(count, "fights", count * frames, "frames", samples, "samples", lives, "life ends",
          maximum, failures, "failures")
    if failures:
        raise SystemExit(1)


def saved_plan(root, dll, name):
    """Untimed CPU check of every eligible job from a private control checkpoint."""
    import torch
    from src.training.ppo import learner, native, rollout
    from .performance_checkpoint import plan_for, restore, training
    from .native_combat.projection import planned_jobs
    from .native_combat.fixtures import fight_hash
    from .native_rollout_benchmark import read_checkpoint

    source, plan, files = read_checkpoint(name, "cpu")
    # Match the saved CPU runtime when validating the private checkpoint.
    torch.set_num_threads(8)
    learner.configure_training("cpu")
    path = root / "restore"
    restore(source, path, files)
    with training(root, path, "cpu") as session:
        assert plan_for(session) == plan
        jobs = planned_jobs(session)
        torch.set_num_threads(1)
        batch = native.Batch(dll, jobs)
        assert batch.indices
        samples = 0
        errors = []
        grouped = both = 0
        with batch.running(1):
            # Reproduce the private control's 24-worker scheduling choices
            # while running each group serially for this correctness check.
            schedule = batch.schedule(jobs, 24)
            assert sorted(i for indices in schedule for i in indices) == list(range(len(jobs)))
            for indices in schedule:
                if indices[0] not in batch.indices:
                    continue
                group = [jobs[i] for i in indices]
                if len(group) > 1:
                    grouped += len(group)
                    opponents = {j.opponent.pilot_path for j in group}
                    if len(opponents) == 1 and opponents.pop() in batch.tiles:
                        both += len(group)
                    fights = batch.group(group)
                else:
                    fights = [batch.fight(group[0])]
                for i, job, actual in zip(indices, group, fights, strict=True):
                    expected = rollout.rollout(job)
                    if fight_hash(expected) != fight_hash(actual):
                        errors.append(i)
                        print("Mismatch", i, job.match, job.opponent, flush=True)
                    samples += len(expected.actions)
        print(grouped, "fights shared trainee weights,", both, "also shared opponent weights.")
        print(len(batch.indices), "eligible of", len(jobs), "fights.", samples, "samples.", len(errors), "failures")
        if errors:
            raise SystemExit(1)


def mixed(root):
    """Real Python workers, native calls, cancellation, retry and one CPU update."""
    import torch
    from src.training.baseline import arena
    from src.training.ppo import learner, native, rollout, trainer
    from .native_combat import fixtures
    from .performance_inputs import fixture_pilot

    torch.set_num_threads(1)
    fixtures.fixtures(root)
    jobs = [fixtures.job(root, 131702, i, i, 240, record_taken=True,
                         damage_rewards=rollout.DamageRewards(1.4), pace=rollout.PaceRule(5))
            for i in range(3)]
    for name in ("Supox", "Chmmr", "Spathi", "Druuge", "Orz", "Yehat"):
        path = root / f"{name}.npz"
        if not path.exists():
            fixture_pilot(name).save(path)
        jobs.insert(1, replace(jobs[0], match=replace(jobs[0].match, opponent=name),
                               opponent=rollout.Opponent(str(path))))
    # Three of the ordinary fights share both networks, with an intervening
    # Python-only start and independent greedy and stochastic draws.
    for seed, greedy in ((131703, False), (131704, True)):
        jobs.insert(2, replace(jobs[0], match=replace(jobs[0].match, seed=seed),
                               opponent=replace(jobs[0].opponent, greedy=greedy)))
    starts = (arena.ChallengeStart(1., .5), arena.ChallengeStart(1., 1.))
    jobs.insert(1, replace(jobs[0], match=replace(jobs[0].match, challenge_starts=starts)))
    with trainer.open_pool(2) as pool:
        if pool.accelerator is None:
            raise RuntimeError("Missing accelerator")
        jobs.extend(replace(jobs[0], match=replace(jobs[0].match, opponent=name), opponent=controller)
                    for name, controller in (("Druuge", rollout.BASELINE), ("Spathi", rollout.ORIGINAL)))
        expected = list(pool.map(rollout.rollout, jobs))
        try:
            pool.fly(rollout.rollout, [replace(j, frames=7200) for j in jobs], lambda: True)
        except trainer.Paused:
            pass
        else:
            raise AssertionError("pause did not abort the batch")
        counts = []
        actual = trainer.collect(pool, rollout.rollout, jobs, lambda: False, counts.append)
        assert counts == list(range(1, len(jobs) + 1))
        assert [fixtures.fight_hash(f) for f in expected] == [fixtures.fight_hash(f) for f in actual]

    def update(fights):
        model = learner.PPOLearner(rollout.load_pilot(jobs[0].pilot_path), device="cpu", seed=131700)
        return model.update(fights, 3), model.state_dict()

    first, second = update(expected), update(actual)
    assert first[0] == second[0]
    torch.testing.assert_close(first[1], second[1], rtol=0, atol=0)
    print("Ordered fights, cancellation, retry and learner matched.",
          sum(map(native.eligible, jobs)), "native of", len(jobs), first[0].samples, "samples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["matrix", "mixed", "plan"])
    parser.add_argument("--checkpoint")
    parser.add_argument("--frames", type=int, default=480)
    parser.add_argument("--seed", type=int, default=131700)
    parser.add_argument("--cells", nargs="+", type=int, default=[0, 1, 2, 3])
    args = parser.parse_args()
    directory = start()
    compact()
    from src.training.ppo import identity
    dll = identity.rollout_library()
    if dll is None:
        raise SystemExit("Build the standalone accelerator for the current sources first.")
    if args.case == "matrix":
        matrix(directory, dll, args.frames, args.seed, args.cells)
    elif args.case == "plan":
        if not args.checkpoint:
            parser.error("Pass the private checkpoint run ID")
        saved_plan(directory, dll, args.checkpoint)
    else:
        mixed(directory)
