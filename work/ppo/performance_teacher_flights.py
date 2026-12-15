"""Fly the next private batch with the two policies produced by performance_teacher."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import multiprocessing
import os
from pathlib import Path
from statistics import mean, median
import tempfile
from unittest.mock import patch

from work.ppo import performance_checkpoint as checkpoint
from work.ppo import performance_records as records
from work.ppo import training_performance as runner
from work.ppo.performance_compare import read
from work.ppo.performance_learning import SHIP
from work.ppo.probe_environment import OUTPUT, digest, new_run


def summarize(rows, results):
    """Keep paired per-fight and equal-strength estimates separate on subsets."""
    groups = {}
    ticks = []
    for row, result in zip(rows, results, strict=True):
        a, b = result["direct"], result["cache"]
        delta = (b["dealt"] - b["taken"]) - (a["dealt"] - a["taken"])
        groups.setdefault("/".join(row["cell"]), []).append(delta)
        if result["first"] is not None:
            ticks.append(result["first"]["tick"])
    if not groups:
        raise ValueError("No paired fights")
    return dict(fights=len(results), diverged=len(ticks), median_tick=median(ticks) if ticks else None,
                net_change=mean(v for group in groups.values() for v in group),
                equal_cell_change=mean(mean(group) for group in groups.values()),
                cells={key: dict(fights=len(values), net_change=mean(values)) for key, values in groups.items()})


def paired_fights(jobs):
    """Observe the first different draw on the same inputs. Each pilot flies independently."""
    import numpy as np
    from src.training.ppo import rollout

    direct, cached = jobs
    pilot = rollout.load_pilot(direct.pilot_path)
    alternative = rollout.load_pilot(cached.pilot_path)
    if not all(np.array_equal(getattr(pilot, k), getattr(alternative, k)) for k in ("mean", "scale")):
        raise ValueError("The two policies must use identical input standardization")
    key = rollout.battle_key(rollout.with_training_delays(direct.match))
    stream = np.random.default_rng(rollout.stable_seed("pilot", key))
    original = rollout.RecordingPilot.act
    first = None

    def observe(self, inputs):
        nonlocal first
        choice = original(self, inputs)
        if first is None:
            a = self.pilot.logits_from_standardized(inputs)
            b = alternative.logits_from_standardized(inputs)
            noise = stream.gumbel(size=a.shape)
            if int((a + noise).argmax()) != choice:
                raise RuntimeError("Diagnostic sampler lost alignment")
            other = int((b + noise).argmax())
            if other != choice:
                first = dict(tick=self.simulation.frame_id, row=len(self.actions), recorded=self.in_play,
                             input_sha256=hashlib.sha256(inputs.tobytes()).hexdigest(),
                             direct=choice, cache=other, gumbel=noise.tolist(),
                             direct_margin=float((a + noise)[choice] - (a + noise)[other]),
                             cache_margin=float((b + noise)[other] - (b + noise)[choice]),
                             logit_delta=float(abs(b - a).max()))
        return choice

    def fly(job):
        run = rollout.arena.run_match
        result = {}

        def capture(*args, **kwargs):
            match = run(*args, **kwargs)
            result.update(dealt=match.harm_dealt, taken=match.harm_taken, kills=match.kills,
                          deaths=match.deaths, planet_hits=match.planet_hits, still=match.still_frames)
            return match

        with patch.object(rollout.arena, "run_match", capture):
            fight = rollout.rollout(job)
        result.update(**records.fight_record(job, fight), reward=float(fight.rewards.sum()),
                      quiet=fight.quiet_cost, actions=np.bincount(fight.actions, minlength=24).tolist())
        return result, fight.actions

    with patch.object(rollout.RecordingPilot, "act", observe):
        a, actions = fly(direct)
    b, other = fly(cached)
    if first is None and a != b:
        raise RuntimeError("Different trajectories without an identified action change")
    if first and first["recorded"]:
        i = first["row"]
        if not np.array_equal(actions[:i], other[:i]) or other[i] != first["cache"]:
            raise RuntimeError("Independent rollout did not reproduce the first action change")
    return dict(first=first, direct=a, cache=b)


def compare(root, args):
    from src.training.ppo import league, rollout, trainer
    from work.ppo.performance_inputs import _row, identity

    manifest = checkpoint.manifest_for(root, args, "next")
    manifest["held_out"] = args.held_out
    manifest["coded"] = args.coded
    arms = []
    with ExitStack() as stack:
        for name in ("direct", "cache"):
            source = args.input / f"1-{name}"
            info = read(source / "manifest.json")
            result = read(source / "runs.jsonl")["output"]
            if any(info[k] != manifest[k] for k in ("game_and_assets", "runtime", "simulation", "hardware")):
                raise ValueError("Use the original device and game")
            tree = root / name
            checkpoint.restore(source / "training", tree, checkpoint.file_hashes(source / "training"))
            session = stack.enter_context(checkpoint.training(root, tree, args.device))
            plan = checkpoint.plan_for(session)
            if plan["hashes"] != result["hashes"] or plan["scores"] != result["scores"]:
                raise RuntimeError("Restored policy or score mismatch")
            manifest[name] = dict(plan=plan, source=digest(source / "manifest.json"))
            path = session._pilot_file(session.learner.pilot(), name)
            if args.held_out:
                plan["seeds"] = [141700, 141701, 141702]
            matches = trainer.training_matches(SHIP, trainer.SHIP_TYPE_CATALOG_ORDER, plan["seeds"])
            choices = list(zip(matches, session.opponents_for(matches), strict=True))
            # Preserve opponent identities and strength cells when replacing the fight seeds.
            rows = [_row(m, op, label) for m, (op, label) in choices]
            for before, after in zip(plan["rows"], rows, strict=True):
                if any(before[k] != after[k] for k in before.keys() - {"seed", "delays"}):
                    raise RuntimeError("Opponent selection changed")
            if args.coded:
                choices = [(m, (rollout.BASELINE, league.baseline_name(m.opponent))) for m, _ in choices]
                rows = [_row(m, op, label) for m, (op, label) in choices]
            plan["rows"] = rows
            arms.append([trainer.RolloutJob(m, path, op, session.pace, session.fight_frames)
                         for m, (op, _) in choices])
        left, right = (manifest[name]["plan"] for name in ("direct", "cache"))
        if (any(left[k] != right[k] for k in left.keys() - {"policy", "hashes"})
                or len(arms[0]) != trainer.FIGHTS_PER_ITERATION):
            raise RuntimeError("Unmatched follow-up jobs")
        jobs = list(zip(*arms, strict=True))
        for a, b in jobs:
            if (a.opponent.pilot_path and
                    digest(Path(a.opponent.pilot_path)) != digest(Path(b.opponent.pilot_path))):
                raise RuntimeError("Different opponent weights")
            if replace(a, pilot_path=b.pilot_path, opponent=b.opponent) != b:
                raise RuntimeError("Different fight settings")
        runner.write_json(root / "manifest.json", manifest)
        with runner.workers_for(root / "workers", args.workers) as pool:
            results = pool.fly(paired_fights, jobs, lambda: False)
        runner.write_json(root / "results.json", results)
        runner.write_json(root / "summary.json", summarize(left["rows"], results))
        print(identity(results), sum(bool(r["first"]) for r in results), "first differences", flush=True)
    if trainer.game_changed():
        raise RuntimeError("Game changed during comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--held-out", action="store_true", help="Use the held-out Mixed seeds")
    parser.add_argument("--coded", action="store_true", help="Balance Coded across every hull and strength cell")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    args.input = args.input.resolve(strict=True)
    if not args.input.is_relative_to(OUTPUT) or args.workers < 1:
        parser.error("Use a private teacher comparison and positive worker count")
    args.device = read(args.input / "manifest.json")["device"]
    root = new_run(args.run_id)
    with patch.dict(os.environ, runner.environment(root)), patch.object(tempfile, "tempdir", str(root)):
        compare(root, args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
