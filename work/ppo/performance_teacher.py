"""Reassess first-epoch teacher reuse on private, full-sized Learn checkpoints."""

import argparse
from functools import partial
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from work.ppo import performance_learn as learn
from work.ppo import performance_records as records
from work.ppo import performance_update as update
from work.ppo import performance_workers as workers
from work.ppo import training_performance as runner
from work.ppo.performance_compare import read, spawn
from work.ppo.performance_learning import paired_times
from work.ppo.probe_environment import OUTPUT, digest, new_run


class Shadow:
    """Recompute each teacher row at its actual position in the current minibatch."""

    def __init__(self):
        self.logs = []
        self.probabilities = []
        self.flips = 0
        self.margin = 0.0
        self.violations = 0

    def compare(self, actual, expected, probability, reference):
        import numpy as np

        if not all(x.shape == expected.shape and np.isfinite(x).all()
                   for x in (actual, expected, probability, reference)):
            raise ValueError("Malformed or non-finite teacher output")
        delta = actual - expected
        change = probability - reference
        self.logs.append(delta)
        self.probabilities.append(change)
        self.violations += int(np.count_nonzero((abs(delta) > 1e-5 + 1e-5 * abs(expected)) |
                                                (abs(change) > 1e-5)))
        picks, direct = actual.argmax(axis=1), expected.argmax(axis=1)
        different, = np.nonzero(picks != direct)
        if len(different):
            self.flips += len(different)
            gap = expected[different, direct[different]] - expected[different, picks[different]]
            self.margin = max(self.margin, float(gap.max()))

    def observe(self, name, frame):
        local = frame.f_locals
        model = local["self"]
        with model.torch.no_grad():
            raw = model.teacher.logits_from_standardized(local["standardized"])
            direct = model.torch.nn.functional.log_softmax(raw, 1)
            cached = local["teacher_log"]
            self.compare(*(t.cpu().numpy() for t in (cached, direct, cached.exp(), direct.exp())))

    def summary(self):
        import numpy as np

        def stats(parts):
            x = np.concatenate(parts)
            magnitude = abs(x)
            return dict(values=x.size, changed=int(np.count_nonzero(x)), maximum=float(magnitude.max()),
                        p99=float(np.percentile(magnitude, 99, overwrite_input=True)),
                        rms=float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))),
                        bias=float(x.mean(dtype=np.float64)), action_bias=x.mean(axis=0, dtype=np.float64).tolist())

        probabilities = stats(self.probabilities)
        return dict(batches=len(self.logs), log=stats(self.logs), probability=probabilities,
                    top_changes=self.flips, largest_log_margin=self.margin, violations=self.violations,
                    bounded=not self.violations and max(map(abs, probabilities["action_bias"])) < 1e-7)


def arm(root, args, mode):
    from src.training.ppo import learner, trainer

    direct = learner.PPOLearner.update
    method = direct if mode == "direct" else update.cached_update(root)
    shadow = Shadow() if mode == "shadow" else None
    steps = {}

    def measured(model, fights, iteration):
        if len(fights) != trainer.FIGHTS_PER_ITERATION:
            return direct(model, fights, iteration)  # Common phase 6 warmup.
        if shadow:
            with update.observe_lines(method, {"distance =": "teacher"}, shadow.observe):
                result = method(model, fights, iteration)
        else:
            result = method(model, fights, iteration)
        for key in ("critic", "policy"):
            optimizer = getattr(model, key + "_optimizer")
            count, = {int(state["step"]) for state in optimizer.state.values()}
            steps[key] = count
        return result

    with patch.object(tempfile, "tempdir", str(root)), patch.object(learner.PPOLearner, "update", measured):
        learn.benchmark(root, args, audit=partial(workers.audit, root, 1))
    runner.write_json(root / "method.json", dict(steps=steps, mode=mode,
                      source=digest(root / "cached_update.py") if mode != "direct" else None))
    if shadow:
        runner.write_json(root / "shadow.json", shadow.summary())


def invariant(output):
    """Exclude only the policy, its optimizer and statistics downstream of its steps."""
    stable = dict(output)
    stable["hashes"] = dict(output["hashes"])
    stable["stats"] = dict(output["stats"])
    for key in ("policy", "policy_optimizer"):
        del stable["hashes"][key]
    for key in ("approximate_kl", "strayed"):
        del stable["stats"][key]
    return stable


def compare(root, args):
    runner.check_paths(root)
    from work.ppo.performance_inputs import identity

    manifest = records.base_manifest(root)
    manifest.update(device=args.device, workers=args.workers, pairs=args.pairs, shadow=args.shadow)
    runner.write_json(root / "manifest.json", manifest)
    fields = ("source", "packages", "hardware", "simulation", "torch_threads", "runtime", "pilots",
              "jobs", "checkpoint", "reference", "game_and_assets", "assets_sha256")
    expected = None
    replays = {}
    blocks = []
    with (root / "runs.jsonl").open("x", encoding="utf-8") as log:
        def run(label, mode):
            nonlocal expected
            directory = root / label
            spawn(directory, arm, args, mode)
            info = read(directory / "manifest.json")
            row = workers.collect(directory, info)
            output = read(directory / "runs.jsonl")["output"]
            method = read(directory / "method.json")
            signature = identity([[info[k] for k in fields], invariant(output), method["steps"]])
            variant = "direct" if mode == "direct" else "cache"
            replay = (row["replay"], method["source"])
            log.write(json.dumps(dict(name=label, signature=signature, method=method, **row)) + "\n")
            log.flush()
            if expected is not None and signature != expected:
                raise RuntimeError(f"Changed inputs, machine, accounting or optimizer steps at {label}")
            if replays.setdefault(variant, replay) != replay:
                raise RuntimeError(f"Non-repeatable {variant} at {label}")
            expected = signature
            return row["seconds"]

        if args.shadow:
            run("shadow", "shadow")
            report = read(root / "shadow/shadow.json")
            print("Teacher within limits", report["bounded"], "top changes", report["top_changes"], flush=True)
            if not report["bounded"]:
                raise RuntimeError("Teacher arithmetic exceeds the D20 trial limits")
        for i in range(args.pairs):
            order = ("direct", "cache") if i % 2 == 0 else ("cache", "direct")
            blocks.append({name: run(f"{i+1}-{name}", name) for name in order})
            timing = {k: paired_times([(b["direct"][k], b["cache"][k]) for b in blocks])
                      for k in ("iterate", "dispatch", "update")}
            runner.write_json(root / "timing.json", timing)
            print(i+1, "iteration ratio", timing["iterate"]["median"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--shadow", action="store_true", help="Check teacher errors in a separate untimed arm")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.set_defaults(iteration_only=True)
    args = parser.parse_args()
    if args.workers < 1 or args.pairs < 0 or (not args.pairs and not args.shadow):
        parser.error("Use positive workers and request pairs or a shadow pass")
    for key in ("input", "reference"):
        path = getattr(args, key).resolve(strict=True)
        if not path.is_relative_to(OUTPUT):
            parser.error("Use private performance inputs")
        setattr(args, key, path)
    root = new_run(args.run_id)
    with patch.dict(os.environ, runner.environment(root)), patch.object(tempfile, "tempdir", str(root)):
        compare(root, args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
