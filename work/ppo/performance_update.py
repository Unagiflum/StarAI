"""Private PPO learner diagnostics. Keep synchronized profiles separate from Learn timings."""

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from functools import partial
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import runpy
import sys
import tempfile
import textwrap
from time import perf_counter
from unittest.mock import patch

from work.ppo import performance_learn as learn
from work.ppo.performance_checkpoint import manifest_for, synchronize
from work.ppo.performance_compare import spawn
from work.ppo.probe_environment import OUTPUT, digest, new_run
from work.ppo.training_performance import environment, workers_for, write_json


@contextmanager
def observe_lines(function, markers, observe):
    """Observe just the update's own lines, leaving Torch and the rest of Python untraced."""
    source, first = inspect.getsourcelines(function)
    sites = {}
    for prefix, name in markers.items():
        line, = (i for i, text in enumerate(source, first) if text.lstrip().startswith(prefix))
        sites[line] = name

    def visit(code, line):
        if line in sites:
            observe(sites[line], sys._getframe(1))

    monitor = sys.monitoring
    tool = monitor.PROFILER_ID
    monitor.use_tool_id(tool, "PPO update")
    try:
        monitor.register_callback(tool, monitor.events.LINE, visit)
        monitor.set_local_events(tool, function.__code__, monitor.events.LINE)
        yield
    finally:
        monitor.set_local_events(tool, function.__code__, 0)
        monitor.register_callback(tool, monitor.events.LINE, None)
        monitor.free_tool_id(tool)


STAGES = {
    "inputs =": "assembly", "count =": "old_policy_and_critic",
    "advantage =": "advantages", "returns =": "normalization_and_keep",
    "order =": "minibatching", "standardized =": "minibatching",
    "predicted =": "critic", "if stopped:": "policy",
    "cache = self._teacher_cache": "teacher", "kls =": "minibatching",
    "teacher_log =": "teacher", "distance =": "policy",
    "kls.append(": "kl", "lives =": "statistics",
}


def profile_update(update, model, fights, iteration, path):
    """Exclusive wall times. Charge explicit transfers to their own buckets once."""
    seconds, calls, sizes = Counter(), Counter(), Counter()
    current = "setup"
    device = model.device
    tensor = model.torch.Tensor

    def start(name, frame=None):
        nonlocal current, before
        synchronize(device)
        now = perf_counter()
        seconds[current] += now - before
        calls[name] += 1
        current, before = name, now

    def transfer(method, name):
        def measured(value, *args, **kwargs):
            # Ignore the optimizer's internal dtype conversions.
            if sys._getframe(1).f_code not in (update.__code__, model._final_values.__code__):
                return method(value, *args, **kwargs)
            previous = current
            start(name)
            out = method(value, *args, **kwargs)
            start(previous)
            if out.device != value.device:
                sizes[name] += value.numel() * value.element_size()
            return out
        return measured

    with (observe_lines(update, STAGES, start),
          patch.object(tensor, "to", transfer(tensor.to, "to_device")),
          patch.object(tensor, "cpu", transfer(tensor.cpu, "to_host"))):
        synchronize(device)
        before = perf_counter()
        result = update(model, fights, iteration)
        start("done")
    if set(STAGES.values()) - seconds.keys() or calls["advantages"] != 1 or not calls["teacher"]:
        raise RuntimeError("Incomplete post-warmup profile")
    write_json(path, dict(seconds=seconds, bytes=sizes, critic_steps=calls["critic"], policy_steps=calls["kl"]))
    return result


def profile(run, args):
    from src.training.ppo import learner, trainer

    update = learner.PPOLearner.update

    def measured(model, fights, iteration):
        if len(fights) != trainer.FIGHTS_PER_ITERATION:  # Leave the small warmup untouched.
            return update(model, fights, iteration)
        return profile_update(update, model, fights, iteration, run / "profile.json")

    with patch.object(learner.PPOLearner, "update", measured):
        learn.benchmark(run, args)
    print(learn.read(run / "profile.json"), flush=True)


def cached_update(root):
    """Change only the frozen teacher in a private copy of the current update."""
    from src.training.ppo import learner

    source = textwrap.dedent(inspect.getsource(learner.PPOLearner.update))
    gate = "self._can_cache_teacher(inputs)"
    teacher = """                with torch.no_grad():
                    teacher_log = (cache[rows] if cache is not None and len(rows) == MINIBATCH
                                   else functional.log_softmax(teacher(batch), 1))"""
    if source.count(gate) != 1 or source.count(teacher) != 1:
        raise RuntimeError("Review teacher experiment against the current update")
    # Preserve the old cross-shape experiment independently of the guarded
    # full-batch implementation in production.
    source = source.replace(gate, "False")
    # At zero weight the production learner visits only the final batch.
    # That leaves the cache incomplete. Keep its diagnostic read direct.
    source = source.replace(teacher, """                if not stray or epoch == 0:
                    with torch.no_grad():
                        teacher_log = functional.log_softmax(teacher(batch), 1)
                    if stray:
                        if cache is None:
                            cache = teacher_log.new_empty((count, teacher_log.shape[1]))
                        cache[rows] = teacher_log
                else:
                    teacher_log = cache[rows]""")
    path = root / "cached_update.py"
    path.write_text("from __future__ import annotations\n" + source, encoding="utf-8")
    return runpy.run_path(str(path), init_globals=vars(learner))["update"]


class TeacherErrors:
    """Compare each read with a fresh teacher call in the same minibatch."""

    def __init__(self):
        self.first = None
        self.sizes = {}
        self.errors = []
        self.by_size = Counter()

    def compare(self, model, local, batch):
        import numpy as np

        with model.torch.no_grad():
            logits = model.teacher.logits_from_standardized(local["standardized"])
            original = model.torch.nn.functional.log_softmax(logits, 1)
        rows = local["rows"].cpu().tolist()
        error = (local["teacher_log"] - original).cpu().numpy()
        self.errors.append(error)
        changed = np.count_nonzero(error, axis=1)
        for sample, count in zip(rows, changed, strict=True):
            first = self.sizes.setdefault(sample, len(rows))
            if count:
                self.by_size[f"{first}->{len(rows)}"] += int(count)
        if self.first is None and changed.any():
            row, action = (int(a[0]) for a in error.nonzero())
            sample = rows[row]
            self.first = dict(batch=batch, sample=sample, action=action, row=row,
                              first_size=self.sizes[sample], size=len(rows),
                              expected=float(original[row, action]), actual=float(local["teacher_log"][row, action]))

    def summary(self):
        import numpy as np

        if not self.errors:
            return {}
        diff = np.concatenate(self.errors).astype(np.float64)
        return dict(values=diff.size, changed=int(np.count_nonzero(diff)), first=self.first, by_size=self.by_size,
                    maximum=float(abs(diff).max()), p99=float(np.percentile(abs(diff), 99)),
                    rms=float(np.sqrt(np.mean(diff * diff))), bias=float(diff.mean()))


def trace_update(model, fights, iteration, *, update, trace, errors=None):
    """Hash actual inputs, shuffles, teacher penalties, losses and unclipped gradients."""
    from work.ppo.performance_inputs import identity
    from work.ppo.performance_learning import canonical

    def checksum(value):
        return identity(canonical(value))

    steps = []
    shadow = TeacherErrors() if errors is not None else None
    item = dict(iteration=iteration, batches=steps)
    trace.append(item)

    def capture(name, frame):
        local = frame.f_locals
        if name == "inputs":
            item["inputs"] = {k: checksum(local[k]) for k in (
                "inputs", "actions", "old_log_prob", "values", "final_values", "advantage", "returns",
                "normalized", "keep", "stray", "gamma", "own_loss")}
        elif name == "critic":
            steps.append(dict(rows=checksum(local["rows"]), critic_loss=float(local["critic_loss"].detach()),
                              critic_grad=checksum([p.grad for p in model.critic.parameters()])))
        elif name == "policy":
            if local["stray"] or local["rows"] is local["batches"][-1]:
                steps[-1].update(teacher=checksum(local["teacher_log"]),
                                 distance=float(local["distance"].detach()))
                if shadow is not None:
                    shadow.compare(model, local, len(steps))
            steps[-1].update(policy_loss=float(local["loss"].detach()),
                             policy_grad=checksum([p.grad for p in model.policy.parameters()]))
        elif name == "kl":
            steps[-1]["kl"] = local["approximate_kl"]

    markers = {"policy_updated = False": "inputs", "torch.nn.utils.clip_grad_norm_(self.critic": "critic",
               "torch.nn.utils.clip_grad_norm_(self.policy": "policy", "stopped = stopped or": "kl"}
    with observe_lines(update, markers, capture):
        result = update(model, fights, iteration)
    if "inputs" not in item or not steps or (result.policy_updated and not any("kl" in step for step in steps)):
        raise RuntimeError("Missing PPO diagnostics")
    if shadow is not None:
        errors.append(dict(iteration=iteration, **shadow.summary()))
    return result


def reference_manifest(root, args):
    from src.training.ppo import trainer
    from work.ppo.performance_learning import OPPONENTS

    reference = learn.read(args.reference / "manifest.json")
    with patch.object(trainer, "SHIP_TYPE_CATALOG_ORDER", OPPONENTS):
        manifest = manifest_for(root, args, "updates")
    if reference["panel"] != "phase6" or reference["device"] != args.device:
        raise ValueError("Use the matching phase 6 reference")
    manifest.update(workload=reference["workload"], pilots=reference["pilots"],
                    reference=digest(args.reference / "checkpoint.json"),
                    expected=digest(args.reference / "continuous/result.json"))
    return manifest


def replay(root, args, variant):
    """Regenerate phase 6 samples on both sides of a real policy update."""
    from src.training.ppo import learner, trainer
    from work.ppo.performance_inputs import identity
    from work.ppo.performance_learning import OPPONENTS, FRAMES, RecordedPool, snapshot
    from work.ppo.performance_replay import difference

    with patch.object(tempfile, "tempdir", str(root)):
        manifest = reference_manifest(root, args)
        checkpoint = learn.read(args.reference / "checkpoint.json")
        expected = learn.read(args.reference / "continuous/result.json")
        tree = root / "training"
        learn.restore(args.reference / "continuous/checkpoint", tree, checkpoint["files"])
        update = learner.PPOLearner.update if variant == "control" else cached_update(root)
        manifest.update(variant=variant,
                        implementation=digest(Path(inspect.getfile(update))), jobs=checkpoint["ready"])
        write_json(root / "manifest.json", manifest)
        trace, results, errors = [], {}, []
        with (patch.object(trainer, "SHIP_TYPE_CATALOG_ORDER", OPPONENTS),
              learn.training(root, tree, args.device) as session,
              workers_for(root / "workers", args.workers) as pool):
            session.fight_frames = FRAMES
            if snapshot(session) != checkpoint["ready"]:
                raise RuntimeError("Different saved learner")
            measured = partial(trace_update, session.learner, update=update, trace=trace,
                               errors=errors if variant == "cache" else None)
            with patch.object(session.learner, "update", measured):
                for name in ("policy", "next"):
                    observed = RecordedPool(pool)
                    stats = session.iterate(observed, check=name == "policy")
                    result = dict(jobs=observed.rows, stats=asdict(stats), state=snapshot(session))
                    write_json(root / f"{name}.json", result)
                    delta = difference(expected[name], learn.read(root / f"{name}.json"))
                    results[name] = dict(digest=identity(result), delta=delta)
                    if delta and variant == "control":
                        raise RuntimeError(f"Reference {name} changed: {delta}")
                    if args.pairs and variant == "control" and name == "policy":
                        (root / "fights.pkl").write_bytes(pickle.dumps(observed.fights))
        if trainer.game_changed():
            raise RuntimeError("Game changed during replay")
        write_json(root / "trace.json", trace)
        write_json(root / "teacher_errors.json", errors)
        write_json(root / "result.json", results)


def fixed(root, args, variant, checksum):
    """Time only the first update, using the current run's verified flights."""
    from src.training.ppo import learner
    from work.ppo.performance_learning import time_update

    with patch.object(tempfile, "tempdir", str(root)):
        manifest = reference_manifest(root, args)
        directory = root.parent / "continuous"
        if digest(directory / "fights.pkl") != checksum:
            raise RuntimeError("Fixed replay samples changed")
        update = learner.PPOLearner.update if variant == "control" else cached_update(root)
        manifest.update(variant=variant, fights=checksum, implementation=digest(Path(inspect.getfile(update))))
        write_json(root / "manifest.json", manifest)
        with patch.object(learner.PPOLearner, "update", update):
            result = time_update(root, variant, args, learner.torch_backend.require_torch())
        write_json(root / "result.json", result)


def screen(run, args, log):
    """Alternate AB/BA. An inexact trial must still reproduce its own trace."""
    from work.ppo.performance_learning import paired_times

    directory = run / "continuous"
    checkpoint = learn.read(args.reference / "checkpoint.json")
    learn.restore(args.reference / "continuous/checkpoint", directory / "checkpoint", checkpoint["files"])
    (run / "control/fights.pkl").rename(directory / "fights.pkl")
    checksum = digest(directory / "fights.pkl")
    pairs = []
    for i in range(args.pairs):
        block = {}
        for variant in (("control", "cache") if i % 2 == 0 else ("cache", "control")):
            root = run / f"{i+1}-{variant}"
            spawn(root, fixed, args, variant, checksum)
            expected = learn.read(run / variant / "policy.json")
            source = learn.read(run / variant / "manifest.json")
            info = learn.read(root / "manifest.json")
            result = learn.read(root / "result.json")
            if (any(info[k] != source[k] for k in ("source", "implementation", "runtime", "hardware", "reference"))
                    or result["stats"] != expected["stats"]
                    or any(expected["state"][k] != v for k, v in result["hashes"].items())):
                raise RuntimeError(f"{root.name} did not repeat its own update")
            row = dict(pair=i + 1, variant=variant, manifest=digest(root / "manifest.json"), **result)
            log.write(json.dumps(row) + "\n")
            log.flush()
            block[variant] = result["seconds"]
        pairs.append((block["control"], block["cache"]))
    timing = paired_times(pairs)
    write_json(run / "timing.json", timing)
    return timing


def verify(run, args):
    from work.ppo.performance_inputs import identity
    from work.ppo.performance_replay import difference

    manifest = reference_manifest(run, args)
    manifest["pairs"] = args.pairs
    write_json(run / "manifest.json", manifest)
    manifest = learn.read(run / "manifest.json")
    lines = [f"# {args.device} update replay", ""]
    traces, results = {}, {}
    with (run / "runs.jsonl").open("x", encoding="utf-8") as log:
        for variant in ("control", "cache"):
            root = run / variant
            spawn(root, replay, args, variant)
            info = learn.read(root / "manifest.json")
            for key in ("source", "game_and_assets", "hardware", "runtime", "reference", "expected", "workload"):
                if info[key] != manifest[key]:
                    raise RuntimeError(f"Changed {key} in {variant}")
            trace = learn.read(root / "trace.json")
            traces[variant] = trace
            results[variant] = learn.read(root / "result.json")
            row = dict(variant=variant, manifest=digest(root / "manifest.json"), trace=identity(trace),
                       results=results[variant])
            log.write(json.dumps(row) + "\n")
            lines.append(f"- {variant} trace {row['trace']}, steps {[len(t['batches']) for t in trace]}.")
    delta = (difference(traces["control"], traces["cache"]) or difference(results["control"], results["cache"]))
    write_json(run / "difference.json", delta)
    lines.append(f"\nFirst difference {delta}.")
    if args.pairs:
        with (run / "runs.jsonl").open("a", encoding="utf-8") as log:
            timing = screen(run, args, log)
        lines.append(f"\nFixed update seconds {timing['pairs']}. Median ratio {timing['median']:.4f}.")
    (run / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(*lines, sep="\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    panel = parser.add_mutually_exclusive_group(required=True)
    panel.add_argument("--input", type=Path, help="Profile a prepared 300-fight Learn iteration")
    panel.add_argument("--verify", action="store_true", help="Compare two steps from the phase 6 checkpoint")
    parser.add_argument("--pairs", type=int, default=0, help="Also time fixed updates after --verify")
    parser.add_argument("--reference", type=Path, required=True)
    parser.set_defaults(iteration_only=True)
    args = parser.parse_args()
    for key in ("input", "reference"):
        if not getattr(args, key):
            continue
        path = getattr(args, key).resolve(strict=True)
        if not path.is_relative_to(OUTPUT):
            parser.error("Use private performance inputs")
        setattr(args, key, path)
    if args.workers < 1:
        parser.error("Positive worker count required")
    if args.pairs < 0 or (args.pairs and not args.verify):
        parser.error("Use nonnegative pairs with --verify")
    run = new_run(args.run_id)
    with patch.dict(os.environ, environment(run)), patch.object(tempfile, "tempdir", str(run)):
        if args.verify:
            verify(run, args)
        else:
            profile(run, args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
