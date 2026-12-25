"""Isolated CUDA screen on frozen production samples. Requires a confirmed pause."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from unittest.mock import patch

from .bf16_math import MODES, mode
from .gpu_investigation import load_fights, setup
from .gpu_variants import orders, paired_results
from .native_combat import directory, start


def gradient_error(reference, candidate):
    import numpy as np
    from .gpu_audit import errors

    result = errors(reference, candidate)
    a, b = reference.astype(np.float64).ravel(), candidate.astype(np.float64).ravel()
    result.update(relative_norm=float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-30)),
                  cosine=float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30)))
    return result


def signature(model, stats):
    from .performance_learning import learner_hashes
    state = model.state_dict()
    steps = {}
    for key in ("policy_optimizer", "critic_optimizer"):
        # Adam creates state lazily. Policy warmup has no policy step yet.
        counts = {int(s["step"]) for s in state[key]["state"].values()}
        if not counts and key == "policy_optimizer" and not stats.policy_updated:
            counts = {0}
        steps[key], = counts
    return dict(hashes=learner_hashes(state), stats=asdict(stats), steps=steps)


def audit(model, fights, step, arm, baseline):
    """Capture the first training minibatch at identical weights and the real clipped gradients."""
    import torch
    from src.training.ppo import learner
    from .gpu_audit import compare, errors
    from .performance_update import observe_lines

    first = {}
    probe = []
    seen = []
    teacher_errors = []

    def collect(name, frame):
        data = frame.f_locals
        if name == "teacher":
            cached = data["cache"] is not None and len(data["rows"]) == learner.MINIBATCH
            seen.append(cached)
            if arm == "control":
                with torch.no_grad():
                    expected = data["teacher"](data["batch"]).log_softmax(1)
                    teacher_errors.append(torch.count_nonzero(
                        expected.view(torch.int32) != data["teacher_log"].view(torch.int32)))
            return
        if name in first:
            return
        network = getattr(model, name)
        first[name] = torch.cat([p.grad.detach().flatten() for p in network.parameters()]).cpu().numpy()
        if name == "critic":
            probe.append(data["standardized"].detach())
            first["predicted"] = data["predicted"].detach().cpu().numpy()
            first["advantages"] = data["advantage"].copy()
        else:
            for key in ("log_prob_all", "teacher_log", "old_log_prob", "ratio"):
                first[key] = data[key].detach().cpu().numpy()

    markers = {"distance =": "teacher", "self.policy_optimizer.step()": "policy",
               "self.critic_optimizer.step()": "critic"}
    with observe_lines(model.update.__func__, markers, collect), mode(model, arm):
        stats = model.update(fights, step)
    if arm == "control":
        if not any(seen) or sum(torch.stack(teacher_errors).tolist()):
            raise AssertionError(f"Teacher cache hits {sum(seen)}, differing scores {sum(teacher_errors)}")
        baseline.update(first)
    diff = {k: gradient_error(baseline[k], x) if k in ("critic", "policy") else errors(baseline[k], x)
            for k, x in first.items()}
    if arm in ("critic", "backward", "split"):
        if any(d["changed"] for key, d in diff.items() if key not in ("critic", "policy")):
            raise AssertionError(f"Changed forward pass in {arm}")
    # At deployment every mode exports float32 weights. Re-evaluate each on
    # exactly the same first minibatch after all optimizer steps have run.
    with torch.no_grad():
        after = {name: getattr(model, name).logits_from_standardized(probe[0]).log_softmax(1)
                 for name in ("policy", "teacher")}
        after["critic"] = model.critic(probe[0])
    if arm == "control":
        baseline["after"] = after
    return dict(signature=signature(model, stats), differences=diff, cache_hits=sum(seen),
                deployed=compare(baseline["after"], after))


def screen(root, source, session, rounds, replay):
    import torch
    from src.training.ppo import identity
    from .native_combat.window import append, write
    from .performance_checkpoint import timer
    from .performance_learning import learner_hashes

    model = session.learner
    fights = load_fights(source)
    starting = deepcopy(model.state_dict())
    hashes = learner_hashes(starting)
    expected = json.loads((source / "control.json").read_text())
    if replay:
        previous = json.loads((replay / "signatures.json").read_text())
    else:
        previous = {}
    signatures = {}

    def restore():
        model.load_state_dict(deepcopy(starting))
        for optimizer in (model.policy_optimizer, model.critic_optimizer):
            optimizer.zero_grad(set_to_none=True)
        if learner_hashes(model.state_dict()) != hashes:
            raise AssertionError("Restoration failed")

    def verify(arm, result):
        if arm in ("control", "direct") and any(result[k] != expected[k] for k in ("stats", "hashes")):
            raise AssertionError("Mismatch with archived direct control")
        if previous and previous[arm] != result:
            raise AssertionError(f"Different replay for {arm}")
        if signatures.setdefault(arm, result) != result:
            raise AssertionError(f"Inconsistent state for {arm}")

    if replay:
        baseline = {}
        report = {}
        for arm in MODES:
            restore()
            result = audit(model, fights, session.iteration, arm, baseline)
            verify(arm, result["signature"])
            report[arm] = result
            write(root / "audit.json", report)
            print("Checked", arm, result["cache_hits"], flush=True)
    else:
        rows = []
        for pair, order in orders(list(MODES), rounds):
            for arm in order:
                restore()
                row = dict(pair=pair, arm=arm, before=torch.cuda.memory_allocated())
                torch.cuda.reset_peak_memory_stats()
                with mode(model, arm), timer(row, "seconds", "cuda"):
                    stats = model.update(fights, session.iteration)
                row["peak"] = torch.cuda.max_memory_allocated()
                row["after"] = torch.cuda.memory_allocated()
                verify(arm, signature(model, stats))
                append(root / "trials.jsonl", row)
                rows.append(row)
                print(pair, arm, round(row["seconds"], 3), round(stats.approximate_kl, 6), flush=True)
        write(root / "signatures.json", signatures)
        write(root / "summary.json", paired_results(rows))
    identity.require_current()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-paused", action="store_true", required=True)
    parser.add_argument("--source", default="ac17e36d3e95")
    parser.add_argument("--rounds", type=int, default=4)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--replay", help="Untimed audit against a completed trial")
    group.add_argument("--turn", choices=("control", "direct"))
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Need at least one measured round")
    root = start()
    print(root.name, flush=True)
    source = directory(args.source)
    manifest = json.loads((source / "manifest.json").read_text())
    if args.turn:
        from src.training.ppo import learner
        from .native_turn_benchmark import benchmark
        if args.turn == "direct":
            with patch.object(learner.PPOLearner, "_can_cache_teacher", lambda self, inputs: False):
                benchmark(root, manifest["checkpoint"])
        else:
            benchmark(root, manifest["checkpoint"])
        return

    replay = directory(args.replay) if args.replay else None
    with setup(root, manifest["checkpoint"]) as (session, _):
        current = json.loads((root / "manifest.json").read_text())
        # The production learner changed since the samples were collected.
        # Verify the original record hashes and direct results independently.
        for key in ("checkpoint", "files", "runtime", "plan", "workers"):
            if manifest[key] != current[key]:
                raise ValueError(key)
        if replay:
            previous = json.loads((replay / "manifest.json").read_text())
            for key in ("game", "plan", "files", "runtime"):
                if previous[key] != current[key]:
                    raise ValueError(key)
        screen(root, source, session, args.rounds, replay)


if __name__ == "__main__":
    main()
