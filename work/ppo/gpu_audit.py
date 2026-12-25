"""Untimed numerical audit of a private learner experiment. No pilot repository writes."""
import argparse
from copy import deepcopy
from dataclasses import asdict
from contextlib import nullcontext
import json

import numpy as np

from .native_combat import directory, start


def errors(reference, trial, *, relative=True):
    if not (np.isfinite(reference).all() and np.isfinite(trial).all()):
        raise ValueError("Non-finite result")
    diff = trial.astype(np.float64) - reference
    magnitude = abs(diff)
    limit = 1e-5 + 1e-5 * abs(reference) if relative else 1e-5
    return dict(n=diff.size, changed=int(np.count_nonzero(diff)), max=float(magnitude.max()),
                p99=float(np.percentile(magnitude, 99)), rms=float(np.mean(diff**2)**.5),
                bias=float(diff.mean()), violations=int(np.count_nonzero(magnitude > limit)))


def compare(reference, candidate):
    out = {}
    for name in ("policy", "teacher"):
        log, other = reference[name], candidate[name]
        p, q = log.exp().cpu().numpy(), other.exp().cpu().numpy()
        a, b = log.cpu().numpy(), other.cpu().numpy()
        top = a.argmax(1)
        flips = np.flatnonzero(top != b.argmax(1))
        margins = a[flips, top[flips]] - a[flips, b[flips].argmax(1)]
        out[name] = dict(log=errors(a, b), prob=errors(p, q, relative=False),
                         action_bias=float(abs((q.astype(np.float64) - p).mean(0)).max()),
                         changed_top=len(flips), largest_margin=float(margins.max(initial=0)))
    out["critic"] = errors(reference["critic"].cpu().numpy(), candidate["critic"].cpu().numpy())
    return out


def verify(root, trials, model, fights, step):
    import torch
    from src.training.ppo import learner
    from .gpu_variants import make_method, precision
    from .native_combat.window import write
    from .performance_update import observe_lines
    from .performance_learning import learner_hashes

    expected = json.loads((trials / "signatures.json").read_text())
    if "control" not in expected:
        raise ValueError("A control is required for gradient comparison")
    state = deepcopy(model.state_dict())
    x = torch.from_numpy(np.concatenate([f.observations for f in fights])).cuda()
    keep = torch.from_numpy(learner.trainable_samples(fights)).cuda()
    generator = torch.Generator(device="cuda").manual_seed(learner.stream_seed("minibatches", model.seed, step))
    indices = keep[torch.randperm(len(keep), device="cuda", generator=generator)]
    x = x[indices[:learner.MINIBATCH]].float()
    reference = {}
    baseline = {}
    summary = {}
    stream = torch.cuda.Stream()
    for arm in sorted(expected, key=lambda name: name != "control"):
        model.load_state_dict(deepcopy(state))
        model.critic_optimizer.zero_grad(set_to_none=True)
        model.policy_optimizer.zero_grad(set_to_none=True)
        method = make_method(root, learner, arm)
        with precision(torch, arm), torch.no_grad():
            inputs = {name: getattr(model, name).logits_from_standardized(x).log_softmax(1)
                      for name in ("policy", "teacher")}
            inputs["critic"] = model.critic(x)
            if arm == "control":
                reference = inputs
            differences = compare(reference, inputs)

        batches = []
        mismatches = []

        def check_teacher(name, frame):
            local = frame.f_locals
            with torch.no_grad():
                original = local["teacher"](local["batch"]).log_softmax(1)
                mismatches.append(torch.count_nonzero(original.view(torch.int32) !=
                                                       local["teacher_log"].view(torch.int32)))

        def collect(optimizer, args, kwargs):
            # Capture the gradient actually consumed by Adam. In particular,
            # this observes every replay, not just the call that built the graph.
            number = len(batches)
            grads = [p.grad.detach().view(torch.int32) for g in optimizer.param_groups for p in g["params"]]
            if arm == "control":
                baseline[number] = [g.clone() for g in grads]
            if number not in baseline:
                batches.append(torch.ones((), dtype=torch.int64, device="cuda"))
            else:
                batches.append(sum(torch.count_nonzero(a != b)
                                   for a, b in zip(grads, baseline[number], strict=True)))

        monitor = (observe_lines(method, {"distance =": "teacher"}, check_teacher) if arm == "cache"
                   else nullcontext())
        torch.cuda.synchronize()
        with (monitor, precision(torch, arm), torch.cuda.stream(stream),
              model.policy_optimizer.register_step_pre_hook(collect),
              model.critic_optimizer.register_step_pre_hook(collect)):
            result = method(model, fights, step)
        torch.cuda.synchronize()
        replay = dict(stats=asdict(result), hashes=learner_hashes(model.state_dict()))
        if replay != expected[arm]:
            raise ValueError(f"Fresh-process drift or changed by instrumentation: {arm}")
        diffs = torch.stack(batches).tolist()
        check = dict(direct=differences, optimizer_steps=len(batches),
                     changed_grad_steps=sum(v != 0 for v in diffs), changed_grad_elements=sum(diffs),
                     teacher_batches=len(mismatches),
                     teacher_differences=sum(torch.stack(mismatches).tolist()) if mismatches else None)
        summary[arm] = check
        write(root / "audit.json", summary)
        print(arm, check["changed_grad_steps"], check["teacher_differences"], flush=True)
        if arm == "cache" and replay["stats"]["policy_updated"] and not mismatches:
            raise ValueError("Incomplete teacher observations")
        if arm in ("cache", "graph") and (
            check["changed_grad_steps"] or check["teacher_differences"] or replay != expected["control"]
        ):
            raise AssertionError(arm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--trials", required=True)
    args = parser.parse_args()
    root = start()
    print(root.name, flush=True)
    from .gpu_investigation import setup, load_fights
    source, trials = directory(args.source), directory(args.trials)
    manifest = json.loads((source / "manifest.json").read_text())
    with setup(root, manifest["checkpoint"]) as (training, _):
        current = json.loads((root / "manifest.json").read_text())
        for key in ("plan", "game", "files", "runtime"):
            if current[key] != manifest[key]:
                raise ValueError(key)
        verify(root, trials, training.learner, load_fights(source), training.iteration)


if __name__ == "__main__":
    main()
