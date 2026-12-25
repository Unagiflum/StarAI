"""Process-local GPU experiments. Nothing in src imports this module."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
import inspect
import json
import textwrap
from unittest.mock import patch


@contextmanager
def precision(torch, arm):
    # The forward wrappers stop reduced precision at the network output,
    # before orientation averaging, log-softmax, entropy, KL and MSE.
    if arm == "tf32":
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("high")
        try:
            yield
        finally:
            torch.set_float32_matmul_precision(previous)
    elif arm == "bf16":
        original = torch.nn.Sequential.forward

        def network(module, inputs):
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                result = original(module, inputs)
            return result.float()

        with patch.object(torch.nn.Sequential, "forward", network):
            yield
    else:
        yield


class CapturedStep:
    """Graph forward, backward and clipping for both disjoint networks.

    Adam stays eager so its host step counter and arithmetic do not change.
    A short eager batch can replace .grad. Restore the captured buffers on
    each replay. The graph lives only through its owning PPO update.
    """

    def __init__(self, model):
        self.model = model
        self.params = list(model.critic.parameters()) + list(model.policy.parameters())
        self.graph = None
        self.warm = 0
        self.calls = 0

    def ready(self):
        self.warm += 1
        return self.warm > 3

    def run(self, compute, rows):
        torch = self.model.torch
        if self.graph is None:
            self.static = torch.empty_like(rows)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.kl, self.distance = compute(self.static)
            self.grads = [p.grad for p in self.params]
        else:
            for param, grad in zip(self.params, self.grads, strict=True):
                param.grad = grad
        self.static.copy_(rows)
        self.graph.replay()
        self.calls += 1
        self.model.critic_optimizer.step()
        self.model.policy_optimizer.step()
        return self.kl.clone(), self.distance.clone()


def variant_source(update, arm):
    """Build private variants from the current method. Reject changed anchors."""
    source = textwrap.dedent(inspect.getsource(update))

    def change(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"Review changed PPO source at {old!r}")
        source = source.replace(old, new)

    loop = "    for _ in range(EPOCHS):"
    if arm == "cache":
        # A short minibatch gets its own direct evaluation every epoch. For
        # use in later full batches, also evaluate its rows at full shape.
        change(loop, """    cache = None
    for epoch in range(EPOCHS):""")
        change("                    teacher_log = functional.log_softmax(teacher(batch), 1)", """                    if epoch == 0 or len(rows) != MINIBATCH or not stray:
                        teacher_log = functional.log_softmax(teacher(batch), 1)
                        if epoch == 0 and stray:
                            if cache is None:
                                cache = teacher_log.new_empty((count, teacher_log.shape[1]))
                            if len(rows) == MINIBATCH:
                                cache[rows] = teacher_log
                            elif count >= MINIBATCH:
                                padded = inputs[:MINIBATCH].to(dtype=torch.float32, copy=True)
                                padded[:len(rows)] = standardized
                                full = self.critic.pair(padded) if paired else padded
                                cache[rows] = functional.log_softmax(teacher(full), 1)[:len(rows)]
                    else:
                        teacher_log = cache[rows]""")
    elif arm == "graph":
        first = source.index("            standardized = inputs[rows]")
        end = source.index("            self.policy_optimizer.step()", first)
        body = source[first:end].replace("            self.critic_optimizer.step()\n", "")
        body = body.replace("            if stopped:\n                continue\n", "")
        body = body.replace("if stray or rows is batches[-1]:", "if stray:")
        if "continue" in body or ".step()" in body:
            raise ValueError("Unexpected step in graph")
        body = textwrap.indent(textwrap.dedent(body), "        ")
        change(loop, """    captured = CapturedStep(self)

    def compute(rows):
""" + body + """        return (ratio.detach() - 1 - log_ratio.detach()).mean(), distance.detach()

""" + loop)
        change("        for rows in batches:", """        for rows in batches:
            if not stopped and stray and len(rows) == MINIBATCH and captured.ready():
                kl, distance = captured.run(compute, rows)
                kls.append(kl)
                policy_updated = True
                continue""")
        change("    lives = int(sum(", """    self.graph_calls = captured.calls
    lives = int(sum(""")
    else:
        raise ValueError(arm)
    return "from __future__ import annotations\n" + source


def make_method(root, learner, arm):
    if arm in ("control", "bf16", "tf32"):
        return learner.PPOLearner.update
    code = variant_source(learner.PPOLearner.update, arm)
    path = root / f"{arm}_update.py"
    path.write_text(code, encoding="utf8")
    namespace = dict(vars(learner), CapturedStep=CapturedStep)
    exec(compile(code, str(path), "exec"), namespace)
    return namespace["update"]


def orders(arms, rounds):
    """Warm first, then reverse alternate orders. Balanced position over each two rounds."""
    yield 0, list(arms)
    for i in range(rounds):
        shift = (i // 2) % len(arms)
        order = arms[shift:] + arms[:shift]
        yield i + 1, order[::-1] if i % 2 == 0 else order


def paired_results(rows):
    """Summarize complete arms. Exclude warmup and resample whole rounds."""
    from itertools import product

    import numpy as np

    times = {}
    for row in rows:
        if row["pair"]:
            times.setdefault(row["arm"], {})[row["pair"]] = row["seconds"]
    control = times["control"]
    n = len(control)
    if n <= 6:
        draws = np.array(list(product(range(n), repeat=n)))
    else:
        draws = np.random.default_rng(131700).integers(n, size=(10000, n))
    reference = np.array(list(control.values()))[draws].sum(1)
    results = {}
    for arm, samples in times.items():
        if samples.keys() != control.keys():
            continue
        values = np.array([samples[pair] for pair in control])
        ratios = reference / values[draws].sum(1)
        limits = np.quantile(ratios, [.025, .975], method="nearest")
        results[arm] = dict(rounds=n, seconds=float(values.mean()), speedup=sum(control.values()) / sum(samples.values()),
                            interval=limits.tolist())
    return results


def benchmark(root, source, session, fights, arms, rounds):
    import torch
    from src.training.ppo import learner, identity
    from .performance_learning import learner_hashes
    from .performance_checkpoint import timer
    from .native_combat.window import write, append

    control = json.loads((source / "control.json").read_text())
    methods = {arm: make_method(root, learner, arm) for arm in arms}
    model = session.learner
    initial = deepcopy(model.state_dict())
    original_hashes = learner_hashes(initial)
    stream = torch.cuda.Stream()
    signatures = {}
    failed = set()
    print("Restored", len(fights), sum(map(len, fights)), flush=True)
    for pair, order in orders(arms, rounds):
        for arm in order:
            if arm in failed:
                continue
            model.load_state_dict(deepcopy(initial))
            model.policy_optimizer.zero_grad(set_to_none=True)
            model.critic_optimizer.zero_grad(set_to_none=True)
            model.graph_calls = 0
            if learner_hashes(model.state_dict()) != original_hashes:
                raise ValueError("Optimizer or weights not restored")
            row = dict(pair=pair, arm=arm)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            try:
                with precision(torch, arm), torch.cuda.stream(stream):
                    with timer(row, "seconds", "cuda"):
                        result = methods[arm](model, fights, session.iteration)
            except RuntimeError as error:
                if arm == "control":
                    raise
                print("FAILED", arm, str(error)[:800], flush=True)
                append(root / "errors.jsonl", dict(**row, error=str(error)))
                failed.add(arm)
                continue
            row.update(peak=torch.cuda.max_memory_allocated(), graph_calls=model.graph_calls)
            if arm == "graph" and not model.graph_calls:
                raise AssertionError("No graph replay")
            state = model.state_dict()
            stats = asdict(result)
            hashes = learner_hashes(state)
            signature = dict(stats=stats, hashes=hashes)
            if arm == "control" and signature != control:
                raise ValueError("Control drift")
            if signatures.setdefault(arm, signature) != signature:
                raise ValueError(f"{arm} replay drift")
            row.update(**signature, exact=signature == control, steps=int(next(iter(
                state["policy_optimizer"]["state"].values()))["step"]))
            if not pair:
                model.pilot().save(root / (arm + ".npz"))
                torch.save(state, root / (arm + ".pth"))
            append(root / "trials.jsonl", row)
            print(pair, arm, round(row["seconds"], 4), "exact", row["exact"],
                  "steps", row["steps"], "graph", row["graph_calls"], flush=True)
    write(root / "signatures.json", signatures)
    rows = (json.loads(line) for line in (root / "trials.jsonl").read_text().splitlines())
    write(root / "summary.json", paired_results(rows))
    identity.require_current()
