"""Untimed held-out deployment comparisons on the private post-update pilots."""
import argparse
import ctypes as ct
from dataclasses import asdict, replace
import statistics

import numpy as np

from .native_combat import directory, start


def deployment(batch, job):
    from src.training.ppo import native
    owner = native.Owner(job, batch.pilots)
    t = owner.desc.frames
    # Only the pilot logits and active steps are needed to reconstruct draws.
    masks = np.full((t, 2), -1, np.int32)
    logits = np.zeros((t, 2, 24), np.float32)
    owner.desc.logits = logits.ctypes.data
    owner.desc.applied = masks.ctypes.data
    if batch.dll.generate(ct.byref(owner.desc), batch.ptr):
        raise RuntimeError(job.match)
    result = owner.fight()
    return result, masks[:result.frames, 0], logits[:result.frames, 0]


def first_difference(job, left, right):
    from src.training.contracts import action_for_index
    from src.training.ppo import rollout
    result, mask, logits = left
    other, controls, alt = right
    count = min(len(mask), len(controls))
    differing = np.flatnonzero(mask[:count] != controls[:count])
    if not len(differing):
        if result != other:
            raise AssertionError("Outcome changed despite identical controls")
        return None
    tick = int(differing[0])
    active = int((mask[:tick] != -1).sum())
    noise = 0
    if not job.greedy:
        match = rollout.with_evaluation_delays(job.match)
        seed = rollout.stable_seed("pilot", rollout.battle_key(match))
        noise = np.random.default_rng(seed).gumbel(size=(active + 1, 24))[-1]
    a, b = logits[tick] + noise, alt[tick] + noise
    i, j = int(a.argmax()), int(b.argmax())
    # Yehat has no action guards, so both indices must map to their applied masks.
    if (action_for_index(i).mask, action_for_index(j).mask) != (mask[tick], controls[tick]):
        raise AssertionError("Policy draw did not explain first different controls")
    return dict(tick=tick, control=i, trial=j, margin=float(a[i] - a[j]),
                changed_margin=float(b[j] - b[i]), logit_error=float(abs(alt[tick] - logits[tick]).max()))


def summarize(results, arm, greedy):
    selected = [r for r in results if r["greedy"] == greedy]
    changed = [r[arm]["first"] for r in selected if r[arm]["first"] is not None]

    def means(key):
        return {field: statistics.mean(r[key]["evaluation"][field] for r in selected)
                for field in ("dealt", "taken", "frames", "kills", "pressure_frames", "survived_cap")}

    diffs = np.array([r[arm]["evaluation"]["dealt"] - r["control"]["evaluation"]["dealt"]
                      for r in selected])
    return dict(n=len(selected), diverged=len(changed),
                median_tick=statistics.median(row["tick"] for row in changed) if changed else None,
                max_margin=max((row["margin"] for row in changed), default=0),
                control=means("control"), candidate=means(arm),
                dealt_difference=float(diffs.mean()), paired_se=float(diffs.std(ddof=1) / np.sqrt(len(diffs))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seeds", nargs="+", type=int, default=[141700, 141701])
    args = parser.parse_args()
    root = start()
    print(root.name, flush=True)
    from src.training.ppo import native, rollout, identity
    from .native_combat.window import write
    source = directory(args.trials)
    arms = ("control", "tf32", "bf16")
    paths = {arm: str(source / (arm + ".npz")) for arm in arms}
    matches = list(rollout.training_matches("Yehat", native.SHIPS, args.seeds))
    jobs = [rollout.EvaluationJob(m, paths["control"], greedy=greedy) for greedy in (True, False)
            for m in matches]
    models = [replace(jobs[0], pilot_path=p) for p in paths.values()]
    batch = native.Batch(identity.rollout_library(), models)
    if not batch.dll or len(batch.indices) != len(models):
        raise ValueError("Expected all three native pilots")

    def compare(job):
        ref = deployment(batch, job)
        row = dict(greedy=job.greedy, control=dict(evaluation=asdict(ref[0])))
        for arm in arms[1:]:
            result = deployment(batch, replace(job, pilot_path=paths[arm]))
            row[arm] = dict(evaluation=asdict(result[0]), first=first_difference(job, ref, result))
        return row

    with batch.running(args.workers) as executor:
        results = list(executor.map(compare, jobs))
    identity.require_current()
    write(root / "deployments.json", results)
    summary = {arm: {mode: summarize(results, arm, mode == "greedy") for mode in ("greedy", "sampled")}
               for arm in arms[1:]}
    print(summary, flush=True)
    write(root / "summary.json", summary)


if __name__ == "__main__":
    main()
