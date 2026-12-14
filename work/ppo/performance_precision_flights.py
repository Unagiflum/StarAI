"""Untimed, unforced phase 14 observation replays. Movement always uses Python."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

from work.ppo import performance_native as native, performance_records as records
from work.ppo.performance_compare import read, spawn
from work.ppo.performance_profile import INDICES
from work.ppo.probe_environment import digest, new_run
from work.ppo.training_performance import check_paths, environment, pool_for, write_json


@dataclass
class Configure:
    imports: native.NativeImports
    mode: str

    def __call__(self, root):
        self.imports(root)
        if self.mode == "python":
            return
        from src.training import observation
        from src.training.ppo import identity
        from work.ppo import performance_precision as precision

        if identity.loaded.cache_info().currsize:
            raise RuntimeError("Game identified before precision selection")
        name = native.PRECISION.name
        projection = precision.Projection(sys.modules[name], self.mode)
        observation._encode_object_slot = projection.slot
        identity.PRECISION += "/projection-v1-" + self.mode
        overrides = identity._overrides
        identity._overrides = lambda: {**overrides(), name: self.imports.paths[name],
                                       precision.__name__: Path(precision.__file__)}


def fly(task):
    import numpy as np
    from src.training.baseline import arena
    from src.training.ppo import rollout
    from work.ppo.performance_inputs import identity
    from work.ppo.performance_precision import checksum
    from work.ppo.performance_replay import trace_frames

    job, path = task
    outcomes = []
    run = arena.run_match

    def measure(*args, **kwargs):
        result = run(*args, **kwargs)
        outcomes.append(asdict(result))
        return result

    with patch.object(arena, "run_match", measure), trace_frames(job.frames) as frames:
        fight = rollout.rollout(job)
    # Preserve decision inputs separately so a near tie can be replayed with the
    # same draw. The state digest covers both sides even during entry and death.
    decisions = [f for f in frames if "1" in f["raw"]]
    raw = np.array([f["raw"]["1"] for f in decisions], np.float64)
    normalized = rollout.load_pilot(job.pilot_path).standardize(raw)
    if (len(decisions) != len(fight) or len(frames) != job.frames + 1
            or normalized.astype(np.float16).tobytes() != fight.observations.tobytes()):
        raise RuntimeError("Observed inputs do not reproduce recorded samples")
    if path is not None:
        np.save(path, raw, allow_pickle=False)
        if job.opponent.original and job.match.opponent == "Chmmr":
            np.save(path.with_suffix(".original.npy"),
                    np.array([f["raw"]["2"] for f in frames if "2" in f["raw"]]), allow_pickle=False)
    opponent = [f["raw"].get("2") for f in frames]
    for row in frames:
        del row["raw"], row["visible_progress"]
    return dict(**records.fight_record(job, fight, details=True), raw=checksum(raw),
                opponent=identity(opponent), normalized=checksum(normalized),
                ticks=[d["frame"] for d in decisions], actions=fight.actions.tolist(),
                controls=[f["controls"] for f in frames],
                behavior=[identity(f) for f in frames], result=outcomes[0], quiet_cost=fight.quiet_cost,
                contacts=sum(len(f["contacts"]) for f in frames),
                mix=[dict(Counter(str(f["controls"][side]["chosen"]) for f in frames
                                  if side in f["controls"])) for side in ("1", "2")])


def replay(root, args, config):
    config(root)
    check_paths(root)
    from work.ppo import performance_inputs as inputs
    from src.training.ppo import league, rollout

    fixtures, frozen, selection = inputs.prepare(root, args.fixtures)
    manifest = records.manifest(root, args, fixtures, frozen, selection, ("Yehat", "Orz"))
    jobs = inputs.replay_jobs(root / "pilots", manifest["jobs"])
    previous = read(args.profile / "manifest.json")
    copy = root / "copy.npz"
    shutil.copyfile(args.profile / copy.name, copy)
    if previous["inputs_sha256"] != manifest["inputs_sha256"] or previous["copy_file"] != digest(copy):
        raise ValueError("Changed phase 7 inputs")
    mixed = frozen["panels"]["mixed"]
    panel = dict(mixed, rows=[mixed["rows"][i] for i in INDICES[:3]])
    jobs += [replace(job, pilot_path=str(copy)) for job in inputs.replay_jobs(root / "pilots", panel)]
    # Repeat the observed Original Chmmr decision on fresh seeds in every strength cell.
    held = dict(frames=manifest["jobs"]["frames"], rows=[
        inputs._row(m, rollout.ORIGINAL, league.original_name(m.opponent))
        for m in rollout.training_matches("Yehat", ["Chmmr"], range(141700, 141703))])
    jobs += inputs.replay_jobs(root / "pilots", held)
    manifest.update(copy=digest(copy), trained=panel, held=held, extension=config.imports.hashes,
                    precision=manifest["simulation"]["precision"], backend=config.mode)
    write_json(root / "manifest.json", manifest)
    passes = []
    for count in (1, 4):
        run = root / str(count)
        tasks = [(job, run / f"{i}.npy" if count == 1 else None) for i, job in enumerate(jobs)]
        with pool_for(run / "workers", count, jobs, configure=config) as (pool, cold):
            write_json(run / "startup.json", cold)
            rows = pool.fly(fly, tasks if count == 1 else reversed(tasks), lambda: False)
        if count != 1:
            rows.reverse()
        if count == 1:
            write_json(run / "jobs.json", rows)
        if passes and rows != passes[0]:
            raise RuntimeError(f"{config.mode} changed with worker count or job order")
        passes.append(rows)
    if config.mode == "python":
        expected = (args.profile / "runs.jsonl").read_text(encoding="utf-8").splitlines()[-3:]
        start = len(manifest["jobs"]["rows"])
        if [r["digest"] for r in passes[0][start:start+3]] != [json.loads(r)["passes"][0]["digest"] for r in expected]:
            raise RuntimeError("Trained control changed")


def decision(left, right, job, ticks, actions):
    """Locate each first change and reconstruct the sampled winner's margin."""
    import numpy as np
    from src.training import contracts as c
    from src.training.ppo import rollout

    if not len(left):
        return {}
    pilot = rollout.load_pilot(job.pilot_path)
    seed = rollout.battle_key(rollout.with_training_delays(job.match))
    a, b = pilot.standardize(left), pilot.standardize(right)
    result = {}
    for key, x, y in (("raw", left, right), ("standardized", a, b),
                      ("recorded", a.astype(np.float16), b.astype(np.float16))):
        delta = x != y
        if not delta.any():
            continue
        i, j = map(int, np.unravel_index(delta.argmax(), delta.shape))
        rng = np.random.default_rng(rollout.stable_seed("pilot", seed))
        for _ in range(i + 1):
            noise = rng.gumbel(size=c.ACTION_OUTPUT_SIZE)
        margins = []
        for values in (a, b):
            logits = pilot.logits_from_standardized(values[i]) + noise
            runner_up, best = np.sort(logits)[-2:]
            if int(logits.argmax()) != actions[i]:
                raise RuntimeError("Decision replay changed the sampled action")
            margins.append(float(best - runner_up))
        result[key] = dict(tick=ticks[i], field=c.OBSERVATION_FIELD_NAMES[j], changed=int(delta.sum()),
                           reference=float(x[i, j]), actual=float(y[i, j]), margins=margins)
    return result


def chmmr(path, tick, row):
    """Recover the special's 90-degree decision margin on the last common state."""
    import numpy as np
    from src.training.baseline.observation_view import ObservationView, bearing_of, wrap_degrees

    index = sum("2" in controls for controls in row["controls"][:tick])
    view = ObservationView(np.load(path, allow_pickle=False)[index])
    own = view.me.velocity_forward, view.me.velocity_right
    relative = view.enemy.velocity_forward, view.enemy.velocity_right
    travel = bearing_of(*own)
    target = bearing_of(own[0] + relative[0], own[1] + relative[1])
    return dict(own=own, relative=relative, travel=travel, target=target,
                margin=90 - abs(wrap_degrees(travel - target)), action=row["controls"][tick]["2"])


def behavior(rows, manifest):
    """Retain individual cell totals so unequal family draws do not reweight strength."""
    groups = {}
    inputs = [(name, job) for name in ("jobs", "trained", "held") for job in manifest[name]["rows"]]
    for (name, job), row in zip(inputs, rows, strict=True):
        key = "/".join([name, job["controller"], *job["cell"]])
        totals = groups.setdefault(key, Counter())
        result = row["result"]
        totals.update(fights=1, dealt=result["damage_dealt"] + result["kills_dealt"],
                      taken=result["damage_taken"] + result["deaths_taken"], kills=result["kills"],
                      deaths=result["deaths"], still=result["still_frames"], contacts=row["contacts"],
                      samples=row["samples"], quiet=row["quiet_cost"], frames=row["frames"])
        for side, counts in enumerate(row["mix"], 1):
            totals.update({f"p{side}_mask_{mask}": n for mask, n in counts.items()})
    return groups


def benchmark(run, args):
    import numpy as np

    configs = [native.imports(args.build, enabled, native.PRECISION) for enabled in (False, True)]
    configs[0](run)
    check_paths(run)
    from work.ppo import performance_inputs as inputs
    from work.ppo.performance_precision import MODES

    manifest = records.base_manifest(run)
    manifest.update(build=digest(args.build / "manifest.json"), modes=["python", *MODES], workers=[1, 4],
                    profile=digest(args.profile / "manifest.json"), panel="quick plus three trained flights")
    write_json(run / "manifest.json", manifest)
    lines = []
    with (run / "runs.jsonl").open("x", encoding="utf-8") as log:
        for mode in manifest["modes"]:
            root = run / mode
            config = configs[0] if mode == "python" else configs[1]
            spawn(root, replay, args, Configure(config, mode))
            info = read(root / "manifest.json")
            rows = read(root / "1/jobs.json")
            write_json(root / "behavior.json", behavior(rows, info))
            if mode == "python":
                control, reference = info, rows
                jobs = inputs.replay_jobs(root / "pilots", info["jobs"])
                jobs += [replace(j, pilot_path=str(root / "copy.npz"))
                         for j in inputs.replay_jobs(root / "pilots", info["trained"])]
                jobs += inputs.replay_jobs(root / "pilots", info["held"])
            if any(control[k] != info[k] for k in ("inputs_sha256", "jobs", "copy", "trained", "held")):
                raise RuntimeError("Changed inputs between arms")
            changes = Counter()
            for i, (a, b, job) in enumerate(zip(reference, rows, jobs, strict=True)):
                split = None
                n = len(a["ticks"])
                if a["behavior"] != b["behavior"]:
                    tick = next(j for j, (x, y) in enumerate(zip(a["behavior"], b["behavior"])) if x != y)
                    # Compare the numerical inputs only while the simulation is still shared.
                    n = sum(t < tick for t in a["ticks"])
                    changes["behavior"] += 1
                    split = dict(tick=tick, expected=a["controls"][tick], actual=b["controls"][tick])
                    if job.opponent.original and job.match.opponent == "Chmmr" and "2" in split["expected"]:
                        split["chmmr"] = [chmmr(folder / "1" / f"{i}.original.npy", tick, row)
                                          for folder, row in ((run / "python", a), (root, b))]
                elif any(a[k] != b[k] for k in ("actions", "ticks", "result", "contacts", "mix", "quiet_cost")):
                    raise RuntimeError(f"Behavior summary changed in {mode} job {i}")
                changes.update(k for k in ("raw", "opponent", "normalized", "digest") if a[k] != b[k])
                differences = decision(np.load(run / "python/1" / f"{i}.npy", allow_pickle=False)[:n],
                                       np.load(root / "1" / f"{i}.npy", allow_pickle=False)[:n],
                                       job, b["ticks"], b["actions"])
                row = dict(mode=mode, index=i, digest=b["digest"], first=differences, split=split,
                           game=info["game_and_assets"], inputs=info["inputs_sha256"])
                log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            lines.append(f"- {mode}, {len(rows)} paired gameplay traces. Changed fights {dict(changes)}")
    (run / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(*lines, sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "fixtures", "profile"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.set_defaults(panel="quick", backend="python", workers=1, repeats=1)
    args = parser.parse_args()
    for key in ("build", "fixtures", "profile"):
        setattr(args, key, getattr(args, key).resolve(strict=True))
    run = new_run(args.run_id)
    with patch.dict(os.environ, environment(run)), patch.object(tempfile, "tempdir", str(run)):
        benchmark(run, args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
