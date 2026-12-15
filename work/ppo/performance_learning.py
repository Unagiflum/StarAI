"""Private phase 6 learner replay and paired E1 cost probe. Never run by unit tests."""

import argparse
from contextlib import closing
from dataclasses import asdict
import hashlib
import importlib.util
import json
import multiprocessing
import os
import pickle
import shutil
import statistics
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

from work.ppo import performance_records as records
from work.ppo.probe_environment import ROOT, digest, new_run
from work.ppo.training_performance import THREADS, check_paths, environment, workers_for, write_json


E1 = "099b74102758e2645e7925f75f76f89db737cbee"
SHIP = "Yehat"
OPPONENTS = (SHIP, "Vux")
FRAMES = 400
BOOTSTRAP_SEED = 131700
HASH_SEEDS = {"continuous": 17, "pause": 83, "restore": 91}


def canonical(value):
    """Hash loaded numerical arrays independently of PyTorch's storage and file IDs."""
    import numpy as np

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return [value.dtype.str, list(value.shape), hashlib.sha256(value.tobytes()).hexdigest()]
    if isinstance(value, dict):
        return {str(k): canonical(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [canonical(item) for item in value]
    return value


def learner_hashes(state):
    from work.ppo.performance_inputs import identity

    return {key: identity(canonical(state[key])) for key in (
        "teacher", "policy", "critic", "policy_optimizer", "critic_optimizer"
    )}


def snapshot(training):
    from src.training.ppo import trainer
    from work.ppo.performance_inputs import identity

    training._ensure_learner()
    state = training.state
    model = training.learner
    if any(next(net.parameters()).device.type != training.device for net in (model.policy, model.critic)):
        raise RuntimeError("Learner ran on the wrong device")
    seeds = trainer.iteration_seeds(state["seed_base"], training.iteration, training.role)
    matches = trainer.training_matches(SHIP, OPPONENTS, seeds)
    names = [name for _, name in training.opponents_for(matches)]
    return dict(iteration=training.iteration, role=training.role, seed_base=state["seed_base"],
                learner_seed=model.seed, copy=identity(canonical(state["copy"])),
                champion=identity(canonical(state.get("champion"))),
                scores=dict(state["opponent_scores"]), next_seeds=seeds, next_opponents=names,
                **learner_hashes(model.state_dict()))


class RecordedPool:
    """Record actual ordered worker results outside any timing comparison."""

    def __init__(self, pool):
        self.pool = pool
        self.rows = []
        self.fights = None

    def fly(self, function, jobs, should_abort, each):
        from src.training.ppo import rollout

        results = self.pool.fly(function, jobs, should_abort, each)
        for job, result in zip(jobs, results, strict=True):
            if function is rollout.rollout:
                row = records.fight_record(job, result, details=True)
                self.fights = results
            elif function is rollout.copy_rollout:
                row = records.copy_record(*result)
            else:
                row = asdict(result)
            self.rows.append(dict(kind=function.__name__, match=asdict(job.match), result=row))
        return results


def verify_branch(root, branch, args, torch, *, pool_factory=workers_for):
    from src.training.model_registry import PilotRepository
    from src.training.ppo import league, learner, schedule, trainer
    from work.ppo.performance_inputs import fixture_pilot

    tree = root / "training"
    if branch == "restore":
        shutil.copytree(root.parent / "pause/training", tree)
    repo = PilotRepository(tree / "default", tree / "models")
    pool = league.OpponentPool.beside(repo.user_dir)
    schedule_file = tree / "pilot_training.json"
    for path in (repo.default_dir, repo.user_dir, pool.directory, schedule_file):
        if not path.resolve().is_relative_to(root):
            raise RuntimeError(f"Unexpected write path {path}")
    if branch != "restore":
        schedule.save_schedule(schedule.Schedule(ships=(SHIP,)).start_run({SHIP: 0}), schedule_file)
        for i, pilot in enumerate(("Vux", "Orz")):
            pool.add("Vux", fixture_pilot(pilot), kind=league.MAIN, iteration=10 * (i + 1))
    plan = schedule.load_schedule(schedule_file)
    torch.manual_seed(HASH_SEEDS[branch])

    def start(role=league.MAIN):
        training = trainer.ShipTraining(
            SHIP, device=args.device, repository=repo, pool=pool, role=role,
            exploiter_run=(plan.starts[SHIP], plan.phases), fight_frames=FRAMES, log=lambda _: None,
        )
        if not training._work.resolve().is_relative_to(root):
            raise RuntimeError("Pilot working directory escaped the run")
        return closing(training)

    result = {}
    with (
        pool_factory(root / "workers", max(1, args.workers // 2) if branch == "restore" else args.workers) as workers,
        patch.object(trainer, "SHIP_TYPE_CATALOG_ORDER", OPPONENTS),
        patch.object(trainer, "COPY_FIRST_SEEDS", (0,)),
        patch.object(trainer, "COPY_SEEDS_PER_ROUND", 1),
        start() as main,
    ):
        observed = RecordedPool(workers)
        if branch != "restore":
            main.make_copy(observed)
            result["copy"] = snapshot(main)
            result["copy_jobs"] = observed.rows
            for i in range(learner.WARMUP_ITERATIONS):
                observed.rows = []
                stats = main.iterate(observed)
                state = snapshot(main)
                if (stats.policy_updated or state["policy"] != result["copy"]["policy"]
                        or state["critic"] == result["copy"]["critic"]):
                    raise RuntimeError("Policy moved during warmup")
                result[f"warmup{i}"] = dict(state=state, stats=asdict(stats), jobs=observed.rows)
            if branch == "continuous":
                shutil.copytree(tree, root / "checkpoint")
        result["ready"] = snapshot(main)
        if branch == "pause":
            saved = (main.state_path, main.model_path, main.metadata_path)
            before = [digest(path) for path in saved]
            main.on_update = lambda _: setattr(main.checks, "should_abort", lambda: True)
            observed.rows = []
            try:
                main.iterate(observed, check=True)
            except trainer.Paused:
                if [digest(path) for path in saved] != before or main.iteration != learner.WARMUP_ITERATIONS + 1:
                    raise RuntimeError("Pause failed to discard the unsaved update")
                result["dropped"] = dict(state=snapshot(main), jobs=observed.rows)
                return result
            raise RuntimeError("Did not pause in the check")
        observed.rows = []
        stats = main.iterate(observed, check=True)
        if not stats.policy_updated or main.iteration != learner.WARMUP_ITERATIONS + 1:
            raise RuntimeError("Missing real policy update")
        result["policy"] = dict(state=snapshot(main), stats=asdict(stats), jobs=observed.rows)
        if result["policy"]["state"]["policy"] == result["ready"]["policy"]:
            raise RuntimeError("Policy weights did not change")
        result["playable"] = trainer.flyable_pilot(repo.user_pilot(SHIP)).matchup_key(SHIP)
        if branch == "continuous":
            (root / "fights.pkl").write_bytes(pickle.dumps(observed.fights))
        # Continue in memory on one side. Rebuild from both populated Adam
        # states on the other, then compare the next samples and update.
        with start() as reloaded:
            if snapshot(reloaded) != result["policy"]["state"]:
                raise RuntimeError("Reload changed policy or optimizer state")
            observed.rows = []
            current = reloaded if branch == "restore" else main
            stats = current.iterate(observed)
            result["next"] = dict(state=snapshot(current), stats=asdict(stats), jobs=observed.rows)
        with start(league.EXPLOITER) as first:
            result["exploiter_start"] = snapshot(first)
            if first.state_path.exists():
                raise RuntimeError("Exploiter already saved")
        with start(league.EXPLOITER) as again:
            if snapshot(again) != result["exploiter_start"]:
                raise RuntimeError("Unsaved exploiter identity changed")
            observed.rows = []
            stats = again.iterate(observed)
            result["exploiter"] = dict(state=snapshot(again), stats=asdict(stats), jobs=observed.rows)
        with start(league.EXPLOITER) as resumed:
            if snapshot(resumed) != result["exploiter"]["state"]:
                raise RuntimeError("Restored exploiter changed")
    return result


def verify_results(run, continuous, pause, restore):
    from work.ppo.performance_inputs import identity
    from work.ppo.performance_replay import difference

    for name, value in {**pause, **restore}.items():
        expected = continuous.get(name)
        if name == "dropped":
            policy = continuous["policy"]
            expected = dict(state={**policy["state"], "champion": continuous["ready"]["champion"]},
                            jobs=[row for row in policy["jobs"] if row["kind"] == "rollout"])
        delta = difference(expected, value)
        if delta:
            write_json(run / "mismatch.json", dict(step=name, **delta))
            raise RuntimeError(f"{name} differs at {delta['field']}")
    if pause["ready"] != restore["ready"] or set(continuous) != set(pause).union(restore) - {"dropped"}:
        raise RuntimeError("Restart did not cover the same steps")
    return identity(continuous)


def time_update(root, arm, args, torch):
    """Replay only the learner on immutable, identical post-warmup inputs."""
    from src.training.model_registry import model_paths, pilot_training_state_path
    from src.training.ppo import learner, trainer

    implementation = learner
    if arm == "E1":
        path = root.parent / "e1_learner.py"
        spec = importlib.util.spec_from_file_location("e1_learner", path)
        implementation = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = implementation
        spec.loader.exec_module(implementation)
    if arm == "one-thread":
        torch.set_num_threads(1)
    directory = root.parent / "continuous"
    fights = pickle.loads((directory / "fights.pkl").read_bytes())
    model, _ = model_paths(directory / "checkpoint/models", SHIP)
    path = pilot_training_state_path(model)

    def sync():
        if args.device == "cuda":
            torch.cuda.synchronize()

    def run_once():
        state = trainer._read_state(path)
        model = implementation.PPOLearner(trainer.pilot_from_arrays(state["copy"]), device=args.device)
        model.load_state_dict(state["learner"])
        iteration = state["iteration"]
        # E1 accepted a generator. Match its permutation to the new default.
        options = {}
        if arm == "E1":
            seed = learner.stream_seed("minibatches", state["learner"]["seed"], iteration)
            options["generator"] = torch.Generator(device=args.device).manual_seed(seed)
        sync()
        start = perf_counter()
        stats = model.update(fights, iteration, **options)
        sync()
        elapsed = perf_counter() - start
        return dict(seconds=elapsed, stats=asdict(stats), hashes=learner_hashes(model.state_dict()))

    warm = run_once()
    result = run_once()
    if result["hashes"] != warm["hashes"]:
        raise RuntimeError(f"{arm} differed after warmup")
    return dict(warmup_seconds=warm["seconds"], **result)


def child(root, arm, args):
    check_paths(root)
    from src.training import torch_backend
    from src.training.ppo import learner, trainer

    start = perf_counter()
    if arm != "E1":
        learner.configure_training(args.device)
    torch = torch_backend.require_torch()
    if (args.device == "cuda") != torch.cuda.is_available():
        raise RuntimeError("Use the matching CPU or CUDA installation")
    loaded = perf_counter() - start
    if arm in ("continuous", "pause", "restore"):
        result = verify_branch(root, arm, args, torch)
        if trainer.game_changed():
            raise RuntimeError("Game files changed during replay")
    else:
        result = time_update(root, arm, args, torch)
    write_json(root / "result.json", result)
    write_json(root / "runtime.json", dict(
        arm=arm, device=args.device, threads=torch.get_num_threads(), torch=str(torch.__version__),
        torch_import_seconds=loaded, deterministic=torch.are_deterministic_algorithms_enabled(),
        workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"), hash_seed=os.environ["PYTHONHASHSEED"],
        parent_peak_bytes=records.peak_bytes(), gpu_peak_bytes=(
            torch.cuda.max_memory_allocated() if args.device == "cuda" else None),
    ))


def launch(run, name, arm, args):
    root = run / name
    settings = environment(root)
    settings["PYTHONHASHSEED"] = str(HASH_SEEDS.get(arm, 17))
    print(name, flush=True)
    start = perf_counter()
    with patch.dict(os.environ, settings):
        process = multiprocessing.get_context("spawn").Process(target=child, args=(root, arm, args))
        process.start()
        process.join()
    if process.exitcode:
        raise RuntimeError(f"{name} exited with {process.exitcode}")
    runtime = json.loads((root / "runtime.json").read_text())
    result = json.loads((root / "result.json").read_text())
    record = dict(name=name, **runtime, wall_seconds=perf_counter() - start, sha256=digest(root / "result.json"))
    if arm != name:
        record.update(result)
    with (run / "runs.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(record) + "\n")
    return result


def paired_times(pairs):
    import numpy as np

    ratios = [b / a for a, b in pairs]
    samples = np.random.default_rng(BOOTSTRAP_SEED).choice(ratios, (10000, len(pairs)))
    limits = np.percentile(np.median(samples, axis=1), [2.5, 97.5])
    return dict(pairs=pairs, median=statistics.median(ratios), low=min(ratios), high=max(ratios),
                interval=limits.tolist(), bootstrap_seed=BOOTSTRAP_SEED)


def benchmark(run, args):
    from src.training.ppo import learner, trainer
    from work.ppo.performance_inputs import fixture_pilot, identity

    check_paths(run)
    source = run / "e1_learner.py"
    source.write_bytes(subprocess.check_output(["git", "show", E1 + ":src/training/ppo/learner.py"], cwd=ROOT))
    manifest = records.base_manifest(run)
    with patch.object(trainer, "SHIP_TYPE_CATALOG_ORDER", OPPONENTS):
        evaluation = trainer.evaluation_fingerprint(SHIP)
    manifest.update(
        panel="phase6", device=args.device, workers=args.workers, pairs=args.pairs,
        e1_revision=E1, e1_learner=digest(source), backend="python", extension=None,
        precision="float32 policy and critic, float16 samples", seed_version=learner.SEED_VERSION,
        evaluations={SHIP: evaluation}, restore_workers=max(1, args.workers // 2),
        thread_environment={key: os.environ.get(key) for key in THREADS},
        pilots={name: fixture_pilot(name).matchup_key(name) for name in ("Vux", "Orz")},
        workload=dict(ship=SHIP, opponents=OPPONENTS, frames=FRAMES, copy_rounds=trainer.COPY_ROUNDS,
                      copy_seeds=[0, 10, 11, 12], check_seeds=trainer.EVALUATION_SEEDS,
                      main_seed=trainer.TRAINING_SEED_BASE, warmup=learner.WARMUP_ITERATIONS,
                      hash_seeds=HASH_SEEDS, schedule_start=0, bootstrap_seed=BOOTSTRAP_SEED),
    )
    write_json(run / "manifest.json", manifest)
    continuous, pause, restore = [launch(run, mode, mode, args) for mode in ("continuous", "pause", "restore")]
    replay = verify_results(run, continuous, pause, restore)
    summary = [f"# {args.device} learner replay", "", f"Exact replay `{replay}`."]
    policy = continuous["policy"]
    checkpoint = run / "continuous/checkpoint"
    hashes = {p.relative_to(checkpoint).as_posix(): digest(p) for p in checkpoint.rglob("*") if p.is_file()}
    write_json(run / "checkpoint.json", dict(files=hashes, ready=continuous["ready"],
                                             fights=digest(run / "continuous/fights.pkl")))
    summary.append(f"Checkpoint state `{identity(continuous['ready'])}`.")
    pairs = []
    for i in range(args.pairs):
        row = {}
        for arm in (("E1", "R") if i % 2 == 0 else ("R", "E1")):
            result = launch(run, f"pair-{i+1}-{arm}", arm, args)
            if (result["stats"] != policy["stats"]
                    or any(value != policy["state"][key] for key, value in result["hashes"].items())):
                raise RuntimeError(f"{arm} changed the fixed update")
            row[arm] = result["seconds"]
        pairs.append((row["E1"], row["R"]))
    one = launch(run, "thread-probe", "one-thread", args)
    changed = [k for k, v in one["hashes"].items() if v != policy["state"][k]]
    summary.append(f"One-thread differences {changed}.")
    timing = paired_times(pairs)
    write_json(run / "timing.json", timing)
    summary.append(f"E1 and R seconds {pairs}. Median R/E1 {timing['median']:.4f}.")
    if trainer.game_changed():
        raise RuntimeError("Game files changed during measurement")
    (run / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(*summary, sep="\n", flush=True)


def main():
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pairs", type=int, default=5)
    args = parser.parse_args()
    if args.workers < 1 or args.pairs < 1:
        parser.error("Positive workers and pairs required")
    run = new_run(args.run_id)
    with patch.dict(os.environ, environment(run)), patch.object(tempfile, "tempdir", str(run)):
        benchmark(run, args)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
