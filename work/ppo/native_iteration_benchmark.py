"""Compare original and optimized CUDA training from the same private critic warmup."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
import shutil
import tempfile
from unittest.mock import patch

from .native_combat import start
from .native_qos_benchmark import plan


def benchmark(root, frames, pairs):
    import torch
    from src.training import windows_qos as qos
    from src.training.ppo import identity, learner, native, rollout, trainer
    from .native_combat.window import affinity, append, status, write
    from .performance_checkpoint import training, file_hashes, restore, timer, timed_method, plan_for
    from .performance_inputs import identity as digest
    from .performance_records import peak_bytes
    from .gpu_variants import paired_results

    workers = affinity().bit_count()
    if not qos.request_current_process_below_normal_priority():
        raise RuntimeError("Priority request failed")
    torch.set_num_threads(min(workers, 8))
    device, runtime = learner.configure_training("cuda")
    base = root / "checkpoint"
    with tempfile.TemporaryDirectory(dir=root) as source:
        sample = plan(root, Path(source), frames, workers)[0]
        with (qos.training_high_qos(), trainer.open_pool(workers) as pool,
              training(root, base, device) as session):
            if pool.accelerator is None:
                raise RuntimeError("No native accelerator")
            shutil.copytree(Path(source) / "pool", session.pool.directory, dirs_exist_ok=True)
            session.pool.check_compatible()
            copy = rollout.load_pilot(sample.pilot_path)
            session.state.update(copy=trainer.pilot_arrays(copy), seed_base=141700, stage=trainer.STAGE_PPO)
            # Use the same post-warmup state for the 50s and 200s panels.
            session.fight_frames = 1200
            session.pace, session.damage_rewards = sample.pace, sample.damage_rewards
            for _ in range(learner.WARMUP_ITERATIONS):
                if session.iterate(pool, check=False).policy_updated:
                    raise AssertionError("Unexpected policy change")
                print("Critic warmup", session.iteration, flush=True)
            write(root / "manifest.json", dict(runtime=runtime, workers=workers, machine=status(),
                                               game=identity.game_fingerprint()))
    files = file_hashes(base)
    before = expected = None
    rows = []
    for pair in range(pairs + 1):
        arms = ("control", "optimized")
        for arm in (arms[::-1] if pair % 2 else arms):
            with ExitStack() as stack:
                if arm == "control":
                    stack.enter_context(patch.object(qos, "request_current_thread_high_qos", None))
                    stack.enter_context(patch.object(native.Batch, "_tile_single", lambda *_: False))
                    stack.enter_context(patch.object(learner, "advantages", learner._individual_advantages))
                else:
                    stack.enter_context(qos.training_high_qos())
                    if not qos._process_qos_users:
                        raise RuntimeError("High QoS request failed")
                pool = stack.enter_context(trainer.open_pool(workers))
                folder = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=root))) / "restore"
                restore(base, folder, files)
                session = stack.enter_context(training(root, folder, device))
                session.fight_frames = frames
                session.pace, session.damage_rewards = sample.pace, sample.damage_rewards
                inputs = plan_for(session)
                if before is None:
                    before = inputs
                    write(root / "update.json", inputs)
                if before != inputs or not session.learner.pilot().enforce_symmetry:
                    raise ValueError("Changed training inputs")
                times = {}
                for obj, method, part in ((pool, "fly", "dispatch"), (session.learner, "update", "learn"),
                                          (learner, "advantages", "gae"), (session, "_save", "save")):
                    stack.enter_context(timed_method(obj, method, times, part, device))
                torch.cuda.reset_peak_memory_stats()
                with timer(times, "seconds", device):
                    stats = session.iterate(pool, check=False)
                if not stats.policy_updated or pool.coverage["native"] != 300:
                    raise ValueError("Incomplete native training iteration")
                outputs = dict(stats=asdict(stats), next_plan=plan_for(session),
                               playable=session.state["publication"]["training"]["weights_key"])
                if expected is None:
                    expected = outputs
                    write(root / "expected.json", outputs)
                if outputs != expected:
                    raise ValueError("Changed training results")
                row = dict(pair=pair, arm=arm, **times, samples=stats.samples, digest=digest(outputs),
                           peak=peak_bytes(), cuda=torch.cuda.max_memory_allocated(),
                           grouped=pool.grouped_fights, both=pool.grouped_opponents)
                append(root / "updates.jsonl", row)
                print(pair, arm, {k: round(t, 3) for k, t in times.items()}, stats.samples, flush=True)
                rows.append(row)
    identity.require_current()
    if pairs:
        print(paired_results(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-paused", action="store_true", required=True)
    parser.add_argument("--frames", type=int, default=1200)
    parser.add_argument("--pairs", type=int, default=5, help="Pairs after warmup. Zero runs one cold pair.")
    args = parser.parse_args()
    if args.pairs < 0:
        parser.error("Expected a nonnegative pair count")
    root = start()
    print(root.name, flush=True)
    benchmark(root, args.frames, args.pairs)
