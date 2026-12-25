"""Isolate opponent grouping from QoS in the same private 300-fight trial."""
import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import statistics
import tempfile
from time import perf_counter, process_time
from unittest.mock import patch

from .native_combat import start
from .native_qos_benchmark import plan


def regroup(batch, jobs, strategy):
    """Experimental all-reflected schedule for the synthetic pool."""
    from src.training.ppo import native

    if not native.shared_hidden(batch.dll) or not all(w[1] for w in batch.pilots.values()):
        raise ValueError('Expected reflected pilots and compatible CPU')
    mine = jobs[0].pilot_path
    repeated = {}
    scripted = []
    for i, job in enumerate(jobs):
        assert job.pilot_path == mine
        path = job.opponent.pilot_path
        if path:
            repeated.setdefault(path, []).append(i)
        else:
            scripted.append(i)
    batch.tiles = {mine: native._tiles(batch.pilots[mine][0])}
    groups = {}

    def combine(indices):
        start = 0
        while start < len(indices):
            size = 2 if len(indices)-start == 4 else 3
            group = tuple(indices[start:start+size])
            groups[group[0]] = group
            start += len(group)

    for path, same in repeated.items():
        batch.tiles[path] = native._tiles(batch.pilots[path][0])
        combine(same)
    combine(scripted)
    result = [groups[i] for i in sorted(groups)]
    if strategy == 'longest':
        result.sort(key=lambda g: -(len(g) * (2 if jobs[g[0]].opponent.pilot_path else 1)))
    return result


def run(root, args):
    from src.training import windows_qos as qos
    from src.training.ppo import identity, native, trainer
    from .performance_inputs import identity as digest
    from .native_combat.fixtures import fight_hash
    from .native_combat.window import affinity, write, append
    from .performance_records import peak_bytes

    if not qos.request_current_process_below_normal_priority():
        raise RuntimeError('Priority request failed')
    workers = affinity().bit_count()
    reference = None
    results = []
    with tempfile.TemporaryDirectory(dir=root) as folder, qos.training_high_qos(), trainer.open_pool(workers) as pool:
        if pool.accelerator is None or not qos._process_qos_users:
            raise RuntimeError('Expected native simulation with High QoS')
        jobs = plan(root, Path(folder), args.frames, workers)
        original = native.Batch.schedule
        for pair in range(1 + args.pairs):
            arms = args.arms if pair % 2 == 0 else args.arms[::-1]
            for arm in arms:
                strategy, _, number = arm.partition('-')
                pool.workers = int(number) if number else workers
                if not 1 <= pool.workers <= workers:
                    raise ValueError('Unexpected worker count')
                stats = {}

                def schedule(batch, tasks, count):
                    if strategy in ('default', 'control'):
                        groups = original(batch, tasks, count)
                    else:
                        groups = regroup(batch, tasks, strategy)
                    assert sorted(i for g in groups for i in g) == list(range(300))
                    stats.update(groups=dict(Counter(map(len, groups))), tiled=len(batch.tiles))
                    return groups

                before = pool.coverage['native']
                with ExitStack() as stack:
                    stack.enter_context(patch.object(native.Batch, 'schedule', schedule))
                    if strategy == 'control':
                        stack.enter_context(patch.object(native.Batch, '_tile_single', lambda *_: False))
                    old_groups, old_both = pool.grouped_fights, pool.grouped_opponents
                    t, cpu = perf_counter(), process_time()
                    fights = pool.fly(trainer.rollout, jobs, lambda: False)
                    elapsed, used = perf_counter()-t, process_time()-cpu
                    stats.update(grouped=pool.grouped_fights-old_groups, both=pool.grouped_opponents-old_both)
                if pool.coverage['native'] - before != 300:
                    raise RuntimeError('Partial coverage')
                hashes = [fight_hash(f) for f in fights]
                if reference is None:
                    reference = hashes
                    write(root / 'hashes.json', hashes)
                if hashes != reference:
                    raise RuntimeError('Fight changed')
                row = dict(pair=pair, arm=arm, seconds=elapsed, cpu=used, samples=sum(map(len, fights)),
                           digest=digest(hashes), peak=peak_bytes(), **stats)
                del fights
                append(root / 'timings.jsonl', row)
                print(pair, arm, round(elapsed, 3), round(used/elapsed, 2), stats, flush=True)
                if pair:
                    results.append(row)
    identity.require_current()
    for arm in args.arms:
        print(arm, statistics.mean(r['seconds'] for r in results if r['arm'] == arm))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-paused', action='store_true', required=True)
    parser.add_argument('--frames', type=int, default=600)
    parser.add_argument('--pairs', type=int, default=3)
    parser.add_argument('--arms', nargs='+', default=['control', 'default'],
                        choices=['control', 'default', 'split', 'split-10', 'longest'])
    args = parser.parse_args()
    root = start()
    print('Private directory', root, flush=True)
    run(root, args)
