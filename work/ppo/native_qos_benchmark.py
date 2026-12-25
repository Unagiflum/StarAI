"""Paired Windows simulation trials. Use only during a confirmed training pause."""
import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
import random
import tempfile
from time import perf_counter, process_time
from unittest.mock import patch

from .native_combat import start


def plan(root, folder, frames, workers):
    from src.training.ppo import identity, reflection, league, rollout
    from src.training.ppo.pace import PaceRule
    from src.training.ppo.damage_rewards import DamageRewards
    from .performance_inputs import CATALOG, fixture_pilot, _row
    from .native_combat.window import write

    def reflected(tag):
        w = fixture_pilot(tag)
        cols = reflection.COLUMNS
        return replace(w, mean=(w.mean + w.mean[cols] * reflection.SIGNS) * 0.5,
                       scale=(w.scale + w.scale[cols]) * 0.5, enforce_symmetry=True)

    versions = league.OpponentPool(folder / 'pool')
    seq = 0
    for ship in CATALOG:
        d = versions.ship_directory(ship)
        d.mkdir(parents=True)
        entries = []
        for i in range(7):
            seq += 1
            name = f'{ship}-v{i}'
            e = league.PoolEntry(ship, name, league.MAIN, 10*i, 0, name+'.npz', i < 2, seq)
            reflected(name).save(e.path(versions))
            entries.append(asdict(e))
        write(d / 'index.json', entries)
    write(versions.directory / 'sequence.json', {'sequence': seq})
    versions.check_compatible()
    trainee = folder / 'trainee.npz'
    reflected('Yehat-QoS').save(trainee)
    matches = rollout.training_matches('Yehat', CATALOG, [141730, 141731, 141732])
    rng = random.Random(rollout.stable_seed('opponents', 'Yehat', 'main', 141700, 3))
    choices = league.choose_opponents(matches, versions, {}, rng)
    jobs = [rollout.RolloutJob(m, str(trainee), o, PaceRule(20, True, 0.075), frames,
                               damage_rewards=DamageRewards(1., 0.75))
            for m, (o, _) in zip(matches, choices, strict=True)]
    rows = [_row(m, o, n) for m, (o, n) in zip(matches, choices, strict=True)]
    if len(jobs) != 300:
        raise ValueError('Incomplete job plan')
    write(root / 'plan.json', dict(rows=rows, workers=workers, frames=frames, versions=seq,
                                  game=identity.game_fingerprint()))
    print('Controllers', Counter(r['controller'] for r in rows), flush=True)
    return jobs


def sample(root, jobs, pair, high, workers):
    from src.training import windows_qos as qos
    from src.training.ppo import trainer, native
    from .performance_inputs import identity as digest
    from .native_combat.fixtures import fight_hash
    from .native_combat.window import affinity, append

    flags = []
    original = qos.request_current_thread_high_qos
    schedule = native.Batch.schedule
    execution = {}

    def enabled():
        flags.append(original())

    def observed(batch, tasks, count):
        groups = schedule(batch, tasks, count)
        execution.update(groups=dict(Counter(map(len, groups))), snapshots=len(batch.pilots),
                         tiled=len(batch.tiles), shared_enemy=sum(
                             len(g) for g in groups if len(g) > 1 and
                             tasks[g[0]].opponent.pilot_path in batch.tiles and
                             len({tasks[i].opponent.pilot_path for i in g}) == 1))
        return groups

    with ExitStack() as stack:
        # The usual benchmark pin() enables High QoS even for the control.
        if high:
            stack.enter_context(qos.training_high_qos())
            if not (qos._process_qos_users and qos._thread_qos_state.users):
                raise RuntimeError('High QoS request failed')
        stack.enter_context(patch.object(qos, 'request_current_thread_high_qos', enabled if high else None))
        stack.enter_context(patch.object(native.Batch, 'schedule', observed))
        # Hold scheduling at its original behavior to isolate QoS.
        stack.enter_context(patch.object(native.Batch, '_tile_single', lambda *_: False))
        pool = stack.enter_context(trainer.open_pool(workers))
        if pool.accelerator is None:
            raise RuntimeError('No accelerator')
        t, c = perf_counter(), process_time()
        fights = pool.fly(trainer.rollout, jobs, lambda: False)
        elapsed, cpu = perf_counter() - t, process_time() - c
        if pool.coverage['native'] != 300 or affinity().bit_count() != workers:
            raise RuntimeError('Unexpected coverage or affinity')
        if high and (not flags or not all(flags)):
            raise RuntimeError('Thread QoS request failed')
    hashes = [fight_hash(f) for f in fights]
    rec = dict(pair=pair, high=high, seconds=elapsed, cpu=cpu, threads=cpu/elapsed, **execution,
               worker_requests=len(flags), samples=sum(map(len, fights)), digest=digest(hashes))
    print(rec, flush=True)
    append(root / 'observations.jsonl', rec)
    return hashes, rec


def benchmark(root):
    from src.training import windows_qos as qos
    from src.training.ppo import identity
    from .native_combat.window import affinity, write

    if not qos.request_current_process_below_normal_priority():
        raise RuntimeError('Below-normal priority request failed')
    workers = affinity().bit_count()
    if identity.rollout_library() is None:
        raise RuntimeError(identity.loaded().fallback)
    reports = []
    reference = None
    with tempfile.TemporaryDirectory(dir=root) as folder:
        jobs = plan(root, Path(folder), 4800, workers)
        for pair in range(5):
            for high in ((False, True) if pair % 2 else (True, False)):
                signatures, record = sample(root, jobs, pair, high, workers)
                if reference is None:
                    reference = signatures
                    write(root / 'hashes.json', reference)
                if reference != signatures:
                    raise AssertionError('Ordered fight outputs changed')
                if pair:
                    reports.append(record)
    identity.require_current()
    for high in (False, True):
        times = [r['seconds'] for r in reports if r['high'] == high]
        print('High QoS', high, times, sum(times)/len(times), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-paused', action='store_true', required=True)
    parser.parse_args()
    output = start()
    print('Private directory', output, flush=True)
    benchmark(output)
