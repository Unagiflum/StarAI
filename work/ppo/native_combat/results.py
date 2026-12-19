"""Recalculate the published statistics offline. Does not execute game code."""
import argparse
from collections import Counter, defaultdict
import heapq
import json
from statistics import median

import numpy as np

from . import directory, start
from .protocol import cases


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]


def paired(left, right):
    indices = sorted(left.keys() & right.keys())
    pairs = np.array([(left[i], right[i]) for i in indices])
    ratios = pairs[:, 0] / pairs[:, 1]
    # Each draw preserves both times and all fights of a trial.
    rng = np.random.default_rng(131700)
    draws = rng.integers(len(pairs), size=(10000, len(pairs)))
    totals = pairs[draws].sum(axis=1)
    return dict(rounds=indices, seconds=pairs.tolist(), means=pairs.mean(axis=0).tolist(),
                ratio=float(pairs[:, 0].sum() / pairs[:, 1].sum()),
                median=float(np.median(ratios)), spread=[float(min(ratios)), float(max(ratios))],
                interval=np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5]).tolist())


def queue_span(rows, workers, speed, gaps):
    """Dispatch the next submitted job to the earliest available worker."""
    ready = [0.] * workers
    for row, gap in zip(rows, gaps, strict=True):
        duration = row['stop'] - row['start']
        if row['ship'] == 'Earthling':
            duration /= speed
        heapq.heapreplace(ready, ready[0] + gap + duration)
    return max(ready)


def project(root, device, workers, speeds):
    samples = lines(root / f'{device}.jsonl')
    for sample in samples:
        if any(sample[k] != samples[0][k] for k in ('stats', 'hashes')):
            raise ValueError(f'{device} iterations disagreed')
    means = {key: sum(s['times'][key] for s in samples) / len(samples)
             for key in samples[0]['times']}
    share = means['dispatch'] / means['iteration']
    rows = read(root / f'{device}-durations.json')
    relevant = [r for r in rows if r['ship'] == 'Earthling']
    if len(rows) != 300 or len(relevant) != 12:
        raise ValueError('Unexpected PPO plan')
    # Estimate non-compute gaps in launch order. Keep job durations in
    # submission order. Also replay with no gaps and constant median gaps.
    first = min(r['start'] for r in rows)
    last = {}
    gaps = []
    for r in sorted(rows, key=lambda r: r['start']):
        gaps.append(max(0., r['start'] - last.get(r['pid'], first)))
        last[r['pid']] = r['stop']
    finish = max(last.values())
    service = sum(r['stop'] - r['start'] for r in rows)
    result = dict(means=means, repeats=len(samples), dispatch_share=share,
                  worker_count=len(last), observed_span=finish - first,
                  tail=finish - max(r['start'] for r in rows),
                  pair_service_fraction=sum(r['stop'] - r['start'] for r in relevant) / service)
    for name, speed in speeds.items():
        scenarios = {}
        for mode, extra in [('observed', gaps), ('median', [median(gaps)] * len(rows)),
                            ('none', [0.] * len(rows))]:
            before = queue_span(rows, workers, 1, extra)
            after = queue_span(rows, workers, speed, extra)
            gain = 1 - after / before
            scenarios[mode] = dict(before=before, after=after, dispatch_saving=gain,
                                   iteration_speedup=1 / (1 - share * gain))
        result[name] = dict(rate=speed, pair=scenarios,
                            full_speedup=1 / (1 - share * (1 - 1 / speed)))
    # Rotation is a sensitivity check, not another measurement or a CI.
    changes = []
    for i in range(len(rows)):
        order = rows[i:] + rows[:i]
        zero = [0.] * len(rows)
        changes.append(1 - queue_span(order, workers, speeds['general'], zero)
                       / queue_span(order, workers, 1, zero))
    result['rotation_p05_p50_p95'] = np.percentile(changes, [5, 50, 95]).tolist()
    return result


def analyze(root):
    frozen = read(root / 'frozen.json')
    machine = read(root / 'machine.json')
    workers = machine['all'].bit_count()
    groups = defaultdict(lambda: defaultdict(dict))
    setup = defaultdict(list)
    differences = []
    reference = {key: read(root / f'{key}.json') for key in ('populated', 'empty', 'states')}
    tape = np.load(root / 'controls.npy', allow_pickle=False)
    if len(tape) != len(reference['populated']):
        raise ValueError('Reference job count')
    for i, serial, arm in frozen['schedule']:
        label = 'one' if serial else 'all'
        path = root / f'{i}-{label}-{arm}.jsonl'
        first, *trials, final = lines(path)
        observed = [(r['label'], r['count']) for r in trials]
        if observed != cases(i, serial, arm):
            raise ValueError(f'Incomplete trial {path.name}')
        cpu_mask = machine['single' if serial else 'all']
        processes = [first['parent'], *first['workers'], final['parent'], *final['final']]
        if any(p['mask'] != cpu_mask for p in processes):
            raise ValueError(f'Affinity changed {path.name}')
        setup[f'{label}-{arm}'].append(dict(
            init=first['init'], assets=first['assets'], load=first['load'], pack=first['pack'],
            coverage=len(first['workers']), parent_peak=final['parent']['peak'],
            worker_peaks=sum(w['peak'] for w in final['final']),
            priority=sorted({p['priority'] for p in processes}), qos=first['parent']['qos']))
        for t in trials:
            if (t['arm'], t['index'], t['workers']) != (arm, i, cpu_mask.bit_count()):
                raise ValueError(path.name)
            count = t['count']
            sim = arm.endswith('sim') or arm in ('once', 'tick')
            expected = reference['states' if sim else t['label']][:count]
            diff = [k for k, (a, b) in enumerate(zip(t['rows'], expected, strict=True)) if a != b]
            if diff != t['changed']:
                raise ValueError('Stored disagreement list changed')
            if diff:
                differences.append(dict(file=path.name, jobs=diff))
            groups[label, count, t['label']][arm][i] = t['seconds']
    ratios = {}
    for (label, count, pool), group in groups.items():
        for a, b in [('python', 'general'), ('python', 'pair'), ('general', 'pair'),
                     ('py-sim', 'sim'), ('py-sim', 'pair-sim'), ('sim', 'pair-sim'),
                     ('control', 'python'), ('tick', 'once'), ('process', 'general'),
                     ('python', 'process'), ('record', 'sim'), ('general', 'record')]:
            if a in group and b in group:
                ratios[f'{label}_{count}_{pool}_{a}_{b}'] = paired(group[a], group[b])
    rates = dict(general=ratios['all_300_populated_python_general']['ratio'],
                 small=ratios['all_12_populated_python_general']['ratio'],
                 process=ratios['all_300_populated_python_process']['ratio'], target=5.)
    projections = {device: project(root, device, workers, rates)
                   for device in ('cpu', 'cuda') if (root / f'{device}.jsonl').exists()}
    panels = {}
    for label in ('populated', 'empty'):
        jobs = reference[label]
        pilots = directory(frozen['panel'].removeprefix('cpp-'))
        selections = read(pilots / label / 'panel.json')[:len(jobs)]
        panels[label] = dict(controllers=Counter(row['controller'] for row in selections),
                             rows=sum(j['rows'] for j in jobs), ends=sum(j['ends'] for j in jobs),
                             bootstraps=sum(j['bootstrap'] for j in jobs))
    panels['populated']['decisions'] = int(np.count_nonzero(tape >= 0))
    return dict(run=root.name, panels=panels, setup=setup, differences=differences, ratios=ratios,
                projections=projections)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=directory)
    args = parser.parse_args()
    out = start() / 'analysis.json'
    report = analyze(args.run)
    out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
    print(out)
    for key, item in report['ratios'].items():
        print(key, round(item['ratio'], 4), [round(x, 4) for x in item['interval']])
