"""Construct fitted pair pilots and fixed 25-plan workloads without live data."""
from collections import Counter
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np

from src.training.ppo import identity, learner, rollout, trainer
from work.ppo.performance_inputs import CATALOG, _pool, _row, fixture_pilot
from .fixtures import SHIPS, digest, job

BASE = 141700
PLANS = 25


def fit(root):
    import torch
    torch.set_num_threads(1)
    learner.configure_training('cpu')
    info = {}
    for i,name in enumerate(SHIPS):
        matches = [job(root,131730,c,1,reverse=i).match for c in range(4)]
        data = [rollout.copy_rollout(rollout.CopyJob(m)) for m in matches]
        obs,labels = (np.concatenate(v) for v in zip(*data))
        seed = learner.stream_seed('copy',name,131730,0)
        w,loss = learner.fit_copy(obs,labels,seed=seed,device='cpu',mirror=True)
        w = replace(w,enforce_symmetry=True)
        w.save(root/(name+'.npz'))
        info[name] = dict(seed=seed,samples=len(labels),loss=float(loss),key=w.matchup_key(name))
        print(name,info[name],flush=True)
    return info


def prepare(root, fitted=True):
    pilots = root/'weights'
    pilots.mkdir()
    info = fit(pilots) if fitted else {}
    for ship in CATALOG:
        if ship not in info:
            fixture_pilot(ship).save(pilots/(ship+'.npz'))
    summary = {}
    for label in ['populated','empty']:
        folder = root/label
        folder.mkdir()
        pool = _pool(folder,pilots,label=='populated')
        pool.check_compatible()
        plans = []
        rows = []
        for iteration in range(PLANS):
            state = dict(seed_base=BASE,opponent_scores={})
            session = SimpleNamespace(ship=SHIPS[0],role=trainer.ROLE_MAIN,pool=pool,
                                      iteration=iteration,state=state)
            seeds = trainer.iteration_seeds(BASE,iteration,session.role)
            matches = trainer.training_matches(session.ship,CATALOG,seeds)
            choices = trainer.ShipTraining.opponents_for(session,matches)
            all_rows = [_row(m,op,name) for m,(op,name) in zip(matches,choices,strict=True)]
            selected = [r for r in all_rows if r['opponent']==SHIPS[1]]
            assert len(all_rows)==300 and len(selected)==12
            rows.extend(selected)
            plans.append(all_rows)
        assert len(set((r['seed'],*r['cell']) for r in rows))==300
        (folder/'plans.json').write_text(json.dumps(plans))
        (folder/'panel.json').write_text(json.dumps(rows))
        summary[label] = dict(Counter(r['controller'] for r in rows))
    game = identity.loaded()
    manifest = dict(game=game.fingerprint,assets=game.assets,stack=game.simulation,
                    pilots=info,counts=summary,frames=1200,base=BASE,scores={},
                    files={p.relative_to(root).as_posix():digest(p) for p in root.rglob('*')
                           if p.is_file() and p.relative_to(root).parts[0] in ('weights','populated','empty')})
    (root/'panel.json').write_text(json.dumps(manifest,indent=2))
    print(root.name,summary,digest(root/'panel.json'),flush=True)


def verify_inputs(root):
    data = json.loads((root/'panel.json').read_text())
    if data['game']!=identity.game_fingerprint():
        raise ValueError('Source, assets or stack changed')
    for file,expected in data['files'].items():
        path = root/file
        if not path.resolve().is_relative_to(root) or digest(path)!=expected:
            raise ValueError(path)
    return data


def jobs(root, label, count):
    from src.training.baseline import arena
    if label not in ('populated','empty') or count not in (12,36,300):
        raise ValueError((label,count))
    rows = json.loads((root/label/'panel.json').read_text())[:count]
    result = []
    for row in rows:
        cell = tuple(row['cell'])
        mode = ('neural','coded','original').index(row['controller'])
        j = job(root/'weights',row['seed'],arena.CELLS.index(cell),mode)
        if _row(j.match,j.opponent,row['opponent_id'])!=row:
            raise ValueError(row)
        result.append(j)
    return result
