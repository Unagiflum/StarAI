import ctypes as ct
import numpy as np
from .fixtures import STATE, job, fixtures, reference
from .bridge import Job, Owner, library


def compare_state(expected, got, quiet=False, tol=1e-10):
    errors = abs(expected-got)>tol
    if not quiet:
        errors[:,5:7]=False
    if not errors.any():
        return
    f = np.where(errors.any(axis=1))[0][0]
    print('first differing tick',f)
    for k in np.where(errors[f])[0][:14]:
        key = ('count','mt','absent','hp1','hp2','quiet1','quiet2','events')[k] if k<8 else (
            str((k-8)//len(STATE))+'.'+STATE[(k-8)%len(STATE)])
        print(key, expected[f,k], got[f,k], 'previous',expected[max(0,f-1),k])
    print('world kinds', expected[f,8::len(STATE)][:int(expected[f,0])],
          got[f,8::len(STATE)][:int(got[f,0])])
    raise AssertionError('state')


def replay(run, binary, seed=131700, cell=0, mode=0, frames=1200, reverse=0):
    fixtures(run)
    j=job(run,seed,cell,mode,frames,reverse)
    expected, trace, controls, raw, logits, events=reference(j)
    dll=library(binary)
    desc=Job()
    owner=Owner(j,desc,controls,True)
    status=dll.batch(ct.byref(desc),1,1)
    compare_state(trace,owner.trace)
    assert status==0
    print('matched',frames,desc.result[:], 'max',abs(trace[:,8:]-owner.trace[:,8:]).max())


def verify(j, dll, live=False):
    from .fixtures import fight_hash
    expected, trace, controls, raw, logits, _ = reference(j)
    desc = Job()
    owner = Owner(j,desc,None if live else controls,True)
    assert dll.batch(ct.byref(desc),1,1) == 0
    actual = owner.fight()
    compare_state(trace,owner.trace,quiet=True)
    np.testing.assert_allclose(raw,owner.raw,rtol=1e-10,atol=1e-10)
    assert fight_hash(expected) == fight_hash(actual)
    return expected,actual


def check_update(root, dll):
    import torch
    from src.training.ppo import learner, rollout
    from src.training.ppo.pace import PaceRule
    torch.set_num_threads(1)
    fixtures(root)
    battles = [job(root,131702,mode,mode,480,record_taken=True,
                   damage_rewards=rollout.DamageRewards(taken=1.4), pace=PaceRule(5))
               for mode in range(3)]
    pairs = [verify(j,dll) for j in battles]
    expected,actual = zip(*pairs)
    np.testing.assert_array_equal(learner.trainable_samples(actual),learner.trainable_samples(expected))
    def update(batch):
        model = learner.PPOLearner(rollout.load_pilot(battles[0].pilot_path),device='cpu',seed=131700)
        stats = model.update(batch,3)
        return stats,model.state_dict()
    stats,trained = update(expected)
    other,received = update(actual)
    assert stats == other
    torch.testing.assert_close(trained,received,rtol=0,atol=0)
    print('Matched learner update',stats)
