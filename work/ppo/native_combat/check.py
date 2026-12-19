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
