import ctypes as ct
import numpy as np
from .fixtures import STATE, job, fixtures, reference
from .bridge import Job, Owner, library, generate, Control
from .fixtures import fight_hash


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
    expected, trace, controls, raw, logits, _ = reference(j)
    desc = Job()
    owner = Owner(j,desc,None if live else controls,True)
    assert dll.batch(ct.byref(desc),1,1) == 0
    if live:
        np.testing.assert_array_equal(controls,owner.applied)
        np.testing.assert_allclose(logits,owner.logits,rtol=1e-5,atol=1e-5)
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


def workers(root, dll):
    from dataclasses import replace
    fixtures(root, symmetric=False)
    first = job(root,frames=128)
    jobs = [replace(first,opponent=replace(first.opponent,greedy=True)),
            job(root,131701,2,1,120),job(root,131703,1,2,160)]
    expected = [fight_hash(verify(j,dll,True)[0]) for j in jobs]
    with Control(dll) as c:
        c.cancel()
        try:
            generate(dll,jobs,2,control=c)
        except InterruptedError:
            assert c.completed()==0
        else:
            raise AssertionError('failed to abandon')
    for order in ([2,1,0], [1,2,0,1]):
        with Control(dll) as c:
            got = generate(dll,[jobs[i] for i in order],2,control=c)
            assert c.completed()==len(order)
        assert [fight_hash(f) for f in got] == [expected[i] for i in order]
    print('Unmarked and greedy, abandonment and reordered retry matched')


def errors(ref, actual):
    if ref.shape != actual.shape:
        return dict(shapes=[ref.shape,actual.shape])
    if ref.tobytes() == actual.tobytes():
        return dict(changed=0,max=0,p99=0,rms=0,signed=0,zero_sign=0)
    err = actual.astype(float)-ref
    return dict(changed=int(np.count_nonzero(err)),max=float(abs(err).max()),
                p99=float(np.percentile(abs(err),99)),rms=float(np.mean(err*err)**.5),
                signed=float(err.mean()),
                zero_sign=int(np.sum((actual==0)&(ref==0)&(np.signbit(actual)!=np.signbit(ref)))))


def differential(j, dll):
    from dataclasses import fields
    expected, state, ctl, raw, logits, _ = reference(j)
    result = {'match':repr(j.match),'frames':j.frames}
    for live in (False,True):
        desc = Job()
        o = Owner(j,desc,None if live else ctl,True)
        assert dll.batch(ct.byref(desc),1,1)==0
        got = o.fight()
        split = np.flatnonzero((ctl!=o.applied).any(axis=1))
        end = int(split[0]) if len(split) else j.frames
        stage = result['live' if live else 'replay'] = dict(
            world=errors(state[:end+1],o.trace[:end+1]), observations=errors(raw[:end+1],o.raw[:end+1]),
            expected=fight_hash(expected),actual=fight_hash(got),
            totals=list(desc.result), samples=[len(expected),len(got)],
            quiet=[expected.quiet_cost,got.quiet_cost],controls=errors(ctl,o.applied))
        for field in fields(got):
            a,b = getattr(expected,field.name),getattr(got,field.name)
            if isinstance(a,np.ndarray) and isinstance(b,np.ndarray):
                stage['fight.'+field.name] = errors(a,b)
        if live:
            stage['logits'] = errors(logits[:end+1],o.logits[:end+1])
            if len(split):
                stage['decision_split'] = (end,ctl[end].tolist(),o.applied[end].tolist())
        elif desc.mode:
            o.raw[:] = raw
            assert dll.fixed_script(ct.byref(desc))==0
            stage['script'] = errors(ctl[:,1],o.applied[:,1])
        if stage['world']['changed']:
            try:
                compare_state(state[:end+1],o.trace[:end+1],True,0)
            except AssertionError:
                pass
    return result


def grid(root,paths):
    import json
    fixtures(root)
    jobs = [job(root,131700+i//4,i%4,i%3) for i in range(12)]
    jobs += [job(root,131720,2,2,7200,record_taken=True)]
    report = []
    for binary in paths:
        dll = library(binary)
        for j in jobs:
            result = differential(j,dll)
            report.append(dict(build=binary.stem,**result))
            (root/'agreement.json').write_text(json.dumps(report,indent=2))
            for stage in ('replay','live'):
                data = result[stage]
                assert data['expected']==data['actual'] and not data['controls']['changed'],data
                assert not data.get('script',{}).get('changed'),data
                for key in ('world','observations','logits'):
                    assert data.get(key,{}).get('max',0)<1e-5,data
            print(binary.stem,j.match.seed,j.frames,'matched',flush=True)
        if binary.stem=='general':
            verify(job(root,131702,frames=320,reverse=True),dll,True)
        private = root/binary.stem
        private.mkdir()
        workers(private,dll)


def check_outputs(run, build, panel, saved):
    """Untimed regression against immutable Python Fight digests from a window."""
    import json
    from .delivery import summary
    from .panels import verify_inputs, jobs
    from .fixtures import digest
    verify_inputs(panel)
    frozen = json.loads((saved/'frozen.json').read_text())
    if digest(panel/'panel.json') != frozen['panel_hash']:
        raise ValueError('Reference and pilot fixtures differ')
    report = {}
    for variant in ('general','pair'):
        dll = library(build/(variant+'.dll'))
        for label in ('populated','empty'):
            expected = json.loads((saved/(label+'.json')).read_text())
            batch = jobs(panel,label,len(expected))
            if label=='populated':
                # Decision 1140 exposed a trackability bug in the measured builds.
                case = batch[118]
                assert case.match.seed==141792 and not case.opponent.pilot_path
                details = differential(case,dll)
                report[variant+'.entry'] = details
                assert details['live']['controls']['changed']==0
                assert details['replay']['script']['changed']==0
            changed = []
            for i,j in enumerate(batch):
                got = generate(dll,[j],1)[0]
                if summary(got)!=expected[i]:
                    changed.append(i)
            report[variant+'.'+label] = dict(jobs=len(batch),changed=changed)
            (run/'recheck.json').write_text(json.dumps(report,indent=2))
            print(variant,label,len(batch),'changed',changed,flush=True)
            assert not changed
