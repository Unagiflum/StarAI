"""Phase 6 only. Run once from a confirmed training pause, never from tests."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import os
import shutil
import subprocess
import sys
from time import perf_counter as clock, sleep

import numpy as np

from work.ppo import performance_records as records
from src.training import windows_qos
from src.training.ppo import trainer, rollout
from . import ROOT, compact
from .bridge import Control, worker_dll, generate, packed
from .delivery import dispatch, summary, capture, fly, Boundary
from .panels import jobs
from .protocol import schedule, cases, freeze


def write(file,value):
    file.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf8')


def append(file,value):
    with file.open('a',encoding='utf8') as out:
        out.write(json.dumps(value,allow_nan=False)+'\n')


def affinity():
    mask,system = ct.c_size_t(),ct.c_size_t()
    if not ct.windll.kernel32.GetProcessAffinityMask(ct.c_void_p(-1),ct.byref(mask),ct.byref(system)):
        raise ct.WinError()
    return mask.value


def pin(mask):
    if not ct.windll.kernel32.SetProcessAffinityMask(ct.c_void_p(-1),ct.c_size_t(mask)):
        raise ct.WinError()
    if affinity()!=mask:
        raise RuntimeError('Pinning failed')
    windows_qos.request_current_process_below_normal_priority()
    windows_qos.request_current_process_high_qos()
    return mask.bit_count()


def status(_=None):
    kernel = ct.windll.kernel32
    qos = (ct.c_uint32*3)(1,0,0)
    handle = ct.c_void_p(-1)
    ok = kernel.GetProcessInformation(handle,4,ct.byref(qos),ct.sizeof(qos))
    return dict(pid=os.getpid(),peak=records.peak_bytes(),mask=affinity(),
                priority=kernel.GetPriorityClass(handle),qos=list(qos) if ok else None)


def inventory(pool,n):
    if pool is None:
        return []
    workers = {}
    for _ in range(5):
        for row in pool.map(status,range(3*n)):
            workers[row['pid']] = row
        if len(workers)==n:
            break
    return list(workers.values())


def run_arm(run,build,panel,index,serial,arm):
    meta = json.loads((run/'machine.json').read_text())
    mask = meta['single'] if serial else meta['all']
    n = pin(mask)
    tag = f"{index}-{'one' if serial else 'all'}-{arm}"
    out = run/(tag+'.jsonl')
    spec = cases(index,serial,arm)
    if not spec or out.exists():
        raise ValueError(tag)
    trial = 'python' if arm=='control' else arm
    process = trial in ('python','py-sim','process')
    crossing = trial in ('tick','once')
    replay = crossing or trial.endswith('sim') or trial=='record'
    tape = np.load(run/'controls.npy') if replay else None
    batches = [(label,jobs(panel,label,count)) for label,count in spec]
    init = clock()
    compact()
    assets = clock()-init
    init = clock()
    if not process:
        worker_dll(build/('pair.dll' if trial.startswith('pair') else 'general.dll'))
    load = clock()-init
    pack = None
    if trial in ('general','pair','record'):
        init = clock()
        for ship in ('Yehat','Earthling'):
            packed(str(panel/'weights'/(ship+'.npz')))
        pack = clock()-init
    init = clock()
    with (trainer.open_pool(n) if process else nullcontext()) as pool:
        # One untimed panel per arm. Use enough jobs to exercise every worker.
        warm = jobs(panel,'populated',300)[:max(3,n)]
        if crossing:
            b = Boundary(build,warm,tape[:len(warm)])
            try:
                b.advance(trial=='tick')
            finally:
                b.finish()
        else:
            dispatch(trial,build,warm,n,pool,tape)
        ready = clock()-init
        before = inventory(pool,n)
        if any(row['mask']!=mask for row in before):
            raise RuntimeError('Worker affinity')
        append(out,dict(init=ready,assets=assets,load=load,pack=pack,workers=before,parent=status()))
        for label,batch in batches:
            if crossing:
                b = Boundary(build,batch,tape[:len(batch)])
                try:
                    start = clock()
                    b.advance(trial=='tick')
                    elapsed = clock()-start
                finally:
                    got = b.finish()
            else:
                start = clock()
                got = dispatch(trial,build,batch,n,pool,tape)
                elapsed = clock()-start
            # Reading, hashing and comparing outputs never contributes to elapsed.
            simulation = crossing or trial.endswith('sim')
            if simulation:
                results = [list(map(float,row)) for row in got]
                expected = json.loads((run/'states.json').read_text())
            else:
                results = list(map(summary,got))
                expected = json.loads((run/(label+'.json')).read_text())
            if len(got)!=len(batch):
                raise ValueError('Dropped job')
            del got
            diffs = [i for i,r in enumerate(results) if r!=expected[i]]
            append(out,dict(index=index,arm=arm,workers=n,label=label,count=len(batch),seconds=elapsed,
                            changed=diffs,rows=results,peak=records.peak_bytes()))
            if diffs and trial in ('python','py-sim'):
                raise RuntimeError('Python reference changed')
        append(out,dict(final=inventory(pool,n),parent=status()))


def profile_job(item):
    """Separate diagnostic pass for the scheduling model."""
    j = item
    start = clock()
    f = rollout.rollout(j)
    stop = clock()
    return dict(pid=os.getpid(),start=start,stop=stop,ship=j.match.opponent,rows=len(f))


def collect(run,build,panel,n):
    compact()
    with trainer.open_pool(n) as pool:
        for label,count in (('populated',300),('empty',36)):
            batch = jobs(panel,label,count)
            tapes,expected = zip(*fly(pool,capture,batch))
            write(run/(label+'.json'),expected)
            if label=='populated':
                np.save(run/'controls.npy',np.stack(tapes))
                states = dispatch('py-sim',build,batch,n,pool,tapes)
                write(run/'states.json',states)
            for variant in ('general','pair'):
                got = dispatch(variant,build,batch,n)
                rows = list(map(summary,got))
                del got
                diffs = [i for i,r in enumerate(rows) if r!=expected[i]]
                write(run/(label+'-'+variant+'.json'),dict(changed=diffs,rows=rows))
                print(label,variant,'held-out differences',len(diffs),flush=True)
    # The initial tape also fixes the number of requested decisions per side.
    dll = worker_dll(build/'general.dll')
    batch = jobs(panel,'populated',300)
    with ThreadPoolExecutor(1) as executor,Control(dll) as control:
        future = executor.submit(generate,dll,batch,n,control=control)
        while not future.done() and not control.completed():
            sleep(.001)
        start = clock()
        control.cancel()
        try:
            future.result()
        except InterruptedError:
            write(run/'cancel.json',dict(seconds=clock()-start,completed=control.completed()))


def compile_cost(run,build):
    # Report vcvars, compile, LTCG and map generation excluding dumpbin.
    for i in range(3):
        variants = ['general','pair']
        for name in variants[::(-1 if i%2 else 1)]:
            out = run/f'link-{i}-{name}'
            out.mkdir()
            shutil.copyfile(build/'tables.inc',out/'tables.inc')
            cmd = (build/(name+'.cmd')).read_text().split('@dumpbin')[0]
            script = out/(name+'.cmd')
            script.write_text(cmd)
            with (out/'build.log').open('w') as log:
                start = clock()
                subprocess.run([str(script)],cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True)
                elapsed = clock()-start
            append(run/'build.jsonl',dict(variant=name,index=i,seconds=elapsed,
                                          size=(out/(name+'.dll')).stat().st_size))


def child(run,build,panel,*args):
    # Separate private process temp paths, including each Python arm's children.
    subprocess.run([sys.executable,'-B','-m','work.ppo.native_combat','_arm',
                    run.name[4:],build.name[4:],panel.name[4:],*map(str,args)],cwd=ROOT,
                   env={**os.environ,'STARAI_CPP_WINDOW':run.name},check=True)


def window(run,build,panel):
    manifest = freeze(build,panel)
    manifest.update(revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    write(run/'frozen.json',manifest)
    available = affinity()
    machine = records.hardware()
    if available.bit_count()<2:
        raise ValueError('No multicore set available')
    machine.update(all=available,single=available & -available)
    write(run/'machine.json',machine)
    print(run.name,'collecting paired actions',flush=True)
    n = pin(available)
    collect(run,build,panel,n)
    compile_cost(run,build)
    for index,serial,arm in schedule():
        print('round',index+1,'one' if serial else 'all',arm,flush=True)
        child(run,build,panel,index,int(serial),arm)
    for device in ('cpu','cuda'):
        child(run,build,panel,device)
    if freeze(build,panel)['source']!=manifest['source']:
        raise RuntimeError('Runner changed during the window')


def execute_child(run,build,panel,args):
    if os.environ.get('STARAI_CPP_WINDOW')!=run.name:
        raise RuntimeError('Private arm requires the active window')
    if len(args)==1:
        from .projection import projection
        projection(run,panel,args[0],pin(json.loads((run/'machine.json').read_text())['all']))
    else:
        index,serial,arm = args
        run_arm(run,build,panel,int(index),bool(int(serial)),arm)
