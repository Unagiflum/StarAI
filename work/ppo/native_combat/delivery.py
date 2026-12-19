"""Untimed paths shared by the correctness checks and later benchmark."""
import ctypes as ct
from functools import lru_cache
from unittest.mock import patch

import numpy as np
from src.training import contracts
from src.training.baseline import arena
from src.training.ppo import rollout, trainer, league
from .bridge import Job, Owner, generate, one_fight, worker_dll
from .fixtures import fight_hash, job


def summary(f):
    return dict(digest=fight_hash(f),rows=len(f),ends=int(f.ends.sum()),
                quiet=f.quiet_cost,net=f.net_harm,bootstrap=f.final_observation is not None,
                actions=np.bincount(f.actions,minlength=24).tolist())


def capture(j):
    # Avoid heavyweight frame tracing when only the workload tape is needed.
    from src.Battle import computer_control
    controls = np.full((j.frames,2),-1,np.int32)
    guard = computer_control.guard_computer_controls
    run = arena.run_match
    tick = -1

    def observed(match,*,on_step,**kw):
        def step(sim):
            nonlocal tick
            on_step(sim)
            tick = sim.frame_id
        return run(match,on_step=step,**kw)

    def action(chosen,ship,enemy):
        applied = guard(chosen,ship,enemy)
        controls[tick,ship.player-1] = applied.mask
        return applied

    with patch.object(computer_control,'guard_computer_controls',action),patch.object(arena,'run_match',observed):
        f = rollout.rollout(j)
    assert (controls[:,0]>=0).sum()==len(f)
    return controls,summary(f)


@lru_cache(1)
def action_pairs():
    keys = {a.mask:a for a in contracts.ACTION_INDEX_TABLE}
    return {(a,b):{i:keys[k] for i,k in enumerate((a,b),1) if k>=0}
            for a in [-1,*keys] for b in [-1,*keys]}


def python_sim(item):
    j,tape = item
    sim,ledger = arena.new_arena_battle(rollout.with_training_delays(j.match),rebirth=True)
    actions = action_pairs()
    for masks in tape.tolist():
        sim.step(actions=actions[tuple(masks)])
    return (*sim.player1.position,*sim.player2.position,sim.player1.current_hp,sim.player2.current_hp,
            sim.rng.getstate()[1][-1],len(ledger.events))


def fly(pool,fn,items):
    return pool.fly(fn,items,lambda:False)


def dispatch(arm,build,jobs,workers,pool=None,tapes=None):
    if arm=='python':
        return fly(pool,rollout.rollout,jobs)
    if arm=='py-sim':
        return fly(pool,python_sim,zip(jobs,tapes))
    if arm=='process':
        return fly(pool,one_fight,[(build/'general.dll',j) for j in jobs])
    dll = worker_dll(build/('pair.dll' if arm.startswith('pair') else 'general.dll'))
    if arm in ('general','pair'):
        return generate(dll,jobs,workers)
    if arm in ('sim','pair-sim','record'):
        return generate(dll,jobs,workers,tapes=tapes,samples=arm=='record')
    raise ValueError(arm)


class Boundary:
    """Only advancement is between marks in the minimal crossing comparison."""
    def __init__(self,build,jobs,tapes):
        self.dll = worker_dll(build/'general.dll')
        self.owners = [Owner(j,Job(),tape,samples=False) for j,tape in zip(jobs,tapes,strict=True)]
        self.handles = [self.dll.begin_replay(ct.byref(o.desc)) for o in self.owners]
        if not all(self.handles):
            self.finish()
            raise RuntimeError('Initialization')

    def advance(self,individual):
        fn = self.dll.advance
        for handle,o in zip(self.handles,self.owners):
            n = o.j.frames
            for _ in range(n if individual else 1):
                if fn(handle,1 if individual else n):
                    raise RuntimeError('Failed to step')

    def finish(self):
        for handle in self.handles:
            if handle:
                self.dll.end_replay(handle)
        self.handles.clear()
        return [tuple(o.desc.result[:8]) for o in self.owners]


def smoke(run,build,panel):
    from .panels import verify_inputs,jobs as panel_jobs
    verify_inputs(panel)
    for label in ('empty','populated'):
        assert len(panel_jobs(panel,label,300))==300
    jobs = [job(panel/'weights',131750+i,i,i,128) for i in range(3)]
    with trainer.open_pool(2) as pool:
        tapes,ref = zip(*fly(pool,capture,jobs))
        states = dispatch('py-sim',build,jobs,2,pool,tapes)
        names = ['a','b','c']
        scores = {}
        for arm in ('python','general','pair','process','record','sim','pair-sim'):
            got = dispatch(arm,build,jobs,2,pool,tapes)
            if arm.endswith('sim'):
                np.testing.assert_array_equal(states,got)
            else:
                assert list(ref)==list(map(summary,got)),arm
                current = {}
                league.update_scores(current,names,got)
                if scores:
                    assert current==scores
                scores = current
            print(arm,'matched',flush=True)
    for individual in (False,True):
        b = Boundary(build,jobs,tapes)
        try:
            b.advance(individual)
        finally:
            values = b.finish()
        np.testing.assert_array_equal(states,values)
    print('Both crossing paths and league scores matched')
    # Death in the last tick and the first truncated replacement frames.
    from .check import verify
    from .fixtures import fixtures
    from .bridge import Control
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from dataclasses import replace
    sub = run/'terminal'
    sub.mkdir()
    fixtures(sub)
    for name in ('general','pair'):
        dll = worker_dll(build/(name+'.dll'))
        for length in (69,70):
            expected,actual = verify(job(sub,131700,2,2,length),dll,live=True)
            assert actual.ends[-1] and actual.final_observation is None
        # Stop after job zero has reached the completion counter.
        work = [replace(jobs[0],frames=1),replace(jobs[1],frames=1200)]
        with Control(dll) as control, ThreadPoolExecutor(1) as executor:
            future = executor.submit(generate,dll,work,1,control=control)
            wait = Event()
            while not future.done() and not control.completed():
                wait.wait(.001)
            control.cancel()
            try:
                future.result()
            except InterruptedError:
                assert control.completed()==1
            else:
                raise AssertionError('No cancellation')
        assert summary(generate(dll,jobs[1:2],1)[0])==ref[1]
    print('Terminal, interrupted discard and subsequent retry matched')
