"""C ABI and owners. Pointers are borrowed only for the duration of a call."""
import ctypes as ct
from pathlib import Path
import random
from functools import lru_cache
import numpy as np
from src.training.ppo import rollout
from src.training.baseline import arena
from .fixtures import STRIDE, SHIPS

P, I, D = ct.c_void_p, ct.c_int, ct.c_double


class Pilot(ct.Structure):
    _fields_ = [('weights', P), ('rng', P), ('symmetry', I), ('greedy', I)]


class Job(ct.Structure):
    _fields_ = [('frames', I), ('first', I), ('hp', I*2), ('delay', I*2),
                ('mode', I), ('quietLimit', I), ('quietRate', D), ('dealt', D), ('taken', D),
                ('seeds', P), ('controls', P), ('pilot', Pilot*2),
                *[(key,P) for key in 'trace raw logits applied rows actions rewards ends weighted loss'.split()],
                ('result',D*16)]


def library(path):
    dll = ct.CDLL(str(path.resolve()))
    if dll.version() != ct.sizeof(Job)*(-1 if path.stem=='pair' else 1):
        raise RuntimeError('Unexpected combat library ABI')
    dll.batch.argtypes = [ct.POINTER(Job), I, I]
    dll.generate.argtypes = [ct.POINTER(Job), I, I, P]
    dll.fixed_script.argtypes = [ct.POINTER(Job)]
    dll.control_new.restype = P
    for fn in (dll.cancel, dll.completed, dll.control_free):
        fn.argtypes = [P]
    dll.cancel.restype = dll.control_free.restype = None
    dll.begin_replay.argtypes = [ct.POINTER(Job)]
    dll.begin_replay.restype = P
    dll.advance.argtypes = [P,I]
    dll.end_replay.argtypes = [P]
    dll.end_replay.restype = None
    blas = ct.CDLL(str(next((Path(np.__file__).parent.parent/'numpy.libs').glob('*openblas*.dll'))))
    if blas.scipy_openblas_get_num_threads64_() != 1:
        raise RuntimeError("Use one BLAS thread")
    dll.blas = blas
    dll.bind.argtypes = [P,P]
    dll.bind.restype = None
    dll.bind(blas.scipy_cblas_sgemm64_,blas.scipy_cblas_sgemv64_)
    return dll


@lru_cache(8)
def packed(path):
    from . import OUTPUT
    file = Path(path)
    if file.resolve() != file or not file.is_relative_to(OUTPUT) or not file.relative_to(OUTPUT).parts[0].startswith('cpp-'):
        raise ValueError('Private weights only')
    w = rollout.load_pilot(path)
    params = [w.mean, w.scale, *(v.ravel() for layer in w.layers for v in layer)]
    if [a.shape for a,b in w.layers] != [(512,682),(512,512),(24,512)]:
        raise ValueError('unsupported network')
    return np.concatenate(params, dtype=np.float32), w.enforce_symmetry


class Owner:
    def __init__(self, j, desc, controls=None, trace=False, samples=True):
        self.j = j
        self.desc = desc
        key = rollout.battle_key(j.match)
        first = SHIPS.index(j.match.ship)
        if SHIPS[1-first] != j.match.opponent or not 1 <= j.frames <= 7200:
            raise ValueError('unsupported matchup or length')
        m = rollout.with_training_delays(j.match)
        desc.first, desc.frames = first, j.frames
        from src.Objects.Ships.catalog import SHIP_DEFINITIONS
        for i,(ship,c) in enumerate(((m.ship,m.ship_condition),(m.opponent,m.opponent_condition))):
            desc.hp[i] = arena.spawn_crew(SHIP_DEFINITIONS[ship], c)
        desc.delay[:] = (m.ship_perception_delay,m.opponent_perception_delay)
        self.seeds = np.asarray([random.Random(s).getstate()[1] for s in
                                 (key,'speed|'+key,'original|'+key+'|2')],dtype=np.uint32)
        desc.seeds = self.seeds.ctypes.data
        if controls is not None:
            self.controls = np.ascontiguousarray(controls, np.int32)
            if self.controls.shape != (j.frames,2):
                raise ValueError('controls')
            desc.controls = self.controls.ctypes.data
        if trace:
            self.trace = np.zeros((j.frames+1, STRIDE))
            desc.trace = self.trace.ctypes.data
        if not samples:
            return
        def allocate(name, shape, dtype):
            array = np.zeros(shape, dtype)
            setattr(self, name, array)
            setattr(desc, name, array.ctypes.data)
        n = j.frames
        if trace:
            allocate('raw', (n+1,2,682), np.float64)
            allocate('applied', (n,2), np.int32)
            allocate('logits', (n,2,24), np.float32)
        allocate('rows', (n+1,682), np.float16)
        allocate('actions', n, np.int64)
        for name in ('rewards','ends'):
            allocate(name, n, np.float32)
        factors = j.damage_rewards.factors(m.ship, m.opponent)
        desc.dealt, desc.taken = factors
        if factors != (1.,1.):
            allocate('weighted', n, np.float32)
        if j.record_taken:
            allocate('loss', n, np.float32)
        desc.quietRate = j.pace.cost_per_frame
        desc.quietLimit = j.pace.limit_frames or 7201
        desc.mode = 2 if j.opponent.original else int(j.opponent.pilot_path is None)
        self.hold = []
        for i,path in enumerate((j.pilot_path,j.opponent.pilot_path)):
            if path is None:
                continue
            weights, symmetric = packed(path)
            p = desc.pilot[i]
            p.weights, p.symmetry, p.greedy = weights.ctypes.data, symmetric, i and j.opponent.greedy
            seed = rollout.stable_seed('pilot', ('opponent',key) if i else key)
            rng = np.random.default_rng(seed)
            assert type(rng.bit_generator) is np.random.PCG64
            p.rng = rng.bit_generator.ctypes.bit_generator
            self.hold.extend((rng,weights))

    def fight(self):
        result = self.desc.result
        n = int(result[10])
        return rollout.Fight(self.rows[:n], self.actions[:n], self.rewards[:n], self.ends[:n],
                             result[11], self.rows[n] if result[12] else None,
                             self.loss[:n] if self.desc.loss else None,
                             self.weighted[:n] if self.desc.weighted else None)


class Control:
    def __init__(self, dll):
        self.dll = dll
        self.ptr = dll.control_new()
        if not self.ptr:
            raise MemoryError()

    def cancel(self):
        self.dll.cancel(self.ptr)

    def completed(self):
        return self.dll.completed(self.ptr)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.dll.control_free(self.ptr)
        self.ptr = None


def generate(dll, jobs, workers, *, tapes=None, samples=True, control=None):
    desc = (Job*len(jobs))()
    owners = [Owner(job, d, tapes[i] if tapes is not None else None, samples=samples)
              for i,(job,d) in enumerate(zip(jobs,desc))]
    if control is None:
        status = dll.batch(desc,len(jobs),workers)
    else:
        status = dll.generate(desc,len(jobs),workers,control.ptr)
    if status == 1:
        raise InterruptedError('Batch abandoned')
    if status:
        raise RuntimeError('Native combat failed')
    if samples:
        return [o.fight() for o in owners]
    return [tuple(d.result[:8]) for d in desc]


@lru_cache(2)
def worker_dll(path):
    return library(path)


def one_fight(item):
    path,job = item
    return generate(worker_dll(path), [job], 1)[0]
