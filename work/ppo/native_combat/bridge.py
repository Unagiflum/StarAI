"""C ABI and owners. Pointers are borrowed only for the duration of a call."""
import ctypes as ct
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
    dll.begin_replay.argtypes = [ct.POINTER(Job)]
    dll.begin_replay.restype = P
    dll.advance.argtypes = [P,I]
    dll.end_replay.argtypes = [P]
    dll.end_replay.restype = None
    return dll


@lru_cache(8)
def packed(path):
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
            self.hold.append(weights)

    def fight(self):
        result = self.desc.result
        n = int(result[10])
        return rollout.Fight(self.rows[:n], self.actions[:n], self.rewards[:n], self.ends[:n],
                             result[11], self.rows[n] if result[12] else None,
                             self.loss[:n] if self.desc.loss else None,
                             self.weighted[:n] if self.desc.weighted else None)
