"""C ABI and owners. Pointers are borrowed only for the duration of a call."""
import ctypes as ct
import random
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


class Owner:
    def __init__(self, j, desc, controls=None, trace=False):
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
