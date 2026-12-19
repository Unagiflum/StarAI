"""C ABI and owners. Pointers are borrowed only for the duration of a call."""
import ctypes as ct
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import random
from functools import lru_cache
import numpy as np
from src.training.ppo import rollout
from src.training.baseline import arena
from . import native_manifest as manifest

SHIPS = ("Yehat", "Earthling")
STRIDE = 8 + 26 * 64  # optional diagnostic trace

P, I, D = ct.c_void_p, ct.c_int, ct.c_double


class Pilot(ct.Structure):
    _fields_ = [('weights', P), ('rng', P), ('symmetry', I), ('greedy', I)]


class Job(ct.Structure):
    _fields_ = [('frames', I), ('first', I), ('hp', I*2), ('delay', I*2),
                ('mode', I), ('quietLimit', I), ('quietRate', D), ('dealt', D), ('taken', D),
                ('seeds', P), ('pilot', Pilot*2),
                *[(key,P) for key in 'trace raw logits applied rows actions rewards ends weighted loss'.split()],
                ('result',D*16)]


@lru_cache(maxsize=1)
def library(path, blas_path, binary_hash):
    """Only called on the validated application paths, once per process."""
    if manifest.sha256(path) != binary_hash:
        raise ValueError("Accelerator changed during startup")
    dll = ct.CDLL(str(path))
    if dll.version() != manifest.ABI or dll.job_size() != ct.sizeof(Job):
        raise ValueError("Unexpected PPO library ABI")
    dll.generate.argtypes = [ct.POINTER(Job), P]
    dll.control_new.restype = P
    for fn in (dll.cancel, dll.control_free):
        fn.argtypes = [P]
        fn.restype = None
    blas = dll.blas = ct.CDLL(str(blas_path))
    blas.scipy_openblas_get_num_threads64_.argtypes = []
    blas.scipy_openblas_set_num_threads64_.argtypes = [I]
    blas.scipy_openblas_set_num_threads64_.restype = None
    dll.bind.argtypes = [P, P]
    dll.bind.restype = None
    dll.bind(blas.scipy_cblas_sgemm64_, blas.scipy_cblas_sgemv64_)
    return dll


def eligible(j):
    if not isinstance(j, rollout.RolloutJob) or not 1 <= j.frames <= 7200:
        return False
    m = j.match
    if (m.variant != arena.DEFAULT_VARIANT or m.entry is not None or m.opponent_entry is not None
            or m.challenge_starts is not None or m.opponent_successors
            or m.ship_condition not in arena.CONDITIONS or m.opponent_condition not in arena.CONDITIONS):
        return False
    return (m.ship, m.opponent) == SHIPS or (
        j.opponent.pilot_path is not None and (m.opponent, m.ship) == SHIPS)


def packed(path):
    """Keep each immutable snapshot only for the current submission."""
    w = rollout.PilotWeights.load(path)
    if w.input_size < 682:
        w = w.with_input_size(682)
    if (w.mean.shape != (682,) or w.scale.shape != (682,) or np.any(w.scale <= 0)
            or [(a.shape, b.shape) for a, b in w.layers] !=
            [((512, 682), (512,)), ((512, 512), (512,)), ((24, 512), (24,))]):
        return None
    params = [w.mean, w.scale, *(v.ravel() for layer in w.layers for v in layer)]
    data = np.concatenate(params, dtype=np.float32)
    if not np.isfinite(data).all():
        return None
    return data, w.enforce_symmetry


class Owner:
    def __init__(self, j, pilots, *, trace=False):
        self.j = j
        self.desc = desc = Job()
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
        if trace:
            self.trace = np.zeros((j.frames+1, STRIDE))
            desc.trace = self.trace.ctypes.data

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
            weights, symmetric = pilots[path]
            p = desc.pilot[i]
            p.weights, p.symmetry, p.greedy = weights.ctypes.data, symmetric, i and j.opponent.greedy
            seed = rollout.stable_seed('pilot', ('opponent',key) if i else key)
            rng = np.random.Generator(np.random.PCG64(seed))
            p.rng = rng.bit_generator.ctypes.bit_generator
            self.hold.extend((rng,weights))

    def fight(self):
        result = self.desc.result
        n = int(result[10])
        return rollout.Fight(self.rows[:n], self.actions[:n], self.rewards[:n], self.ends[:n],
                             result[11], self.rows[n] if result[12] else None,
                             self.loss[:n] if self.desc.loss else None,
                             self.weighted[:n] if self.desc.weighted else None)


class Batch:
    """One cancel flag and immutable policy snapshots shared across this batch."""
    def __init__(self, dll, jobs):
        self.dll = dll
        self.pilots = {}
        self.indices = set()
        for index, job in enumerate(jobs):
            if not eligible(job):
                continue
            for path in (job.pilot_path, job.opponent.pilot_path):
                if path is None:
                    continue
                if path not in self.pilots:
                    self.pilots[path] = packed(path)
                if self.pilots[path] is None:
                    break
            else:
                self.indices.add(index)

    def fight(self, job):
        owner = Owner(job, self.pilots)
        status = self.dll.generate(ct.byref(owner.desc), self.ptr)
        if status:
            raise RuntimeError(f"Native PPO fight failed ({status}) for {job.match}")
        return owner.fight()

    def cancel(self):
        self.dll.cancel(self.ptr)

    @contextmanager
    def running(self, workers):
        # The learner is idle during collection. Its NumPy may have been
        # imported before the single-threaded worker environment was set.
        blas = self.dll.blas
        original = blas.scipy_openblas_get_num_threads64_()
        self.ptr = self.dll.control_new()
        if not self.ptr:
            raise MemoryError()
        try:
            if original != 1:
                blas.scipy_openblas_set_num_threads64_(1)
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ppo") as pool:
                yield pool
        finally:
            self.dll.control_free(self.ptr)
            self.ptr = None
            if original != 1:
                blas.scipy_openblas_set_num_threads64_(original)
