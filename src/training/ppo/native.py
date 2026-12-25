"""C ABI and owners. Pointers are borrowed only for the duration of a call."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes as ct
from functools import lru_cache
import random

import numpy as np

from src.training import windows_qos
from src.training.baseline import arena, deployment
from src.training.ppo import rollout
from . import native_manifest as manifest

# These ranges match Kind in native/ppo/core.hpp and index the generated tables.
SHIPS = (
    "Yehat", "Earthling", "Supox", "Spathi", "Druuge", "Thraddash", "Mycon", "Utwig", "Shofixti",
    "KohrAh", "Ilwrath", "ZoqFotPik", "Pkunk", "Umgah", "Syreen", "Arilou", "Androsynth",
    "Mmrnmrhm", "Vux", "Slylandro", "Melnorme", "Chenjesu", "KzerZa", "Orz", "Chmmr",
)
CODED = frozenset(SHIPS)
PROJECTILES = (
    "YehatA1", "EarthlingA1", "SupoxA1", "SpathiA1", "SpathiA2", "DruugeA1", "ThraddashA1",
    "ThraddashA2", "MyconA1", "UtwigA1", "ShofixtiA1", "KohrAhA1", "KohrAhA2", "IlwrathA1",
    "ZoqFotPikA1", "PkunkA1", "SyreenA1", "AndrosynthA1", "MmrnmrhmYWingA1", "VuxA2", "MelnormeA1",
    "MelnormeA2", "ChenjesuA1", "ChenjesuA1Shard", "ChenjesuA2", "KzerZaA1", "KzerZaA2", "OrzA1",
    "OrzA3",
)
KINDS = (
    *SHIPS, *PROJECTILES, "YehatA2", "EarthlingA2", "Asteroid", "Planet", "UtwigA2", "ShofixtiA2",
    "ZoqFotPikA2", "UmgahA1", "SyreenA2", "SyreenCrew", "BattleEffect", "ArilouA1", "ArilouA2",
    "MmrnmrhmXFormA1", "VuxA1", "SlylandroA1", "SlylandroA2", "KzerZaA2Laser", "ChmmrA1",
    "ChmmrA2", "ChmmrSatellite", "ChmmrSatelliteLaser",
)
CAPACITY = 160
STRIDE = 8 + 26 * CAPACITY  # optional diagnostic trace

P, I, D = ct.c_void_p, ct.c_int, ct.c_double


class Pilot(ct.Structure):
    _fields_ = [('weights', P), ('rng', P), ('symmetry', I), ('greedy', I)]


class Evaluation(ct.Structure):
    _fields_ = [('damage', D*2), ('kills', D*2), ('frames', I), ('active', I),
                ('pressure', I), ('longest', I), ('stalled', I), ('lost', I), ('credited', I)]


class Job(ct.Structure):
    _fields_ = [('frames', I), ('kinds', I*2), ('hp', I*2), ('delay', I*2),
                ('mode', I), ('watchOpponent', I), ('quietLimit', I), ('quietRate', D), ('dealt', D), ('taken', D),
                ('seeds', P), ('deployments', P*2), ('pilot', Pilot*2),
                *[(key, P) for key in 'trace raw logits applied rows actions rewards ends weighted loss'.split()],
                ('samples', I), ('bootstrap', I), ('quietCost', D), ('evaluation', ct.POINTER(Evaluation)), ('student', P)]


@lru_cache(maxsize=1)
def library(path, blas_path, binary_hash):
    """Only called on the validated application paths, once per process."""
    if manifest.sha256(path) != binary_hash:
        raise ValueError("Accelerator changed during startup")
    dll = ct.CDLL(str(path))
    if dll.version() != manifest.ABI or dll.job_size() != ct.sizeof(Job):
        raise ValueError("Unexpected PPO library ABI")
    dll.generate.argtypes = [ct.POINTER(Job), P]
    dll.generate_group.argtypes = [ct.POINTER(ct.POINTER(Job)), I, P, P, P]
    dll.compatible_hidden.argtypes = [P, P, P]
    dll.compatible_vector.argtypes = [P, P]
    dll.open_fight.argtypes = [ct.POINTER(Job)]
    dll.open_fight.restype = P
    dll.advance.argtypes = [P, I, ct.POINTER(D)]
    dll.close_fight.argtypes = [P]
    dll.close_fight.restype = None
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


def pilot_paths(j):
    if isinstance(j, rollout.CopyJob):
        return j.student_path, None
    return j.pilot_path, j.opponent.pilot_path


def frame_count(j):
    if isinstance(j, rollout.CopyJob):
        return arena.DEFAULT_FRAMES
    if isinstance(j, rollout.EvaluationJob):
        return j.frame_limit if j.frame_limit is not None else deployment.deployment_frames(j.match.ship)
    return j.frames


def eligible(j):
    """Ordinary fights with both hulls and controllers verified in the native world."""
    if isinstance(j, rollout.CopyJob):
        if j.match.ship not in CODED or j.match.opponent not in CODED:
            return False
    elif isinstance(j, rollout.EvaluationJob):
        if (j.pilot_path is None and j.match.ship not in CODED) or external_script(j):
            return False
    elif not isinstance(j, rollout.RolloutJob) or not j.pilot_path:
        return False
    if not 1 <= frame_count(j) <= 7200:
        return False
    m = j.match
    if (m.variant != arena.DEFAULT_VARIANT or m.entry is not None or m.opponent_entry is not None
            or m.challenge_starts is not None or m.opponent_successors
            or m.ship_condition not in arena.CONDITIONS or m.opponent_condition not in arena.CONDITIONS):
        return False
    return m.ship in SHIPS and m.opponent in SHIPS


def external_script(j):
    return (not isinstance(j, rollout.CopyJob) and j.opponent.pilot_path is None and not j.opponent.original
            and j.match.opponent not in CODED)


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


def _tiles(weights):
    """Store K by 16 consecutive output columns per tile of each hidden layer."""
    # The two AVX loads for one row then fit in a single cache line.
    size = (682 + 512) * 512
    storage = np.empty(size + 15, dtype=np.float32)
    skip = (-storage.ctypes.data % 64) // storage.itemsize
    result = storage[skip:skip + size]
    offset = 1364
    start = 0
    for n in (682, 512):
        matrix = weights[offset:offset + n * 512].reshape(32, 16, n)
        result[start:start + n * 512].reshape(32, n, 16)[:] = matrix.transpose(0, 2, 1)
        start += n * 512
        offset += (n + 1) * 512
    return result


@lru_cache(maxsize=1)
def shared_hidden(dll):
    """Require the known CPU kernel and its exact accumulation order.

    Only called in the training parent with BLAS already single-threaded.
    Use a private deterministic example independent of any pilot or fight.
    """
    features = getattr(np._core._multiarray_umath, "__cpu_features__", {})
    if not all(features.get(f) for f in ("AVX2", "FMA3")):
        return False
    try:
        core = dll.blas.scipy_openblas_get_corename64_
    except AttributeError:
        return False
    core.restype = ct.c_char_p
    if core() != b"Haswell":
        return False
    generator = np.random.Generator(np.random.PCG64(91247))
    w = generator.standard_normal(1364 + (683 + 513) * 512, dtype=np.float32)
    x = generator.standard_normal((6, 682), dtype=np.float32)
    tiles = _tiles(w)
    return dll.compatible_hidden(w.ctypes.data + 1364 * 4, tiles.ctypes.data, x.ctypes.data) == 1


@lru_cache(maxsize=1)
def shared_vector(dll):
    """Also verify the distinct BLAS accumulation used by older pilots."""
    if not shared_hidden(dll):
        return False
    generator = np.random.Generator(np.random.PCG64(91753))
    w = generator.standard_normal((683 + 513) * 512, dtype=np.float32)
    x = generator.standard_normal((3, 682), dtype=np.float32)
    return dll.compatible_vector(w.ctypes.data, x.ctypes.data) == 1


def run_group(dll, owners, tiles, control, opponent_tiles=None):
    """All borrowed arrays and descriptors stay alive through the native call."""
    count = len(owners)
    descriptors = (ct.POINTER(Job) * count)(*(ct.pointer(o.desc) for o in owners))
    enemy = opponent_tiles.ctypes.data if opponent_tiles is not None else None
    return dll.generate_group(descriptors, count, tiles.ctypes.data, enemy, control)


class Owner:
    """Own all borrowed buffers and random states until the fight returns."""

    def __init__(self, j, pilots, *, trace=False):
        from src.Objects.Ships.catalog import SHIP_DEFINITIONS

        if not eligible(j):
            raise ValueError("unsupported matchup or length")
        self.desc = desc = Job()
        checking = isinstance(j, rollout.EvaluationJob)
        copying = isinstance(j, rollout.CopyJob)
        opponent = rollout.BASELINE if copying else j.opponent
        m = rollout.with_evaluation_delays(j.match) if checking else rollout.with_training_delays(j.match)
        n = frame_count(j)
        desc.kinds[:] = (SHIPS.index(m.ship), SHIPS.index(m.opponent))
        desc.frames = n
        desc.hp[:] = (arena.spawn_crew(SHIP_DEFINITIONS[m.ship], m.ship_condition),
                      arena.spawn_crew(SHIP_DEFINITIONS[m.opponent], m.opponent_condition))
        desc.delay[:] = (m.ship_perception_delay, m.opponent_perception_delay)
        key = rollout.battle_key(m)
        keys = (key, "speed|" + key, "original|" + key + "|2")
        self.seeds = np.asarray([random.Random(k).getstate()[1] for k in keys], dtype=np.uint32)
        if self.seeds.shape != (3, 625):
            raise RuntimeError("Unexpected Python Random state")
        desc.seeds = self.seeds.ctypes.data
        # Like ArenaSimulation, use independent streams for each deployment.
        # A permanent replacement must complete entry before it can die again.
        self.deployments = []
        for side, name in enumerate((m.ship, m.opponent)):
            if name == "Chmmr":
                directions = np.asarray([
                    random.Random(f"{key}|{side + 1}|{life}").choice((-1, 1))
                    for life in range(n // 35 + 2)
                ], dtype=np.int32)
                self.deployments.append(directions)
                desc.deployments[side] = directions.ctypes.data
                continue
            if copying or name != "Pkunk":
                continue
            ship = SHIP_DEFINITIONS[name]
            counts = np.zeros(n // 35 + 2, np.int32)
            for life in range(len(counts)):
                for attempt in range(n // 35 + 1):
                    draw = random.Random(f"{key}|rebirth|{side + 1}|{life}|{attempt}").random()
                    if draw >= ship.initial_rebirth_chance * ship.rebirth_chance_decay**attempt:
                        break
                    counts[life] += 1
            self.deployments.append(counts)
            desc.deployments[side] = counts.ctypes.data

        def allocate(name, shape, dtype):
            array = np.zeros(shape, dtype)
            setattr(self, name, array)
            setattr(desc, name, array.ctypes.data)

        if trace:
            allocate("trace", (n + 1, STRIDE), np.float64)
            allocate("raw", (n + 1, 2, 682), np.float64)
            allocate("applied", (n, 2), np.int32)
            allocate("logits", (n, 2, 24), np.float32)
        if checking:
            self.match = m
            self.evaluation = Evaluation()
            desc.evaluation = ct.pointer(self.evaluation)
        else:
            allocate("rows", (n if copying else n + 1, 682), np.float16)
            allocate("actions", n, np.int64)
        if copying:
            allocate("student", n, np.uint8)
            if j.student_path is not None:
                # CopyRecorder draws per stretch of decisions, across replacements.
                length = rollout.STUDENT_STRETCH_FRAMES
                rng = np.random.default_rng(rollout.stable_seed("copy", m.seed))
                draws = rng.random((n + length - 1) // length)
                self.student[:] = np.repeat(draws < float(j.share), length)[:n]
        elif not checking:
            for name in ("rewards", "ends"):
                allocate(name, n, np.float32)
            factors = j.damage_rewards.factors(m.ship, m.opponent)
            desc.dealt, desc.taken = factors
            if factors != (1.0, 1.0):
                allocate("weighted", n, np.float32)
            if j.record_taken:
                allocate("loss", n, np.float32)
            desc.quietRate = j.pace.cost_per_frame
            desc.quietLimit = j.pace.limit_frames or 7201
        desc.mode = 2 if opponent.original else int(opponent.pilot_path is None)
        desc.watchOpponent = not desc.mode or (m.opponent, m.ship) in arena.REENGAGE_AFTER
        self.hold = []
        for side, path in enumerate(pilot_paths(j)):
            if path is None:
                continue
            weights, symmetric = pilots[path]
            p = desc.pilot[side]
            p.weights = weights.ctypes.data
            p.symmetry = symmetric
            p.greedy = opponent.greedy if side else copying or (checking and j.greedy)
            seed = rollout.stable_seed("pilot", ("opponent", key) if side else key)
            rng = np.random.Generator(np.random.PCG64(seed))
            p.rng = rng.bit_generator.ctypes.bit_generator
            self.hold.extend((rng, weights))

    def scripted(self, dll, job):
        from src.training.baseline.controller import BaselineController

        enemy = job.match.opponent
        script = job.opponent.controller(rollout.battle_key(job.match), enemy) or BaselineController(enemy)
        view = (D * 682)()
        handle = dll.open_fight(ct.byref(self.desc))
        if not handle:
            raise RuntimeError(f"Cannot start native fight for {job.match}")
        player = None
        action = -1
        abandon = arena._abandon
        try:
            decisions = 0
            while True:
                if abandon is not None and decisions % arena.ABANDON_CHECK_FRAMES == 0 and abandon.is_set():
                    raise arena.FightAbandoned()
                current = dll.advance(handle, action, view)
                if current == 0:
                    return self.fight()
                if current < 0:
                    raise RuntimeError(f"Native scripted fight failed for {job.match}")
                if current != player:
                    if player is not None:
                        script.reset()
                    player = current
                action = script.decide(view)
                if not 0 <= action < 24:
                    raise ValueError("Invalid scripted action")
                decisions += 1
        finally:
            dll.close_fight(handle)

    def fight(self):
        if self.desc.evaluation:
            e, m = self.evaluation, self.match
            return rollout.Evaluation(
                opponent=m.opponent, seed=m.seed, cell=arena.CELL_CODES[m.ship_condition, m.opponent_condition],
                dealt=e.damage[1] + e.kills[1], taken=e.damage[0] + e.kills[0], frames=e.frames,
                longest_gap=e.longest, active_frames=e.active, pressure_frames=e.pressure,
                longest_without_progress=e.stalled, survived_cap=not e.lost, kills=e.credited,
            )
        n = self.desc.samples
        if self.desc.student:
            return (self.rows[:n] if n else self.rows[:0, :0]), self.actions[:n]
        return rollout.Fight(
            self.rows[:n], self.actions[:n], self.rewards[:n], self.ends[:n], self.desc.quietCost,
            self.rows[n] if self.desc.bootstrap else None,
            self.loss[:n] if self.desc.loss else None,
            self.weighted[:n] if self.desc.weighted else None,
        )


def scripted_fight(job):
    """Run Python strategies in the existing processes, with independent GILs."""
    from .identity import rollout_library
    weights = packed(job.pilot_path)
    if weights is None:
        raise RuntimeError("Native policy changed after dispatch")
    return Owner(job, {job.pilot_path: weights}).scripted(rollout_library(), job)


class Batch:
    """One cancel flag and immutable policy snapshots shared across this batch."""

    def __init__(self, dll, jobs, job_type=None):
        self.dll = dll
        self.pilots = {}
        self.tiles = {}
        self.indices = set()
        self.scripted = set()
        for index, job in enumerate(jobs):
            if (job_type is not None and not isinstance(job, job_type)) or not eligible(job):
                continue
            for path in pilot_paths(job):
                if path is None:
                    continue
                if path not in self.pilots:
                    self.pilots[path] = packed(path)
                if self.pilots[path] is None:
                    break
            else:
                self.indices.add(index)
                if external_script(job):
                    self.scripted.add(index)

    def schedule(self, jobs, workers):
        """Give one worker up to three compatible jobs. Keep enough independent
        tasks to fill the pool, and leave a short tail for load balancing."""
        candidates = {}
        for i, job in enumerate(jobs):
            if i not in self.indices or i in self.scripted or isinstance(job, rollout.CopyJob):
                continue
            if job.pilot_path is not None:
                candidates.setdefault((job.pilot_path, frame_count(job)), []).append(i)
        groups = {}
        self.tiles = {}

        def compatible(path):
            return shared_hidden(self.dll) if self.pilots[path][1] else shared_vector(self.dll)

        def prepare(path):
            if path not in self.tiles:
                weights, symmetric = self.pilots[path]
                # Vector groups reuse the original matrix without a second copy.
                self.tiles[path] = _tiles(weights) if symmetric else weights

        def combine(indices):
            start = 0
            while len(indices) - start >= 2:
                # Four jobs make two pairs. Avoid stranding one of them.
                width = 2 if len(indices) - start == 4 else 3
                group = tuple(indices[start:start + width])
                groups[group[0]] = group
                for i in group[1:]:
                    groups[i] = ()
                start += len(group)

        for (path, _), indices in candidates.items():
            if len(indices) < max(3, workers * 2) or not compatible(path):
                continue
            # Keep a final wave of single jobs for load balancing. Prefer
            # matching both policies, even with different sampling modes.
            bulk = indices[:-workers]
            repeated = {}
            for i in bulk:
                opponent = jobs[i].opponent.pilot_path
                if opponent is not None and compatible(opponent):
                    repeated.setdefault(opponent, []).append(i)
            for opponent, same in repeated.items():
                if len(same) >= 2:
                    prepare(opponent)
                    combine(same)
                elif self._tile_single(jobs[same[0]]):
                    # A mixed group can only tile the trainee. This opponent
                    # runs faster alone with both reflected matrices tiled.
                    groups[same[0]] = (same[0],)
            combine([i for i in bulk if i not in groups])
            prepare(path)
        return [group for i in range(len(jobs)) if (group := groups.get(i, (i,)))]

    def _tile_single(self, job):
        enemy = job.opponent.pilot_path
        return (isinstance(job, rollout.RolloutJob) and enemy is not None
                and self.pilots[job.pilot_path][1] and self.pilots[enemy][1])

    def opponent_tiles(self, jobs):
        enemy = jobs[0].opponent.pilot_path
        return self.tiles.get(enemy) if all(j.opponent.pilot_path == enemy for j in jobs) else None

    def group(self, jobs):
        owners = [Owner(j, self.pilots) for j in jobs]
        other = self.opponent_tiles(jobs)
        if other is None and len(jobs) == 1 and self._tile_single(jobs[0]):
            # Keep this copy for one call only. A large league can
            # have hundreds of distinct opponents in the same batch.
            other = _tiles(self.pilots[jobs[0].opponent.pilot_path][0])
        status = run_group(self.dll, owners, self.tiles[jobs[0].pilot_path], self.ptr, other)
        if status:
            raise RuntimeError(f"Native fight group failed ({status}) for {[j.match for j in jobs]}")
        return [o.fight() for o in owners]

    def fight(self, job):
        # The last wave stays independently schedulable, while still
        # reusing the tile layout already built for the reflected policy.
        if (not isinstance(job, rollout.CopyJob) and job.pilot_path in self.tiles
                and self.pilots[job.pilot_path][1] and not external_script(job)):
            return self.group([job])[0]
        owner = Owner(job, self.pilots)
        if external_script(job):
            return owner.scripted(self.dll, job)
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
            # These threads live only for this batch. A denied QoS request is harmless.
            with ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="ppo",
                initializer=windows_qos.request_current_thread_high_qos,
            ) as pool:
                yield pool
        finally:
            self.dll.control_free(self.ptr)
            self.ptr = None
            if original != 1:
                blas.scipy_openblas_set_num_threads64_(original)
