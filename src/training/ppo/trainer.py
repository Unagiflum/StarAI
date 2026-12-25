"""Train one ship's pilot: start from its Default pilot or a copy of its
baseline, then improve it with PPO.

Progress lives beside the model the game plays (spec D6): ``<Ship>-NN.pth``
and ``.json`` are the pilot. The replaceable ``.ppo.pth`` checkpoint references
the frozen ``.copy.npz`` and an exact prefix of the ship's ``.history.db``.

A ship moves through two stages:

1. Copy: fly the baseline and record its actions, then train a pilot to
   choose them, adding fights where the pilot flies stretches itself so it
   learns what to do after its own mistakes (``COPY_ROUNDS``). A ship with
   a Default pilot (spec D12) skips this: training starts from that pilot,
   at its iteration, unless told to start from the baseline.
2. PPO: each iteration flies ``FIGHTS_PER_ITERATION`` fights against the
   baselines and updates the pilot on them (``learner.PPOLearner``).

The user's pilot file holds the playable pilot, not the newest: the copy or
the Default pilot at first, then each checked pilot (at the end of every
turn) that does at least as well as it on the same fights
(``consider_playable``). The newest lives in the training state.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, replace
import hashlib
import math
import multiprocessing
import os
from pathlib import Path
import random
import shutil
import tempfile
import time
import uuid
from typing import Any, Sequence

import numpy as np

import src.const as const
from src.persistence import EXPECTED_READ_ERRORS, atomic_copy_file, atomic_write_json, read_json, replace_file
from src.training import torch_backend
from src.training.baseline import arena, deployment
from src.training.contracts import OBSERVATION_INPUT_SIZE, SHIP_TYPE_CATALOG_ORDER
from src.training.harm import HARM_VERSION
from src.training.model_registry import (
    PilotRepository,
    StoredPilot,
    metadata_from_state,
    model_basename,
    model_paths,
    pilot_training_state_path,
)
from src.training.pilot_network import PilotWeights, is_pilot_architecture
from src.training.ppo import history, identity
from src.training.ppo.display import damage
from src.training.ppo.identity import fingerprint_files, game_fingerprint
from src.training.ppo import learner as ppo_learner
from src.training.ppo import league as ppo_league
from src.training.ppo.damage_rewards import DamageRewards
from src.training.ppo.pace import DEFAULT_PACE, PaceRule
from src.training.ppo.pilot_files import STATE_VERSION, STORAGE_VERSION
from src.training.ppo.schedule import EXPLOITER_ITERATIONS, PANEL_EVERY, ExploiterSettings, fight_seconds, recorded_limit
from src.training.ppo.rollout import (
    CopyJob,
    Evaluation,
    EvaluationJob,
    Opponent,
    RolloutJob,
    copy_rollout,
    evaluate,
    rollout,
    stable_seed,
    training_matches,
)


STATE_FORMAT = "starai-ppo"
STAGE_COPY = "copy"
STAGE_PPO = "ppo"
DEFAULT_TARGET_ITERATIONS = 200
# 25 opponents x 4 starting conditions x 3 seeds.
SEEDS_PER_ITERATION = 3
FIGHTS_PER_ITERATION = len(SHIP_TYPE_CATALOG_ORDER) * len(arena.CELLS) * SEEDS_PER_ITERATION
# Training seeds start here; evaluation seeds are never trained on. An
# iteration flies seeds base + 10 * iteration + k.
TRAINING_SEED_BASE = 100_000
# Keep the original 30-iteration reservation even for shorter exploiters.
# Changing it would shift endless main runs into previously used seeds.
EXPLOITER_SEED_BASE = 1_000_000
EXPLOITER_SEED_STRIDE = 1_000
EXPLOITER_RESERVED_SEEDS = 300
EVALUATION_SEEDS = (1000, 1001)
# How often a pool flying fights asks whether the player has paused.
POLL_SECONDS = 0.1
FINAL_SEEDS = tuple(range(2000, 2010))
# Copy rounds: the baseline alone on COPY_FIRST_SEEDS, then rounds where the
# copy flies COPY_STUDENT_SHARE of the stretches.
COPY_FIRST_SEEDS = (0, 1, 2)
COPY_ROUNDS = 4
COPY_SEEDS_PER_ROUND = 2
COPY_STUDENT_SHARE = 0.8
PILOT_DESCRIPTION = "PPO pilot"
# A finished exploiter's check (``exploiter_check``) is kept in this file in
# its ship's pool folder, one record per exploiter.
EXPLOITER_CHECKS_FILE = ppo_league.EXPLOITER_CHECKS_FILE
# Opponents named in the check's line in the log, most gained first.
EXPLOITER_GAINS_SHOWN = 3
ROLE_MAIN = ppo_league.MAIN
ROLE_EXPLOITER = ppo_league.EXPLOITER
# The fewest seconds between progress reports while fights are flown.
STATUS_EVERY_SECONDS = 1.0
# A copy's agreement with its baseline is measured on this many frames.
AGREEMENT_FRAMES = 20_000
# Opponents named in the pace summary's longest quiet spells.
LONGEST_SHOWN = 5
# The baseline flies a check's fights the same way every time until the game
# changes, so its results are kept in this folder of the user's models, one
# file per ship, under a fingerprint of the game (``game_fingerprint``): a
# check then flies only the pilot.
BASELINE_CHECKS_DIRECTORY = "baseline_checks"
BASELINE_CHECKS_FORMAT = 3
CHECK_OBJECTIVE = "deployment_harm"


def iteration_seeds(base, iteration, role):
    first = base + iteration * 10
    if role == ROLE_MAIN and first >= EXPLOITER_SEED_BASE:
        reserved = EXPLOITER_RESERVED_SEEDS
        block, offset = divmod(first - EXPLOITER_SEED_BASE, EXPLOITER_SEED_STRIDE - reserved)
        first = EXPLOITER_SEED_BASE + block * EXPLOITER_SEED_STRIDE + reserved + offset
    return [first + k for k in range(SEEDS_PER_ITERATION)]


def pilot_arrays(pilot: PilotWeights) -> dict[str, Any]:
    """A pilot as plain arrays, for the training state file."""

    arrays = {
        "mean": pilot.mean,
        "scale": pilot.scale,
        "layers": [[weight, bias] for weight, bias in pilot.layers],
    }
    if pilot.enforce_symmetry:
        arrays["enforce_symmetry"] = True
    return arrays


def pilot_from_arrays(arrays: Mapping[str, Any]) -> PilotWeights:
    return PilotWeights(
        mean=np.asarray(arrays["mean"], np.float32),
        scale=np.asarray(arrays["scale"], np.float32),
        enforce_symmetry=arrays.get("enforce_symmetry", False),
        layers=tuple(
            (np.asarray(weight, np.float32), np.asarray(bias, np.float32))
            for weight, bias in arrays["layers"]
        ),
    )


def widen_state_inputs(state: dict[str, Any], input_size: int = OBSERVATION_INPUT_SIZE) -> int | None:
    """Give training state made for fewer observation inputs the ones added
    since, in place, as ``PilotWeights.with_input_size`` gives a pilot
    them: zero weights, a mean of 0 and a spread of 1, in the copy, the
    champion, the policy, the teacher and the critic, and zero moments in
    their optimizers. Every pilot in it plays as before and can learn to
    use the new inputs. Returns the size it had, or None when unchanged.
    State for more inputs is left for ``_check_inputs`` to refuse."""

    copy = state.get("copy")
    if copy is None:
        return None
    old = int(np.asarray(copy["mean"]).shape[0])
    if old >= int(input_size):
        return None
    state["copy"] = pilot_arrays(pilot_from_arrays(copy).with_input_size(input_size))
    champion = state.get("champion")
    if champion:
        champion["pilot"] = pilot_arrays(
            pilot_from_arrays(champion["pilot"]).with_input_size(input_size)
        )
    learner = state.get("learner")
    if learner is not None:
        torch = torch_backend.require_torch()
        extra = int(input_size) - old

        def widened(tensor, fill: float = 0.0):
            if not torch.is_tensor(tensor) or tensor.dim() not in (1, 2) or tensor.shape[-1] != old:
                return tensor
            padding = torch.full((*tensor.shape[:-1], extra), fill, dtype=tensor.dtype)
            return torch.cat([tensor, padding.to(tensor.device)], dim=-1)

        for name in ("policy", "teacher"):
            if name not in learner:
                continue
            network = learner[name]
            network["input_mean"] = widened(network["input_mean"])
            network["input_scale"] = widened(network["input_scale"], 1.0)
            network["layers.0.weight"] = widened(network["layers.0.weight"])
        learner["critic"]["0.weight"] = widened(learner["critic"]["0.weight"])
        for name in ("policy_optimizer", "critic_optimizer"):
            # Only the first layer's weight reads the inputs: its moments
            # are the only ones of the inputs' width.
            for moments in learner[name]["state"].values():
                for key, value in moments.items():
                    if torch.is_tensor(value) and value.dim() == 2:
                        moments[key] = widened(value)
    return old


class MissingCopyError(RuntimeError):
    """The only reason to skip a scheduled exploiter."""


class PilotInUseError(RuntimeError):
    """The user's pilot file holds a model training didn't write; it must be
    moved first."""


class Paused(Exception):
    """The player paused part-way through a step. Nothing of the step was
    saved, so it is dropped: training continues from the last save, and the
    step is flown again (on the same seeds) when the run resumes."""


def collect(pool, function, jobs, should_abort: Callable[[], bool], each=None) -> list:
    """``pool.map(function, jobs)``, calling ``each`` with the count done
    after every result. When ``should_abort`` says so, ``Paused`` is raised.

    A ``FightPool`` flies them (``FightPool.fly``), giving up the fights
    under way. Any other pool (a plain executor, a test's stand-in) is
    mapped: the fights not yet begun are cancelled, and the workers finish
    the ones under way."""

    if should_abort():
        raise Paused()
    fly = getattr(pool, "fly", None)
    if fly is not None:
        return fly(function, jobs, should_abort, each)
    results = []
    found = pool.map(function, jobs, chunksize=1)
    try:
        for result in found:
            results.append(result)
            if should_abort():
                raise Paused()
            if each is not None:
                each(len(results))
    finally:
        # Closing the results cancels the fights still waiting for a worker.
        close = getattr(found, "close", None)
        if close is not None:
            close()
    return results


def is_pilot(stored: StoredPilot) -> bool:
    metadata = stored.metadata if isinstance(stored.metadata, Mapping) else {}
    return is_pilot_architecture(metadata.get("architecture"))


def flyable_pilot(stored: StoredPilot) -> PilotWeights:
    """A stored pilot as weights that read today's observations. A pilot of
    an older schema gains the newer inputs with zero weights."""

    from src.training.model_loader import load_inference_model

    loaded = load_inference_model(stored, device_choice="cpu")
    network = getattr(loaded.model, "inner", loaded.model)
    return PilotWeights.from_network(network).with_input_size(OBSERVATION_INPUT_SIZE)


def back_up_user_pilot(repository: PilotRepository, ship: str) -> Path | None:
    """Move every file of the user's pilot to ``models_backup`` beside the
    models folder; return the folder they went to."""

    base = model_basename(ship)
    user_dir = repository.user_dir
    files = [
        path
        for path in user_dir.glob("*")
        if path.is_file() and (path.name.startswith(base + ".") or path.name.startswith("_" + base + "."))
    ]
    if not files:
        return None
    target = user_dir.parent / "models_backup" / f"{base}_{time.strftime('%Y%m%d-%H%M%S')}"
    target.mkdir(parents=True, exist_ok=True)
    for path in files:
        shutil.move(str(path), str(target / path.name))
    return target


def moved_line(repository: PilotRepository, ship: str, moved: Path | None) -> str:
    """The log line for a backed-up pilot, naming the folder from the game's
    data folder (the full path doesn't fit the training screen's log)."""

    shown = moved
    if moved is not None:
        try:
            shown = moved.relative_to(repository.user_dir.parent)
        except ValueError:
            pass
    return f"Moved the old {model_basename(ship)} to {shown}"


class FightPool:
    """The worker processes that fly fights (``open_pool``): a context
    manager, as the executor it wraps. ``fly`` lets a pause take effect
    within a fraction of a second."""

    def __init__(self, executor, workers: int, abandon, accelerator=None):
        self.accelerator = accelerator
        self.coverage = {"native": 0, "scripted": 0, "python": 0}
        self.grouped_fights = 0
        self.grouped_opponents = 0
        self.on_coverage = None
        self.executor = executor
        self.workers = max(1, int(workers))
        # Set while the workers are to give up their fights
        # (``arena.abandon_fights_on``).
        self.abandon = abandon

    def __enter__(self) -> "FightPool":
        return self

    def __exit__(self, *exception) -> bool:
        self.executor.shutdown(wait=True, cancel_futures=True)
        return False

    def map(self, function, jobs, chunksize: int = 1):
        yield from self.executor.map(function, jobs, chunksize=chunksize)
        identity.require_current()

    def fly(self, function, jobs, should_abort: Callable[[], bool], each=None) -> list:
        """``function`` over ``jobs`` in the workers, results in ``jobs``
        order, calling ``each`` with the count done after every result.

        Each worker has one task (up to three fights), so none waits queued
        where it can't be cancelled, and ``should_abort`` is asked every
        ``POLL_SECONDS``, not only as results come. When it says so, or a
        fight fails, the fights under way are given up (their step is
        dropped, so their results would be thrown away) and, once they
        have stopped, ``Paused`` (or the failure) is raised."""

        jobs = list(jobs)
        job_type = None
        if function is rollout:
            job_type = RolloutJob
        elif function is evaluate:
            job_type = EvaluationJob
        elif function is copy_rollout:
            job_type = CopyJob
        if self.accelerator is not None and job_type is not None:
            from .native import Batch
            batch = Batch(self.accelerator, jobs, job_type)
            if batch.indices:
                with batch.running(min(self.workers, len(batch.indices))) as threads:
                    return self._dispatch(function, jobs, should_abort, each, batch, threads)
        return self._dispatch(function, jobs, should_abort, each)

    def _dispatch(self, function, jobs, should_abort, each, batch=None, threads=None):
        # A group advances on a single worker and shares only the matrix
        # reads. Store every result by its original job index.
        schedule = batch.schedule(jobs, self.workers) if batch is not None else [(i,) for i in range(len(jobs))]
        results: list = [None] * len(jobs)
        running: dict = {}
        started = finished = 0
        grouped = both = 0
        self.abandon.clear()
        try:
            while finished < len(jobs):
                while started < len(schedule) and len(running) < self.workers:
                    indices = schedule[started]
                    index = indices[0]
                    if len(indices) > 1:
                        group = [jobs[i] for i in indices]
                        grouped += len(group)
                        if batch.opponent_tiles(group) is not None:
                            both += len(group)
                        future = threads.submit(batch.group, group)
                    elif batch is not None and index in batch.scripted:
                        from .native import scripted_fight
                        future = self.executor.submit(scripted_fight, jobs[index])
                    elif batch is not None and index in batch.indices:
                        future = threads.submit(batch.fight, jobs[index])
                    else:
                        future = self.executor.submit(function, jobs[index])
                    running[future] = indices
                    started += 1
                done, _waiting = wait(running, timeout=POLL_SECONDS, return_when=FIRST_COMPLETED)
                for future in done:
                    indices = running.pop(future)
                    values = future.result() if len(indices) > 1 else (future.result(),)
                    for index, value in zip(indices, values, strict=True):
                        results[index] = value
                        finished += 1
                        if each is not None:
                            each(finished)
                if should_abort():
                    raise Paused()
        except BaseException:
            self.abandon.set()
            if batch is not None:
                batch.cancel()
            # They stop within a few frames; a fight that ends meanwhile is
            # thrown away all the same.
            wait(running)
            self.abandon.clear()
            raise
        identity.require_current()
        # Only count completed dispatches. A native group contributes each
        # fight once. Scripted workers use C++ physics with Python decisions.
        accelerated = len(batch.indices) if batch is not None else 0
        scripted = len(batch.scripted) if batch is not None else 0
        self.coverage["native"] += accelerated - scripted
        self.coverage["scripted"] += scripted
        self.coverage["python"] += finished - accelerated
        self.grouped_fights += grouped
        self.grouped_opponents += both
        if self.on_coverage and finished:
            self.on_coverage(**self.coverage)
        return results


def open_pool(workers: int | None = None) -> FightPool:
    """Worker processes for fights, below normal priority (``arena``)."""

    # Load torch first: it sizes its thread pool from OMP_NUM_THREADS when it
    # loads, and the learner in this process should keep every core.
    torch_backend.require_torch()
    for name in identity.WORKER_THREADS:
        # One thread per worker: they share the CPUs.
        os.environ.setdefault(name, "1")
    # Hash the game before the workers start and load it, so the baseline's
    # kept results are filed under the code they fly (``game_changed``).
    identity.require_current()
    expected = game_fingerprint()
    count = int(workers or arena.DEFAULT_WORKERS)
    context = multiprocessing.get_context()
    abandon = context.Event()
    executor = ProcessPoolExecutor(
        max_workers=count,
        mp_context=context,
        initializer=arena._worker_init,
        initargs=(arena.DEFAULT_PERCEPTION_DELAY, abandon, True, expected),
    )
    return FightPool(executor, count, abandon, identity.rollout_library())


def paired_difference(base: Sequence[float], other: Sequence[float]) -> tuple[float, float]:
    """Mean of ``other - base`` over the same fights, and its 95% half-width."""

    return _mean_interval(np.asarray(other, float) - np.asarray(base, float))


def _mean_interval(values: np.ndarray) -> tuple[float, float]:
    """Sample mean and 95% half-width for outputs or paired differences."""

    if len(values) < 2:
        return float(values.mean()) if len(values) else 0.0, math.inf
    return float(values.mean()), float(1.96 * values.std(ddof=1) / math.sqrt(len(values)))


def pace_summary(ship: str, base, rows, pace: PaceRule = DEFAULT_PACE) -> dict[str, Any]:
    """How the pilot's longest quiet spells (``deployment.Pace``) compare
    with the baseline's in the same fights: P90s and shares over the pace
    limit the pilot trains under (``pace``), in seconds, and the opponents
    where the pilot goes over the limit in more fights than the baseline,
    most first. With the rule off there is no limit: the limit and the
    shares are None and no opponent is listed."""

    limit = pace.limit_frames

    def over(row) -> bool:
        return limit is not None and row.longest_gap > limit

    quieter = []
    for opponent in SHIP_TYPE_CATALOG_ORDER:
        mine = [row for row in rows if row.opponent == opponent]
        theirs = [row for row in base if row.opponent == opponent]
        mine_over, theirs_over = sum(map(over, mine)), sum(map(over, theirs))
        if limit is not None and mine_over > theirs_over:
            quieter.append([opponent, mine_over, theirs_over, len(mine)])
    quieter.sort(key=lambda item: item[2] - item[1])
    longest = []
    for opponent in SHIP_TYPE_CATALOG_ORDER:
        mine = [row.longest_gap for row in rows if row.opponent == opponent]
        theirs = [row.longest_gap for row in base if row.opponent == opponent]
        if mine:
            longest.append([
                opponent,
                float(np.mean(mine)) / const.FPS,
                float(np.mean(theirs)) / const.FPS if theirs else None,
            ])
    longest.sort(key=lambda item: -item[1])
    return {
        "limit": None if limit is None else limit / const.FPS,
        "pilot_p90": deployment.p90_gap(rows) / const.FPS,
        "baseline_p90": deployment.p90_gap(base) / const.FPS,
        "pilot_over": None if limit is None else deployment.cell_share(rows, over),
        "baseline_over": None if limit is None else deployment.cell_share(base, over),
        "quieter": quieter,
        # The opponents the pilot is quiet against longest: the mean of each
        # fight's longest quiet spell, the pilot's and the baseline's.
        "longest": longest[:LONGEST_SHOWN],
    }


def summarize(rows) -> dict[str, float]:
    return {
        "dealt": float(np.mean([row.dealt for row in rows])),
        "taken": float(np.mean([row.taken for row in rows])),
        "net": float(np.mean([row.net for row in rows])),
        "life_seconds": float(np.mean([row.frames for row in rows]) / const.FPS),
        "kills": float(np.mean([row.kills for row in rows])),
        "survived_cap": float(np.mean([row.survived_cap for row in rows])),
        "active_seconds": float(np.mean([row.active_frames for row in rows]) / const.FPS),
        "pressure_frames": float(np.mean([row.pressure_frames for row in rows])),
        "progress_p90": deployment.p90_gap(rows, lambda row: row.longest_without_progress) / const.FPS,
        "over_progress": deployment.cell_share(rows, lambda row: row.longest_without_progress > deployment.PROGRESS_LIMIT),
        "empty": deployment.cell_share(rows, lambda row: row.dealt <= deployment.HARM_EPSILON),
        "empty_survivor": deployment.cell_share(
            rows, lambda row: row.dealt <= deployment.HARM_EPSILON and row.survived_cap
        ),
        "early_empty_loss": deployment.cell_share(
            rows, lambda row: row.dealt <= deployment.HARM_EPSILON and not row.survived_cap
            and row.active_frames <= deployment.PACE_LIMIT
        ),
    }


def check_frames(fight_frames: int, seeds) -> int:
    """Routine checks match PPO. Final-test survivors get twice as long."""

    return 2 * fight_frames if tuple(seeds) == FINAL_SEEDS else fight_frames


def evaluation_fingerprint(
    ship: str, seeds=EVALUATION_SEEDS, *, greedy=True, fight_frames: int = arena.DEFAULT_FRAMES
) -> str:
    """Key the ordered fight panel independently of the build that flew it."""
    seeds = tuple(seeds)
    rules = (
        HARM_VERSION, CHECK_OBJECTIVE, ship, seeds, bool(greedy), SHIP_TYPE_CATALOG_ORDER,
        arena.CELLS, arena.DEFAULT_PERCEPTION_DELAY, check_frames(fight_frames, seeds),
    )
    return hashlib.sha256(repr(rules).encode("utf-8")).hexdigest()


def game_changed() -> bool:
    """Monitor the code and dependencies used by live workers and cached baseline fights."""
    return identity.game_changed()


def baseline_checks_directory(repository: PilotRepository) -> Path:
    return repository.user_dir / BASELINE_CHECKS_DIRECTORY


class PilotChecks:
    """A ship's pilot against every baseline, paired with the baseline flying
    the same fights. Needs no training state, so any pilot the game can play
    can be checked: the Default pilot, one installed by hand or in training.

    ``status`` hears progress as ``ShipTraining``'s does. With ``store``, a
    folder, the baseline's results are kept there by game and fight panel
    (``BASELINE_CHECKS_DIRECTORY``).
    """

    def __init__(
        self,
        ship: str,
        *,
        log: Callable[[str], None] = print,
        status: Callable[[str, int | None, int | None], None] | None = None,
        store: Path | None = None,
        pace: PaceRule = DEFAULT_PACE,
        fight_frames: int = arena.DEFAULT_FRAMES,
    ):
        self.ship = ship
        self.pace = pace
        self.fight_frames = int(fight_frames)
        self.log = log
        self.status = status or (lambda text, done=None, total=None: None)
        self.store = Path(store) if store is not None else None
        self.work = Path(tempfile.mkdtemp(prefix=f"starai-ppo-{ship}-"))
        self._baseline_rows: dict[str, list[Evaluation]] = {}
        # Whether the log has heard that the game changed (``_game_changed``).
        self._told_changed = False
        # The player's pause: when it says so, fights stop part-way (``Paused``).
        self.should_abort: Callable[[], bool] = lambda: False

    def close(self) -> None:
        shutil.rmtree(self.work, ignore_errors=True)

    def pilot_file(self, pilot: PilotWeights, name: str) -> str:
        """Save ``pilot`` where workers can read it; return the path."""

        path = self.work / f"{name}.npz"
        pilot.save(path)
        return str(path)

    def fly(self, pool, function, jobs, label: str, *, done: int = 0, total: int | None = None) -> list:
        """``pool.map(function, jobs)``, telling ``status`` how many fights
        of ``label`` are done; ``Paused`` if ``should_abort`` cuts it short."""

        total = len(jobs) + done if total is None else total
        reported = 0.0
        self.status(label, done, total)

        def each(count):
            nonlocal reported
            now = time.time()
            if now - reported >= STATUS_EVERY_SECONDS:
                reported = now
                self.status(label, done + count, total)

        results = collect(pool, function, jobs, self.should_abort, each)
        self.status(label, done + len(results), total)
        return results

    def _panel_key(self, seeds, *, greedy=True) -> str:
        return evaluation_fingerprint(self.ship, seeds, greedy=greedy, fight_frames=self.fight_frames)

    def baseline_rows(self, pool, seeds=EVALUATION_SEEDS, *, label="Checking", total=None):
        """The baseline's results on ``seeds``: kept from earlier, or flown
        (and kept)."""

        seeds = tuple(int(seed) for seed in seeds)
        matches = training_matches(self.ship, SHIP_TYPE_CATALOG_ORDER, seeds)
        rows = self._known_baseline_rows(seeds, matches)
        if rows is None:
            limit = check_frames(self.fight_frames, seeds)
            rows = self.fly(
                pool, evaluate, [EvaluationJob(m, None, frame_limit=limit) for m in matches], label,
                total=total or 2 * len(matches),
            )
            self._baseline_rows[self._panel_key(seeds)] = rows
            self._store_baseline_rows(seeds, rows)
        return rows

    def _known_baseline_rows(self, seeds: tuple[int, ...], matches) -> list[Evaluation] | None:
        """The baseline's results on ``seeds`` from this process or the
        store, or None if they must be flown."""

        key = self._panel_key(seeds)
        if key in self._baseline_rows:
            return self._baseline_rows[key]
        stored = self._read_store().get(key)
        if not isinstance(stored, list) or len(stored) != len(matches):
            return None
        try:
            rows = [Evaluation(**row) for row in stored]
        except TypeError:
            return None
        if any(
            (row.opponent, row.seed, row.cell) != (
                match.opponent, match.seed, arena.CELL_CODES[match.ship_condition, match.opponent_condition]
            )
            for row, match in zip(rows, matches)
        ):
            return None
        self._baseline_rows[key] = rows
        return rows

    def _store_path(self) -> Path | None:
        return None if self.store is None else self.store / f"{self.ship}.json"

    def _read_store(self, *, check_disk: bool = True) -> dict[str, Any]:
        """The ship's kept baseline results by seeds, if the game they were
        flown in is the one this process loaded and, with ``check_disk``,
        still the one on disk (``game_changed``)."""

        path = self._store_path()
        if path is None or not path.exists():
            return {}
        try:
            found = read_json(path)
        except EXPECTED_READ_ERRORS:
            return {}
        if (
            not isinstance(found, Mapping)
            or found.get("format") != BASELINE_CHECKS_FORMAT
            or found.get("ship") != self.ship
            or found.get("fingerprint") != game_fingerprint()
            or not isinstance(found.get("checks"), Mapping)
        ):
            return {}
        if check_disk and self._game_changed():
            return {}
        return dict(found["checks"])

    def _game_changed(self) -> bool:
        """``game_changed``, said once in the log."""

        changed = game_changed()
        if changed and not self._told_changed:
            self._told_changed = True
            self.log(
                f"{self.ship}: the game on disk has changed since training started, so the baseline's "
                "check results are neither reused nor kept until training starts again"
            )
        return changed

    def _store_baseline_rows(self, seeds: tuple[int, ...], rows) -> None:
        path = self._store_path()
        if path is None:
            return
        if self._game_changed():
            # These were flown by code that is no longer on disk.
            return
        checks = self._read_store(check_disk=False)
        checks[self._panel_key(seeds)] = [asdict(row) for row in rows]
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(path, {
                "format": BASELINE_CHECKS_FORMAT,
                "fingerprint": game_fingerprint(),
                "ship": self.ship,
                "checks": checks,
            })
        except OSError as error:
            self.log(f"{self.ship}: couldn't keep the baseline's check results ({error})")

    def evaluate_pilot(self, pool, pilot_path: str, seeds=EVALUATION_SEEDS, *, greedy=True, iteration=None):
        """The pilot against every baseline on ``seeds``, paired with the
        baseline flying the same fights. Keep ordered output rows for
        selection and separate net rows for fleet picking."""

        seeds = tuple(int(seed) for seed in seeds)
        matches = training_matches(self.ship, SHIP_TYPE_CATALOG_ORDER, seeds)
        fresh = self._known_baseline_rows(seeds, matches) is None
        total = len(matches) * (2 if fresh else 1)
        base = self.baseline_rows(pool, seeds, total=total)
        limit = check_frames(self.fight_frames, seeds)
        rows = self.fly(
            pool, evaluate, [EvaluationJob(m, pilot_path, greedy, frame_limit=limit) for m in matches], "Checking",
            done=total - len(matches), total=total,
        )
        difference, half_width = paired_difference(
            [row.net for row in base], [row.net for row in rows]
        )
        dealt_difference, dealt_half = paired_difference(
            [row.dealt for row in base], [row.dealt for row in rows]
        )
        by_opponent = {}
        by_cell = {}
        if len(base) != len(rows) or any(
            (b.opponent, b.seed, b.cell) != (r.opponent, r.seed, r.cell) for b, r in zip(base, rows)
        ):
            raise ValueError("Pilot and baseline must fly the same ordered starts.")
        for opponent in SHIP_TYPE_CATALOG_ORDER:
            paired = [(b, r) for b, r in zip(base, rows) if r.opponent == opponent]
            by_opponent[opponent] = paired_difference([b.dealt for b, _ in paired], [r.dealt for _, r in paired])
            by_cell[opponent] = {}
            for cell in deployment.CELL_ORDER:
                starts = [(b, r) for b, r in paired if r.cell == cell]
                if starts:
                    mean, half = paired_difference([b.dealt for b, _ in starts], [r.dealt for _, r in starts])
                    by_cell[opponent][cell] = {
                        "difference": mean, "half_width": half if len(starts) > 1 else None,
                        "empty": sum(r.dealt <= deployment.HARM_EPSILON for _, r in starts),
                        "baseline_empty": sum(b.dealt <= deployment.HARM_EPSILON for b, _ in starts),
                    }
        return {
            "iteration": iteration,
            "harm": HARM_VERSION,
            "objective": CHECK_OBJECTIVE,
            "frame_limit": limit,
            "panel_key": self._panel_key(seeds, greedy=greedy),
            "seeds": list(seeds),
            "pilot": summarize(rows),
            "baseline": summarize(base),
            "net_difference": difference,
            "net_half_width": half_width,
            "dealt_difference": dealt_difference,
            "dealt_half_width": dealt_half,
            "by_opponent": by_opponent,
            "by_cell": by_cell,
            "pace": pace_summary(self.ship, base, rows, self.pace),
            "outputs": [float(row.dealt) for row in rows],
            "baseline_outputs": [float(row.dealt) for row in base],
            "nets": [float(row.net) for row in rows],
            "baseline_nets": [float(row.net) for row in base],
        }

    def report(self, result: Mapping[str, Any], tag: str) -> None:
        pilot, base = result["pilot"], result["baseline"]
        self.log(
            f"{self.ship} {tag} over {result['frame_limit'] / const.FPS:g} s, "
            f"damage dealt {damage(pilot['dealt']):.3f} vs baseline {damage(base['dealt']):.3f} "
            f"({damage(result['dealt_difference']):+.3f} ±{damage(result['dealt_half_width']):.3f}), "
            f"taken {damage(pilot['taken']):.3f} vs {damage(base['taken']):.3f}, "
            f"net {damage(pilot['net']):+.3f} vs {damage(base['net']):+.3f}"
        )
        self.log(
            f"{self.ship} progress gap P90 {pilot['progress_p90']:.1f}s vs {base['progress_p90']:.1f}s, "
            f"empty deployments {pilot['empty']:.0%} vs {base['empty']:.0%}, "
            f"early empty losses {pilot['early_empty_loss']:.0%} vs {base['early_empty_loss']:.0%}"
        )
        losses = sorted(
            (mean, name) for name, (mean, half) in result["by_opponent"].items() if mean + half < 0
        )
        if losses:
            self.log(f"{self.ship} opponents with clear output losses ({len(losses)}), worst first, "
                     + ", ".join(f"{name} {damage(mean):+.3f}" for mean, name in losses[:5]))
        pace = result["pace"]
        line = (
            f"{self.ship} {tag} pace: P90 quiet spell {pace['pilot_p90']:.1f}s (baseline "
            f"{pace['baseline_p90']:.1f}s, "
        )
        if pace["limit"] is None:
            line += "pace limit off)"
        else:
            line += (
                f"limit {pace['limit']:.0f}s); over the limit in "
                f"{pace['pilot_over']:.0%} of fights (baseline {pace['baseline_over']:.0%})"
            )
        if pace["quieter"]:
            line += "; over it more often than the baseline vs " + ", ".join(
                f"{opponent} {mine}/{count} (baseline {theirs})"
                for opponent, mine, theirs, count in pace["quieter"]
            )
        self.log(line)


# Deployment harm differences this small are ties.
TIE_TOLERANCE = 1e-9
# Per-fight results kept in a check, left out of the pilot's metadata.
CHECK_ROW_KEYS = ("nets", "baseline_nets", "outputs", "baseline_outputs")


def without_rows(result: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """A check without its per-fight results, for the pilot's metadata."""

    if result is None:
        return None
    return {key: value for key, value in result.items() if key not in CHECK_ROW_KEYS}


def fleet_matchups(ship, champion):
    """Absolute net harm for a fresh pick against strong and weak opponents.

    Reconstruct the checked fights in their original order. Each column
    averages the same seeds. The latest check may belong to a losing
    challenger, so only use the playable pilot's own rows.
    """
    matches = training_matches(ship, SHIP_TYPE_CATALOG_ORDER, EVALUATION_SEEDS)
    nets = champion.get("nets", ())
    if len(nets) != len(matches) or tuple(champion.get("seeds", ())) != EVALUATION_SEEDS:
        return None
    values = {
        name: {condition: [] for condition in arena.CONDITIONS}
        for name in SHIP_TYPE_CATALOG_ORDER
    }
    for match, net in zip(matches, nets):
        if match.ship_condition == arena.STRONG:
            values[match.opponent][match.opponent_condition].append(net)
    return {
        name: [round(sum(column) / len(column), 5) for column in columns.values()]
        for name, columns in values.items()
    }


def current_harm(result: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    """``result`` with its margins over the baseline blank if they were
    scored under another harm (``HARM_VERSION``)."""

    if result is None or result.get("harm") == HARM_VERSION:
        return result
    return {
        **result,
        "net_difference": None,
        "net_half_width": None,
        "dealt_difference": None,
        "dealt_half_width": None,
        "by_opponent": {},
        "by_cell": {},
    }


def _cache_dealt_mean(result) -> None:
    """Compute the absolute interval once, including on resuming old checks."""

    if "dealt_mean" not in result and result.get("outputs"):
        mean, half = _mean_interval(np.asarray(result["outputs"], float))
        result["dealt_mean"] = mean
        result["dealt_mean_half_width"] = half if math.isfinite(half) else None


def result_history(evaluations, panels, *, champion=None) -> dict[str, list[dict[str, Any]]]:
    """Every check's and panel's result, for the pilot's metadata and the
    training screen's chart: each with its iteration and the harm it was
    scored under (``HARM_VERSION``; None before checks recorded it). A
    panel from before panels recorded it takes its turn's check's: the
    latest check at or before its iteration."""

    # A rechecked incumbent can still be selected. Use its matching check
    # at that iteration in the history, leaving the training records intact.
    if champion and champion.get("outputs"):
        by_iteration = {int(result.get("iteration") or 0): result for result in evaluations}
        by_iteration[champion["iteration"]] = dict(champion)
        evaluations = [by_iteration[at] for at in sorted(by_iteration)]
    checks = []
    for result in evaluations:
        if result.get("dealt_difference") is None and result.get("net_difference") is None:
            continue
        _cache_dealt_mean(result)
        checks.append({
            "iteration": int(result.get("iteration") or 0),
            "harm": result.get("harm"),
            "frame_limit": recorded_limit(result),
            "dealt_mean": result.get("dealt_mean"),
            "dealt_mean_half_width": result.get("dealt_mean_half_width"),
            "dealt_difference": result.get("dealt_difference"),
            "dealt_half_width": result.get("dealt_half_width"),
            "net_difference": result.get("net_difference"),
            "net_half_width": result.get("net_half_width"),
        })
    pools = []
    for panel in panels:
        if panel.get("pool_newer") is None:
            continue
        iteration = int(panel.get("iteration") or 0)
        if "harm" in panel:
            harm = panel["harm"]
        else:
            earlier = [check for check in checks if check["iteration"] <= iteration]
            harm = earlier[-1]["harm"] if earlier else None
        pools.append({
            "iteration": iteration, "harm": harm, "frame_limit": recorded_limit(panel),
            "pool_newer": float(panel["pool_newer"]),
        })
    return {"checks": checks, "panels": pools}


def _routine_panel(ship: str, result: Mapping[str, Any], fight_frames: int) -> bool:
    # Earlier v4 records have seeds and harm, but their fingerprint also
    # covered the entire build. Only new records have a separate panel key.
    return (
        result.get("harm") == HARM_VERSION
        and tuple(result.get("seeds", ())) == EVALUATION_SEEDS
        and recorded_limit(result) == fight_frames
        and result.get("panel_key") in (None, evaluation_fingerprint(ship, fight_frames=fight_frames))
    )


def playable_comparison(champion: Mapping[str, Any], result: Mapping[str, Any]) -> tuple[float, float] | None:
    """The paired output difference of ``result`` over the playable pilot's check,
    fight by fight, or None if they didn't fly the same fights."""

    panel, other = champion.get("panel_key"), result.get("panel_key")
    if (
        champion.get("harm") != result.get("harm")
        or recorded_limit(champion) != recorded_limit(result)
        or (panel is not None and other is not None and panel != other)
        or list(champion.get("seeds", ())) != list(result.get("seeds", ()))
    ):
        return None
    theirs, mine = champion.get("outputs"), result.get("outputs")
    if not theirs or not mine or len(theirs) != len(mine):
        return None
    return paired_difference(theirs, mine)


def pilot_name(iteration: int) -> str:
    return "the copy" if int(iteration) == 0 else f"iteration {int(iteration)}"


def copy_agreement(pilot: PilotWeights, observations: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """How often ``pilot`` picks the baseline's action: on every frame, and
    on the frames where the baseline fires a weapon or its special, the rare
    frames that matter most."""

    from src.training.contracts import action_for_index

    labels = np.asarray(labels)
    if len(labels) == 0:
        return 0.0, 0.0
    weapon = np.array(
        [action.a1 or action.a2 for action in map(action_for_index, range(int(labels.max()) + 1))]
    )[labels]
    choices = pilot.logits(np.asarray(observations, np.float32)).argmax(1)
    agrees = choices == labels
    return float(agrees.mean()), float(agrees[weapon].mean()) if weapon.any() else 0.0


def sample_evenly(count: int, most: int) -> np.ndarray:
    """At most ``most`` indices spread evenly over ``count`` frames, so a
    sample meets every opponent rather than the last few."""

    if count <= most:
        return np.arange(count)
    return np.linspace(0, count - 1, most).astype(np.int64)


class ShipTraining:
    """One ship's pilot training, into the user's pilot files.

    A new pilot starts from a copy of the ship's baseline. Default pilots
    play no part in training (spec D12).

    With ``role`` ``ROLE_EXPLOITER`` it trains an exploiter instead: a pilot
    started from the main pilot's copy and trained only against the other
    ships' current pilots, which joins the opponent pool when done. An
    exploiter has no pilot file; its state lives in the pool folder.

    ``status`` hears what it is doing, for the training screen: a word and,
    where there are steps, how many are done of how many (``"Panel", 340,
    1200``).

    ``on_update`` hears the iteration reached as each update is made, before
    the iteration's check (at the end of a turn) and its save.
    """

    def __init__(
        self,
        ship: str,
        *,
        repository: PilotRepository | None = None,
        device: str | None = None,
        log: Callable[[str], None] = print,
        replace_existing: bool = False,
        pool: ppo_league.OpponentPool | None = None,
        role: str = ROLE_MAIN,
        exploiter_run: tuple[int, int] | None = None,
        exploiter_settings: ExploiterSettings = ExploiterSettings(),
        status: Callable[[str, int | None, int | None], None] | None = None,
        on_update: Callable[[int], None] | None = None,
        pace: PaceRule = DEFAULT_PACE,
        damage_rewards: DamageRewards = DamageRewards(),
        fight_frames: int = arena.DEFAULT_FRAMES,
    ):
        if ship not in SHIP_TYPE_CATALOG_ORDER:
            raise ValueError(f"unknown ship {ship!r}")
        self.ship = ship
        self.pace = pace
        self.damage_rewards = damage_rewards
        self.fight_frames = int(fight_frames)
        self.repository = repository or PilotRepository(
            const.DEFAULT_PILOTS_PATH, const.MODELS_PATH
        )
        self.device, self.runtime = ppo_learner.configure_training(device)
        self.log = log
        self.status = status or (lambda text, done=None, total=None, **_: None)
        self._report_batches = status is not None
        self.on_update = on_update
        self.pool = pool
        self.role = role
        self.exploiter_settings = exploiter_settings
        if pool is not None:
            pool.check_compatible()
        self.model_path, self.metadata_path = model_paths(self.repository.user_dir, ship)
        self.history_start = None
        main_state_path = pilot_training_state_path(self.model_path)
        if role == ROLE_EXPLOITER:
            if pool is None:
                raise ValueError("an exploiter needs the opponent pool")
            self.state_path = pool.ship_directory(ship) / "exploiter.ppo.pth"
        else:
            self.state_path = main_state_path
            self._check_user_pilot(replace_existing)
        self.state = self._load_state()
        self._saved_iteration = self.iteration if self.state_path.exists() else None
        self._migrating = self._saved_iteration is not None and not self.state.pop("external", False)
        if role == ROLE_EXPLOITER and self.state["copy"] is None:
            # Start from the main pilot's copy of the baseline.
            main = _resume_state(main_state_path, ship, ROLE_MAIN, self.runtime) if main_state_path.exists() else None
            if main is None or main.get("copy") is None:
                raise MissingCopyError(f"{ship} has no copy to start an exploiter from")
            self.state["copy"] = main["copy"]
            self.state["stage"] = STAGE_PPO
            # D7 schedules one whole exploiter at a time. No pool insertion
            # intervenes before its first save. A saved, unfinished exploiter
            # keeps its original identity even across Clear Schedule.
            self.state["exploiter_run"] = exploiter_run or (main["iteration"], 0)
            slot = pool.next_sequence() - 1
            self.state["seed_base"] = EXPLOITER_SEED_BASE + EXPLOITER_SEED_STRIDE * slot
        self.learner: ppo_learner.PPOLearner | None = None
        self.checks = PilotChecks(
            ship, log=log, status=self.status, store=baseline_checks_directory(self.repository),
            pace=pace, fight_frames=self.fight_frames,
        )
        # When this training last saved (time.time()), or None: a pause
        # drops the work after it.
        self.saved_at: float | None = None

    # ----- the user's pilot and state ------------------------------------

    def _check_user_pilot(self, replace_existing: bool) -> None:
        current = self.repository.user_pilot(self.ship)
        if current.is_user and self.state_path.exists():
            training = (current.metadata or {}).get("training")
            if isinstance(training, Mapping):
                self.history_start = training.get("history_start")
        # A model this training didn't write (an older network, or a pilot
        # installed by hand) is moved aside, never overwritten.
        if current.is_user and not self.state_path.exists():
            if not replace_existing:
                kind = "a pilot without training state" if is_pilot(current) else "a model that isn't a pilot"
                raise PilotInUseError(f"{model_basename(self.ship)} holds {kind}")
            moved = back_up_user_pilot(self.repository, self.ship)
            self.log(moved_line(self.repository, self.ship, moved))

    def _load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            return _resume_state(self.state_path, self.ship, self.role, self.runtime)
        return {
            "format": STATE_FORMAT,
            "version": STATE_VERSION,
            "ship": self.ship,
            "role": self.role,
            "runtime": self.runtime,
            "seed_base": TRAINING_SEED_BASE,
            "stage": STAGE_COPY,
            "iteration": 0,
            "copy": None,
            "learner": None,
            "history": [],
            "evaluations": [],
            "panels": [],
            "opponent_scores": {},
            "last_snapshot": None,
            # Time spent on this ship: in all, and on its copy.
            "seconds": 0.0,
            "copy_seconds": 0.0,
        }

    @property
    def stage(self) -> str:
        return str(self.state["stage"])

    @property
    def iteration(self) -> int:
        return int(self.state["iteration"])

    def _history_iteration(self, iteration: int) -> int:
        """Translate a lifetime iteration for the training log and panel cadence."""

        return max(0, iteration - self.history_start["iteration"]) if self.history_start else iteration

    def _pilot_label(self, iteration: int) -> str:
        if self.history_start:
            return f"iteration {self._history_iteration(iteration)}"
        return pilot_name(iteration)

    def _save(self, pilot: PilotWeights, *, note: str) -> None:
        """Commit training before publishing the playable pilot and progress."""
        if self.learner is not None:
            self.state["learner"] = self.learner.state_dict()
        packed = dict(self.state, version=STORAGE_VERSION)
        if self._migrating:
            backup = self.state_path.with_suffix(".v4.pth")
            if not backup.exists():
                atomic_copy_file(self.state_path, backup)
        if self.state["copy"] is not None:
            frozen = pilot_from_arrays(self.state["copy"])
            path = _copy_path(self.state_path)
            if not self.state.get("copy_key"):
                frozen.save(path)
                self.state["copy_key"] = frozen.matchup_key(self.ship)
            packed["copy_key"] = self.state["copy_key"]
            packed["copy_width"] = frozen.input_size
            packed.pop("copy")
            if packed["learner"] is not None:
                packed["learner"] = {k: v for k, v in packed["learner"].items() if k != "teacher"}
        if self.role == ROLE_MAIN:
            self._retire_scores()
            database = history.database_path(self.model_path)
            ref = history.append(database, self.state, result_history)
            for name in history.SERIES:
                packed.pop(name, None)
            packed["history_ref"] = ref
            playable = self.playable_pilot(pilot)
            metadata = self._model_metadata(playable, note=note, ref=ref)
            packed["publication"] = metadata
            packed.pop("unselected_pilot", None)
            if not self.state.get("champion"):
                packed["unselected_pilot"] = pilot_arrays(playable)
        _write_state(self.state_path, packed)
        self._migrating = False
        self._saved_iteration = self.iteration
        self.saved_at = time.time()
        if self.role == ROLE_MAIN:
            history.attach(self.state, database, ref, validate=False)
            self.state["publication"] = metadata
            _publish(self.model_path, self.metadata_path, playable, metadata)

    def _retire_scores(self):
        """Pool sequence numbers are never reused. Archive evicted opponents."""
        if self.pool is None:
            return
        active = {entry.name for entry in self.pool.all_entries()}
        scores = self.state["opponent_scores"]
        retired = {key: scores.pop(key) for key in list(scores)
                   if key.count(":") == 3 and key not in active}
        if retired:
            self.state.setdefault("retired_scores", []).append(
                {"iteration": self.iteration, "scores": retired}
            )

    def playable_pilot(self, newest: PilotWeights) -> PilotWeights:
        """The pilot the game flies: the best checked so far (``champion``),
        or ``newest`` before any check has chosen one."""

        champion = self.state.get("champion")
        return pilot_from_arrays(champion["pilot"]) if champion else newest

    def _model_metadata(self, pilot: PilotWeights, *, note: str, ref: dict) -> dict:
        key = pilot.matchup_key(self.ship)
        previous = self.state.get("publication", {})
        same = previous.get("training", {}).get("weights_key") == key
        progress = {
            # Older games match this field against the playable weights.
            "completed_batches": previous["progress"]["completed_batches"] if same else self.iteration,
            "training_iteration": self.iteration,
            "stage": self.stage,
            "seconds": float(self.state.get("seconds", 0.0)),
            "copy_seconds": float(self.state.get("copy_seconds", 0.0)),
        }
        # Keep the lifetime records for learning and selection, but only
        # publish results since Clear History to the training screen.
        evaluations = self.state["evaluations"]
        panels = self.state["panels"]
        cutoff = self.history_start["iteration"] if self.history_start else -1
        latest = evaluations[-1] if evaluations else None
        if latest and int(latest.get("iteration") or 0) <= cutoff:
            latest = None
        latest = current_harm(latest)
        panel = None
        if panels:
            panel = {key: value for key, value in panels[-1].items() if key != "results"}
            if int(panel.get("iteration") or 0) <= cutoff:
                panel = None
        champion = self.state.get("champion")
        playable = None
        scored = False
        if champion:
            # Scored under another harm, its margin shows blank until it is
            # checked again (``_recheck_playable``).
            scored = champion.get("harm") == HARM_VERSION
            playable = {
                "iteration": int(champion["iteration"]),
                "frame_limit": recorded_limit(champion),
                "dealt_mean": float(np.mean(champion["outputs"])) if scored and champion.get("outputs") else None,
                "dealt_difference": champion.get("dealt_difference") if scored else None,
                "dealt_half_width": champion.get("dealt_half_width") if scored else None,
                "net_difference": champion.get("net_difference") if scored else None,
                "net_half_width": champion.get("net_half_width") if scored else None,
                "matchups": fleet_matchups(self.ship, champion) if scored else None,
            }
            note = f"{note}; flies {pilot_name(champion['iteration'])}"
        metadata = metadata_from_state(
            ship=self.ship,
            description=PILOT_DESCRIPTION,
            architecture=pilot.architecture(),
            training={
                "method": "ppo",
                "state_version": STORAGE_VERSION,
                "save_id": uuid.uuid4().hex,
                "weights_key": key,
                "history_ref": ref,
                "harm": HARM_VERSION,
                "note": note,
                "pace": self.pace.to_json(),
                "fight_seconds": self.fight_frames / const.FPS,
                "latest_evaluation": without_rows(latest),
                "latest_panel": panel,
                "playable": playable,
                "history": result_history(
                    [], [], champion=champion if scored and champion["iteration"] > cutoff else None,
                ),
            },
            progress=progress,
        )
        if self.history_start is not None:
            metadata["training"]["history_start"] = self.history_start
        return metadata

    @property
    def _work(self) -> Path:
        return self.checks.work

    def _pilot_file(self, pilot: PilotWeights, name: str) -> str:
        return self.checks.pilot_file(pilot, name)

    def close(self) -> None:
        self.checks.close()

    def _fly(self, pool, function, jobs, label: str, *, done: int = 0, total: int | None = None) -> list:
        return self.checks.fly(pool, function, jobs, label, done=done, total=total)

    def _spent(self, began: float) -> None:
        self.state["seconds"] = float(self.state.get("seconds", 0.0)) + time.time() - began

    # ----- evaluation -----------------------------------------------------

    def baseline_rows(self, pool, seeds=EVALUATION_SEEDS, *, label="Checking", total=None):
        return self.checks.baseline_rows(pool, seeds, label=label, total=total)

    def evaluate_pilot(self, pool, pilot_path: str, seeds=EVALUATION_SEEDS, *, greedy=True):
        """The pilot against every baseline on ``seeds`` (``PilotChecks``)."""

        return self.checks.evaluate_pilot(pool, pilot_path, seeds, greedy=greedy, iteration=self.iteration)

    def _report(self, result: Mapping[str, Any], tag: str) -> None:
        self.checks.report(result, tag)

    def consider_playable(self, result: Mapping[str, Any], pilot: PilotWeights) -> bool:
        """Make the checked ``pilot`` the one the game flies if it did at
        least as well as the playable pilot on the same fights, fight by
        fight; the first check makes it playable. Returns whether it did.

        Every check flies the same fights (``EVALUATION_SEEDS``), so picking
        the best of many flatters the winner: the final test (``FINAL_SEEDS``)
        is how good the chosen pilot is.
        """

        if not _routine_panel(self.ship, result, self.fight_frames):
            self.log(f"{self.ship} needs a current check before choosing a playable pilot")
            return False
        iteration = int(result.get("iteration") or 0)
        champion = self.state.get("champion")
        compared = playable_comparison(champion, result) if champion else None
        if champion and compared is None:
            self.log(f"{self.ship} keeps its playable pilot until the checks can be paired")
            return False
        elif compared is not None:
            difference, half = compared
            # A tie plays the newer pilot; rounding mustn't make it a loss.
            if difference < -TIE_TOLERANCE:
                self.log(
                    f"{self.ship} {self._pilot_label(iteration)} vs the playable "
                    f"{self._pilot_label(champion['iteration'])}: {damage(difference):+.3f} ±{damage(half):.3f}; "
                    "it stays out of play"
                )
                return False
            self.log(
                f"{self.ship} {self._pilot_label(iteration)} vs the playable "
                f"{self._pilot_label(champion['iteration'])}: {damage(difference):+.3f} ±{damage(half):.3f}; it plays now"
            )
        self.state["champion"] = {
            "iteration": iteration,
            "harm": result.get("harm"),
            "frame_limit": self.fight_frames,
            "panel_key": result.get("panel_key"),
            "pilot": pilot_arrays(pilot),
            "seeds": list(result.get("seeds", ())),
            "outputs": list(result["outputs"]),
            "dealt_difference": result["dealt_difference"],
            "dealt_half_width": result["dealt_half_width"],
            "nets": list(result.get("nets", ())),
            "net_difference": result.get("net_difference"),
            "net_half_width": result.get("net_half_width"),
        }
        return True

    def _recheck_playable(self, pool) -> None:
        """Refresh missing or incompatible scores before pairing fights."""

        champion = self.state.get("champion")
        if not champion:
            return
        same_harm = champion.get("harm") == HARM_VERSION
        fights = len(EVALUATION_SEEDS) * len(arena.CELLS) * len(SHIP_TYPE_CATALOG_ORDER)
        if (
            _routine_panel(self.ship, champion, self.fight_frames)
            and len(champion.get("nets", ())) == fights
            and len(champion.get("outputs", ())) == fights
        ):
            return
        iteration = int(champion["iteration"])
        pilot = pilot_from_arrays(champion["pilot"])
        result = self.checks.evaluate_pilot(pool, self._pilot_file(pilot, "playable"), iteration=iteration)
        champion.update(
            harm=result["harm"],
            frame_limit=result["frame_limit"],
            panel_key=result["panel_key"],
            seeds=list(result.get("seeds", ())),
            outputs=list(result["outputs"]),
            dealt_difference=result["dealt_difference"],
            dealt_half_width=result["dealt_half_width"],
            nets=list(result.get("nets", ())),
            net_difference=result.get("net_difference"),
            net_half_width=result.get("net_half_width"),
        )
        self.log(
            f"{self.ship} {self._pilot_label(iteration)}, the playable pilot, checked again under "
            f"the new {'evaluation rules' if same_harm else 'scoring rules'}, damage dealt "
            f"{damage(result['dealt_difference']):+.3f} ±{damage(result['dealt_half_width']):.3f} vs baseline"
        )

    def _check_copy_for_play(self, pool) -> None:
        """Training state from before pilots were chosen by their checks has
        no playable pilot: check the copy, so the newest must beat it."""

        if self.state.get("champion") or self.state.get("copy") is None:
            return
        copy = pilot_from_arrays(self.state["copy"])
        result = self.checks.evaluate_pilot(pool, self._pilot_file(copy, "copy"), iteration=0)
        self.consider_playable(result, copy)

    # ----- stages ---------------------------------------------------------

    def make_copy(self, pool, should_stop: Callable[[], bool] = lambda: False) -> bool:
        """Copy the baseline; return False if stopped before it finished."""

        began = time.time()
        jobs = [CopyJob(m) for m in training_matches(self.ship, SHIP_TYPE_CATALOG_ORDER, COPY_FIRST_SEEDS)]
        self.status("Copying", 1, COPY_ROUNDS)
        observations, labels = self._copy_data(pool, jobs)
        pilot = None
        for round_index in range(COPY_ROUNDS):
            self.status("Copying", round_index + 1, COPY_ROUNDS)
            seed = ppo_learner.stream_seed("copy", self.ship, self.state["seed_base"], round_index)
            pilot, loss = ppo_learner.fit_copy(observations, labels, device=self.device, seed=seed)
            if round_index == COPY_ROUNDS - 1:
                # From the first playable check through PPO, keep the mode
                # with the copy so exploiters and resumed runs inherit it.
                pilot = replace(pilot, enforce_symmetry=True)
            # Agreement says how often the copy picks the baseline's action,
            # not how well it fights: the copy's check after the last round
            # does that. The frames are spread over every opponent.
            sample = sample_evenly(len(labels), AGREEMENT_FRAMES)
            learned = copy_agreement(pilot, observations[sample], labels[sample])
            line = (
                f"{self.ship} copy round {round_index + 1}/{COPY_ROUNDS}: {len(labels)} frames, "
                f"loss {loss:.3f}, agrees {learned[0]:.1%} (weapon frames {learned[1]:.1%}) "
                "on frames it learned from"
            )
            if round_index == COPY_ROUNDS - 1 or should_stop():
                self.log(f"{line} [{time.time() - began:.0f}s]")
                if round_index == COPY_ROUNDS - 1:
                    break
                return False
            student = self._pilot_file(pilot, f"student_{round_index}")
            first = 10 + COPY_SEEDS_PER_ROUND * round_index
            seeds = range(first, first + COPY_SEEDS_PER_ROUND)
            jobs = [
                CopyJob(m, student, COPY_STUDENT_SHARE)
                for m in training_matches(self.ship, SHIP_TYPE_CATALOG_ORDER, seeds)
            ]
            more_observations, more_labels = self._copy_data(pool, jobs)
            # The next round's fights are new to this copy: how it does on
            # states it reaches itself, which it hasn't learned from.
            sample = sample_evenly(len(more_labels), AGREEMENT_FRAMES)
            unseen = copy_agreement(pilot, more_observations[sample], more_labels[sample])
            self.log(
                f"{line}, {unseen[0]:.1%} ({unseen[1]:.1%}) on new fights "
                f"[{time.time() - began:.0f}s]"
            )
            observations = np.concatenate([observations, more_observations])
            labels = np.concatenate([labels, more_labels])
        del observations, labels
        self.state["copy"] = pilot_arrays(pilot)
        self.state["stage"] = STAGE_PPO
        self.state["iteration"] = 0
        self._ensure_learner()
        result = self.evaluate_pilot(pool, self._pilot_file(pilot, "copy"))
        result["iteration"] = 0
        self.state["evaluations"].append(result)
        self._report(result, "copy")
        self.consider_playable(result, pilot)
        self.state["copy_seconds"] = float(self.state.get("copy_seconds", 0.0)) + time.time() - began
        self._spent(began)
        self._save(pilot, note="copy of the baseline")
        return True

    def _copy_data(self, pool, jobs):
        parts = collect(pool, copy_rollout, jobs, self.checks.should_abort)
        observations = np.concatenate([part[0] for part in parts if len(part[1])])
        labels = np.concatenate([part[1] for part in parts if len(part[1])])
        return observations, labels

    def _ensure_learner(self) -> None:
        if self.learner is not None:
            return
        copy = pilot_from_arrays(self.state["copy"])
        seed = ppo_learner.stream_seed(
            self.role, self.ship, self.state["seed_base"], self.state.get("exploiter_run")
        )
        self.learner = ppo_learner.PPOLearner(copy, device=self.device, seed=seed)
        if self.state.get("learner") is not None:
            self.learner.load_state_dict(self.state["learner"])

    def opponents_for(self, matches) -> list[tuple[Opponent, str]]:
        """Each fight's opponent and its name (spec D8)."""

        rng = random.Random(stable_seed(
            "opponents", self.ship, self.role, self.state.get("seed_base", TRAINING_SEED_BASE), self.iteration
        ))
        only = None
        if self.role == ROLE_EXPLOITER:
            only = {
                ship: entry
                for ship in SHIP_TYPE_CATALOG_ORDER
                if (entry := self.pool.newest(ship, ROLE_MAIN)) is not None
            }
        return ppo_league.choose_opponents(
            matches, self.pool, self.state["opponent_scores"], rng, only=only
        )

    def iterate(self, pool, *, check: bool = False) -> ppo_learner.UpdateStats:
        """Fly one iteration's fights and update the pilot on them; with
        ``check`` (a main pilot's turn ends here), check it against the
        baseline afterwards."""

        self._ensure_learner()
        began = time.time()
        iteration = self.iteration
        pilot_path = self._pilot_file(self.learner.pilot(), f"policy_{iteration:04d}")
        base = int(self.state.get("seed_base", TRAINING_SEED_BASE))
        seeds = iteration_seeds(base, iteration, self.role)
        matches = training_matches(self.ship, SHIP_TYPE_CATALOG_ORDER, seeds)
        opponents = self.opponents_for(matches)
        jobs = [
            RolloutJob(match, pilot_path, opponent, self.pace, self.fight_frames, damage_rewards=self.damage_rewards)
            for match, (opponent, _name) in zip(matches, opponents)
        ]
        fights = self._fly(pool, rollout, jobs, "Simulating")
        flown = time.time() - began
        # Switch as soon as the fights finish. The learner determines the
        # number of trainable rows during preparation.
        self.status("Learning", 0, None)
        reported = 0.0

        def progress(done, total):
            nonlocal reported
            now = time.monotonic()
            if done == 0 or done == total or now - reported >= STATUS_EVERY_SECONDS:
                reported = now
                self.status("Learning", done, total)

        ppo_league.update_scores(
            self.state["opponent_scores"], [name for _opponent, name in opponents], fights
        )
        half_life = (self.exploiter_settings.half_life if self.role == ROLE_EXPLOITER
                     else ppo_learner.STRAY_HALF_LIFE)
        stats = self.learner.update(fights, iteration, stray_half_life=half_life,
                                    progress=progress if self._report_batches else None)
        self.state["iteration"] = iteration + 1
        if self.on_update is not None:
            self.on_update(self.iteration)
        record = {"iteration": iteration + 1, **asdict(stats), "fly_seconds": flown,
                  "learn_seconds": time.time() - began - flown}
        self.state["history"].append(record)
        self.log(
            f"{self.ship} iteration {self._history_iteration(self.iteration)}: "
            f"net damage per life {damage(stats.net_harm_per_life):+.3f}, "
            f"quiet cost per fight {damage(stats.quiet_cost_per_fight):.3f}, "
            f"{stats.samples} samples, explained {stats.explained_variance:.2f}, "
            f"entropy {stats.entropy:.3f}, kl {stats.approximate_kl:.4f}, "
            f"stray weight {stats.stray_weight:.3f} [{flown:.0f}s + {record['learn_seconds']:.0f}s]"
        )
        pilot = self.learner.pilot()
        if self.role == ROLE_MAIN and check:
            self._check_copy_for_play(pool)
            self._recheck_playable(pool)
            result = self.evaluate_pilot(pool, self._pilot_file(pilot, f"evaluate_{self.iteration:04d}"))
            self.state["evaluations"].append(result)
            self._report(result, self._pilot_label(self.iteration))
            self.consider_playable(result, pilot)
        self._spent(began)
        self._save(pilot, note=f"PPO iteration {self.iteration}")
        for old in self._work.glob("policy_*.npz"):
            if old.name != Path(pilot_path).name:
                old.unlink(missing_ok=True)
        return stats

    def run(
        self,
        pool,
        *,
        target_iterations: int = DEFAULT_TARGET_ITERATIONS,
        should_stop: Callable[[], bool] = lambda: False,
        should_pause: Callable[[], bool] | None = None,
        should_abort: Callable[[], bool] | None = None,
        check_every: int | None = None,
    ) -> None:
        """Train until the target, or until ``should_stop`` says so after a
        step. An exploiter trains to ``target_iterations`` or its configured length,
        whichever is lower. A main pilot is checked at the target (the end of
        a turn) and, with ``check_every``, at its multiples on the way.

        The copy isn't saved part-way, so only ``should_pause`` (the player's
        pause; ``should_stop`` if not given) cuts it short.

        ``should_abort`` (the training screen's pause) stops the fights
        part-way and raises ``Paused``; the unsaved step is dropped. It
        stays in force for ``end_turn`` and the exploiter's check.
        """

        if should_abort is not None:
            self.checks.should_abort = should_abort
        if self.stage == STAGE_COPY:
            if not self.make_copy(pool, should_pause or should_stop) or should_stop():
                return
        if self.role == ROLE_EXPLOITER:
            target_iterations = min(int(target_iterations), self.exploiter_settings.iterations)
        while self.iteration < int(target_iterations) and not should_stop():
            # A turn ends with a check, so the screen and the playable
            # pilot keep up with every turn (spec D7).
            following = self.iteration + 1
            check = following >= int(target_iterations) or bool(check_every and following % int(check_every) == 0)
            self.iterate(pool, check=check)
        if self.role == ROLE_EXPLOITER and self.done():
            self.finish_exploiter(pool)

    def done(self, target_iterations: int = DEFAULT_TARGET_ITERATIONS) -> bool:
        if self.role == ROLE_EXPLOITER:
            return self.iteration >= self.exploiter_settings.iterations
        return self.stage == STAGE_PPO and self.iteration >= int(target_iterations)

    # ----- the opponent pool (spec D8) ------------------------------------

    def finish_exploiter(self, pool) -> ppo_league.PoolEntry:
        self._ensure_learner()
        pilot = self.learner.pilot()
        check = self.exploiter_check(pool, self._pilot_file(pilot, "exploiter"))
        if check is not None:
            self._keep_exploiter_check(check)
            self.log(_exploiter_check_line(self.ship, check))
        entry = self.pool.add(self.ship, pilot, kind=ROLE_EXPLOITER, iteration=self.iteration)
        self.state_path.unlink(missing_ok=True)
        _copy_path(self.state_path).unlink(missing_ok=True)
        self.log(f"{self.ship} exploiter joined the opponent pool after {self.iteration} iterations")
        return entry

    def exploiter_check(self, pool, pilot_path: str) -> dict[str, Any] | None:
        """Whether the exploiter found something (spec D8): it and its
        ship's baseline fly the same fights (the panel's seeds) against the
        newest main pilot of every ship, the pilots it hunted. An exploiter
        that does no better than the baseline found no weakness the baseline
        doesn't already reach."""

        targets = {
            ship: entry
            for ship in SHIP_TYPE_CATALOG_ORDER
            if (entry := self.pool.newest(ship, ROLE_MAIN)) is not None
        }
        if not targets:
            return None
        jobs = []
        for ship, entry in targets.items():
            opponent = Opponent(pilot_path=str(entry.path(self.pool)), greedy=True)
            for match in training_matches(self.ship, [ship], ppo_league.PANEL_SEEDS):
                jobs.append(EvaluationJob(match, None, opponent=opponent, frame_limit=self.fight_frames))
                jobs.append(EvaluationJob(match, pilot_path, opponent=opponent, frame_limit=self.fight_frames))
        rows = self._fly(pool, evaluate, jobs, "Checking")
        base, mine = rows[0::2], rows[1::2]
        difference, half_width = paired_difference([row.net for row in base], [row.net for row in mine])
        by_opponent = {}
        for ship in targets:
            theirs = [row.net for row in base if row.opponent == ship]
            ours = [row.net for row in mine if row.opponent == ship]
            by_opponent[ship] = list(paired_difference(theirs, ours))
        return {
            "iteration": self.iteration,
            "frame_limit": self.fight_frames,
            "created": time.time(),
            "targets": {ship: entry.name for ship, entry in targets.items()},
            "exploiter": float(np.mean([row.net for row in mine])),
            "baseline": float(np.mean([row.net for row in base])),
            "net_difference": difference,
            "net_half_width": half_width,
            "by_opponent": by_opponent,
        }

    def _keep_exploiter_check(self, check: Mapping[str, Any]) -> None:
        path = self.pool.ship_directory(self.ship) / EXPLOITER_CHECKS_FILE
        try:
            checks = read_json(path) if path.exists() else []
        except EXPECTED_READ_ERRORS:
            checks = []
        if not isinstance(checks, list):
            checks = []
        checks.append(dict(check))
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, checks)

    def panel_iteration(self) -> int | None:
        """The last panel since clearing history, in schedule iterations."""

        panels = self.state["panels"]
        if not panels:
            return None
        at = self._history_iteration(int(panels[-1].get("iteration", 0)))
        return None if self.history_start and at == 0 else at

    def panel_due(self, every: int) -> bool:
        """Whether a panel is due: the pilot has reached a multiple of
        ``every`` iterations since the last panel, or there was none (or the
        pilot started again, below it)."""

        since = self.panel_iteration()
        current = self._history_iteration(self.iteration)
        if since is None or current < since:
            return True
        every = max(1, int(every))
        return current // every > since // every

    def next_panel_iteration(self, every: int) -> int:
        """The multiple of ``every`` iterations at which the next panel is due."""

        every = max(1, int(every))
        return ((self.panel_iteration() or 0) // every + 1) * every

    def end_turn(self, pool, *, last: bool = False, every: int = PANEL_EVERY) -> dict[str, Any] | None:
        """After a main pilot's turn: snapshot it into the opponent pool if it
        has moved on enough, then fly the panel if it is due every ``every``
        iterations (``panel_due``; the schedule's ``panel_interval``), or
        with ``last`` (the ship's last turn of the run) if it has anything
        new to show. Returns the panel summary, or None if no panel flew."""

        if self.role != ROLE_MAIN or self.pool is None or self.stage != STAGE_PPO:
            return None
        began = time.time()
        snapshot = self.state.get("last_snapshot")
        snapshot_due = snapshot is None or self.iteration - int(snapshot) >= ppo_league.SNAPSHOT_EVERY
        current = self._history_iteration(self.iteration)
        due = self.panel_due(every) or (last and self.panel_iteration() != current)
        if not due:
            self.log(f"{self.ship} panel waits until iteration {self.next_panel_iteration(every)}")
            if not snapshot_due and self._saved_iteration == self.iteration:
                return None
        self._ensure_learner()
        pilot = self.learner.pilot()
        if snapshot_due:
            newest = self.pool.newest(self.ship, ROLE_MAIN)
            # A panel cut short by a pause has already added this snapshot.
            if newest is None or newest.iteration != self.iteration:
                self.pool.add(self.ship, pilot, kind=ROLE_MAIN, iteration=self.iteration)
            self.state["last_snapshot"] = self.iteration
        jobs = []
        if due:
            path = self._pilot_file(pilot, f"panel_{self.iteration:04d}")
            include_kept = len(self.state["panels"]) % ppo_league.PANEL_KEPT_EVERY == 0
            jobs = ppo_league.panel_jobs(
                self.ship, path, self.pool, include_kept=include_kept, frame_limit=self.fight_frames
            )
        if not jobs:
            self._spent(began)
            self._save(pilot, note=f"PPO iteration {self.iteration}")
            return None
        rows = self._fly(pool, evaluate, [job for job, _name in jobs], "Panel")
        summary = ppo_league.summarize_panel([name for _job, name in jobs], rows, self.pool)
        summary["iteration"] = self.iteration
        summary["harm"] = HARM_VERSION
        summary["frame_limit"] = self.fight_frames
        self.state["panels"].append(summary)
        self.log(_panel_line(self.ship, dict(summary, iteration=current)))
        self._spent(began)
        self._save(pilot, note=f"PPO iteration {self.iteration}")
        return summary


def _exploiter_check_line(ship: str, check: Mapping[str, Any]) -> str:
    difference, half = check["net_difference"], check["net_half_width"]
    if difference - half > 0:
        verdict = "found an edge"
    elif difference + half < 0:
        verdict = "did worse than the baseline"
    else:
        verdict = "no clear edge"
    gains = sorted(check["by_opponent"].items(), key=lambda item: -item[1][0])[:EXPLOITER_GAINS_SHOWN]
    return (
        f"{ship} exploiter check vs {len(check['targets'])} main pilots: net damage "
        f"{damage(check['exploiter']):+.3f} vs the baseline's {damage(check['baseline']):+.3f}: "
        f"{damage(difference):+.3f} ±{damage(half):.3f}, {verdict}; most gained vs "
        + ", ".join(f"{opponent} {damage(gain):+.2f}" for opponent, (gain, _half) in gains)
    )


def _panel_line(ship: str, summary: Mapping[str, Any]) -> str:
    def shown(value):
        return "-" if value is None else f"{damage(value):+.3f}"

    kept = summary.get("pool_kept")
    pace = summary.get("pace_p90")
    return (
        f"{ship} panel at iteration {summary['iteration']}: net damage vs the newest pool versions, "
        f"older half {shown(summary['pool_older'])}, newer half {shown(summary['pool_newer'])}"
        + ("" if kept is None else f"; vs kept older versions {shown(kept)}")
        + f" ({summary['pool_versions']} versions); P90 quiet spell "
        + ("-" if pace is None else f"{pace:.1f}s")
    )


def _copy_path(path: Path) -> Path:
    return path.with_suffix("").with_suffix(".copy.npz")


def _publish(model, path, pilot, metadata):
    """Rotate only on a change of weights. Progress has its own iteration."""
    from src.training.checkpoint import save_training_checkpoint
    from src.training.model_persistence import load_model_save_pair, rotate_previous_model_save

    key = metadata["training"]["weights_key"]
    current = load_model_save_pair(model, path) or {}
    if ((current.get("training") or {}).get("weights_key") != key
            or current["progress"]["completed_batches"] != metadata["progress"]["completed_batches"]):
        rotate_previous_model_save(model, path)
        save_training_checkpoint(model, pilot.to_network(), extra_state={
            "completed_batches": metadata["progress"]["completed_batches"],
            "weights_key": key,
        })
    atomic_write_json(path, metadata)


def _read_state(path: Path) -> dict[str, Any]:
    torch = torch_backend.require_torch()
    state = torch.load(path, map_location="cpu", weights_only=False)
    if (not isinstance(state, dict) or state.get("format") != STATE_FORMAT
            or state.get("version") not in (STATE_VERSION, STORAGE_VERSION)):
        raise RuntimeError(f"Incompatible PPO state in {path}. Expected version {STATE_VERSION} or {STORAGE_VERSION}. "
                           "Start with a fresh training directory.")
    if state["version"] == STORAGE_VERSION:
        state["external"] = True
        state["version"] = STATE_VERSION
        if state["role"] == ROLE_MAIN:
            history.attach(state, history.database_path(path.with_suffix("")), state["history_ref"])
        if state.get("copy_key"):
            frozen = PilotWeights.load(_copy_path(path))
            if frozen.matchup_key(state["ship"]) != state["copy_key"]:
                raise RuntimeError(f"Wrong baseline copy for {path}")
            state["copy"] = pilot_arrays(frozen)
            # Keep the original copy file through later schema changes.
            # On the first load only, widen the rest of the learner too.
            width = state.get("copy_width", frozen.input_size)
            if width > frozen.input_size:
                state["copy"] = pilot_arrays(frozen.with_input_size(width))
    for key, default in (
        ("panels", []), ("opponent_scores", {}), ("last_snapshot", None), ("copy_seconds", 0.0),
    ):
        state.setdefault(key, default)
    widen_state_inputs(state)
    return state


def _resume_state(path, ship, role, runtime):
    state = _read_state(path)
    if (state.get("ship"), state.get("role")) != (ship, role):
        raise RuntimeError(f"{path} does not hold the {ship} {role} learner")
    if state.get("runtime") != runtime:
        raise RuntimeError(f"Incompatible PPO settings in {path}. Saved {state.get('runtime')}, current {runtime}")
    if (not isinstance(state.get("seed_base"), int)
            or (role == ROLE_EXPLOITER and not state.get("exploiter_run"))
            or (state.get("learner") is not None and "seed" not in state["learner"])):
        raise RuntimeError(f"Missing PPO seed identity in {path}")
    if state.get("copy") is not None:
        size = len(state["copy"]["mean"])
        if size != OBSERVATION_INPUT_SIZE:
            raise RuntimeError(f"{path.name} was made for {size} observation inputs, not "
                               f"{OBSERVATION_INPUT_SIZE}; delete it to start {ship} afresh")
    return state


def check_resume(ships, repository, pool, runtime):
    """Refuse incompatible saves across the whole schedule before its first write."""
    pool.check_compatible()
    repair = []
    for ship in ships:
        model, metadata = model_paths(repository.user_dir, ship)
        main = pilot_training_state_path(model)
        exploiter = pool.ship_directory(ship) / "exploiter.ppo.pth"
        if main.exists():
            state = _resume_state(main, ship, ROLE_MAIN, runtime)
            publication = state.get("publication")
            if publication:
                current = read_json(metadata) if metadata.exists() else {}
                if (not model.exists() or current.get("training", {}).get("save_id")
                        != publication["training"]["save_id"]):
                    pilot = state["champion"]["pilot"] if state.get("champion") else state["unselected_pilot"]
                    repair.append((model, metadata, pilot_from_arrays(pilot), publication))
        if exploiter.exists():
            _resume_state(exploiter, ship, ROLE_EXPLOITER, runtime)
    for item in repair:
        _publish(*item)


def _write_state(path: Path, state: Mapping[str, Any]) -> None:
    torch = torch_backend.require_torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as stream:
        torch.save(dict(state), stream)
        stream.flush()
        os.fsync(stream.fileno())
    replace_file(temporary, path)


# The final tests run on a pilot, kept beside the user's models: the final
# seeds are a fair test only of a pilot chosen without them, so each new use
# says how often the ship has met them already.
FINAL_TESTS_FILE = "final_tests.json"


def final_tests(repository: PilotRepository) -> list[dict[str, Any]]:
    path = repository.user_dir / FINAL_TESTS_FILE
    try:
        found = read_json(path) if path.exists() else []
    except EXPECTED_READ_ERRORS:
        found = []
    return [item for item in found if isinstance(item, Mapping)] if isinstance(found, list) else []


def check_pilot(
    ship: str,
    pool,
    *,
    default: bool = False,
    repository: PilotRepository | None = None,
    final: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Check against every baseline (``PilotChecks``) the pilot the game
    flies for User-Trained, or with ``default`` the Default pilot: with or
    without training state. With ``final``, on the final-test seeds, and the
    test is recorded (``FINAL_TESTS_FILE``)."""

    repository = repository or PilotRepository(const.DEFAULT_PILOTS_PATH, const.MODELS_PATH)
    current = repository.default_pilot(ship)
    if not default:
        user = repository.user_pilot(ship)
        current = user if user.exists else current
    if not current.exists:
        raise PilotInUseError(f"{ship} has no {'Default ' if default else ''}pilot")
    pilot = flyable_pilot(current)
    metadata = current.metadata if isinstance(current.metadata, Mapping) else {}
    progress = metadata.get("progress") if isinstance(metadata.get("progress"), Mapping) else {}
    training = metadata.get("training") if isinstance(metadata.get("training"), Mapping) else {}
    playable = training.get("playable") if isinstance(training.get("playable"), Mapping) else {}
    if final:
        earlier = [item for item in final_tests(repository) if item.get("ship") == ship]
        if earlier:
            log(
                f"{ship} has met the final seeds {len(earlier)} time(s) before: a pilot chosen "
                "after seeing them is no longer fairly tested by them"
            )
    checks = PilotChecks(
        ship, log=log, store=baseline_checks_directory(repository),
        pace=PaceRule.from_json(training.get("pace")),
        fight_frames=fight_seconds(training.get("fight_seconds")) * const.FPS,
    )
    try:
        seeds = FINAL_SEEDS if final else EVALUATION_SEEDS
        result = checks.evaluate_pilot(pool, checks.pilot_file(pilot, "evaluate"), seeds)
        checks.report(result, "final test" if final else "evaluation")
        for opponent, (difference, half) in result["by_opponent"].items():
            log(f"  {opponent:<11} {damage(difference):+.2f} ±{damage(half):.2f}")
    finally:
        checks.close()
    if final:
        tests = final_tests(repository)
        tests.append({
            "ship": ship,
            "source": current.source,
            "description": current.description,
            "iteration": progress.get("training_iteration", progress.get("completed_batches")),
            "playable_iteration": playable.get("iteration"),
            "time": time.time(),
            "harm": result["harm"],
            "objective": result["objective"],
            "frame_limit": result["frame_limit"],
            "panel_key": result["panel_key"],
            "dealt_difference": result["dealt_difference"],
            "dealt_half_width": result["dealt_half_width"],
            "by_opponent": result["by_opponent"],
            "by_cell": result["by_cell"],
            "pilot": result["pilot"],
            "baseline": result["baseline"],
            "net_difference": result["net_difference"],
            "net_half_width": result["net_half_width"],
        })
        repository.user_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(repository.user_dir / FINAL_TESTS_FILE, tests)
    return result


def install_pilot(
    ship: str,
    pilot: PilotWeights,
    *,
    repository: PilotRepository | None = None,
    description: str = PILOT_DESCRIPTION,
    note: str = "",
    replace_existing: bool = False,
    log: Callable[[str], None] = print,
) -> Path:
    """Make ``pilot`` the user's pilot for ``ship``, without training state.

    A pilot read before the perception delay input existed gains it with a
    zero weight.
    """

    from src.training.checkpoint import save_training_checkpoint

    repository = repository or PilotRepository(const.DEFAULT_PILOTS_PATH, const.MODELS_PATH)
    current = repository.user_pilot(ship)
    if current.is_user:
        if not replace_existing:
            raise PilotInUseError(f"{model_basename(ship)} already holds a model")
        moved = back_up_user_pilot(repository, ship)
        log(moved_line(repository, ship, moved))
    pilot = pilot.with_input_size(OBSERVATION_INPUT_SIZE)
    model_path, metadata_path = model_paths(repository.user_dir, ship)
    save_training_checkpoint(model_path, pilot.to_network(), extra_state={"completed_batches": 0})
    atomic_write_json(
        metadata_path,
        metadata_from_state(
            ship=ship,
            description=description,
            architecture=pilot.architecture(),
            training={"method": "ppo", "note": note},
            progress={"completed_batches": 0},
        ),
    )
    return model_path


def prototype_pilot(path: Path) -> PilotWeights:
    """A pilot saved by the prototype (``work/ppo/ppo_prototype.py``)."""

    net = np.load(path, allow_pickle=True)["net"].item()
    return PilotWeights(
        mean=np.asarray(net["mu"], np.float32),
        scale=np.asarray(net["sd"], np.float32),
        layers=tuple(
            (np.asarray(weight, np.float32), np.asarray(bias, np.float32))
            for weight, bias in (*net["hidden"], net["out"])
        ),
    )
