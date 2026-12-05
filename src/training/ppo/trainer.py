"""Train one ship's pilot: copy its baseline, then improve it with PPO.

Progress lives beside the model the game plays (spec D6): ``<Ship>-NN.pth``
and ``.json`` are the pilot; ``<Ship>-NN.ppo.pth`` holds the copy, critic,
optimizers and history needed to continue. Every finished step saves both,
so training can stop between steps and continue later.

A ship moves through two stages:

1. Copy: fly the baseline and record its actions, then train a pilot to
   choose them, adding fights where the pilot flies stretches itself so it
   learns what to do after its own mistakes (``COPY_ROUNDS``).
2. PPO: each iteration flies ``FIGHTS_PER_ITERATION`` fights against the
   baselines and updates the pilot on them (``learner.PPOLearner``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import math
import os
from pathlib import Path
import random
import shutil
import tempfile
import time
from typing import Any, Sequence

import numpy as np

import src.const as const
from src.persistence import EXPECTED_READ_ERRORS, atomic_write_json, read_json
from src.training import torch_backend
from src.training.baseline import arena, deployment
from src.training.contracts import OBSERVATION_INPUT_SIZE, SHIP_TYPE_CATALOG_ORDER
from src.training.model_registry import (
    TrainingModelRepository,
    TrainingModelSlot,
    metadata_from_state,
    model_basename,
    model_paths,
    pilot_training_state_path,
)
from src.training.pilot_network import PilotWeights, is_pilot_architecture
from src.training.ppo import learner as ppo_learner
from src.training.ppo import league as ppo_league
from src.training.ppo.rollout import (
    CopyJob,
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
STATE_VERSION = 1
STAGE_COPY = "copy"
STAGE_PPO = "ppo"
DEFAULT_TARGET_ITERATIONS = 200
# 25 opponents x 4 starting conditions x 3 seeds.
SEEDS_PER_ITERATION = 3
FIGHTS_PER_ITERATION = len(SHIP_TYPE_CATALOG_ORDER) * len(arena.CELLS) * SEEDS_PER_ITERATION
# Training seeds start here; evaluation seeds are never trained on.
TRAINING_SEED_BASE = 100_000
EVALUATION_SEEDS = (1000, 1001)
FINAL_SEEDS = tuple(range(2000, 2010))
EVALUATE_EVERY = 10
# Copy rounds: the baseline alone on COPY_FIRST_SEEDS, then rounds where the
# copy flies COPY_STUDENT_SHARE of the stretches.
COPY_FIRST_SEEDS = (0, 1, 2)
COPY_ROUNDS = 4
COPY_SEEDS_PER_ROUND = 2
COPY_STUDENT_SHARE = 0.8
PILOT_DESCRIPTION = "PPO pilot"
# An exploiter trains this many iterations against the current pilots, then
# joins the opponent pool (spec D8).
EXPLOITER_ITERATIONS = 30
# A finished exploiter's check (``exploiter_check``) is kept in this file in
# its ship's pool folder, one record per exploiter.
EXPLOITER_CHECKS_FILE = "exploiter_checks.json"
# Opponents named in the check's line in the log, most gained first.
EXPLOITER_GAINS_SHOWN = 3
ROLE_MAIN = ppo_league.MAIN
ROLE_EXPLOITER = ppo_league.EXPLOITER
# The fewest seconds between progress reports while fights are flown.
STATUS_EVERY_SECONDS = 1.0
# Opponents named in the pace summary's longest quiet spells.
LONGEST_SHOWN = 5


def pilot_arrays(pilot: PilotWeights) -> dict[str, Any]:
    """A pilot as plain arrays, for the training state file."""

    return {
        "mean": pilot.mean,
        "scale": pilot.scale,
        "layers": [[weight, bias] for weight, bias in pilot.layers],
    }


def pilot_from_arrays(arrays: Mapping[str, Any]) -> PilotWeights:
    return PilotWeights(
        mean=np.asarray(arrays["mean"], np.float32),
        scale=np.asarray(arrays["scale"], np.float32),
        layers=tuple(
            (np.asarray(weight, np.float32), np.asarray(bias, np.float32))
            for weight, bias in arrays["layers"]
        ),
    )


class SlotInUseError(RuntimeError):
    """The slot holds a model that isn't a pilot; it must be moved first."""


def is_pilot_slot(slot: TrainingModelSlot) -> bool:
    metadata = slot.metadata if isinstance(slot.metadata, Mapping) else {}
    return is_pilot_architecture(metadata.get("architecture"))


def back_up_slot(repository: TrainingModelRepository, ship: str, slot: int) -> Path | None:
    """Move every file of a user slot to ``models_backup`` beside the models
    folder; return the folder they went to."""

    base = model_basename(ship, slot)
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


def moved_line(repository: TrainingModelRepository, ship: str, slot: int, moved: Path | None) -> str:
    """The log line for a backed-up slot, naming the folder from the game's
    data folder (the full path doesn't fit the training screen's log)."""

    shown = moved
    if moved is not None:
        try:
            shown = moved.relative_to(repository.user_dir.parent)
        except ValueError:
            pass
    return f"Moved the old {model_basename(ship, slot)} to {shown}"


def open_pool(workers: int | None = None) -> ProcessPoolExecutor:
    """Worker processes for fights, below normal priority (``arena``)."""

    # Load torch first: it sizes its thread pool from OMP_NUM_THREADS when it
    # loads, and the learner in this process should keep every core.
    torch_backend.require_torch()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        # One thread per worker: they share the CPUs.
        os.environ.setdefault(name, "1")
    return ProcessPoolExecutor(
        max_workers=int(workers or arena.DEFAULT_WORKERS),
        initializer=arena._worker_init,
    )


def paired_difference(base: Sequence[float], other: Sequence[float]) -> tuple[float, float]:
    """Mean of ``other - base`` over the same fights, and its 95% half-width."""

    differences = np.asarray(other, float) - np.asarray(base, float)
    if len(differences) < 2:
        return float(differences.mean()) if len(differences) else 0.0, math.inf
    return float(differences.mean()), float(1.96 * differences.std(ddof=1) / math.sqrt(len(differences)))


def pace_summary(ship: str, base, rows) -> dict[str, Any]:
    """How the pilot's longest quiet spells (``deployment.Pace``) compare
    with the baseline's in the same fights: P90s and shares over the ship's
    pace limit, in seconds, and the opponents where the pilot goes over the
    limit in more fights than the baseline, most first."""

    limit = deployment.pace_limit(ship)

    def over(row) -> bool:
        return row.longest_gap > limit

    quieter = []
    for opponent in SHIP_TYPE_CATALOG_ORDER:
        mine = [row for row in rows if row.opponent == opponent]
        theirs = [row for row in base if row.opponent == opponent]
        mine_over, theirs_over = sum(map(over, mine)), sum(map(over, theirs))
        if mine_over > theirs_over:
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
        "limit": limit / const.FPS,
        "pilot_p90": deployment.p90_gap(rows) / const.FPS,
        "baseline_p90": deployment.p90_gap(base) / const.FPS,
        "pilot_over": deployment.cell_share(rows, over),
        "baseline_over": deployment.cell_share(base, over),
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
    }


class ShipTraining:
    """One ship's pilot training in one slot.

    With ``role`` ``ROLE_EXPLOITER`` it trains an exploiter instead: a pilot
    started from the main pilot's copy and trained only against the other
    ships' current pilots, which joins the opponent pool when done. An
    exploiter has no slot; its state lives in the pool folder.

    ``status`` hears what it is doing, for the training screen: a word and,
    where there are steps, how many are done of how many (``"Panel", 340,
    1200``).
    """

    def __init__(
        self,
        ship: str,
        slot: int = 1,
        *,
        repository: TrainingModelRepository | None = None,
        device: str | None = None,
        log: Callable[[str], None] = print,
        replace_existing: bool = False,
        pool: ppo_league.OpponentPool | None = None,
        role: str = ROLE_MAIN,
        status: Callable[[str, int | None, int | None], None] | None = None,
    ):
        if ship not in SHIP_TYPE_CATALOG_ORDER:
            raise ValueError(f"unknown ship {ship!r}")
        self.ship = ship
        self.slot = int(slot)
        self.repository = repository or TrainingModelRepository(
            const.DEFAULT_MODELS_PATH, const.MODELS_PATH
        )
        torch = torch_backend.require_torch()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.log = log
        self.status = status or (lambda text, done=None, total=None: None)
        self.pool = pool
        self.role = role
        self.model_path, self.metadata_path = model_paths(
            self.repository.user_dir, ship, self.slot
        )
        main_state_path = pilot_training_state_path(self.model_path)
        if role == ROLE_EXPLOITER:
            if pool is None:
                raise ValueError("an exploiter needs the opponent pool")
            self.state_path = pool.ship_directory(ship) / "exploiter.ppo.pth"
        else:
            self.state_path = main_state_path
            self._check_slot(replace_existing)
        self.state = self._load_state()
        self._check_inputs()
        if role == ROLE_EXPLOITER and self.state["copy"] is None:
            # Start from the main pilot's copy of the baseline.
            main = _read_state(main_state_path) if main_state_path.exists() else None
            if main is None or main.get("copy") is None:
                raise RuntimeError(f"{ship} has no copy to start an exploiter from")
            self.state["copy"] = main["copy"]
            self.state["stage"] = STAGE_PPO
        self.learner: ppo_learner.PPOLearner | None = None
        self._work = Path(tempfile.mkdtemp(prefix=f"starai-ppo-{ship}-"))
        self._baseline_rows = None

    # ----- slot and state -----------------------------------------------

    def _check_slot(self, replace_existing: bool) -> None:
        current = self.repository.slot_for(self.ship, self.slot)
        if current.is_bundled:
            raise SlotInUseError(
                f"{model_basename(self.ship, self.slot)} is bundled with the game and read-only"
            )
        # A model this training didn't write (an older network, or a pilot
        # installed by hand) is moved aside, never overwritten.
        if current.is_user and not self.state_path.exists():
            if not replace_existing:
                kind = "a pilot without training state" if is_pilot_slot(current) else "a model that isn't a pilot"
                raise SlotInUseError(f"{model_basename(self.ship, self.slot)} holds {kind}")
            moved = back_up_slot(self.repository, self.ship, self.slot)
            self.log(moved_line(self.repository, self.ship, self.slot, moved))

    def _load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            return _read_state(self.state_path)
        return {
            "format": STATE_FORMAT,
            "version": STATE_VERSION,
            "ship": self.ship,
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

    def _check_inputs(self) -> None:
        """Refuse training state made for other observation inputs: its
        pilot learned without the inputs added since (spec D11)."""

        copy = self.state.get("copy")
        if copy is None:
            return
        size = int(np.asarray(copy["mean"]).shape[0])
        if size != OBSERVATION_INPUT_SIZE:
            raise RuntimeError(
                f"{self.state_path.name} was made for {size} observation inputs, not "
                f"{OBSERVATION_INPUT_SIZE}; delete it to start {self.ship} afresh"
            )

    @property
    def stage(self) -> str:
        return str(self.state["stage"])

    @property
    def iteration(self) -> int:
        return int(self.state["iteration"])

    def _save(self, pilot: PilotWeights, *, note: str) -> None:
        """Write the pilot for the game, then the state to continue from."""

        if self.role == ROLE_MAIN:
            self._save_model(pilot, note=note)
        if self.learner is not None:
            self.state["learner"] = self.learner.state_dict()
        _write_state(self.state_path, self.state)

    def _save_model(self, pilot: PilotWeights, *, note: str) -> None:
        from src.training.checkpoint import save_training_checkpoint
        from src.training.model_persistence import rotate_previous_model_save

        progress = {
            "completed_batches": self.iteration,
            "stage": self.stage,
            "seconds": float(self.state.get("seconds", 0.0)),
            "copy_seconds": float(self.state.get("copy_seconds", 0.0)),
        }
        latest = self.state["evaluations"][-1] if self.state["evaluations"] else None
        panel = None
        if self.state["panels"]:
            panel = {key: value for key, value in self.state["panels"][-1].items() if key != "results"}
        metadata = metadata_from_state(
            ship=self.ship,
            slot=self.slot,
            description=PILOT_DESCRIPTION,
            architecture=pilot.architecture(),
            training={
                "method": "ppo",
                "note": note,
                "latest_evaluation": latest,
                "latest_panel": panel,
            },
            game_settings={
                "ship_directions": const.SHIP_DIRECTIONS,
                "asteroid_count": const.DEFAULT_GAMEPLAY["asteroid_count"],
                "ai_repeat_key_delay": const.AI_INPUT_REPEAT_DELAY_FRAMES,
                "perception_delay_range": [0, const.PERCEPTION_DELAY_MAX_FRAMES],
                "fps": const.FPS,
            },
            progress=progress,
        )
        network = pilot.to_network()
        # Keep the last good pair, which the game falls back to if this
        # write is cut short.
        rotate_previous_model_save(self.model_path, self.metadata_path)
        save_training_checkpoint(
            self.model_path,
            network,
            extra_state={"completed_batches": self.iteration},
        )
        atomic_write_json(self.metadata_path, metadata)

    def _pilot_file(self, pilot: PilotWeights, name: str) -> str:
        """Save ``pilot`` where workers can read it; return the path."""

        path = self._work / f"{name}.npz"
        pilot.save(path)
        return str(path)

    def close(self) -> None:
        shutil.rmtree(self._work, ignore_errors=True)

    def _fly(self, pool, function, jobs, label: str, *, done: int = 0, total: int | None = None) -> list:
        """``pool.map(function, jobs)``, telling ``status`` how many fights
        of ``label`` are done."""

        total = len(jobs) + done if total is None else total
        results = []
        reported = 0.0
        self.status(label, done, total)
        for result in pool.map(function, jobs, chunksize=1):
            results.append(result)
            now = time.time()
            if now - reported >= STATUS_EVERY_SECONDS:
                reported = now
                self.status(label, done + len(results), total)
        self.status(label, done + len(results), total)
        return results

    def _spent(self, began: float) -> None:
        self.state["seconds"] = float(self.state.get("seconds", 0.0)) + time.time() - began

    # ----- evaluation -----------------------------------------------------

    def baseline_rows(self, pool, seeds=EVALUATION_SEEDS, *, label="Checking", total=None):
        if seeds == EVALUATION_SEEDS and self._baseline_rows is not None:
            return self._baseline_rows
        matches = training_matches(self.ship, SHIP_TYPE_CATALOG_ORDER, seeds)
        rows = self._fly(
            pool, evaluate, [EvaluationJob(m, None) for m in matches], label,
            total=total or 2 * len(matches),
        )
        if seeds == EVALUATION_SEEDS:
            self._baseline_rows = rows
        return rows

    def evaluate_pilot(self, pool, pilot_path: str, seeds=EVALUATION_SEEDS, *, greedy=True):
        """The pilot against every baseline on ``seeds``, paired with the
        baseline flying the same fights."""

        matches = training_matches(self.ship, SHIP_TYPE_CATALOG_ORDER, seeds)
        fresh = not (seeds == EVALUATION_SEEDS and self._baseline_rows is not None)
        total = len(matches) * (2 if fresh else 1)
        base = self.baseline_rows(pool, seeds, total=total)
        rows = self._fly(
            pool, evaluate, [EvaluationJob(m, pilot_path, greedy) for m in matches], "Checking",
            done=total - len(matches), total=total,
        )
        difference, half_width = paired_difference(
            [row.net for row in base], [row.net for row in rows]
        )
        dealt_difference, dealt_half = paired_difference(
            [row.dealt for row in base], [row.dealt for row in rows]
        )
        by_opponent = {}
        for opponent in SHIP_TYPE_CATALOG_ORDER:
            mine = [row.net for row in rows if row.opponent == opponent]
            theirs = [row.net for row in base if row.opponent == opponent]
            by_opponent[opponent] = paired_difference(theirs, mine)
        return {
            "iteration": self.iteration,
            "seeds": list(seeds),
            "pilot": summarize(rows),
            "baseline": summarize(base),
            "net_difference": difference,
            "net_half_width": half_width,
            "dealt_difference": dealt_difference,
            "dealt_half_width": dealt_half,
            "by_opponent": by_opponent,
            "pace": pace_summary(self.ship, base, rows),
        }

    def _report(self, result: Mapping[str, Any], tag: str) -> None:
        pilot, base = result["pilot"], result["baseline"]
        self.log(
            f"{self.ship} {tag}: net harm {pilot['net']:+.3f} (dealt {pilot['dealt']:.3f}, "
            f"taken {pilot['taken']:.3f}) vs baseline {base['net']:+.3f} (dealt "
            f"{base['dealt']:.3f}, taken {base['taken']:.3f}): "
            f"{result['net_difference']:+.3f} ±{result['net_half_width']:.3f}"
        )
        pace = result["pace"]
        line = (
            f"{self.ship} {tag} pace: P90 quiet spell {pace['pilot_p90']:.1f}s (baseline "
            f"{pace['baseline_p90']:.1f}s, limit {pace['limit']:.0f}s); over the limit in "
            f"{pace['pilot_over']:.0%} of fights (baseline {pace['baseline_over']:.0%})"
        )
        if pace["quieter"]:
            line += "; over it more often than the baseline vs " + ", ".join(
                f"{opponent} {mine}/{count} (baseline {theirs})"
                for opponent, mine, theirs, count in pace["quieter"]
            )
        self.log(line)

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
            pilot, loss = ppo_learner.fit_copy(observations, labels, device=self.device, seed=round_index)
            self.log(
                f"{self.ship} copy round {round_index + 1}/{COPY_ROUNDS}: {len(labels)} frames, "
                f"loss {loss:.3f}, agrees {ppo_learner.agreement(pilot, observations[-20000:], labels[-20000:]):.1%} "
                f"[{time.time() - began:.0f}s]"
            )
            if round_index == COPY_ROUNDS - 1:
                break
            if should_stop():
                return False
            student = self._pilot_file(pilot, f"student_{round_index}")
            first = 10 + COPY_SEEDS_PER_ROUND * round_index
            seeds = range(first, first + COPY_SEEDS_PER_ROUND)
            jobs = [
                CopyJob(m, student, COPY_STUDENT_SHARE)
                for m in training_matches(self.ship, SHIP_TYPE_CATALOG_ORDER, seeds)
            ]
            more_observations, more_labels = self._copy_data(pool, jobs)
            observations = np.concatenate([observations, more_observations])
            labels = np.concatenate([labels, more_labels])
        del observations, labels
        self.state["copy"] = pilot_arrays(pilot)
        self.state["stage"] = STAGE_PPO
        self.state["iteration"] = 0
        self.learner = ppo_learner.PPOLearner(pilot, device=self.device)
        result = self.evaluate_pilot(pool, self._pilot_file(pilot, "copy"))
        result["iteration"] = 0
        self.state["evaluations"].append(result)
        self._report(result, "copy")
        self.state["copy_seconds"] = float(self.state.get("copy_seconds", 0.0)) + time.time() - began
        self._spent(began)
        self._save(pilot, note="copy of the baseline")
        return True

    def _copy_data(self, pool, jobs):
        parts = list(pool.map(copy_rollout, jobs, chunksize=1))
        observations = np.concatenate([part[0] for part in parts if len(part[1])])
        labels = np.concatenate([part[1] for part in parts if len(part[1])])
        return observations, labels

    def _ensure_learner(self) -> None:
        if self.learner is not None:
            return
        copy = pilot_from_arrays(self.state["copy"])
        self.learner = ppo_learner.PPOLearner(copy, device=self.device)
        if self.state.get("learner") is not None:
            self.learner.load_state_dict(self.state["learner"])

    def opponents_for(self, matches) -> list[tuple[Opponent, str]]:
        """Each fight's opponent and its name (spec D8)."""

        rng = random.Random(stable_seed("opponents", self.ship, self.role, self.iteration))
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

    def iterate(self, pool) -> ppo_learner.UpdateStats:
        """Fly one iteration's fights and update the pilot on them."""

        self._ensure_learner()
        began = time.time()
        iteration = self.iteration
        pilot_path = self._pilot_file(self.learner.pilot(), f"policy_{iteration:04d}")
        seeds = [TRAINING_SEED_BASE + iteration * 10 + k for k in range(SEEDS_PER_ITERATION)]
        matches = training_matches(self.ship, SHIP_TYPE_CATALOG_ORDER, seeds)
        opponents = self.opponents_for(matches)
        jobs = [
            RolloutJob(match, pilot_path, opponent)
            for match, (opponent, _name) in zip(matches, opponents)
        ]
        if self.role == ROLE_EXPLOITER:
            # An exploiter's turn reports its iterations, not its fights.
            self.status("Exploiter", iteration + 1, EXPLOITER_ITERATIONS)
            fights = list(pool.map(rollout, jobs, chunksize=1))
        else:
            fights = self._fly(pool, rollout, jobs, "Training")
        flown = time.time() - began
        ppo_league.update_scores(
            self.state["opponent_scores"], [name for _opponent, name in opponents], fights
        )
        stats = self.learner.update(fights, iteration)
        self.state["iteration"] = iteration + 1
        record = {"iteration": iteration + 1, **asdict(stats), "fly_seconds": flown,
                  "learn_seconds": time.time() - began - flown}
        self.state["history"].append(record)
        self.log(
            f"{self.ship} iteration {iteration + 1}: net harm per life {stats.net_harm_per_life:+.3f}, "
            f"quiet cost per fight {stats.quiet_cost_per_fight:.3f}, "
            f"{stats.samples} samples, explained {stats.explained_variance:.2f}, "
            f"entropy {stats.entropy:.3f}, kl {stats.approximate_kl:.4f}, "
            f"stray weight {stats.stray_weight:.3f} [{flown:.0f}s + {record['learn_seconds']:.0f}s]"
        )
        pilot = self.learner.pilot()
        if self.role == ROLE_MAIN and self.iteration % EVALUATE_EVERY == 0:
            result = self.evaluate_pilot(pool, self._pilot_file(pilot, f"evaluate_{self.iteration:04d}"))
            self.state["evaluations"].append(result)
            self._report(result, f"iteration {self.iteration}")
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
    ) -> None:
        """Train until the target, or until ``should_stop`` says so after a
        step. An exploiter trains to ``target_iterations`` or its own 30,
        whichever is lower.

        The copy isn't saved part-way, so only ``should_pause`` (the player's
        pause; ``should_stop`` if not given) cuts it short.
        """

        if self.stage == STAGE_COPY:
            if not self.make_copy(pool, should_pause or should_stop) or should_stop():
                return
        if self.role == ROLE_EXPLOITER:
            target_iterations = min(int(target_iterations), EXPLOITER_ITERATIONS)
        while self.iteration < int(target_iterations) and not should_stop():
            self.iterate(pool)
        if self.role == ROLE_EXPLOITER and self.iteration >= EXPLOITER_ITERATIONS:
            self.finish_exploiter(pool)

    def done(self, target_iterations: int = DEFAULT_TARGET_ITERATIONS) -> bool:
        if self.role == ROLE_EXPLOITER:
            return self.iteration >= EXPLOITER_ITERATIONS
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
                jobs.append(EvaluationJob(match, None, opponent=opponent))
                jobs.append(EvaluationJob(match, pilot_path, opponent=opponent))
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

    def end_turn(self, pool) -> dict[str, Any] | None:
        """After a main pilot's turn: snapshot it into the opponent pool if it
        has moved on enough, then fly the panel. Returns the panel summary."""

        if self.role != ROLE_MAIN or self.pool is None or self.stage != STAGE_PPO:
            return None
        began = time.time()
        self._ensure_learner()
        pilot = self.learner.pilot()
        last = self.state.get("last_snapshot")
        if last is None or self.iteration - int(last) >= ppo_league.SNAPSHOT_EVERY:
            self.pool.add(self.ship, pilot, kind=ROLE_MAIN, iteration=self.iteration)
            self.state["last_snapshot"] = self.iteration
        path = self._pilot_file(pilot, f"panel_{self.iteration:04d}")
        include_kept = len(self.state["panels"]) % ppo_league.PANEL_KEPT_EVERY == 0
        jobs = ppo_league.panel_jobs(self.ship, path, self.pool, include_kept=include_kept)
        rows = self._fly(pool, evaluate, [job for job, _name in jobs], "Panel")
        summary = ppo_league.summarize_panel([name for _job, name in jobs], rows, self.pool)
        summary["iteration"] = self.iteration
        self.state["panels"].append(summary)
        self.log(_panel_line(self.ship, summary))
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
        f"{ship} exploiter check vs {len(check['targets'])} main pilots: net harm "
        f"{check['exploiter']:+.3f} vs the baseline's {check['baseline']:+.3f}: "
        f"{difference:+.3f} ±{half:.3f}, {verdict}; most gained vs "
        + ", ".join(f"{opponent} {gain:+.2f}" for opponent, (gain, _half) in gains)
    )


def _panel_line(ship: str, summary: Mapping[str, Any]) -> str:
    def shown(value):
        return "-" if value is None else f"{value:+.3f}"

    kept = summary.get("pool_kept")
    pace = summary.get("pace_p90")
    return (
        f"{ship} panel at iteration {summary['iteration']}: net harm vs baselines "
        f"{shown(summary['baselines'])}; vs the newest pool versions, older half "
        f"{shown(summary['pool_older'])}, newer half {shown(summary['pool_newer'])}"
        + ("" if kept is None else f"; vs kept older versions {shown(kept)}")
        + f" ({summary['pool_versions']} versions); P90 quiet spell "
        + ("-" if pace is None else f"{pace:.1f}s")
    )


def _read_state(path: Path) -> dict[str, Any]:
    torch = torch_backend.require_torch()
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("format") != STATE_FORMAT or int(state.get("version", 0)) != STATE_VERSION:
        raise RuntimeError(f"{path} isn't a pilot training state this game reads")
    for key, default in (
        ("panels", []), ("opponent_scores", {}), ("last_snapshot", None), ("copy_seconds", 0.0),
    ):
        state.setdefault(key, default)
    return state


def _write_state(path: Path, state: Mapping[str, Any]) -> None:
    torch = torch_backend.require_torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(dict(state), temporary)
    os.replace(temporary, path)


def install_pilot(
    ship: str,
    pilot: PilotWeights,
    slot: int = 1,
    *,
    repository: TrainingModelRepository | None = None,
    description: str = PILOT_DESCRIPTION,
    note: str = "",
    replace_existing: bool = False,
    log: Callable[[str], None] = print,
) -> Path:
    """Put ``pilot`` in a slot for the game to play, without training state.

    A pilot read before the perception delay input existed gains it with a
    zero weight.
    """

    from src.training.contracts import OBSERVATION_INPUT_SIZE
    from src.training.checkpoint import save_training_checkpoint

    repository = repository or TrainingModelRepository(const.DEFAULT_MODELS_PATH, const.MODELS_PATH)
    current = repository.slot_for(ship, slot)
    if current.is_bundled:
        raise SlotInUseError(f"{model_basename(ship, slot)} is bundled with the game and read-only")
    if current.is_user:
        if not replace_existing:
            raise SlotInUseError(f"{model_basename(ship, slot)} already holds a model")
        moved = back_up_slot(repository, ship, slot)
        log(moved_line(repository, ship, slot, moved))
    pilot = pilot.with_input_size(OBSERVATION_INPUT_SIZE)
    model_path, metadata_path = model_paths(repository.user_dir, ship, slot)
    save_training_checkpoint(model_path, pilot.to_network(), extra_state={"completed_batches": 0})
    atomic_write_json(
        metadata_path,
        metadata_from_state(
            ship=ship,
            slot=slot,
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
