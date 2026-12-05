"""Fights for PPO training, flown in worker processes with numpy alone.

A pilot flies player 1 against a baseline (or, with ``Opponent``, another
pilot). While its ship is in play it records each standardized observation
and the action it took. Its reward (spec D10) is harm dealt minus harm
taken, measured as the deployment score measures harm (``harm.py``,
limpets included). A life ends when an ordinary replacement takes its
ship's place; harm until then, its own death included, is credited to the
life's last decision.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import random
from types import SimpleNamespace
from typing import Sequence
import zlib

import numpy as np

import src.const as const
from src.training.baseline import arena, deployment
from src.training.harm import (
    HARM_DAMAGE_ENEMY,
    HARM_DAMAGE_TAKEN,
    HARM_KILL_ENEMY,
    HARM_OWN_DEATH,
    HarmTracker,
)
from src.training.pilot_network import PilotWeights


DEALT = (HARM_DAMAGE_ENEMY, HARM_KILL_ENEMY)
TAKEN = (HARM_DAMAGE_TAKEN, HARM_OWN_DEATH)
# Each side's perception delay is drawn from this range for every training
# fight (spec D2); evaluations use the game's default.
DELAY_RANGE = (0, const.PERCEPTION_DELAY_MAX_FRAMES)
EVALUATION_DELAY = const.DEFAULT_GAMEPLAY["perception_delay_frames"]


def net_harm(totals) -> float:
    """Harm dealt minus harm taken, from ``HarmTracker.totals``."""

    return sum(totals[name] for name in DEALT) - sum(totals[name] for name in TAKEN)


def with_training_delays(match: arena.ArenaMatch) -> arena.ArenaMatch:
    """``match`` with each side's perception delay drawn from its seed."""

    rng = random.Random(f"delays|{arena._battle_key(match)}")
    low, high = DELAY_RANGE
    return replace(
        match,
        ship_perception_delay=rng.randint(low, high),
        opponent_perception_delay=rng.randint(low, high),
    )


def with_evaluation_delays(match: arena.ArenaMatch) -> arena.ArenaMatch:
    return replace(
        match,
        ship_perception_delay=EVALUATION_DELAY,
        opponent_perception_delay=EVALUATION_DELAY,
    )


def stable_seed(*parts) -> int:
    """A seed that is the same in every process (``hash`` of a string is
    not)."""

    return zlib.crc32(repr(parts).encode("utf-8"))


# ----- pilots in workers ---------------------------------------------------

_LOADED: dict[str, PilotWeights] = {}


def load_pilot(path: str | None) -> PilotWeights | None:
    """The pilot saved at ``path``, kept while the path stays the same.

    Each iteration saves to a new path, so a cached pilot is never stale.
    """

    if path is None:
        return None
    pilot = _LOADED.get(path)
    if pilot is None:
        if len(_LOADED) >= 8:
            _LOADED.clear()
        pilot = _LOADED[path] = PilotWeights.load(path)
    return pilot


class PilotController:
    """Fly a side with a pilot; arena controllers need only ``decide`` and
    ``reset``."""

    def __init__(self, pilot: PilotWeights, *, seed, greedy: bool):
        self.pilot = pilot
        self.greedy = bool(greedy)
        self.rng = np.random.default_rng(stable_seed("pilot", seed))

    def reset(self) -> None:
        pass

    def decide(self, observation) -> int:
        standardized = self.pilot.standardize(observation)
        return self.act(standardized)

    def act(self, standardized) -> int:
        logits = self.pilot.logits_from_standardized(standardized)
        if not self.greedy:
            logits = logits + self.rng.gumbel(size=logits.shape)
        return int(logits.argmax())


class RecordingPilot(PilotController):
    """A sampling pilot for player 1 that records samples and rewards.

    Pass ``on_step`` to ``arena.run_match``.
    """

    def __init__(self, pilot: PilotWeights, *, seed):
        super().__init__(pilot, seed=seed, greedy=False)
        self.observations: list[np.ndarray] = []
        self.actions: list[int] = []
        self.rewards: list[float] = []
        self.ends: list[int] = []
        self.harm = HarmTracker()
        self.before = None
        self.offset = 0
        self.in_play = False

    def decide(self, observation) -> int:
        standardized = self.pilot.standardize(observation)
        action = self.act(standardized)
        if self.in_play:
            self.observations.append(standardized.astype(np.float16))
            self.actions.append(action)
            self.rewards.append(0.0)
            self.ends.append(0)
        return action

    def on_step(self, simulation) -> None:
        ledger = simulation.training_event_ledger
        if self.before is not None and self.rewards:
            events = ledger.events[self.offset:]
            found = self.harm.contributions(self.before, SimpleNamespace(events=events))
            if not self.ends[-1]:
                self.rewards[-1] += sum(
                    c.amount for c in found if c.component in DEALT
                ) - sum(c.amount for c in found if c.component in TAKEN)
            if simulation.player1 is not self.before.self_ship:
                self.ends[-1] = 1
        ship, enemy = simulation.player1, simulation.player2
        self.offset = len(ledger.events)
        self.before = SimpleNamespace(
            self_ship=ship,
            enemy_ship=enemy,
            self_crew=ship.current_hp,
            enemy_crew=enemy.current_hp,
            self_limpets=ship.limpets_attached,
            enemy_limpets=enemy.limpets_attached,
        )
        self.in_play = deployment._in_play(simulation, ship, 1)

    def fight(self) -> "Fight":
        size = self.pilot.input_size
        return Fight(
            observations=(
                np.stack(self.observations)
                if self.observations
                else np.zeros((0, size), np.float16)
            ),
            actions=np.asarray(self.actions, np.int64),
            rewards=np.asarray(self.rewards, np.float32),
            ends=np.asarray(self.ends, np.float32),
        )


@dataclass(frozen=True)
class Opponent:
    """Who flies player 2: its baseline (``pilot_path`` None) or a pilot."""

    pilot_path: str | None = None
    greedy: bool = False

    def controller(self, seed):
        pilot = load_pilot(self.pilot_path)
        if pilot is None:
            return None
        return PilotController(pilot, seed=("opponent", seed), greedy=self.greedy)


BASELINE = Opponent()


@dataclass(frozen=True)
class Fight:
    """One training fight's samples, in order. ``ends[t]`` is 1 when a life
    ended after sample ``t``."""

    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    ends: np.ndarray

    def __len__(self) -> int:
        return len(self.actions)


@dataclass(frozen=True)
class RolloutJob:
    match: arena.ArenaMatch
    pilot_path: str
    opponent: Opponent = BASELINE


def rollout(job: RolloutJob) -> Fight:
    """Fly one training fight and return its samples."""

    match = with_training_delays(job.match)
    pilot = RecordingPilot(load_pilot(job.pilot_path), seed=match.seed)
    controllers = {1: pilot}
    opponent = job.opponent.controller(match.seed)
    if opponent is not None:
        controllers[2] = opponent
    arena.run_match(match, on_step=pilot.on_step, rebirth=True, controllers=controllers)
    return pilot.fight()


# ----- evaluation ------------------------------------------------------------


@dataclass(frozen=True)
class Evaluation:
    """One deployment: harm dealt and taken before the ship was replaced."""

    opponent: str
    seed: int
    cell: str
    dealt: float
    taken: float
    frames: int
    longest_gap: int

    @property
    def net(self) -> float:
        return self.dealt - self.taken


@dataclass(frozen=True)
class EvaluationJob:
    match: arena.ArenaMatch
    pilot_path: str | None
    greedy: bool = True
    opponent: Opponent = BASELINE


def evaluate(job: EvaluationJob) -> Evaluation:
    """Measure one deployment of the pilot (or, without one, the baseline)."""

    match = with_evaluation_delays(job.match)
    controllers = {}
    pilot = load_pilot(job.pilot_path)
    if pilot is not None:
        controllers[1] = PilotController(pilot, seed=match.seed, greedy=job.greedy)
    opponent = job.opponent.controller(match.seed)
    if opponent is not None:
        controllers[2] = opponent
    measured = deployment.Deployment()
    stop = lambda: measured.lost  # noqa: E731
    arena.run_match(
        match,
        frames=deployment.deployment_frames(match.ship),
        on_step=measured.on_step,
        rebirth=True,
        stop=stop,
        controllers=controllers,
    )
    totals = measured.harm.totals
    return Evaluation(
        opponent=match.opponent,
        seed=match.seed,
        cell=arena.CELL_CODES[(match.ship_condition, match.opponent_condition)],
        dealt=sum(totals[name] for name in DEALT),
        taken=sum(totals[name] for name in TAKEN),
        frames=measured.frames,
        longest_gap=measured.pace.longest,
    )


def training_matches(ship: str, opponents: Sequence[str], seeds: Sequence[int]):
    return arena.build_matches([ship], list(opponents), list(seeds))


# ----- copying the baseline -----------------------------------------------

# A student flies stretches of this many frames at a time, so it meets the
# states its own mistakes lead to.
STUDENT_STRETCH_FRAMES = 48


class CopyRecorder:
    """Fly player 1 with its baseline (or, for a share of stretches, with a
    student pilot), recording each observation and the baseline's action.

    Training a copy on its own states as well as the baseline's (DAgger) keeps
    it from drifting where the baseline never goes.
    """

    def __init__(self, ship: str, student: PilotWeights | None, share: float, seed):
        from src.training.baseline.controller import BaselineController

        self.expert = BaselineController(ship)
        self.student = student
        self.share = float(share)
        self.rng = np.random.default_rng(stable_seed("copy", seed))
        self.observations: list[np.ndarray] = []
        self.labels: list[int] = []
        self.flying_student = False
        self.left = 0

    def reset(self) -> None:
        self.expert.reset()

    def decide(self, observation) -> int:
        label = self.expert.decide(observation)
        self.observations.append(np.asarray(observation, dtype=np.float16))
        self.labels.append(int(label))
        if self.student is None:
            return label
        if self.left <= 0:
            self.flying_student = bool(self.rng.random() < self.share)
            self.left = STUDENT_STRETCH_FRAMES
        self.left -= 1
        if not self.flying_student:
            return label
        return self.student.choose_action(observation)


@dataclass(frozen=True)
class CopyJob:
    match: arena.ArenaMatch
    student_path: str | None = None
    share: float = 0.0


def copy_rollout(job: CopyJob):
    """Fly one fight for the copy; return (observations, baseline actions)."""

    match = with_training_delays(job.match)
    recorder = CopyRecorder(match.ship, load_pilot(job.student_path), job.share, match.seed)
    arena.run_match(match, controllers={1: recorder})
    observations = (
        np.stack(recorder.observations)
        if recorder.observations
        else np.zeros((0, 0), np.float16)
    )
    return observations, np.asarray(recorder.labels, np.int64)
