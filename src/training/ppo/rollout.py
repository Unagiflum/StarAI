"""Fights for PPO training, flown in worker processes with numpy alone.

A pilot flies player 1 against Coded, Original or a saved neural pilot.
While its ship is in play it records each standardized observation
and the action it took. Its default reward (spec D10) is harm dealt minus harm
taken, measured as the deployment score measures harm (``harm.py``,
limpets included), less a small cost for each frame it stays quiet past
the pace limit (spec D11): the training screen's ``pace.PaceRule``. A life
ends when an ordinary replacement takes its ship's place; harm until then,
its own death included, is credited to the life's last decision.

A decision is recorded whenever the battle flies the pilot's ship: whenever
it is alive and not itself entering or awaiting rebirth. An opposing Pkunk's
re-entry doesn't stop it, for the battle still flies the survivor then. A
fight cut off at its length keeps the observation after its last frame, for
the learner to bootstrap from.

Every side a pilot flies keeps its quiet clock (``deployment.PressureWatch``),
which the pilot reads as an input, as it does in battle.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import random
from typing import Sequence
import zlib

import numpy as np

import src.const as const
from src.training.baseline import arena, deployment
from src.training.contracts import OBSERVATION_INPUT_SIZE
from src.training.harm import (
    HARM_DAMAGE_ENEMY,
    HARM_DAMAGE_TAKEN,
    HARM_KILL_ENEMY,
    HARM_OWN_DEATH,
)
from src.training.pilot_network import PilotWeights
from src.training.ppo.damage_rewards import DamageRewards
from src.training.ppo.pace import DEFAULT_PACE, PaceRule


DEALT = (HARM_DAMAGE_ENEMY, HARM_KILL_ENEMY)
TAKEN = (HARM_DAMAGE_TAKEN, HARM_OWN_DEATH)
# Each side's perception delay is drawn from this range for every training
# fight (spec D2); evaluations use the game's default.
DELAY_RANGE = (0, const.PERCEPTION_DELAY_MAX_FRAMES)
EVALUATION_DELAY = const.DEFAULT_GAMEPLAY["perception_delay_frames"]
# The default rule's cost of staying quiet (spec D11), for each second in
# play past the pace limit without pressing the opponent. Sized so the
# baselines would pay little (``work/ppo/quiet_cost.py``, 2026-12-05): over
# 15 s in 18% of training fights, 1.85 s past it per fight, so 0.046 harm a
# fight on average (Vux, the most, 0.11). Quiet from 15 s to the end of a
# 50 s fight costs 0.875. The training screen sets the rule (``PaceRule``).
QUIET_COST_PER_SECOND = DEFAULT_PACE.cost_per_10_seconds / 10
QUIET_COST_PER_FRAME = DEFAULT_PACE.cost_per_frame


def net_harm(totals) -> float:
    """Harm dealt minus harm taken, from ``HarmTracker.totals``."""

    return sum(totals[name] for name in DEALT) - sum(totals[name] for name in TAKEN)


def with_training_delays(match: arena.ArenaMatch) -> arena.ArenaMatch:
    """Apply the training opening distribution and seeded perception delays."""

    rng = random.Random(f"delays|{arena._battle_key(match)}")
    low, high = DELAY_RANGE
    return replace(
        match,
        ship_perception_delay=rng.randint(low, high),
        opponent_perception_delay=rng.randint(low, high),
        speed_start="training",
    )


def with_evaluation_delays(match: arena.ArenaMatch) -> arena.ArenaMatch:
    return replace(
        match,
        ship_perception_delay=EVALUATION_DELAY,
        opponent_perception_delay=EVALUATION_DELAY,
        speed_start="standard",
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
    A pilot saved before the latest inputs existed gains them with zero
    weights.
    """

    if path is None:
        return None
    pilot = _LOADED.get(path)
    if pilot is None:
        if len(_LOADED) >= 8:
            _LOADED.clear()
        pilot = PilotWeights.load(path)
        if pilot.input_size < OBSERVATION_INPUT_SIZE:
            pilot = pilot.with_input_size(OBSERVATION_INPUT_SIZE)
        _LOADED[path] = pilot
    return pilot


def battle_key(match: arena.ArenaMatch) -> str:
    """The match's battle, which seeds a pilot's draws: every fight of an
    iteration draws its own, even fights that share a numeric seed."""

    return arena._battle_key(match)


def flies(simulation, player: int = 1) -> bool:
    """Whether the battle flies ``player``'s ship this frame: it is alive and
    neither entering nor awaiting rebirth. The other ship's state doesn't
    matter: the battle takes a survivor's controls while its opponent
    enters."""

    ship = simulation.player1 if int(player) == 1 else simulation.player2
    if not getattr(ship, "currently_alive", False):
        return False
    absent = getattr(simulation, "training_ship_absent", None)
    if absent is not None:
        return not absent(player)
    entry = getattr(simulation, "entry", None)
    return entry is None or ship not in getattr(entry, "entering_ships", ())


def observe(simulation, player: int = 1) -> np.ndarray:
    """``player``'s observation of ``simulation`` as ``arena.run_match``
    builds it."""

    from src.training.observation import build_observation_context, pilot_observation

    ship, enemy = (
        (simulation.player1, simulation.player2)
        if int(player) == 1
        else (simulation.player2, simulation.player1)
    )
    context = build_observation_context(simulation.player1, simulation.player2, simulation.world)
    return np.asarray(
        pilot_observation(
            ship,
            enemy,
            frame_id=simulation.frame_id,
            game_objects=simulation.world,
            context=context,
            validate=False,
        ),
        dtype=np.float32,
    )


def quiet_cost(watch: deployment.PressureWatch, pace: PaceRule = DEFAULT_PACE) -> float:
    """The reward's cost under ``pace`` for the frame ``watch`` last judged."""

    return pace.quiet_cost(watch)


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

    Pass ``on_step`` to ``arena.run_match``: it also keeps the pilot's quiet
    clock (``watch``), which measures the harm too. After the fight,
    ``fight`` returns the samples with the observation after the last frame.
    """

    def __init__(self, pilot: PilotWeights, *, seed, pace: PaceRule = DEFAULT_PACE,
                 record_taken: bool = False, damage_factors: tuple[float, float] = (1.0, 1.0)):
        super().__init__(pilot, seed=seed, greedy=False)
        self.pace = pace
        self.observations: list[np.ndarray] = []
        self.actions: list[int] = []
        self.rewards: list[float] = []
        # Keep the ledger reward for league sampling and reporting. Only
        # allocate a second array when this matchup needs different weights.
        self.dealt_factor, self.taken_factor = damage_factors
        self.weighted: list[float] | None = [] if damage_factors != (1.0, 1.0) else None
        # Only the offline reward trials need the signed own loss per decision.
        self.taken: list[float] | None = [] if record_taken else None
        self.ends: list[int] = []
        self.watch = deployment.PressureWatch(1)
        self.quiet_cost = 0.0
        self.in_play = False
        self.simulation = None

    def decide(self, observation) -> int:
        standardized = self.pilot.standardize(observation)
        action = self.act(standardized)
        if self.in_play:
            self.observations.append(standardized.astype(np.float16))
            self.actions.append(action)
            self.rewards.append(0.0)
            if self.weighted is not None:
                self.weighted.append(0.0)
            if self.taken is not None:
                self.taken.append(0.0)
            self.ends.append(0)
        return action

    def on_step(self, simulation) -> None:
        watch = self.watch
        flown = watch.before.self_ship if watch.before is not None else None
        if watch.observe(simulation) and self.rewards:
            if not self.ends[-1]:
                found = watch.effects
                cost = quiet_cost(watch, self.pace)
                self.quiet_cost += cost
                dealt = sum(c.amount for c in found if c.component in DEALT)
                taken = sum(c.amount for c in found if c.component in TAKEN)
                self.rewards[-1] += dealt - taken - cost
                if self.weighted is not None:
                    self.weighted[-1] += self.dealt_factor * dealt - self.taken_factor * taken - cost
                if self.taken is not None:
                    self.taken[-1] += taken
            if simulation.player1 is not flown:
                self.ends[-1] = 1
        watch.snapshot(simulation)
        self.in_play = flies(simulation, 1)
        self.simulation = simulation

    def final_observation(self) -> np.ndarray | None:
        """The standardized observation after the last frame, to bootstrap
        from; None if the last sample ended its life or there is none."""

        if not self.actions or self.ends[-1] or self.simulation is None:
            return None
        observed = observe(self.simulation, 1)
        return self.pilot.standardize(observed).astype(np.float16)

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
            quiet_cost=float(self.quiet_cost),
            final_observation=self.final_observation(),
            taken=None if self.taken is None else np.asarray(self.taken, np.float32),
            weighted=None if self.weighted is None else np.asarray(self.weighted, np.float32),
        )


@dataclass(frozen=True)
class Opponent:
    """A serializable opponent choice. The default is always Coded."""

    pilot_path: str | None = None
    greedy: bool = False
    original: bool = False

    def __post_init__(self):
        if self.original and self.pilot_path is not None:
            raise ValueError("Original cannot also fly a saved pilot")

    def controller(self, seed, ship):
        if self.original:
            from src.training.original import OriginalController

            return OriginalController.for_player(ship, seed, 2)
        pilot = load_pilot(self.pilot_path)
        if pilot is None:
            return None
        return PilotController(pilot, seed=("opponent", seed), greedy=self.greedy)


BASELINE = Opponent()
ORIGINAL = Opponent(original=True)


@dataclass(frozen=True)
class Fight:
    """One training fight's samples, in order. ``ends[t]`` is 1 when a life
    ended after sample ``t``. ``rewards`` include the quiet cost, whose
    total is ``quiet_cost``. ``final_observation`` is the standardized
    observation after the last frame of a fight cut off at its length, where
    the learner bootstraps; None when the last life ended there."""

    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    ends: np.ndarray
    quiet_cost: float = 0.0
    final_observation: np.ndarray | None = None
    taken: np.ndarray | None = None
    weighted: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.actions)

    @property
    def net_harm(self) -> float:
        """Harm dealt minus harm taken: the rewards without the quiet cost."""

        return float(self.rewards.sum()) + float(self.quiet_cost)

    def learning_rewards(self, own_loss: float) -> np.ndarray:
        """Use scheduled rewards for PPO. Offline loss trials reweight raw samples."""

        if own_loss == 1.0:
            return self.rewards if self.weighted is None else self.weighted
        if self.taken is None or self.taken.shape != self.rewards.shape:
            raise ValueError("Changing the loss weight requires own harm per decision")
        return self.rewards + (1.0 - own_loss) * self.taken


@dataclass(frozen=True)
class RolloutJob:
    match: arena.ArenaMatch
    pilot_path: str
    opponent: Opponent = BASELINE
    pace: PaceRule = DEFAULT_PACE
    # The fight's length (the training screen's Fight Length).
    frames: int = arena.DEFAULT_FRAMES
    record_taken: bool = False
    damage_rewards: DamageRewards = DamageRewards()


def rollout(job: RolloutJob) -> Fight:
    """Fly one training fight and return its samples."""

    match = with_training_delays(job.match)
    key = battle_key(match)
    pilot = RecordingPilot(
        load_pilot(job.pilot_path), seed=key, pace=job.pace, record_taken=job.record_taken,
        damage_factors=job.damage_rewards.factors(match.ship, match.opponent),
    )
    controllers = {1: pilot}
    on_step = pilot.on_step
    opponent = job.opponent.controller(key, match.opponent)
    if opponent is not None:
        controllers[2] = opponent
    if job.opponent.pilot_path is not None:
        on_step = _with_watch(on_step, deployment.PressureWatch(2))
    arena.run_match(match, frames=job.frames, on_step=on_step, rebirth=True, controllers=controllers)
    return pilot.fight()


def _with_watch(on_step, watch):
    """``on_step`` that also keeps ``watch``: a pilot opponent's quiet clock."""

    def step(simulation):
        watch.on_step(simulation)
        on_step(simulation)

    return step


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
    active_frames: int = 0
    pressure_frames: int = 0
    longest_without_progress: int = 0
    survived_cap: bool = False
    kills: int = 0

    @property
    def net(self) -> float:
        return self.dealt - self.taken


@dataclass(frozen=True)
class EvaluationJob:
    match: arena.ArenaMatch
    pilot_path: str | None
    greedy: bool = True
    opponent: Opponent = BASELINE
    frame_limit: int | None = None


def evaluate(job: EvaluationJob) -> Evaluation:
    """Measure one deployment of the pilot (or, without one, the baseline)."""

    return evaluate_with_weights(job, load_pilot(job.pilot_path))


def evaluate_with_weights(job: EvaluationJob, pilot: PilotWeights | None) -> Evaluation:
    """Run the same check with a pilot already in memory."""
    match = with_evaluation_delays(job.match)
    controllers = {}
    key = battle_key(match)
    if pilot is not None:
        controllers[1] = PilotController(pilot, seed=key, greedy=job.greedy)
    # The deployment's watch keeps the pilot's quiet clock.
    measured = deployment.Deployment()
    on_step = measured.on_step
    opponent = job.opponent.controller(key, match.opponent)
    if opponent is not None:
        controllers[2] = opponent
    if job.opponent.pilot_path is not None:
        on_step = _with_watch(on_step, deployment.PressureWatch(2))
    stop = lambda: measured.lost  # noqa: E731
    arena.run_match(
        match,
        frames=job.frame_limit if job.frame_limit is not None else deployment.deployment_frames(match.ship),
        on_step=on_step,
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
        active_frames=measured.pace.active,
        pressure_frames=measured.pace.pressure,
        longest_without_progress=measured.pace.longest_without_progress,
        survived_cap=not measured.lost,
        kills=measured.kills,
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
    # The copy's observations carry the quiet clock, as its pilot's will.
    arena.run_match(match, controllers={1: recorder}, on_step=deployment.PressureWatch(1).on_step)
    observations = (
        np.stack(recorder.observations)
        if recorder.observations
        else np.zeros((0, 0), np.float16)
    )
    return observations, np.asarray(recorder.labels, np.int64)
