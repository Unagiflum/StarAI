"""The training schedule (spec D7): which ships train, in what order, and
how far.

Training goes in runs. Start begins one: each checked ship gets the run's
iterations (``run_iterations``) more, rounded up to whole turns, from
wherever it stands. Ships take turns of ``turn_iterations`` in the order
shown, so the ships of a run advance together and one that was ahead stays
ahead. The first round only brings each ship to a multiple of the turn, so
after it every ship has the same iterations left and they all finish in the
same round.

A run's length can change while it is under way, in whole turns, but never
to end before the round after the one under way (``shortest_run``): every
ship's end stays ahead of it, so no ship has already flown what would have
been its last turn. Exploiter phases follow: those past a shorter run's end
fall away, and a longer run gains its phases as it reaches them.

A run can also have no end (``endless``): its ships take turns until it is
paused and cleared, so no turn is a ship's last and nothing is left to
estimate. Ending it (``with_endless``) gives it its length again, no
sooner than ``shortest_run`` allows.

Exploiter phases (spec D8) come between rounds at the configured iteration
thresholds. Every checked ship's exploiter trains its full length in turn.

The schedule and its place survive closing the game: it lives in
``pilot_training.json`` in the user's data, and the training log in
``pilot_training.log`` beside it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
import math
from pathlib import Path
from typing import Any

import src.const as const
from src.persistence import EXPECTED_READ_ERRORS, atomic_write_json, file_lock, read_json
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER
from src.training.harm import HARM_VERSION
from src.training.ppo.damage_rewards import DamageRewards
from src.training.ppo.pace import DEFAULT_PACE, PaceRule


SCHEDULE_FILE_NAME = "pilot_training.json"
LOG_FILE_NAME = "pilot_training.log"
# Schedules from before runs (version 1) keep their ships and settings; their
# place in the old rotation means nothing now.
SCHEDULE_VERSION = 4
# A turn trains a ship this many iterations: about 10 minutes on most ships,
# longer on slow ones. Every turn ends with a check against the baseline, so
# short turns cost more checks (spec D7).
DEFAULT_TURN_ITERATIONS = 10
TURN_ITERATIONS_RANGE = (1, 50)
# The iterations each ship gets in a run: as few as one of the shortest turns.
DEFAULT_RUN_ITERATIONS = 200
RUN_ITERATIONS_RANGE = (TURN_ITERATIONS_RANGE[0], 1000)
# The PPO fight limit also caps routine checks and panels. Independent
# final tests allow twice as long. Only training bootstraps at the limit.
DEFAULT_FIGHT_SECONDS = 50
FIGHT_SECONDS_RANGE = (20, 300)
FIGHT_SECONDS_STEP = 5
# Defaults for existing schedules and new runs. Thirty iterations use
# the 300 seeds reserved for each exploiter (spec D8).
EXPLOITER_ITERATIONS = 14
EXPLOITERS_FIRST_AT = 20
EXPLOITERS_EVERY = 110
EXPLOITER_TIMING_RANGE = (1, 1000)
EXPLOITER_ITERATIONS_RANGE = (4, 30)
EXPLOITER_HALF_LIFE_RANGE = (1, 100)
# A ship's main pilot flies its panel (spec D8) on the turn that reaches a
# multiple of this many iterations, rounded up to whole turns
# (``panel_interval``), and always on its first turn and its last turn of a
# run. At a full pool a panel is 1,000 to 1,400 fights: an eighth to a sixth
# of the 9,000 training fights between panels.
PANEL_EVERY = 30
# Time estimates before a ship has measured its own (spec D7): a copy, and
# an iteration with its share of checks and panels.
DEFAULT_COPY_SECONDS = 600.0
DEFAULT_ITERATION_SECONDS = 65.0
MAIN = "main"
EXPLOITER = "exploiter"
TIMING_WINDOW = 12
# Each phase keeps a short fleet-wide history of (ship, fight length, seconds).
Timings = Mapping[str, tuple[tuple[str, int, float], ...]]


@dataclass(frozen=True)
class ActivePhase:
    """The iteration count at the start of a phase stays fixed until the
    next one, even if a checkpoint is published in the meantime."""

    ship: str
    name: str
    iteration: int
    started: float


def _read_timings(data) -> Timings:
    if not isinstance(data, Mapping):
        return {}
    result = {}
    for key, rows in data.items():
        if not isinstance(rows, (list, tuple)):
            continue
        samples = []
        for row in rows[-TIMING_WINDOW:]:
            try:
                ship, length, seconds = row
                seconds = float(seconds)
                if ship in SHIP_TYPE_CATALOG_ORDER and 0 < seconds < math.inf:
                    samples.append((ship, int(length), seconds))
            except (ValueError, TypeError, OverflowError):
                continue
        if samples:
            result[key] = tuple(samples)
    return result


def fight_seconds(value) -> int:
    """``value`` as a fight length: whole steps within its range, or the
    default when it isn't a number."""

    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return DEFAULT_FIGHT_SECONDS
    if not math.isfinite(seconds):
        return DEFAULT_FIGHT_SECONDS
    low, high = FIGHT_SECONDS_RANGE
    steps = round((max(low, min(high, seconds)) - low) / FIGHT_SECONDS_STEP)
    return int(low + steps * FIGHT_SECONDS_STEP)


def recorded_limit(result: Mapping[str, Any]) -> int:
    # Older champions, panels and chart points omit the cap. Their checks
    # always lasted up to 50 s, regardless of the saved training duration.
    return result.get("frame_limit", 50 * const.FPS)


def schedule_path() -> Path:
    return Path(const.USER_DATA_ROOT) / SCHEDULE_FILE_NAME


def log_path(schedule_file: Path | None = None) -> Path:
    """The training log, beside the schedule."""

    return Path(schedule_file or schedule_path()).with_name(LOG_FILE_NAME)


def format_clock(seconds) -> str:
    """A duration as hours, minutes and seconds: 00:00:05, 131:20:05."""

    seconds = max(0, int(float(seconds)))
    hours, rest = divmod(seconds, 3600)
    return f"{hours:02d}:{rest // 60:02d}:{rest % 60:02d}"


def whole_turns(iterations: int, turn: int) -> int:
    """``iterations`` rounded up to a multiple of ``turn``."""

    turn = max(1, int(turn))
    return -(-max(0, int(iterations)) // turn) * turn


def panel_interval(turn_iterations: int) -> int:
    """The iterations between a ship's panels: ``PANEL_EVERY`` rounded up to
    whole turns, so panels land on its multiples (every turn ends on a
    multiple of the turn): 30 for turns of 5, 10 or 15, 40 for turns of 20."""

    return whole_turns(PANEL_EVERY, turn_iterations)


@dataclass(frozen=True)
class ExploiterSettings:
    first: int = EXPLOITERS_FIRST_AT
    interval: int = EXPLOITERS_EVERY
    iterations: int = EXPLOITER_ITERATIONS
    half_life: int = 7

    @classmethod
    def from_json(cls, data):
        if not isinstance(data, Mapping):
            return cls()

        def setting(key, bounds):
            try:
                value = int(data[key])
            except (KeyError, TypeError, ValueError, OverflowError):
                return getattr(cls, key)
            return max(bounds[0], min(bounds[1], value))

        return cls(
            first=setting("first", EXPLOITER_TIMING_RANGE),
            interval=setting("interval", EXPLOITER_TIMING_RANGE),
            iterations=setting("iterations", EXPLOITER_ITERATIONS_RANGE),
            half_life=setting("half_life", EXPLOITER_HALF_LIFE_RANGE),
        )


@dataclass(frozen=True)
class Step:
    """What trains next: a ship's turn (``MAIN``) to iteration ``end``, or
    an exploiter (``EXPLOITER``) to its configured length."""

    kind: str
    ship: str
    end: int


@dataclass(frozen=True)
class Schedule:
    # The ships to train, in turn order.
    ships: tuple[str, ...] = ()
    turn_iterations: int = DEFAULT_TURN_ITERATIONS
    run_iterations: int = DEFAULT_RUN_ITERATIONS
    # A run without an end: its ships train until it is paused and cleared.
    endless: bool = False
    exploiters: bool = True
    # Default for ships without an individual rule.
    pace: PaceRule = DEFAULT_PACE
    # How long their training fights last, in seconds.
    fight_seconds: int = DEFAULT_FIGHT_SECONDS
    # The run: each ship's iterations when it began (empty before the first
    # run and after a clear), and whether every ship has reached its target.
    starts: Mapping[str, int] = field(default_factory=dict)
    finished: bool = False
    # Where the run stands: the round (round 0 brings ships to a multiple of
    # the turn), the next ship's place in it, and the ship whose turn began
    # but hasn't ended because a pause cut it short.
    round: int = 0
    next_index: int = 0
    current: str | None = None
    # Exploiter phases finished, whether one is under way, the place in the
    # ships of the exploiter training in it, and that exploiter's iterations.
    phases: int = 0
    phase: bool = False
    exploiter_index: int = 0
    exploiter_iteration: int = 0
    # Training time this run: each ship's, and the exploiters' with the
    # iterations it bought.
    seconds: Mapping[str, float] = field(default_factory=dict)
    exploiter_seconds: float = 0.0
    exploiter_iterations: int = 0
    # Retain an older paused run for display and Clear Schedule only.
    version: int = SCHEDULE_VERSION
    # Keep settings for unchecked ships too, just like the fleet defaults.
    pace_overrides: Mapping[str, PaceRule] = field(default_factory=dict)
    exploiter_settings: ExploiterSettings = ExploiterSettings()
    damage_rewards: DamageRewards = DamageRewards()
    damage_overrides: Mapping[str, DamageRewards] = field(default_factory=dict)
    timings: Timings = field(default_factory=dict)

    def damage_for(self, ship: str) -> DamageRewards:
        return self.damage_overrides.get(ship, self.damage_rewards)

    def pace_for(self, ship: str) -> PaceRule:
        """The rule for both the ship's main pilot and its exploiter."""

        return self.pace_overrides.get(ship, self.pace)

    # ----- the run --------------------------------------------------------

    @property
    def in_run(self) -> bool:
        """A run has started and not finished: its ships and settings are
        fixed until it is cleared."""

        return bool(self.starts) and not self.finished

    @property
    def run_length(self) -> int:
        """The iterations each ship gets after the first round: the run's
        iterations in whole turns. An endless run keeps it, for when it is
        given an end."""

        return whole_turns(self.run_iterations, self.turn_iterations)

    @property
    def last_round(self) -> int:
        return self.run_length // max(1, int(self.turn_iterations))

    @property
    def shortest_run(self) -> int:
        """The fewest iterations a ship can get in the run under way: whole
        turns through the round after the one under way, so every ship's end
        stays ahead of where it has trained to. In the run's last round that
        is more than the run already has: then it can only grow."""

        turn = max(1, int(self.turn_iterations))
        if self.endless:
            return (self.round + 1) * turn
        return min(self.run_length, (self.round + 1) * turn)

    def with_run_length(self, iterations: int) -> "Schedule":
        """The run under way with ``iterations`` a ship, in whole turns:
        rounded to the nearest turn, within ``RUN_ITERATIONS_RANGE`` (or the
        run's length, if longer), and no fewer than ``shortest_run``. Not in
        a run, just the setting."""

        low, high = RUN_ITERATIONS_RANGE
        try:
            wanted = int(iterations)
        except (TypeError, ValueError):
            return self
        if not self.in_run:
            return replace(self, run_iterations=max(low, min(high, wanted)))
        turn = max(1, int(self.turn_iterations))
        # A run given an end past the range (``with_endless``) can keep it.
        longest = max(high // turn * turn, self.run_length)
        wanted = max(turn, min(longest, round(wanted / turn) * turn))
        return replace(self, run_iterations=max(self.shortest_run, wanted))

    def with_endless(self, endless: bool) -> "Schedule":
        """The run with no end, or with its length again: in a run under way
        no sooner than the round after the one under way (``shortest_run``),
        which may be past the slider's range."""

        if endless or not self.in_run or not self.endless:
            return replace(self, endless=bool(endless))
        return replace(self, endless=False, run_iterations=max(self.shortest_run, self.run_length))

    def with_ships(self, ships: Sequence[str]) -> "Schedule":
        ships = tuple(ship for ship in dict.fromkeys(ships) if ship in SHIP_TYPE_CATALOG_ORDER)
        return replace(self, ships=ships)

    def start_run(self, iterations: Mapping[str, int]) -> "Schedule":
        """A new run for the checked ships from their ``iterations``."""

        return replace(
            self,
            version=SCHEDULE_VERSION,
            starts={ship: max(0, int(iterations.get(ship, 0))) for ship in self.ships},
            finished=False, round=0, next_index=0, current=None,
            phases=0, phase=False, exploiter_index=0, exploiter_iteration=0,
            seconds={}, exploiter_seconds=0.0, exploiter_iterations=0,
        )

    def cleared(self) -> "Schedule":
        """No ships and no run; the settings stay."""

        return Schedule(
            turn_iterations=self.turn_iterations,
            run_iterations=self.run_iterations,
            endless=self.endless,
            exploiters=self.exploiters,
            exploiter_settings=self.exploiter_settings,
            pace=self.pace,
            pace_overrides=self.pace_overrides,
            damage_rewards=self.damage_rewards,
            damage_overrides=self.damage_overrides,
            fight_seconds=self.fight_seconds,
        )

    @property
    def fight_frames(self) -> int:
        """The frames each training fight lasts."""

        return int(self.fight_seconds) * const.FPS

    def without(self, ship: str) -> "Schedule":
        """The schedule once ``ship``'s pilot is gone: its time in the last
        run goes with it."""

        timings = {key: tuple(row for row in rows if row[0] != ship) for key, rows in self.timings.items()}
        return replace(self, seconds={name: value for name, value in self.seconds.items() if name != ship},
                       timings={key: rows for key, rows in timings.items() if rows})

    def with_timing(self, ship: str, role: str, phase: str, seconds: float) -> "Schedule":
        if not 0 < seconds < math.inf:
            return self
        key = f"{role}:{phase}"
        samples = self.timings.get(key, ()) + ((ship, self.fight_seconds, seconds),)
        return replace(self, timings={**self.timings, key: samples[-TIMING_WINDOW:]})

    def start_of(self, ship: str, iteration: int = 0) -> int:
        """Where ``ship`` starts: in the run under way, or at ``iteration``
        in the next run."""

        if self.in_run and ship in self.starts:
            return int(self.starts[ship])
        return max(0, int(iteration))

    def target(self, ship: str, iteration: int = 0) -> int | None:
        """The iteration ``ship`` trains to: its start brought to a multiple
        of the turn, plus the run; None in an endless run. ``iteration`` is
        where it stands, for a run not yet started."""

        if self.endless:
            return None
        start = whole_turns(self.start_of(ship, iteration), self.turn_iterations)
        return start + self.run_length

    def turn_end(self, ship: str) -> int:
        """The iteration ``ship``'s turn in this round trains to."""

        start = whole_turns(self.start_of(ship), self.turn_iterations)
        end = start + self.round * max(1, int(self.turn_iterations))
        target = self.target(ship)
        return end if target is None else min(target, end)

    # ----- exploiters -----------------------------------------------------

    @property
    def phase_interval(self) -> int:
        """At most one phase per round, even for very short intervals."""

        return max(self.turn_iterations, self.exploiter_settings.interval)

    def phase_at(self, index: int) -> int:
        """Main iterations per ship at the given zero-based phase."""

        return whole_turns(self.exploiter_settings.first + index * self.phase_interval, self.turn_iterations)

    def _phase_after(self, round_: int) -> bool:
        """Whether an exploiter phase follows round ``round_``."""

        return (
            self.exploiters
            and (self.endless or round_ < self.last_round)
            and round_ * max(1, int(self.turn_iterations)) >= self.phase_at(self.phases)
        )

    def exploiter_phases(self) -> int | None:
        """How many exploiter phases a whole run has; None in an endless run."""

        if not self.exploiters:
            return 0
        if self.endless:
            return None
        # Count thresholds reached by the penultimate round.
        last = self.run_length - max(1, int(self.turn_iterations))
        return max(0, 1 + (last - self.exploiter_settings.first) // self.phase_interval)

    def _phase_iterations_trained(self) -> int:
        """Count an exploiter paused under an earlier, longer limit only
        up to its current target so it cannot count toward the next ship."""

        if not self.phase:
            return 0
        length = self.exploiter_settings.iterations
        return self.exploiter_index * length + min(self.exploiter_iteration, length)

    def exploiter_iterations_left(self) -> int | None:
        """Exploiter iterations still to train in the run under way, or in
        the next run; None in an endless run with exploiters."""

        if self.exploiters and self.endless:
            return None
        done = self.phases if self.in_run else 0
        left = max(0, self.exploiter_phases() - done) * len(self.ships) * self.exploiter_settings.iterations
        if self.in_run:
            left -= min(left, self._phase_iterations_trained())
        return left

    def exploiter_iterations_trained(self) -> int:
        """Exploiter iterations trained in the run under way: an exploiter
        skipped for want of a copy counts as trained."""

        if not self.in_run:
            return 0
        return self.phases * len(self.ships) * self.exploiter_settings.iterations + self._phase_iterations_trained()

    def iterations_before_exploiters(self, iterations: Mapping[str, int]) -> int | None:
        """The ships' training iterations, all told, before the next
        exploiter phase begins, given each ship's ``iterations``, in the run
        under way or the next run; ``None`` when a phase is under way or
        none is to come."""

        if not self.exploiters or not self.ships or (self.in_run and self.phase):
            return None
        turn = max(1, int(self.turn_iterations))
        at = self.phase_at(self.phases if self.in_run else 0)
        if self.in_run:
            at = max(at, self.round * turn)
        if not self.endless and at >= self.run_length:
            return None
        left = 0
        for ship in self.ships:
            done = max(0, int(iterations.get(ship, 0)))
            left += max(0, whole_turns(self.start_of(ship, done), turn) + at - done)
        return left

    @property
    def exploiter_ship(self) -> str | None:
        """The ship whose exploiter trains in the phase under way."""

        if self.in_run and self.phase and self.exploiter_index < len(self.ships):
            return self.ships[self.exploiter_index]
        return None

    # ----- stepping through the run --------------------------------------

    def next_step(self, iterations: Mapping[str, int]) -> tuple[Step | None, "Schedule"]:
        """What trains next, given each ship's ``iterations``, and the
        schedule once it has begun; ``None`` once the run is finished.

        A ship already at its turn's end skips the turn, unless it is the
        one whose turn a pause cut short (it still flies its panel).
        """

        schedule = self
        missing = {ship: int(iterations.get(ship, 0)) for ship in self.ships if ship not in self.starts}
        if missing:
            schedule = replace(schedule, starts={**schedule.starts, **missing})
        if not schedule.ships or schedule.finished:
            return None, replace(schedule, finished=bool(schedule.starts))
        for _ in range((schedule._rounds_to_pass(iterations) + 2) * (len(schedule.ships) + 2) * 2):
            if schedule.phase:
                ship = schedule.exploiter_ship
                if ship is not None:
                    return Step(EXPLOITER, ship, schedule.exploiter_settings.iterations), schedule
                schedule = replace(
                    schedule, phase=False, phases=schedule.phases + 1, exploiter_index=0, exploiter_iteration=0
                )
                continue
            if schedule.next_index >= len(schedule.ships):
                finished_round = schedule.round
                if not schedule.endless and finished_round >= schedule.last_round:
                    return None, replace(schedule, finished=True, current=None)
                schedule = replace(schedule, round=finished_round + 1, next_index=0)
                if schedule._phase_after(finished_round):
                    schedule = replace(schedule, phase=True, exploiter_index=0, exploiter_iteration=0)
                continue
            ship = schedule.ships[schedule.next_index]
            end = schedule.turn_end(ship)
            if schedule.current == ship or int(iterations.get(ship, 0)) < end:
                return Step(MAIN, ship, end), replace(schedule, current=ship)
            schedule = replace(schedule, next_index=schedule.next_index + 1)
        return None, replace(schedule, finished=True, current=None)

    def _rounds_to_pass(self, iterations: Mapping[str, int]) -> int:
        """The most rounds ``next_step`` may pass, skipping ships already at
        their turn's end: to the last round, or in an endless run to just
        past the ship furthest ahead."""

        if not self.endless:
            return self.last_round
        turn = max(1, int(self.turn_iterations))
        ahead = (
            (max(0, int(iterations.get(ship, 0)) - whole_turns(self.start_of(ship), turn)) // turn)
            for ship in self.ships
        )
        return max([self.round, *ahead]) + 1

    def turn_done(self) -> "Schedule":
        return replace(self, current=None, next_index=self.next_index + 1)

    def exploiter_done(self) -> "Schedule":
        return replace(self, exploiter_index=self.exploiter_index + 1, exploiter_iteration=0)

    def exploiter_paused(self, iteration: int) -> "Schedule":
        return replace(self, exploiter_iteration=max(0, int(iteration)))

    def add_seconds(self, ship: str, seconds: float) -> "Schedule":
        found = dict(self.seconds)
        found[ship] = float(found.get(ship, 0.0)) + max(0.0, float(seconds))
        return replace(self, seconds=found)

    def add_exploiter_seconds(self, seconds: float, iterations: int) -> "Schedule":
        return replace(
            self,
            exploiter_seconds=self.exploiter_seconds + max(0.0, float(seconds)),
            exploiter_iterations=self.exploiter_iterations + max(0, int(iterations)),
        )

    # ----- saving ---------------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["ships"] = list(self.ships)
        data["starts"] = dict(self.starts)
        data["seconds"] = dict(self.seconds)
        data["pace"] = self.pace.to_json()
        data["pace_overrides"] = {ship: rule.to_json() for ship, rule in self.pace_overrides.items()}
        return data

    @classmethod
    def from_json(cls, data: Any) -> "Schedule":
        if not isinstance(data, Mapping):
            return cls()
        defaults = cls()

        def number(key, kind, low=None, high=None):
            value = data.get(key, getattr(defaults, key))
            try:
                value = kind(value)
            except (TypeError, ValueError):
                return getattr(defaults, key)
            if low is not None:
                value = max(low, min(high, value))
            return value

        def per_ship(key, kind):
            found = data.get(key)
            if not isinstance(found, Mapping):
                return {}
            kept = {}
            for ship, value in found.items():
                if ship in SHIP_TYPE_CATALOG_ORDER:
                    try:
                        kept[ship] = max(kind(0), kind(value))
                    except (TypeError, ValueError):
                        continue
            return kept

        def overrides(key, rule_type):
            saved = data.get(key)
            return {
                ship: rule_type.from_json(rule)
                for ship, rule in saved.items()
                if ship in SHIP_TYPE_CATALOG_ORDER and isinstance(rule, Mapping)
            } if isinstance(saved, Mapping) else {}

        ships = data.get("ships", ())
        ships = tuple(
            ship for ship in dict.fromkeys(ships if isinstance(ships, (list, tuple)) else ())
            if ship in SHIP_TYPE_CATALOG_ORDER
        )
        settings = cls(
            ships=ships,
            # Schedules from before turns were iterations hold turn_minutes:
            # they get the default.
            turn_iterations=number("turn_iterations", int, *TURN_ITERATIONS_RANGE),
            # Ending an endless run can set a length past the range
            # (``with_endless``), so only its lowest is kept to.
            run_iterations=number("run_iterations", int, RUN_ITERATIONS_RANGE[0], math.inf),
            endless=bool(data.get("endless", defaults.endless)),
            exploiters=bool(data.get("exploiters", defaults.exploiters)),
            exploiter_settings=ExploiterSettings.from_json(data.get("exploiter_settings")),
            pace=PaceRule.from_json(data.get("pace")),
            pace_overrides=overrides("pace_overrides", PaceRule),
            damage_rewards=DamageRewards.from_json(data.get("damage_rewards")),
            damage_overrides=overrides("damage_overrides", DamageRewards),
            timings=_read_timings(data.get("timings")),
            fight_seconds=fight_seconds(data.get("fight_seconds", defaults.fight_seconds)),
        )
        version = data.get("version", 1)
        if not isinstance(version, int) or version < 2:
            return settings
        current = data.get("current")
        return replace(
            settings,
            version=version,
            starts=per_ship("starts", int),
            finished=bool(data.get("finished", False)),
            round=max(0, number("round", int)),
            next_index=max(0, number("next_index", int)),
            current=current if current in ships else None,
            phases=max(0, number("phases", int)),
            phase=bool(data.get("phase", False)),
            exploiter_index=max(0, number("exploiter_index", int)),
            exploiter_iteration=max(0, number("exploiter_iteration", int)),
            seconds=per_ship("seconds", float),
            exploiter_seconds=max(0.0, number("exploiter_seconds", float)),
            exploiter_iterations=max(0, number("exploiter_iterations", int)),
        )


def load_schedule(path: Path | None = None) -> Schedule:
    path = Path(path or schedule_path())
    if not path.exists():
        return Schedule()
    try:
        return Schedule.from_json(read_json(path))
    except EXPECTED_READ_ERRORS:
        return Schedule()


def save_schedule(schedule: Schedule, path: Path | None = None) -> None:
    atomic_write_json(Path(path or schedule_path()), schedule.to_json())


def schedule_lock(path: Path | None = None):
    """Hold the schedule while it is read, changed and saved. During a run
    the training process and the screen (changing the run's length) both
    change it; each holds this so neither saves over the other's change."""

    path = Path(path or schedule_path())
    return file_lock(path.with_name(path.name + ".lock"))


def update_schedule(change: Callable[[Schedule], Schedule], path: Path | None = None) -> Schedule:
    """Load the schedule, ``change`` it and save it, holding it throughout
    (``schedule_lock``); the schedule saved."""

    with schedule_lock(path):
        schedule = change(load_schedule(path))
        save_schedule(schedule, path)
    return schedule


@dataclass(frozen=True)
class ShipProgress:
    """What the training screen shows for a ship, read from its pilot's
    metadata. ``stage`` is ``"waiting"`` (no pilot of the player's own: its
    training will start with a copy of the baseline), ``"copy"`` or
    ``"ppo"``. Default pilots play no part in training (spec D12)."""

    ship: str
    stage: str = "waiting"
    iteration: int = 0
    net_difference: float | None = None
    net_half_width: float | None = None
    dealt_difference: float | None = None
    dealt_half_width: float | None = None
    dealt_mean: float | None = None
    coded_mean: float | None = None
    playable_mean: float | None = None
    checked_iteration: int | None = None
    # From the same check: P90s of the longest quiet spells, in seconds.
    pace_p90: float | None = None
    baseline_pace_p90: float | None = None
    pace_limit: float | None = None
    # Opponents it is quiet against longest: [name, pilot s, baseline s];
    # and those where it goes over the limit more often than the baseline:
    # [name, pilot fights, baseline fights, fights].
    pace_longest: tuple = ()
    pace_quieter: tuple = ()
    panel: Mapping[str, Any] = field(default_factory=dict)
    # Checks and panels under the current harm and latest check's duration:
    # (iteration, output or difference, margin) and (iteration, net vs the pool);
    # and how many earlier ones used other scoring rules or durations.
    dealt_history: tuple = ()
    check_history: tuple = ()
    panel_history: tuple = ()
    older_checks: int = 0
    older_panels: int = 0
    # The iteration of the pilot the game flies, if a check chose one.
    playable_iteration: int | None = None
    # Time since the last history reset, and time on the copy: for the
    # estimates. The screen shows the run's time from the schedule.
    seconds: float = 0.0
    copy_seconds: float = 0.0
    # When the pilot was last saved (the end of its last step), as time.time().
    saved_at: float | None = None
    # Add this to the schedule's count for the learner's lifetime iteration.
    history_start: int = 0
    # Panel cadence survives changing fight length, even when its score is hidden.
    last_panel: int | None = None

    @property
    def copied(self) -> bool:
        """Past the copy: training."""
        return self.stage == "ppo"

    @property
    def seconds_per_iteration(self) -> float | None:
        """Time per iteration since the copy, checks and panels included."""

        if not self.copied or self.iteration <= 0:
            return None
        return max(0.0, self.seconds - self.copy_seconds) / self.iteration


def read_progress(ship: str, user_dir: Path, *, include_history: bool = True) -> ShipProgress:
    """A ship's progress from its pilot's metadata (no PyTorch needed)."""

    from src.training.model_registry import model_paths

    _model, metadata_path = model_paths(Path(user_dir), ship)
    try:
        stamp = metadata_path.stat()
        if include_history:
            # The screen refreshes every five seconds. Each atomic publication
            # or history reset replaces metadata, even when weights are unchanged.
            try:
                return _charted_progress(ship, metadata_path, stamp.st_mtime_ns, stamp.st_size, stamp.st_ino)
            except (RuntimeError, KeyError, TypeError, ValueError):
                # Standalone playable pairs have no database. Keep current
                # scores available and retry the chart on the next refresh.
                pass
        metadata = read_json(metadata_path)
    except EXPECTED_READ_ERRORS:
        return ShipProgress(ship)
    return progress_from_metadata(ship, metadata, stamp.st_mtime)


@lru_cache(maxsize=2 * len(SHIP_TYPE_CATALOG_ORDER))
def _charted_progress(ship, path, mtime_ns, size, inode):
    from src.training.ppo import history

    metadata = read_json(path)
    training = metadata.get("training") if isinstance(metadata, dict) else None
    if isinstance(training, dict) and training.get("history_ref"):
        start = training.get("history_start") or {}
        training["history"] = history.chart(
            history.database_path(path), training["history_ref"],
            int(start.get("iteration", -1)), training["history"]["checks"],
        )
    return progress_from_metadata(ship, metadata, mtime_ns / 1e9)


def progress_from_metadata(ship: str, metadata, saved_at: float | None = None) -> ShipProgress:
    from src.training.pilot_network import is_pilot_architecture

    if not isinstance(metadata, Mapping) or not is_pilot_architecture(metadata.get("architecture")):
        return ShipProgress(ship)
    progress = metadata.get("progress", {}) if isinstance(metadata.get("progress"), Mapping) else {}
    training = metadata.get("training", {}) if isinstance(metadata.get("training"), Mapping) else {}
    start = training.get("history_start") or {}
    offset = int(start.get("iteration", 0))
    latest = training.get("latest_evaluation") if isinstance(training.get("latest_evaluation"), Mapping) else {}
    if training.get("harm") != HARM_VERSION or latest.get("harm", HARM_VERSION) != HARM_VERSION:
        # Scored under another harm: blank until the ship's next check.
        latest = {}
    panel = training.get("latest_panel") if isinstance(training.get("latest_panel"), Mapping) else {}
    last_panel = _optional_iteration(panel.get("iteration"))
    playable = training.get("playable") if isinstance(training.get("playable"), Mapping) else {}
    # Until a new run's first check, the displayed scores still belong to
    # the previous run. Use the recorded limit, not the new slider setting.
    limit = recorded_limit(latest or panel or playable)
    if recorded_limit(panel) != limit:
        panel = {}
    elif offset and panel:
        panel = dict(panel, iteration=int(panel["iteration"]) - offset)
    if recorded_limit(playable) != limit:
        playable = {}
    pace = latest.get("pace") if isinstance(latest.get("pace"), Mapping) else {}
    history = training.get("history") if isinstance(training.get("history"), Mapping) else {}
    checks, older_checks = _history(history.get("checks"), ("dealt_difference", "dealt_half_width"), limit, offset)
    panels, older_panels = _history(history.get("panels"), ("pool_newer",), limit, offset)
    checked = _optional_iteration(latest.get("iteration"))
    selected = _optional_iteration(playable.get("iteration"))
    if checked is not None:
        checked -= offset
    if selected is not None:
        selected = max(0, selected - offset)
    mean = _dealt_mean(latest.get("pilot"))
    if mean is None:
        mean = _finite(latest.get("dealt_mean"))
    coded = _dealt_mean(latest.get("baseline"))
    gain = _finite(latest.get("dealt_difference"))
    if gain is None and mean is not None and coded is not None:
        # Both means come from the same check. Subtract before rounding.
        gain = mean - coded
    selected_mean = _finite(playable.get("dealt_mean")) if training.get("harm") == HARM_VERSION else None
    # Older saves recorded only the difference against the routine baseline.
    difference = _finite(playable.get("dealt_difference"))
    if selected_mean is None and coded is not None and difference is not None:
        selected_mean = coded + difference
    absolute, _ = _history(history.get("checks"), ("dealt_mean", "dealt_mean_half_width"), limit, offset)
    # Older metadata has no absolute margins. Show known means without
    # bars until the trainer saves the intervals from its per-fight rows.
    points = {row[0]: row for row in absolute}
    champion = start.get("champion") or {}
    if champion.get("harm") == HARM_VERSION and recorded_limit(champion) == limit:
        initial = champion["dealt_mean"]
        margin = champion.get("dealt_mean_half_width")
        points[0] = (0, initial) if margin is None else (0, initial, margin)
        if selected == 0 and selected_mean is None:
            selected_mean = initial
    for at, score in ((checked, mean), (selected, selected_mean)):
        if at is not None and score is not None:
            points.setdefault(at, (at, score))
    return ShipProgress(
        ship=ship,
        stage=str(progress.get("stage", "ppo")),
        iteration=max(0, int(progress.get("training_iteration", progress.get("completed_batches", 0)) or 0) - offset),
        history_start=offset,
        last_panel=last_panel - offset if last_panel is not None and last_panel > offset else None,
        net_difference=latest.get("net_difference"),
        net_half_width=latest.get("net_half_width"),
        dealt_difference=gain,
        dealt_half_width=latest.get("dealt_half_width"),
        dealt_mean=mean,
        coded_mean=coded,
        playable_mean=selected_mean,
        checked_iteration=checked,
        pace_p90=pace.get("pilot_p90"),
        baseline_pace_p90=pace.get("baseline_p90"),
        pace_limit=pace.get("limit"),
        pace_longest=_rows(pace.get("longest")),
        pace_quieter=_rows(pace.get("quieter")),
        panel=panel,
        dealt_history=tuple(sorted(points.values())),
        check_history=checks,
        panel_history=panels,
        older_checks=older_checks,
        older_panels=older_panels,
        playable_iteration=selected,
        seconds=max(0.0, _seconds(progress.get("seconds")) - _seconds(start.get("seconds"))),
        copy_seconds=0.0 if start else _seconds(progress.get("copy_seconds")),
        saved_at=saved_at,
    )


def _finite(value) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _dealt_mean(summary) -> float | None:
    return _finite(summary.get("dealt")) if isinstance(summary, Mapping) else None


def _history(entries, keys, limit, offset) -> tuple[tuple, int]:
    """The entries of a pilot's result history (``trainer.result_history``)
    scored under the current harm and limit, as (iteration, *``keys``) in iteration
    order, and how many were scored under another. Entries that can't be
    read are left out."""

    kept, older = [], 0
    for entry in entries if isinstance(entries, (list, tuple)) else ():
        if not isinstance(entry, Mapping):
            continue
        if entry.get("harm") != HARM_VERSION or recorded_limit(entry) != limit:
            older += 1
            continue
        try:
            row = (int(entry["iteration"]) - offset, *(float(entry[key]) for key in keys))
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(value) for value in row[1:]):
            continue
        kept.append(row)
    return tuple(sorted(kept, key=lambda row: row[0])), older


def _optional_iteration(value) -> int | None:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def _rows(value) -> tuple:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(tuple(row) for row in value if isinstance(row, (list, tuple)) and row)


def _seconds(value) -> float:
    try:
        return max(0.0, float(value or 0.0))
    except (TypeError, ValueError):
        return 0.0


@dataclass(frozen=True)
class Estimate:
    """Seconds to go, including the current phase's budget (step)."""

    remaining: float
    step: float


def _rates(progress: Mapping[str, ShipProgress]) -> tuple[float, float]:
    """The ships' average time per iteration and per copy, or the defaults."""

    rates = [p.seconds_per_iteration for p in progress.values() if p.seconds_per_iteration]
    copies = [p.copy_seconds for p in progress.values() if p.copied and p.copy_seconds > 0]
    rate = sum(rates) / len(rates) if rates else DEFAULT_ITERATION_SECONDS
    copy = sum(copies) / len(copies) if copies else DEFAULT_COPY_SECONDS
    return rate, copy


def _averages(schedule: Schedule, role: str) -> dict[str, float]:
    rates = {}
    for key, rows in schedule.timings.items():
        if key.startswith(role + ":"):
            seconds = [duration for _, length, duration in rows if length == schedule.fight_seconds]
            if seconds:
                rates[key.split(":", 1)[1]] = sum(seconds) / len(seconds)
    return rates


@dataclass(frozen=True)
class _PhaseRates:
    simulation: float
    learning: float
    check: float
    panel: float
    copy: float

    def estimate(self, iterations, checks, *, panels=0, copying=False, active=None):
        # Once learning starts, the current iteration's fights are done.
        simulations = max(0, iterations - int(active == "Learning"))
        remaining = (simulations * self.simulation + iterations * self.learning
                     + checks * self.check + panels * self.panel + (self.copy if copying else 0))
        step = {"Copying": self.copy, "Simulating": self.simulation, "Learning": self.learning,
                "Checking": self.check, "Panel": self.panel}.get(active, 0.0)
        return Estimate(remaining, min(step, remaining))


def _phase_rates(samples, per, copy=0.0) -> _PhaseRates:
    # Split the old aggregate provisionally. A routine cached check has
    # 200 fights to an iteration's 300. Panel sizes depend on the pool.
    sim = samples.get("Simulating", per / 2)
    learn = samples.get("Learning", per / 2)
    check = samples.get("Checking", sim * 2 / 3)
    # Older copies include their check in copy_seconds.
    return _PhaseRates(sim, learn, check, samples.get("Panel", sim),
                       samples.get("Copying", max(0.0, copy - check)))


def _panels_left(schedule, item, done, target, active):
    """Match ShipTraining.panel_due, including a saved turn still awaiting
    its panel after a pause. Count overlapping first/regular/last panels once."""
    turn = schedule.turn_iterations
    every = panel_interval(turn)
    last = item.last_panel if item.last_panel is not None else _optional_iteration(item.panel.get("iteration"))
    pending = (schedule.in_run and schedule.current == item.ship and done == schedule.turn_end(item.ship))
    at_end = pending or active == "Panel" or (active == "Checking" and done > 0)
    first = done if at_end else (done // turn + 1) * turn
    if first > target:
        return 0
    regular = target // every - first // every
    final = int(target > first and target % every != 0)
    due = (active == "Panel" or last is None or first < last or first // every > last // every
           or (first == target and first != last))
    return int(due) + regular + final


def estimates(
    progress: Mapping[str, ShipProgress], targets: Mapping[str, int],
    schedule: Schedule | None = None, active: ActivePhase | None = None,
) -> dict[str, Estimate]:
    """Main time left, with a legacy aggregate until phase measurements arrive."""

    rate, copy = _rates(progress)
    samples = _averages(schedule, MAIN) if schedule else {}
    found = {}
    for ship, target in targets.items():
        item = progress.get(ship) or ShipProgress(ship)
        live = active if active and active.ship == ship else None
        phase = live.name if live else None
        done = live.iteration if live else (item.iteration if item.copied else 0)
        left = max(0, int(target) - done)
        per = item.seconds_per_iteration or rate
        if not schedule or (not samples and not live and schedule.current != ship):
            if item.copied:
                found[ship] = Estimate(left * per, per if left else 0.0)
            else:
                found[ship] = Estimate(left * per + copy, copy)
            continue
        rates = _phase_rates(samples, per, copy)
        copying = phase == "Copying" if live else not item.copied
        # Each turn ends in one check. Checking starts after the update
        # (including the last one), and the baseline copy has its own check.
        checks = (left + schedule.turn_iterations - 1) // schedule.turn_iterations
        checks += int(copying or phase == "Checking")
        panels = _panels_left(schedule, item, done, target, phase)
        found[ship] = rates.estimate(left, checks, panels=panels, copying=copying, active=phase)
    return found


def _exploiter_rate(schedule: Schedule, progress: Mapping[str, ShipProgress]) -> float:
    if schedule.exploiter_iterations > 0 and schedule.exploiter_seconds > 0:
        return schedule.exploiter_seconds / schedule.exploiter_iterations
    return _rates(progress)[0]


def _exploiter_samples(schedule: Schedule, main: Mapping[str, float]) -> dict[str, float]:
    # A full exploiter check flies both sides, including the baseline.
    samples = _averages(schedule, EXPLOITER)
    for key in ("Simulating", "Learning"):
        if key in main:
            samples.setdefault(key, main[key])
    if "Checking" in main:
        samples.setdefault("Checking", 2 * main["Checking"])
    return samples


def endless_exploiter_share(schedule: Schedule, progress: Mapping[str, ShipProgress]) -> float:
    """Long-run fraction of time spent on exploiters, excluding one-time copies."""

    if not schedule.exploiters or not schedule.ships:
        return 0.0
    fallback = _rates(progress)[0]
    samples = _averages(schedule, MAIN)
    if samples:
        rates = _phase_rates(samples, fallback)
        per = (rates.simulation + rates.learning + rates.check / schedule.turn_iterations
               + rates.panel / panel_interval(schedule.turn_iterations))
    else:
        per = sum(progress[ship].seconds_per_iteration or fallback for ship in schedule.ships) / len(schedule.ships)
    main = schedule.phase_interval * per
    extra = _exploiter_samples(schedule, samples)
    per = _exploiter_rate(schedule, progress)
    count = schedule.exploiter_settings.iterations
    cost = _phase_rates(extra, per).estimate(count, 1).remaining if extra else count * per
    return cost / (main + cost)


def exploiter_estimate(schedule: Schedule, progress: Mapping[str, ShipProgress],
                       active: ActivePhase | None = None) -> Estimate | None:
    """One check remains for each outstanding exploiter, including one
    that reached its last iteration but has yet to finish its check."""

    if active:
        schedule = schedule.exploiter_paused(active.iteration)
    left = schedule.exploiter_iterations_left()
    if left is None:
        return None
    if not schedule.exploiters:
        return Estimate(0.0, 0.0)
    samples = _exploiter_samples(schedule, _averages(schedule, MAIN))
    rate = _exploiter_rate(schedule, progress)
    if not samples and not active and not (schedule.in_run and schedule.phase):
        return Estimate(left * rate, rate if left else 0.0)
    phases = schedule.exploiter_phases() - (schedule.phases if schedule.in_run else 0)
    checks = phases * len(schedule.ships)
    if schedule.in_run and schedule.phase:
        checks -= schedule.exploiter_index
    return _phase_rates(samples, rate).estimate(left, max(0, checks), active=active.name if active else None)
