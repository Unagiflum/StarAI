"""The training schedule (spec D7): which ships train, in what order, and
how many iterations each turn trains.

Ships take turns, so every ship improves early. A turn is a number of
iterations, not minutes, and the ship with the fewest iterations goes next,
so slow ships keep level with fast ones. After every
``EXPLOITER_EVERY_TURNS`` ship turns one ship, in rotation, trains an
exploiter for a turn (spec D8), once every scheduled ship's main pilot has
trained about as long as an exploiter does. The schedule and its place survive
closing the game: it lives in ``pilot_training.json`` in the user's data,
and the training log in ``pilot_training.log`` beside it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import src.const as const
from src.persistence import EXPECTED_READ_ERRORS, atomic_write_json, read_json
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER


SCHEDULE_FILE_NAME = "pilot_training.json"
LOG_FILE_NAME = "pilot_training.log"
# A turn trains a ship up to the next multiple of this many iterations:
# about 10 minutes on most ships, longer on slow ones (spec D7).
DEFAULT_TURN_ITERATIONS = 10
TURN_ITERATIONS_RANGE = (2, 50)
DEFAULT_TARGET_ITERATIONS = 200
TARGET_ITERATIONS_RANGE = (10, 1000)
# An exploiter turn comes after this many ship turns: about a fifth of the
# time, so most ships get an exploiter in a full run.
EXPLOITER_EVERY_TURNS = 5
# Exploiter turns wait until every scheduled ship's main pilot has this many
# iterations (or the target, if lower) and a version in the pool: about as
# long as an exploiter trains, so it hunts pilots that have learned something.
EXPLOITERS_FROM_ITERATION = 30
# Time estimates before a ship has measured its own (spec D7): a copy, and
# an iteration with its share of checks and panels.
DEFAULT_COPY_SECONDS = 600.0
DEFAULT_ITERATION_SECONDS = 65.0


def schedule_path() -> Path:
    return Path(const.USER_DATA_ROOT) / SCHEDULE_FILE_NAME


def log_path(schedule_file: Path | None = None) -> Path:
    """The training log, beside the schedule."""

    return Path(schedule_file or schedule_path()).with_name(LOG_FILE_NAME)


@dataclass(frozen=True)
class Schedule:
    # The ships to train, in turn order.
    ships: tuple[str, ...] = ()
    turn_iterations: int = DEFAULT_TURN_ITERATIONS
    target_iterations: int = DEFAULT_TARGET_ITERATIONS
    exploiters: bool = True
    # Where the rotation stands: the next ship's place in ``ships``.
    next_index: int = 0
    rounds: int = 0
    # The next ship (place in ``ships``) to train an exploiter, whether an
    # exploiter turn is due, and ship turns since the last one was due.
    next_exploiter: int = 0
    exploiter_due: bool = False
    turns_since_exploiter: int = 0
    # Time spent training, in all.
    elapsed_seconds: float = 0.0

    def with_ships(self, ships: Sequence[str]) -> "Schedule":
        """The schedule for ``ships``, its places kept: the next ship and the
        next exploiter stay the same ships while they are still scheduled.
        The screen saves the schedule at every start, so a pause must not
        send the exploiter rotation back to the first ship."""

        ships = tuple(ship for ship in dict.fromkeys(ships) if ship in SHIP_TYPE_CATALOG_ORDER)
        current = self.ships[self.next_index] if self.ships and self.next_index < len(self.ships) else None
        next_index = ships.index(current) if current in ships else 0
        # The exploiter rotation goes on from its ship or, if that ship was
        # taken off, from the next one after it that is still scheduled.
        next_exploiter = 0
        count = len(self.ships)
        for step in range(count):
            ship = self.ships[(self.next_exploiter + step) % count]
            if ship in ships:
                next_exploiter = ships.index(ship)
                break
        return replace(self, ships=ships, next_index=next_index, next_exploiter=next_exploiter)

    def next_ship(
        self, iterations: Mapping[str, int], exploiters_ready: bool = True
    ) -> tuple[str | None, "Schedule"]:
        """The next ship to train and the schedule after its turn starts.

        The ship with the fewest ``iterations`` goes next, so slow ships keep
        level with fast ones; among equals, the next in turn order. Ships at
        their target are skipped; ``None`` when every ship is done. Until
        ``exploiters_ready`` (``exploiters_ready()``) turns don't count
        towards an exploiter turn.
        """

        count = len(self.ships)
        chosen = None
        for step in range(count):
            index = (self.next_index + step) % count
            done = int(iterations.get(self.ships[index], 0))
            if done >= self.target_iterations:
                continue
            if chosen is None or done < chosen[1]:
                chosen = (index, done)
        if chosen is None:
            return None, self
        index = chosen[0]
        following = index + 1
        counting = self.exploiters and exploiters_ready
        turns = self.turns_since_exploiter + int(counting)
        due = counting and turns >= EXPLOITER_EVERY_TURNS
        return self.ships[index], replace(
            self,
            next_index=following % count,
            rounds=self.rounds + int(following >= count),
            exploiter_due=self.exploiter_due or due,
            turns_since_exploiter=0 if due else turns,
        )

    def turn_end(self, iteration: int, target: int | None = None) -> int:
        """The iteration a turn starting at ``iteration`` trains to: the next
        multiple of ``turn_iterations``, or ``target`` (the schedule's, if not
        given) if lower. A turn cut short by a pause finishes at the same
        multiple."""

        step = max(1, int(self.turn_iterations))
        limit = self.target_iterations if target is None else int(target)
        return min(int(limit), (max(0, int(iteration)) // step + 1) * step)

    def next_exploiter_ship(self, ready: bool = True) -> tuple[str | None, "Schedule"]:
        """The ship whose exploiter trains now, if one is due and ``ready``
        (``exploiters_ready()``)."""

        if not (ready and self.exploiters and self.exploiter_due and self.ships):
            return None, self
        index = self.next_exploiter % len(self.ships)
        return self.ships[index], self

    def exploiter_finished(self) -> "Schedule":
        count = max(1, len(self.ships))
        return replace(self, next_exploiter=(self.next_exploiter + 1) % count, exploiter_due=False)

    def exploiter_paused(self) -> "Schedule":
        """An unfinished exploiter waits for the next exploiter turn."""

        return replace(self, exploiter_due=False)

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["ships"] = list(self.ships)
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

        ships = data.get("ships", ())
        ships = tuple(
            ship for ship in dict.fromkeys(ships if isinstance(ships, (list, tuple)) else ())
            if ship in SHIP_TYPE_CATALOG_ORDER
        )
        count = max(1, len(ships))
        return cls(
            ships=ships,
            # Schedules from before turns were iterations hold turn_minutes:
            # they get the default.
            turn_iterations=number("turn_iterations", int, *TURN_ITERATIONS_RANGE),
            target_iterations=number("target_iterations", int, *TARGET_ITERATIONS_RANGE),
            exploiters=bool(data.get("exploiters", defaults.exploiters)),
            next_index=number("next_index", int) % count,
            rounds=max(0, number("rounds", int)),
            next_exploiter=number("next_exploiter", int) % count,
            exploiter_due=bool(data.get("exploiter_due", False)),
            turns_since_exploiter=max(0, number("turns_since_exploiter", int)),
            elapsed_seconds=max(0.0, number("elapsed_seconds", float)),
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


def add_elapsed(path: Path | None, seconds: float) -> None:
    """Add ``seconds`` to the saved schedule's training time."""

    try:
        schedule = load_schedule(path)
        save_schedule(
            replace(schedule, elapsed_seconds=schedule.elapsed_seconds + max(0.0, float(seconds))),
            path,
        )
    except OSError:
        pass


@dataclass(frozen=True)
class ShipProgress:
    """What the training screen shows for a ship, read from its slot files."""

    ship: str
    stage: str = "waiting"
    iteration: int = 0
    net_difference: float | None = None
    net_half_width: float | None = None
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
    # Time spent on the ship, in all and on its copy.
    seconds: float = 0.0
    copy_seconds: float = 0.0

    @property
    def copied(self) -> bool:
        return self.stage == "ppo"

    @property
    def seconds_per_iteration(self) -> float | None:
        """Time per iteration since the copy, checks and panels included."""

        if not self.copied or self.iteration <= 0:
            return None
        return max(0.0, self.seconds - self.copy_seconds) / self.iteration


def exploiters_ready(
    schedule: Schedule, iterations: Mapping[str, int], in_pool: Callable[[str], bool]
) -> bool:
    """Whether exploiters have pilots worth hunting: every scheduled ship's
    main pilot has ``EXPLOITERS_FROM_ITERATION`` iterations (or the target,
    if lower) and a version in the opponent pool (``in_pool``)."""

    needed = min(EXPLOITERS_FROM_ITERATION, schedule.target_iterations)
    return all(iterations.get(ship, 0) >= needed and in_pool(ship) for ship in schedule.ships)


def read_progress(ship: str, user_dir: Path, slot: int = 1) -> ShipProgress:
    """A ship's progress from its pilot's metadata (no PyTorch needed)."""

    from src.training.model_registry import model_paths
    from src.training.pilot_network import is_pilot_architecture

    _model, metadata_path = model_paths(Path(user_dir), ship, slot)
    if not metadata_path.exists():
        return ShipProgress(ship)
    try:
        metadata = read_json(metadata_path)
    except EXPECTED_READ_ERRORS:
        return ShipProgress(ship)
    if not isinstance(metadata, Mapping) or not is_pilot_architecture(metadata.get("architecture")):
        return ShipProgress(ship)
    progress = metadata.get("progress", {}) if isinstance(metadata.get("progress"), Mapping) else {}
    training = metadata.get("training", {}) if isinstance(metadata.get("training"), Mapping) else {}
    latest = training.get("latest_evaluation") if isinstance(training.get("latest_evaluation"), Mapping) else {}
    panel = training.get("latest_panel") if isinstance(training.get("latest_panel"), Mapping) else {}
    pace = latest.get("pace") if isinstance(latest.get("pace"), Mapping) else {}
    return ShipProgress(
        ship=ship,
        stage=str(progress.get("stage", "ppo")),
        iteration=int(progress.get("completed_batches", 0) or 0),
        net_difference=latest.get("net_difference"),
        net_half_width=latest.get("net_half_width"),
        pace_p90=pace.get("pilot_p90"),
        baseline_pace_p90=pace.get("baseline_p90"),
        pace_limit=pace.get("limit"),
        pace_longest=_rows(pace.get("longest")),
        pace_quieter=_rows(pace.get("quieter")),
        panel=panel,
        seconds=_seconds(progress.get("seconds")),
        copy_seconds=_seconds(progress.get("copy_seconds")),
    )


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
    """Time a ship has taken and is expected to take, in seconds."""

    spent: float
    remaining: float


def estimates(
    progress: Mapping[str, ShipProgress], target_iterations: int
) -> dict[str, Estimate]:
    """Each ship's time spent and left until ``target_iterations``.

    A ship's own time per iteration once it has one, else the average of
    the ships that have, else ``DEFAULT_ITERATION_SECONDS``; the same for
    copies. Rough until a ship has flown a few turns.
    """

    rates = [p.seconds_per_iteration for p in progress.values() if p.seconds_per_iteration]
    copies = [p.copy_seconds for p in progress.values() if p.copied and p.copy_seconds > 0]
    rate = sum(rates) / len(rates) if rates else DEFAULT_ITERATION_SECONDS
    copy = sum(copies) / len(copies) if copies else DEFAULT_COPY_SECONDS
    found = {}
    for ship, item in progress.items():
        left = max(0, int(target_iterations) - (item.iteration if item.copied else 0))
        remaining = left * (item.seconds_per_iteration or rate)
        if not item.copied:
            remaining += copy
        found[ship] = Estimate(item.seconds, remaining)
    return found


def run_remaining(
    estimates_by_ship: Mapping[str, Estimate], ships: Sequence[str], exploiters: bool
) -> float:
    """Time left for the scheduled ``ships``, with exploiter turns' share."""

    left = sum(estimates_by_ship[ship].remaining for ship in ships if ship in estimates_by_ship)
    return left * (1.0 + 1.0 / EXPLOITER_EVERY_TURNS) if exploiters else left
