"""The training schedule (spec D7): which ships train, in what order, and
how long each turn lasts.

Ships take turns, so every ship improves early. After every
``EXPLOITER_EVERY_TURNS`` ship turns one ship, in rotation, trains an
exploiter for a turn (spec D8). The schedule and its place survive
closing the game: it lives in ``pilot_training.json`` in the user's data.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import src.const as const
from src.persistence import EXPECTED_READ_ERRORS, atomic_write_json, read_json
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER


SCHEDULE_FILE_NAME = "pilot_training.json"
DEFAULT_TURN_MINUTES = 10.0
TURN_MINUTES_RANGE = (2.0, 60.0)
DEFAULT_TARGET_ITERATIONS = 200
TARGET_ITERATIONS_RANGE = (10, 1000)
# An exploiter turn comes after this many ship turns: about a fifth of the
# time, so most ships get an exploiter in a full run.
EXPLOITER_EVERY_TURNS = 5


def schedule_path() -> Path:
    return Path(const.USER_DATA_ROOT) / SCHEDULE_FILE_NAME


@dataclass(frozen=True)
class Schedule:
    # The ships to train, in turn order.
    ships: tuple[str, ...] = ()
    turn_minutes: float = DEFAULT_TURN_MINUTES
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

    def with_ships(self, ships: Sequence[str]) -> "Schedule":
        ships = tuple(ship for ship in dict.fromkeys(ships) if ship in SHIP_TYPE_CATALOG_ORDER)
        current = self.ships[self.next_index] if self.ships and self.next_index < len(self.ships) else None
        next_index = ships.index(current) if current in ships else 0
        return replace(self, ships=ships, next_index=next_index, next_exploiter=0)

    def next_ship(self, finished: Mapping[str, bool]) -> tuple[str | None, "Schedule"]:
        """The next ship to train and the schedule after its turn starts.

        Ships at their target are skipped; ``None`` when every ship is done.
        """

        count = len(self.ships)
        for step in range(count):
            index = (self.next_index + step) % count
            ship = self.ships[index]
            if finished.get(ship):
                continue
            following = index + 1
            wrapped = following >= count
            turns = self.turns_since_exploiter + 1
            due = self.exploiters and turns >= EXPLOITER_EVERY_TURNS
            return ship, replace(
                self,
                next_index=following % count,
                rounds=self.rounds + int(wrapped),
                exploiter_due=self.exploiter_due or due,
                turns_since_exploiter=0 if due else turns,
            )
        return None, self

    def next_exploiter_ship(self) -> tuple[str | None, "Schedule"]:
        """The ship whose exploiter trains now, if one is due."""

        if not (self.exploiters and self.exploiter_due and self.ships):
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
            turn_minutes=number("turn_minutes", float, *TURN_MINUTES_RANGE),
            target_iterations=number("target_iterations", int, *TARGET_ITERATIONS_RANGE),
            exploiters=bool(data.get("exploiters", defaults.exploiters)),
            next_index=number("next_index", int) % count,
            rounds=max(0, number("rounds", int)),
            next_exploiter=number("next_exploiter", int) % count,
            exploiter_due=bool(data.get("exploiter_due", False)),
            turns_since_exploiter=max(0, number("turns_since_exploiter", int)),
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
    panel: Mapping[str, Any] = field(default_factory=dict)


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
        panel=panel,
    )
