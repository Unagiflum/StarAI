"""Versioned StarAI campaign checkpoints, independent of battle fleet saves."""

from dataclasses import asdict, dataclass, field, fields
from datetime import date, datetime, timedelta
from pathlib import Path

from src import const
from src.persistence import atomic_write_json, read_json


OPTIONS = {
    "Escort pilot": ("Human", "Original", "Coded", "Default", "User-Trained"),
    "Flagship pilot": ("Human", "Original"),
    "Enemy pilot": ("Original", "Coded", "Default", "User-Trained"),
    "Ship selection": ("Manual", "Automatic"),
}
VERSION = 1


class SaveError(Exception):
    """An unavailable or incompatible campaign checkpoint."""


@dataclass
class Campaign:
    settings: dict[str, str]
    day: str
    events: list[dict[str, str]]
    location: str = "Sol"
    ticks: int = 0
    slylandro_multiplier: int = 1
    crew: int = 50
    fuel: int = 1000  # hundredths, as in UQM
    landers: int = 1
    resource_units: int = 0
    escorts: list[dict] = field(default_factory=lambda: [{"ship": "Earthling", "crew": 18}])
    starbase_visited: bool = False


def new_game(settings):
    # globdata.c, clock.c and gameev.c. A zero-delay ramp-up fires immediately,
    # leaving the first probe multiplier in effect and its successor queued.
    start = date(2155, 2, 17)
    return Campaign(settings.copy(), start.isoformat(), [
        {"day": (start + timedelta(days=1)).isoformat(), "event": "HYPERSPACE_ENCOUNTER_EVENT"},
        {"day": "2155-03-17", "event": "ARILOU_ENTRANCE_EVENT"},
        {"day": (start + timedelta(days=182)).isoformat(), "event": "SLYLANDRO_RAMP_UP"},
        {"day": "2159-02-17", "event": "KOHR_AH_VICTORIOUS_EVENT"},
    ])


def save_directory():
    return const.USER_DATA_ROOT / "campaign"


def checkpoints():
    try:
        return sorted(save_directory().glob("*.json"), reverse=True)
    except OSError as exc:
        raise SaveError("Cannot read the campaign save folder.") from exc


def save_game(state: Campaign) -> Path:
    path = save_directory() / datetime.now().strftime("%Y-%m-%d %H-%M-%S-%f.json")
    try:
        atomic_write_json(path, {"version": VERSION, "campaign": asdict(state)})
    except OSError as exc:
        raise SaveError("Could not save the campaign. Check the data folder.") from exc
    return path


def load_game(path: Path) -> Campaign:
    try:
        record = read_json(path)
        if type(record["version"]) is not int or record["version"] != VERSION:
            raise SaveError("This campaign save version is unsupported.")
        data = record["campaign"]
        if not isinstance(data, dict):
            raise ValueError
        data.setdefault("starbase_visited", False)
        if data.keys() != {f.name for f in fields(Campaign)}:
            raise ValueError
        state = Campaign(**data)
        if type(state.starbase_visited) is not bool:
            raise ValueError
        if state.location != "Sol" or not isinstance(state.settings, dict):
            raise ValueError
        if state.settings.keys() != OPTIONS.keys():
            raise ValueError
        if any(state.settings[k] not in options for k, options in OPTIONS.items()):
            raise ValueError
        for value in (state.ticks, state.slylandro_multiplier, state.crew, state.fuel,
                      state.landers, state.resource_units):
            if type(value) is not int or value < 0:
                raise ValueError
        if not isinstance(state.events, list) or not isinstance(state.escorts, list):
            raise ValueError
        day = date.fromisoformat(state.day)
        for event in state.events:
            if date.fromisoformat(event["day"]) < day or not isinstance(event["event"], str):
                raise ValueError
        for escort in state.escorts:
            if escort["ship"] != "Earthling" or type(escort["crew"]) is not int or escort["crew"] < 0:
                raise ValueError
        return state
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SaveError("This campaign save is damaged or unreadable.") from exc
