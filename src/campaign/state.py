"""Versioned StarAI campaign checkpoints, independent of battle fleet saves."""

from dataclasses import asdict, dataclass, field, fields
from datetime import date, datetime, timedelta
from pathlib import Path

from src import const
from src.persistence import atomic_write_json, read_json
from .equipment import Equipment
from .hyperspace import DAY_TICKS, Travel
from .navigation import Flight, position
from .sol import CATEGORIES, LUNAR_TRACTORS, WORLDS, deposits


OPTIONS = {
    "Escort pilot": ("Human", "Original", "Coded", "Default", "User-Trained"),
    "Flagship pilot": ("Human", "Original"),
    "Enemy pilot": ("Original", "Coded", "Default", "User-Trained"),
    "Ship selection": ("Manual", "Automatic"),
}
VERSION = 7
CAPTAIN = "Zelnick"
FLAGSHIP = "Vindicator"
NAME_LIMIT = 15  # SIS_NAME_SIZE includes the terminating byte.
SAVE_SLOTS = range(1, 6)
DESCRIPTION_LIMIT = 20
STAGES = ("", "fwiffo", "spathi", "ilwrath", "defend", "alliance", "ready", "docked", "lost")
ESCORT_CAPACITY = {"Earthling": 18, "Spathi": 30}
EVENTS = {"HYPERSPACE_ENCOUNTER_EVENT", "ARILOU_ENTRANCE_EVENT", "ARILOU_EXIT_EVENT",
          "SLYLANDRO_RAMP_UP", "KOHR_AH_VICTORIOUS_EVENT"}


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
    escorts: list[dict] = field(default_factory=lambda: [{"ship": "Earthling", "crew": 18, "bay": 0}])
    starbase_visited: bool = False
    flight: Flight = field(default_factory=Flight)
    portal_open: bool = False
    kohr_ah_frenzy: bool = False
    probe_delivered: bool = False
    visited: list[str] = field(default_factory=list)
    scans: dict[str, int] = field(default_factory=dict)
    retrieved: dict[str, int] = field(default_factory=dict)
    destroyed_tractors: int = 0
    cargo: list[int] = field(default_factory=lambda: [0] * len(CATEGORIES))
    sorties: int = 0
    radioactives_provided: bool = False
    given_fuel: bool = False
    lander_replaced: bool = False
    asked_about_base: bool = False
    will_destroy_base: bool = False
    moonbase_destroyed: bool = False
    moonbase_on_ship: bool = False
    stage: str = ""
    pluto_found: bool = False
    equipment: Equipment = field(default_factory=Equipment)
    alliance: str = ""
    established: str = ""
    crew_bought: int = 0
    mineral_loads: list[int] = field(default_factory=lambda: [0, 0, 0])
    travel: Travel = field(default_factory=Travel)
    captain_name: str = CAPTAIN
    flagship_name: str = FLAGSHIP

    @property
    def escort_formation(self):
        return tuple((entry["bay"], entry["ship"]) for entry in self.escorts)

    @property
    def ilwrath_pending(self):
        return self.stage in ("ilwrath", "defend")

    def advance(self, ticks=1):
        """Advance flight time, including each intervening day's events."""
        days, self.ticks = divmod(self.ticks + ticks, DAY_TICKS)
        for _ in range(days):
            today = date.fromisoformat(self.day) + timedelta(days=1)
            self.day = today.isoformat()
            due = [e for e in self.events if e["day"] <= self.day]
            self.events = [e for e in self.events if e["day"] > self.day]
            for event in due:
                self.dispatch(today, event["event"])
            self.events.sort(key=lambda e: e["day"])

    def dispatch(self, day, event):
        # gameev.c. Keep scheduling the daily encounter until fleets are ported.
        if event == "HYPERSPACE_ENCOUNTER_EVENT":
            day += timedelta(days=1)
        elif event == "ARILOU_ENTRANCE_EVENT":
            self.portal_open = True
            day += timedelta(days=3)
            event = "ARILOU_EXIT_EVENT"
        elif event == "ARILOU_EXIT_EVENT":
            self.portal_open = False
            day = (day + timedelta(days=15)).replace(day=17)
            event = "ARILOU_ENTRANCE_EVENT"
        elif event == "SLYLANDRO_RAMP_UP":
            if self.slylandro_multiplier >= 4:
                return
            self.slylandro_multiplier += 1
            day += timedelta(days=182)
        elif event == "KOHR_AH_VICTORIOUS_EVENT":
            self.kohr_ah_frenzy = True
            return
        self.events.append({"day": day.isoformat(), "event": event})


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


def slot_path(number: int) -> Path:
    if number not in SAVE_SLOTS:
        raise SaveError("Invalid save slot.")
    return save_directory() / f"slot-{number}.json"


def save_date(day: str) -> str:
    return date.fromisoformat(day).strftime("%b %d %Y")


def save_summary(path: Path) -> tuple[str, str]:
    """Read only the display fields. A bad file must not hide other saves."""
    try:
        record = read_json(path)
        day = save_date(record["campaign"]["day"])
        description = record.get("description") or record["campaign"]["location"]
        if not isinstance(description, str) or not description.isprintable():
            raise ValueError
        return day, description[:DESCRIPTION_LIMIT]
    except (OSError, ValueError, KeyError, TypeError):
        return "", "Unreadable save"


def save_game(state: Campaign, *, slot=None, description="") -> Path:
    record = {"version": VERSION, "campaign": asdict(state)}
    if slot is None:
        path = save_directory() / datetime.now().strftime("%Y-%m-%d %H-%M-%S-%f.json")
    else:
        path = slot_path(slot)
        record["description"] = description.strip()[:DESCRIPTION_LIMIT] or state.location
    try:
        atomic_write_json(path, record)
    except OSError as exc:
        raise SaveError("Could not save the campaign. Check the data folder.") from exc
    return path


def delete_game(path: Path):
    """Remove only the selected campaign file, including damaged standard saves."""
    if path.parent != save_directory() or path.suffix.lower() != ".json":
        raise SaveError("Invalid campaign save.")
    if path not in (slot_path(i) for i in SAVE_SLOTS):
        try:
            datetime.strptime(path.stem, "%Y-%m-%d %H-%M-%S-%f")
        except ValueError:
            # The browser also lists renamed saves and unrelated JSON files.
            load_game(path)
    try:
        path.unlink()
    except OSError as exc:
        raise SaveError("Could not delete the save.") from exc


def load_game(path: Path) -> Campaign:
    try:
        record = read_json(path)
        if type(record["version"]) is not int or record["version"] not in range(1, VERSION + 1):
            raise SaveError("This campaign save version is unsupported.")
        data = record["campaign"]
        if not isinstance(data, dict):
            raise ValueError
        if record["version"] == 1:
            data.setdefault("starbase_visited", False)
            # Phase 6 saved only the initial Sol checkpoint and visit flag.
            if data.keys() != {"settings", "day", "events", "location", "ticks", "slylandro_multiplier",
                               "crew", "fuel", "landers", "resource_units", "escorts", "starbase_visited"}:
                raise ValueError
            data = {**asdict(new_game({})), **data}
        if record["version"] < 7:
            data["destroyed_tractors"] = 0
        if record["version"] < 6:
            data.update(captain_name=CAPTAIN, flagship_name=FLAGSHIP)
        for name in (data["captain_name"], data["flagship_name"]):
            if not isinstance(name, str) or not name.strip() or not name.isprintable() or len(name.encode()) > NAME_LIMIT:
                raise ValueError
        if record["version"] < 5:
            if data["location"] != "Sol":
                raise ValueError
            data["travel"] = asdict(Travel())
        if record["version"] == 2:
            pending = data.pop("ilwrath_pending")
            defaults = asdict(new_game({}))
            added = {"stage", "pluto_found", "equipment", "alliance", "established", "crew_bought", "mineral_loads"}
            if type(pending) is not bool or data.keys() != defaults.keys() - added:
                raise ValueError
            data = {**defaults, **data, "stage": "ilwrath" if pending else ""}
        if data.keys() != {f.name for f in fields(Campaign)}:
            raise ValueError
        if record["version"] in (2, 3):
            old = data["flight"]
            if not isinstance(old, dict) or type(old["heading"]) is not int or not 0 <= old["heading"] < 16:
                raise ValueError
            old["heading"] *= 4
            old.update(zoom=1, braking=False)
        if not isinstance(data["flight"], dict) or data["flight"].keys() != {f.name for f in fields(Flight)}:
            raise ValueError
        flight = data["flight"] = Flight(**data["flight"])
        flight.validate()
        if record["version"] in (2, 3):
            # Orbit and docking checkpoints belong to the body on the new chart.
            if flight.orbit or flight.departed:
                flight.x, flight.y = position(flight.orbit or flight.departed, flight.system)
            flight.update_zoom()
        if record["version"] < 7 and flight.system == "Sol" and flight.orbit == "Pluto":
            # Older orbit and Fwiffo checkpoints predate Pluto's moon view.
            flight.system = "Pluto"
            flight.selected = flight.departed = "Pluto"
            flight.x, flight.y = position("Pluto", "Pluto")
            flight.zoom = 1
        if not isinstance(data["equipment"], dict) or data["equipment"].keys() != {f.name for f in fields(Equipment)}:
            raise ValueError
        data["equipment"] = Equipment(**data["equipment"])
        data["equipment"].validate()
        if not isinstance(data["travel"], dict) or data["travel"].keys() != {f.name for f in fields(Travel)}:
            raise ValueError
        data["travel"] = Travel(**data["travel"])
        state = Campaign(**data)
        state.travel.validate(state)
        if state.stage not in STAGES or state.alliance not in ("", "name_1", "name_2", "name_3", "name_4"):
            raise ValueError
        if state.established != "" and date.fromisoformat(state.established) > date.fromisoformat(state.day):
            raise ValueError
        if (not isinstance(state.mineral_loads, list) or len(state.mineral_loads) != 3
                or any(type(n) is not int or n not in range(7) for n in state.mineral_loads)):
            raise ValueError
        if any(type(getattr(state, f.name)) is not bool for f in fields(Campaign) if f.type is bool):
            raise ValueError
        if not isinstance(state.visited, list) or any(n not in WORLDS for n in state.visited):
            raise ValueError
        if not isinstance(state.scans, dict) or not isinstance(state.retrieved, dict):
            raise ValueError
        if type(state.destroyed_tractors) is not int or not 0 <= state.destroyed_tractors < 1 << LUNAR_TRACTORS:
            raise ValueError
        for name, mask in state.scans.items():
            if name not in WORLDS or type(mask) is not int or not 0 <= mask <= 7:
                raise ValueError
        for name, mask in state.retrieved.items():
            if name not in WORLDS or type(mask) is not int or not 0 <= mask < 1 << len(deposits(name)):
                raise ValueError
        if (not isinstance(state.cargo, list) or len(state.cargo) != len(CATEGORIES)
                or any(type(v) is not int or v < 0 for v in state.cargo)
                or sum(state.cargo) > state.equipment.storage):
            raise ValueError
        if not isinstance(state.settings, dict):
            raise ValueError
        if state.settings.keys() != OPTIONS.keys():
            raise ValueError
        if any(state.settings[k] not in options for k, options in OPTIONS.items()):
            raise ValueError
        for value in (state.ticks, state.slylandro_multiplier, state.crew, state.fuel,
                      state.landers, state.resource_units, state.sorties, state.crew_bought):
            if type(value) is not int or value < 0:
                raise ValueError
        if (state.ticks >= DAY_TICKS or not isinstance(state.events, list)
                or not isinstance(state.escorts, list) or len(state.escorts) > 12):
            raise ValueError
        day = date.fromisoformat(state.day)
        for event in state.events:
            if date.fromisoformat(event["day"]) < day or event["event"] not in EVENTS:
                raise ValueError
        occupied = set()
        for index, escort in enumerate(state.escorts):
            if (not isinstance(escort, dict) or escort["ship"] not in ESCORT_CAPACITY
                    or type(escort["crew"]) is not int or not 0 <= escort["crew"] <= ESCORT_CAPACITY[escort["ship"]]
                    or not isinstance(escort.get("captain", ""), str)):
                raise ValueError
            # Older saves only recorded roster order, with no empty bays.
            bay = escort.setdefault("bay", index)
            if type(bay) is not int or bay not in range(12) or bay in occupied:
                raise ValueError
            occupied.add(bay)
        return state
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SaveError("This campaign save is damaged or unreadable.") from exc
