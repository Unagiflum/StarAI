"""Each race's sixteen captains' names, from UQM's ship strings: a ship is
given one when it is built, as UQM names its captains."""

import json
import random

import src.const as const

CAPTAIN_NAMES_PATH = const.source_path("Objects/Ships/captain_names.json")

with open(CAPTAIN_NAMES_PATH, "r", encoding="utf-8") as _names_file:
    CAPTAIN_NAMES = {
        ship_name: tuple(names) for ship_name, names in json.load(_names_file).items()
    }

# Its own generator, so naming a captain leaves the battle's random draws as
# they were.
_name_rng = random.Random()


def pick_captain_name(ship_name, rng=None):
    """One of the ship's captains' names, or None for a ship without any."""
    names = CAPTAIN_NAMES.get(ship_name)
    if not names:
        return None
    return (rng or _name_rng).choice(names)
