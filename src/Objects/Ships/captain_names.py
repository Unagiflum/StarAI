"""Captains' names for each race, in three lists:

- "uqm": UQM's own (from its ship strings, the story's included);
- "user": any the user adds, up to ``MAX_USER_NAMES``, none to start with;
- "StarAI": names of ours in the race's style, enough with UQM's that two
  full fleets of one race need not share a name.

A match names its captains together, so no two ships in it share a name:
UQM's and the user's names are drawn first, from one pool, then StarAI's,
and should those run out a name from the first pool is repeated with a
numeral ("Decker II"). Every Slylandro probe is 2418-B unless the user
names some.

The lists are tidied as they load: names are stripped of spaces at their
ends and empty ones dropped; a user name that repeats another user name or
one of UQM's, case ignored, is dropped, and a StarAI name the user has
listed is dropped from StarAI's list, so it is drawn with the first pool.
"""

import json
import random

import src.const as const

CAPTAIN_NAMES_PATH = const.source_path("Objects/Ships/captain_names.json")
MAX_USER_NAMES = 100


def _clean(names):
    """The names as strings stripped of end spaces, empty ones dropped."""
    cleaned = (str(name).strip() for name in names or ())
    return [name for name in cleaned if name]


def tidy_name_lists(lists):
    """``(uqm, user, starai)`` from one race's lists, tidied as the module
    docstring says."""
    uqm = _clean(lists.get("uqm"))
    seen = {name.casefold() for name in uqm}
    user = []
    for name in _clean(lists.get("user")):
        if name.casefold() not in seen and len(user) < MAX_USER_NAMES:
            seen.add(name.casefold())
            user.append(name)
    starai = [name for name in _clean(lists.get("StarAI")) if name.casefold() not in seen]
    return tuple(uqm), tuple(user), tuple(starai)


with open(CAPTAIN_NAMES_PATH, "r", encoding="utf-8") as _names_file:
    _names = {ship: tidy_name_lists(lists) for ship, lists in json.load(_names_file).items()}

UQM_CAPTAIN_NAMES = {ship: lists[0] for ship, lists in _names.items()}
USER_CAPTAIN_NAMES = {ship: lists[1] for ship, lists in _names.items()}
STARAI_CAPTAIN_NAMES = {ship: lists[2] for ship, lists in _names.items()}

# Its own generator, so naming captains leaves the battle's random draws as
# they were.
_name_rng = random.Random()

_NUMERALS = (
    ("M", 1000), ("CM", 900), ("D", 500), ("CD", 400), ("C", 100), ("XC", 90),
    ("L", 50), ("XL", 40), ("X", 10), ("IX", 9), ("V", 5), ("IV", 4), ("I", 1),
)


def roman_numeral(number):
    numeral = ""
    for letters, value in _NUMERALS:
        while number >= value:
            numeral += letters
            number -= value
    return numeral


def pick_captain_name(ship_name, rng=None, taken=frozenset()):
    """One of the ship's captains' names not in taken, or None for a ship
    without any."""
    rng = rng or _name_rng
    # UQM's and the user's names, each once.
    first = tuple(
        dict.fromkeys(UQM_CAPTAIN_NAMES.get(ship_name, ()) + USER_CAPTAIN_NAMES.get(ship_name, ()))
    )
    starai = STARAI_CAPTAIN_NAMES.get(ship_name, ())
    if not first:
        return None
    if len(first) == 1 and not starai:
        return first[0]
    for names in (first, starai):
        free = [name for name in names if name not in taken]
        if free:
            return rng.choice(free)
    base = rng.choice(first)
    number = 2
    while f"{base} {roman_numeral(number)}" in taken:
        number += 1
    return f"{base} {roman_numeral(number)}"


def assign_captain_names(ships, rng=None):
    """Name the captains of ships that fight in one match, no two alike."""
    taken = set()
    for ship in ships:
        name = pick_captain_name(ship.name, rng, taken)
        ship.captain_name = name
        if name is not None:
            taken.add(name)
