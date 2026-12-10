"""Captains' names for each race: UQM's own (from its ship strings, the
story's included), then names of ours in the race's style, enough that two
full fleets of one race need not share a name.

A match names its captains together, so no two ships in it share a name:
UQM's names are drawn first, then ours, and should those run out a name is
repeated with a numeral ("Decker II"). Every Slylandro probe is 2418-B.
"""

import json
import random

import src.const as const

CAPTAIN_NAMES_PATH = const.source_path("Objects/Ships/captain_names.json")

with open(CAPTAIN_NAMES_PATH, "r", encoding="utf-8") as _names_file:
    _names = json.load(_names_file)

UQM_CAPTAIN_NAMES = {ship: tuple(lists["uqm"]) for ship, lists in _names.items()}
OUR_CAPTAIN_NAMES = {ship: tuple(lists["ours"]) for ship, lists in _names.items()}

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
    uqm = UQM_CAPTAIN_NAMES.get(ship_name, ())
    ours = OUR_CAPTAIN_NAMES.get(ship_name, ())
    if not uqm:
        return None
    if len(set(uqm)) == 1 and not ours:
        return uqm[0]
    for names in (uqm, ours):
        free = [name for name in names if name not in taken]
        if free:
            return rng.choice(free)
    base = rng.choice(uqm)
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
