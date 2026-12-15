"""Outer systems. Reproduce the default FillOrbits sequence in planets/orbits.c."""

from functools import cache
from typing import NamedTuple

from .sol import random_stream
from .stars import BY_NAME


# Indexed as in plandata.h. HD BETA planet.* resource stems.
TYPES = """
oolite yttric quasidegenerate lanthanide treasure urea metal radioactive opalescent cyanic
acid alkali halide green copper carbide ultramarine noble azure chondrite purple superdense
pellucid dust crimson cimmerian infrared selenic auric fluorescent ultraviolet plutonic
rainbow shattered sapphire organic xenolithic redux primordial emerald chlorine magnetic
water telluric hydrocarbon iodine vinylogous ruby magma maroon bluegas cyangas greengas
greygas orangegas purplegas redgas violetgas yellowgas
""".split()
# PLANET_ALWAYS (255) and PLANET_NEVER (0) by star colour and planet type.
DISTRIBUTION = (
    "AAAAAAAAAAAAAAAAAAANNNNNNNNAAAAANNAAAAANAAAANNNNNNAAAAAAAAA",
    "NNAAAAAAAAAAAAAAAAAAAAANNNNAAAAANNNAAAAAAAAAAANNNNAAAAAAAAA",
    "NNNNNANANNAAAAAAAAAAAAAAAAAANNNNNNNNNNNNAAAAAAANAAAAAAAAAAA",
    "NNNNNAANNNNNNNNNAAAAAAAAAAAANNNNNNNNNNNNNAAAAAAAAAAAAAAAAAA",
    "AAAAAAAAAAAAANNNNNNNNNNNNNNAAAAANNAAAAAANNNNNNAANNAAAAAAAAA",
    "NNNNAAAAAAAAAAAAAAAAAAAAAAAAANNNNNNAAAANAAAAAAANAAAAAAAAAAA",
)


class Planet(NamedTuple):
    radius: int
    angle: int
    kind: int


@cache
def planets(system):
    star = BY_NAME[system]
    x, y = star.point
    rng = random_stream(x | y << 16)
    next(rng)  # LoadSolarSys consumes the sun's random seed first
    count = 0
    while not count:
        count = (next(rng) & 65535) % 10
    orbits = []
    for _ in range(count):
        while True:
            value = next(rng)
            kind = ((value >> 8) & 255) % len(TYPES)
            if DISTRIBUTION[star.color][kind] == "A" and value & 255 < 255:
                break
        minimum = ((4, 12), (8, 13), (16, 33))[star.size][kind >= 50] * 64
        while True:
            radius = minimum + (next(rng) & 65535) % (124 * 64 - minimum)
            if all(abs(p.radius // 320 - radius // 320) > 1 for p in orbits):
                break
        orbits.append(Planet(radius, next(rng) % 64, kind))
    return dict(zip("I II III IV V VI VII VIII IX".split(), sorted(orbits)))
