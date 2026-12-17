"""Sol geometry and survey data from gensol.c, orbits.c and surface.c."""

from dataclasses import dataclass
from functools import cache
from math import cos, sin, tau


WIDTH, HEIGHT = 242, 75
PLANETS = ("Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune", "Pluto")
MOONS = {
    "Earth": ("Starbase", "Moon"),
    "Jupiter": ("Io", "Europa", "Ganymede", "Callisto"),
    "Saturn": ("Titan",),
    "Neptune": ("Triton",),
    "Pluto": ("Charon",),
}
GIANTS = PLANETS[4:8]
# plandata.h world IDs select one of the five orbit themes in lander.c.
WORLD_TYPES = {
    "Mercury": 6, "Venus": 38, "Earth": 42, "Mars": 23, "Jupiter": 56,
    "Saturn": 54, "Uranus": 52, "Neptune": 50, "Pluto": 22, "Moon": 27,
    "Io": 7, "Europa": 12, "Ganymede": 9, "Callisto": 22, "Titan": 11, "Triton": 46,
    "Charon": 27,
}
SHIELDED = "Earth"
BASE = (WIDTH * 3 // 4, HEIGHT // 4)
LUNAR_TRACTORS = 10
WORTH = (1, 2, 3, 4, 5, 6, 8, 25)
CATEGORIES = ("Common", "Corrosive", "Base metals", "Noble", "Rare earth", "Precious", "Radioactives", "Exotic")


@dataclass(frozen=True)
class World:
    au: float
    density: int
    radius: int
    temperature: int
    weather: int
    tectonics: int
    rotation: int  # tenths of an hour
    tilt: int
    atmosphere: int | None  # hundredths of Earth's, None for gas giants

    @property
    def gravity(self):
        return self.density * self.radius // 100

    @property
    def cost(self):
        return min(300, self.gravity * 2)


WORLDS = {
    "Mercury": World(.39, 98, 38, 165, 0, 2, 14160, 3, 0),
    "Venus": World(.72, 95, 95, 457, 7, 1, 58320, 177, 9000),
    "Earth": World(1, 100, 100, 22, 1, 1, 240, 23, 100),
    "Mars": World(1.52, 72, 53, -53, 1, 1, 246, 24, 1),
    "Jupiter": World(5.2, 24, 1120, -143, 7, 0, 98, 3, None),
    "Saturn": World(9.52, 13, 945, -197, 7, 0, 102, 27, None),
    "Uranus": World(19.16, 21, 411, -217, 7, 0, 172, 98, None),
    "Neptune": World(29.99, 28, 396, -229, 7, 0, 182, 30, None),
    "Pluto": World(39.37, 33, 18, -235, 0, 0, 1533, 119, 0),
    "Moon": World(1, 60, 25, -18, 0, 0, 6960, 0, 0),
    "Io": World(5.2, 69, 25, -163, 0, 3, 390, 0, 0),
    "Europa": World(5.2, 54, 25, -161, 0, 1, 840, 0, 0),
    "Ganymede": World(5.2, 35, 41, -164, 0, 0, 1728, 0, 0),
    "Callisto": World(5.2, 35, 38, -167, 0, 1, 4008, 0, 0),
    "Titan": World(9.52, 34, 40, -178, 2, 1, 3816, 0, 160),
    "Triton": World(29.99, 95, 27, -216, 1, 0, 4300, 0, 10),
    # MegaMod 0.8.2 Extended, GenerateSol_generateOrbital.
    "Charon": World(39.37, 1, 9, -220, 0, 0, 1533, 0, 0),
}


def random_stream(seed):
    # random2.c uses unsigned DWORD subtraction before testing against M.
    modulus = 2147483647
    if seed > modulus:
        seed -= modulus
    seed = seed or 1
    while True:
        seed = (16807 * (seed % 127773) - 2836 * (seed // 127773)) & 0xffffffff
        if seed > modulus:
            seed -= modulus
        seed = seed or 1
        yield seed


def vector(angle):
    return sin(angle * tau / 64), -cos(angle * tau / 64)


def system():
    seeds, angles, radii = {}, {}, {}
    solar = random_stream(334241042)
    for planet in PLANETS:
        seeds[planet] = next(solar)
        angle = (seeds[planet] >> 8) % 64
        angles[planet] = {"Pluto": 56, "Venus": -angle % 64}.get(planet, angle)
        if planet not in MOONS:
            continue
        # FillOrbits generates the moon seeds before Sol changes types and positions.
        rng = random_stream(seeds[planet])
        slots = {}
        for _ in MOONS[planet]:
            while True:
                n = next(rng)
                if ((n >> 8) & 255) % 29 >= 4 and n & 255 < 255:
                    break
            slot = next(rng) % 4
            while slot in slots:
                slot = next(rng) % 4
            slots[slot] = next(rng) % 64
        for name, slot in zip(MOONS[planet], sorted(slots)):
            angle = slots[slot]
            x, y = (int(v * 16384) * (35 + 20 * slot) >> 14 for v in vector(angle))
            seeds[name] = (x & 65535) | ((y & 65535) << 16)
            angles[name], radii[name] = angle, slot
        if planet == "Earth":
            angles.update(Starbase=48, Moon=next(rng) % 64)
            radii.update(Starbase=0, Moon=3)
    return seeds, angles, radii


SEEDS, ANGLES, SLOTS = system()

# plandata.c, ordered by useful element slot. Each entry is (name, category,
# deposit class). Classes index the quantity and quality pairs below.
CLASSES = ((1, 0), (4, 0), (4, 1), (4, 2), (8, 2))
ELEMENTS = {
    "Mercury": (("Iron", 2, 4), ("Nickel", 2, 3), ("Vanadium", 2, 2), ("Silver", 5, 2),
                ("Uranium", 6, 3), ("Sulfur", 1, 2), ("Copper", 2, 3)),
    "Venus": (("Cesium", 2, 2), ("Barium", 2, 2), ("Rubidium", 2, 2), ("Methane", 0, 4),
              ("Ammonia", 0, 4)),
    "Mars": (("Bismuth", 2, 1), ("Aluminum", 2, 1), ("Potassium", 2, 1)),
    "Moon": (("Iron", 2, 1), ("Aluminum", 2, 1), ("Calcium", 2, 2)),
    "Io": tuple((name, 6, 2) for name in
                ("Astatine", "Francium", "Radium", "Actinium", "Thorium", "Protactinium")),
    "Europa": (("Fluorine", 1, 2), ("Bromine", 1, 2), ("Bromine", 1, 2),
               ("Astatine", 6, 2), ("Iodine", 1, 2)),
    "Ganymede": (("Cyanoacetylene", 0, 4),),
    "Titan": (("Calcium", 2, 2), ("Barium", 2, 2), ("Strontium", 2, 2)),
    "Triton": (("Titanium", 2, 1), ("Arsenic", 0, 1), ("Potassium", 2, 1), ("Rhenium", 2, 1)),
    "Callisto": (("TZO crystals", 7, 0),),
    "Pluto": (("TZO crystals", 7, 0),),
}


@dataclass(frozen=True)
class Deposit:
    element: str
    category: int
    amount: int
    point: tuple[int, int]


@cache
def deposits(name):
    rng = random_stream(SEEDS[name])
    # calc.c consumes 15 draws for density, size, rotation, tilt and tectonics.
    # Temperature and atmosphere use another two, except for airless types
    # and LIGHT atmospheres below COLD_THRESHOLD (one temperature draw).
    extra = 0 if name == "Triton" else 1 if name in (
        "Io", "Europa", "Ganymede", "Callisto", "Pluto", "Charon") else 2
    for _ in range(15 + extra):
        next(rng)
    nodes = []
    # MegaMod's CustomMineralDeposits fills the first unused roll on
    # the Selenic world with five light deposits of Charon Dust.
    elements = ELEMENTS.get(name, ())
    dust = name == "Charon"
    if dust:
        elements = ELEMENTS["Moon"] + (("", 0, None),)
    for element, category, abundance in elements:
        quantity, quality = CLASSES[abundance] if abundance is not None else (0, 0)
        count = (next(rng) & 255) % (quantity + 1)
        if dust and not count:
            element, category, quality, count = "Charon Dust", 7, 0, 5
            dust = False
        for _ in range(count):
            fine = (next(rng) & 65535) % 100 + quality * 50
            n = next(rng)
            point = 8 + (n & 255) % (WIDTH - 16), 8 + ((n >> 8) & 255) % (HEIGHT - 16)
            nodes.append(Deposit(element, category, fine // 10 + 1, point))
            if len(nodes) == 32:
                return tuple(nodes)
    return tuple(nodes)
