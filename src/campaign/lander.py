"""Planet-side sorties. Only the surviving crew and hold return to the SIS."""

from bisect import bisect_right
from dataclasses import dataclass
from math import hypot
from random import Random

from .navigation import facing
from .sol import BASE, CATEGORIES, GIANTS, HEIGHT, SEEDS, SHIELDED, WIDTH, WORLDS, deposits, vector


FPS = 35
MINERAL, ENERGY, BIOLOGICAL = 1, 2, 4
ALL = MINERAL | ENERGY | BIOLOGICAL
FWIFFO = (20, HEIGHT - 8)
HOLD = 50


def landing_error(state):
    name = state.flight.orbit
    if not name or name == SHIELDED or name in GIANTS:
        return "No landing through a slave shield or on a gas giant."
    if not state.landers or not state.crew:
        return "Lander and crew required."
    if state.fuel < WORLDS[name].cost:
        return "Insufficient fuel."


def remaining(state, name):
    mask = state.retrieved.get(name, 0)
    for index, node in enumerate(deposits(name)):
        if not mask & (1 << index):
            yield index, node


def delta(start, end):
    dx = (end[0] - start[0] + WIDTH / 2) % WIDTH - WIDTH / 2
    return dx, end[1] - start[1]


def tractors(name):
    if name != "Moon":
        return []
    rng = Random(SEEDS[name])
    return [(rng.randrange(8, WIDTH - 8), rng.randrange(8, HEIGHT - 8), rng.randrange(16))
            for _ in range(10)]


@dataclass
class Hazard:
    kind: str
    point: tuple[float, float]
    duration: int
    direct: bool = False
    age: int = 0
    heading: int = 0


class Sortie:
    def __init__(self, state, site):
        error = landing_error(state)
        if error:
            raise ValueError(error)
        self.state = state
        self.name = state.flight.orbit
        world = WORLDS[self.name]
        state.fuel -= world.cost
        self.crew = min(state.crew, 12)
        state.crew -= self.crew
        self.capacity = min(state.equipment.storage - sum(state.cargo), HOLD)
        self.cargo = [0] * len(CATEGORIES)
        state.sorties += 1
        self.rng = Random(SEEDS[self.name] + state.sorties)
        self.heading = self.rng.randrange(16)
        self.turn_wait = 0
        # RANDOM_MISS in InitPlanetSide uses the magnified (4x) coordinates.
        self.point = ((site[0] + self.rng.randrange(-64, 64) / 4) % WIDTH,
                      max(0, min(HEIGHT - .25, site[1] + self.rng.randrange(-64, 64) / 4)))
        self.target = None
        self.tractors = tractors(self.name)
        self.hazards = []
        thermal = bisect_right((50, 100, 150, 250, 350, 550, 800), world.temperature)
        self.chances = {
            "lavaspot": (0, 0, 3, 6, 12, 36, 72, 144)[thermal],
            "quake": (0, 0, 3, 6, 12, 24, 48, 96)[world.tectonics],
            "lightning": (0, 0, 3, 6, 9, 18, 36, 72)[world.weather],
        }
        self.done = self.report = False
        self.notice = ""
        self.feedback = None
        self.sounds = [10]

    def takeoff(self):
        if self.done:
            return
        self.done = True
        if not self.crew:
            self.state.landers -= 1
            self.sounds.append(12)
            self.notice = "Lander and cargo lost."
            return
        self.state.crew += self.crew
        for i, amount in enumerate(self.cargo):
            self.state.cargo[i] += amount
        self.sounds.append(11)
        self.notice = f"Recovered {sum(self.cargo)} units. {self.crew} crew returned."

    def collect(self):
        if self.name == "Pluto" and not self.state.pluto_found and hypot(*delta(self.point, FWIFFO)) <= 5:
            # gensol.c only removes the signal if someone survives the ambush.
            self.crew = max(0, self.crew - 8)
            self.sounds.append(4)
            if self.crew:
                self.report = self.state.pluto_found = True
                self.state.stage = "fwiffo"
            self.takeoff()
            return
        if self.name == "Moon" and not self.state.moonbase_destroyed and hypot(*delta(self.point, BASE)) <= 5:
            self.report = self.state.moonbase_destroyed = self.state.moonbase_on_ship = True
            self.takeoff()
            return
        for i, node in remaining(self.state, self.name):
            if hypot(*delta(self.point, node.point)) > 2.5:
                continue
            amount = min(node.amount, self.capacity - sum(self.cargo))
            if not amount:
                if self.notice != "Hold full":
                    self.sounds.append(9)
                self.notice = "Hold full"
                break
            self.cargo[node.category] += amount
            self.state.retrieved[self.name] = self.state.retrieved.get(self.name, 0) | (1 << i)
            self.notice = f"+{amount} {node.element}  /  {CATEGORIES[node.category]}"
            self.feedback = (f"+{amount} {node.element}", 0, (255, 236, 130))
            self.sounds.append(8)

    def hazards_tick(self):
        rng = self.rng
        for kind, chance in self.chances.items():
            if rng.randrange(256) >= chance:
                continue
            point = ((self.point[0] + rng.uniform(-22, 22)) % WIDTH,
                     (self.point[1] + rng.uniform(-10, 10)) % HEIGHT)
            if kind == "lightning":
                hazard = Hazard(kind, point, rng.randrange(11, 21), rng.randrange(4) == 0)
                self.sounds.append(2)
            else:
                hazard = Hazard(kind, point, 68 if kind == "quake" else 23, heading=rng.randrange(16))
                if kind == "lavaspot":
                    self.sounds.append(3)
            self.hazards.append(hazard)
        lightning_hit = False
        spreading = []
        for hazard in self.hazards:
            hazard.age += 1
            if hazard.kind == "quake" and hazard.age == 39:
                self.sounds.append(1)
            if hazard.kind == "lavaspot" and hazard.age == 5 and rng.randrange(100) < 90:
                dx, dy = vector(hazard.heading * 4)
                point = ((hazard.point[0] + dx) % WIDTH, min(HEIGHT - .25, max(0, hazard.point[1] + dy)))
                spreading.append(Hazard("lavaspot", point, 23,
                                        heading=(hazard.heading + rng.randrange(-1, 2)) % 16))
            if hazard.direct:
                hazard.point = self.point
                if lightning_hit or rng.randrange(100) >= 10:
                    continue
                lightning_hit = True
            elif (hazard.kind == "lightning" or hypot(*delta(self.point, hazard.point)) > 2.6
                  or rng.randrange(100) >= 25):
                continue
            self.crew -= 1
            self.feedback = ("Crew lost", 0, (255, 111, 86))
            self.sounds.append(4)
            if not self.crew:
                self.takeoff()
                return
        self.hazards = [h for h in self.hazards if h.age < h.duration]
        self.hazards.extend(spreading)

    def tick(self, turn=0, thrust=False):
        if self.done:
            return
        if self.feedback:
            text, age, color = self.feedback
            self.feedback = (text, age + 1, color) if age < FPS else None
        if turn or thrust:
            self.target = None
        if self.target:
            dx, dy = delta(self.point, self.target)
            error = (facing(dx, dy, 16) - self.heading + 8) % 16 - 8
            if hypot(dx, dy) < .5:
                self.target = None
            else:
                turn = (error > 0) - (error < 0)
                thrust = not turn
        if self.turn_wait:
            self.turn_wait -= 1
        elif turn:
            self.heading = (self.heading + turn) % 16
            self.turn_wait = 2
        if thrust:
            dx, dy = vector(self.heading * 4)
            self.point = ((self.point[0] + dx * .4) % WIDTH,
                          min(HEIGHT - .25, max(0, self.point[1] + dy * .4)))
        for i, (x, y, angle) in enumerate(self.tractors):
            if not 1 < y < HEIGHT - 1 or self.rng.randrange(80) == 0:
                angle = self.rng.randrange(16)
            dx, dy = vector(angle * 4)
            self.tractors[i] = (float((x + dx * .1) % WIDTH), min(HEIGHT - 1, max(0, y + dy * .1)), angle)
        self.collect()
        if not self.done:
            self.hazards_tick()
