"""Planet-side sorties. Only the surviving crew and hold return to the SIS."""

from bisect import bisect_right
from dataclasses import dataclass
from math import hypot
from random import Random

from .sol import BASE, CATEGORIES, GIANTS, HEIGHT, LUNAR_TRACTORS, SEEDS, SHIELDED, WIDTH, WORLDS, deposits, vector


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


def tractors(name, destroyed=0):
    if name != "Moon":
        return {}
    rng = Random(SEEDS[name])
    # Keep each original node's identity and starting position across visits.
    nodes = {}
    for i in range(LUNAR_TRACTORS):
        point = rng.randrange(8, WIDTH - 8), rng.randrange(8, HEIGHT - 8), rng.randrange(16)
        if not destroyed & (1 << i):
            nodes[i] = point
    return nodes


@dataclass
class StunBolt:
    point: tuple[float, float]
    heading: int
    speed: float
    life: int = 12

    def advance(self):
        dx, dy = vector(self.heading * 4)
        self.point = ((self.point[0] + self.speed * dx) % WIDTH, self.point[1] + self.speed * dy)
        self.life -= 1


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
        self.fire_wait = 0
        self.fire_pressed = False
        self.shots = []
        self.impact = None
        # RANDOM_MISS in InitPlanetSide uses the magnified (4x) coordinates.
        self.point = ((site[0] + self.rng.randrange(-64, 64) / 4) % WIDTH,
                      max(0, min(HEIGHT - .25, site[1] + self.rng.randrange(-64, 64) / 4)))
        self.tractors = tractors(self.name, state.destroyed_tractors)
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
        self.sounds = []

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
        self.notice = ""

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
            self.feedback = (f"+{amount} {node.element}", 0, True)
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
            self.feedback = ("Crew lost", 0, False)
            self.sounds.append(4)
            if not self.crew:
                self.takeoff()
                return
        self.hazards = [h for h in self.hazards if h.age < h.duration]
        self.hazards.extend(spreading)

    def update_shots(self, fire, thrust):
        # LanderFire gives a bolt six magnified map pixels per frame,
        # plus the lander's velocity. Lunar tractors have zero bio value.
        if self.fire_wait:
            self.fire_wait -= 1
        elif fire or self.fire_pressed:
            self.shots.append(StunBolt(self.point, self.heading, 1.5 + (.4 if thrust else 0)))
            self.sounds.append(5)
            self.fire_wait = 15
        self.fire_pressed = False
        if self.impact:
            point, ticks = self.impact
            self.impact = (point, ticks - 1) if ticks > 1 else None
        for bolt in self.shots.copy():
            if not bolt.life:
                self.shots.remove(bolt)
                continue
            bolt.advance()
            tractor = next((i for i, point in self.tractors.items() if hypot(*delta(bolt.point, point)) <= 2), None)
            if tractor is not None:
                del self.tractors[tractor]
                self.state.destroyed_tractors |= 1 << tractor
            else:
                mineral = next((i for i, node in remaining(self.state, self.name)
                                if hypot(*delta(bolt.point, node.point)) <= 1.5), None)
                if mineral is None:
                    continue
                self.state.retrieved[self.name] = self.state.retrieved.get(self.name, 0) | (1 << mineral)
            self.impact = bolt.point, 4
            self.sounds.append(6)
            self.shots.remove(bolt)

    def tick(self, turn=0, thrust=False, fire=False):
        if self.done:
            return
        if self.feedback:
            text, age, pickup = self.feedback
            self.feedback = (text, age + 1, pickup) if age < FPS else None
        if self.turn_wait:
            self.turn_wait -= 1
        elif turn:
            self.heading = (self.heading + turn) % 16
            self.turn_wait = 2
        self.update_shots(fire, thrust)
        if thrust:
            dx, dy = vector(self.heading * 4)
            self.point = ((self.point[0] + dx * .4) % WIDTH,
                          min(HEIGHT - .25, max(0, self.point[1] + dy * .4)))
        for i, (x, y, angle) in self.tractors.items():
            if not 1 < y < HEIGHT - 1 or self.rng.randrange(80) == 0:
                angle = self.rng.randrange(16)
            dx, dy = vector(angle * 4)
            self.tractors[i] = (float((x + dx * .1) % WIDTH), min(HEIGHT - 1, max(0, y + dy * .1)), angle)
        self.collect()
        if not self.done:
            self.hazards_tick()
