"""Interplanetary flight in Sol. Coordinates are independent of display scale."""

from dataclasses import dataclass
from math import atan2, hypot, tau

from .sol import ANGLES, MOONS, PLANETS, SLOTS, vector

FPS = 30
CENTER = 500, 350
# Compress distant orbits and spread the inner planets on the same chart.
RADII = dict(zip(PLANETS, (90, 136, 185, 230, 280, 326, 371, 416, 459)))
RADII.update({name: 170 + slot * 90 for name, slot in SLOTS.items()})


def position(name, system):
    if name == system:
        return CENTER
    x, y = vector(ANGLES[name])
    return 500 + x * RADII[name], 350 + y * RADII[name] * .68


def facing(dx, dy):
    return round(atan2(dx, -dy) * 16 / tau) % 16


@dataclass
class Flight:
    system: str = "Sol"
    x: float = 500
    y: float = 677
    vx: float = 0
    vy: float = 0
    heading: int = 0
    turn_wait: int = 0
    thrust_wait: int = 0
    selected: str = "Earth"
    target: str | None = None
    orbit: str | None = None
    departed: str | None = None
    probe: list[float] | None = None

    @property
    def destinations(self):
        return PLANETS if self.system == "Sol" else (*MOONS[self.system], self.system)

    def validate(self):
        if self.system != "Sol" and self.system not in MOONS:
            raise ValueError
        if self.selected not in self.destinations:
            raise ValueError
        for name in (self.target, self.orbit, self.departed):
            if name is not None and name not in self.destinations:
                raise ValueError
        if self.orbit == "Starbase" or (self.orbit and self.target):
            raise ValueError
        if self.probe is not None:
            if (self.system != "Earth" or not isinstance(self.probe, list) or len(self.probe) != 2
                    or any(type(v) not in (int, float) or not 0 <= v <= limit
                           for v, limit in zip(self.probe, (1000, 700)))):
                raise ValueError
        for number, low, high in ((self.x, 0, 1000), (self.y, 0, 700),
                                  (self.vx, -16, 16), (self.vy, -16, 16)):
            if type(number) not in (int, float) or not low <= number <= high:
                raise ValueError
        for n, limit in ((self.heading, 16), (self.turn_wait, 18), (self.thrust_wait, 2)):
            if type(n) is not int or not 0 <= n < limit:
                raise ValueError

    def stop(self):
        self.vx = self.vy = self.turn_wait = self.thrust_wait = 0
        self.target = None

    def leave_system(self):
        self.stop()
        self.probe = None
        self.departed = self.selected = self.system
        self.system = "Sol"
        self.x, self.y = position(self.selected, self.system)

    def arrive(self, name):
        self.stop()
        self.selected = self.departed = name
        if self.system == "Sol" and name in MOONS:
            self.system = name
            self.x, self.y = 500, 677
            self.heading = 0
            self.departed = None
            self.selected = MOONS[name][0]
        elif name != "Starbase":
            self.orbit = name
        return name

    def tick(self, turn=0, thrust=False, equipment=None):
        if self.orbit:
            return
        # solarsys.c uses one 8-unit chart step per installed drive plus five.
        maximum = 5 + len(equipment.drives) if equipment else 7
        if turn or thrust:
            self.target = None
        if self.target:
            # Course selection uses the same 16 facings and turn delay as manual
            # flight. Cancel drift before aligning for the approach.
            x, y = position(self.target, self.system)
            dx, dy = x - self.x, y - self.y
            distance = hypot(dx, dy)
            if distance <= 22:
                return self.arrive(self.target)
            error = (facing(dx, dy) - self.heading + 8) % 16 - 8
            turn = (error > 0) - (error < 0)
            speed = hypot(self.vx, self.vy)
            if turn:
                self.vx *= .7
                self.vy *= .7
            else:
                speed = min(maximum, speed + .5)
                self.vx, self.vy = speed * dx / distance, speed * dy / distance

        if self.turn_wait:
            self.turn_wait -= 1
        elif turn:
            self.heading = (self.heading + turn) % 16
            self.turn_wait = equipment.turn_wait if equipment else 13
        if self.thrust_wait:
            self.thrust_wait -= 1
        elif thrust:
            dx, dy = vector(self.heading * 4)
            self.vx += dx
            self.vy += dy
            divisor = max(1, hypot(self.vx, self.vy) / maximum)
            self.vx /= divisor
            self.vy /= divisor
            self.thrust_wait = 1

        self.x += self.vx
        self.y += self.vy
        if not (0 <= self.x <= 1000 and 0 <= self.y <= 700):
            if self.system != "Sol":
                self.leave_system()
            else:
                self.x = min(985, max(15, self.x))
                self.y = min(685, max(15, self.y))
                self.stop()
            return

        for name in self.destinations:
            x, y = position(name, self.system)
            near = hypot(x - self.x, y - self.y) <= (70 if name == self.system else 22)
            if name == self.departed and not near:
                self.departed = None
            if near and name != self.departed and self.target in (None, name):
                return self.arrive(name)
