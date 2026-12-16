"""Interplanetary flight. Coordinates are independent of display scale."""

from dataclasses import dataclass, replace
from math import atan2, hypot, inf, tau

from .sol import ANGLES, MOONS, PLANETS, SLOTS, vector
from .stars import BY_NAME
from .systems import planets

FPS = 30
CENTER = 500, 350
# gensol.c keeps the terrestrial orbits to scale and compresses the giants.
# solarsys.c projects the 242-wide display with an eight-pixel margin.
SCALE = 1000 / 242
DISPLAY = 113 * SCALE
RADII = {name: DISPLAY * au / 16 for name, au in
         zip(PLANETS, (.39, .72, 1, 1.52, 5, 7.5, 10, 12.5, 15.5))}
RADII.update({name: (35 + slot * 20) * SCALE for name, slot in SLOTS.items()})
# Eight IP units per drive, DISPLAY_TO_LOC = 56, MAX_ZOOM_RADIUS = 128 << 6.
STEP = 8 * 56 * SCALE / 8192
ZOOM_STEP = {1: STEP, 2: STEP / 2, 4: STEP / 2, 8: STEP / 4}


def radius_of(name, system):
    if system != "Sol" and system in BY_NAME:
        return DISPLAY * planets(system)[name].radius / 8192
    return RADII[name]


def position(name, system):
    if name == system:
        return CENTER
    angle = planets(system)[name].angle if system != "Sol" and system in BY_NAME else ANGLES[name]
    x, y = vector(angle)
    radius = radius_of(name, system)
    return 500 + x * radius, 350 + (.25 + y / 2) * radius


def facing(dx, dy, directions=64):
    return round(atan2(dx, -dy) * directions / tau) % directions


def rotate(ship, turn, wait, assisted):
    # Four fine steps per original turn. Count quarter ticks so e.g.
    # a 14-tick turn takes alternating four and three ticks per step.
    for _ in range(4):
        if ship.turn_wait:
            ship.turn_wait -= 1
        elif turn:
            step = 1 if turn > 0 else -1
            ship.heading = (ship.heading + step) % 64
            ship.turn_wait = wait
            if assisted:
                turn -= step


def destination_grid(flight):
    """Keep the displayed grid and directional navigation in sync."""
    choices = (*flight.destinations, "cancel")
    numbered = flight.system != "Sol" and flight.system in BY_NAME
    return choices, max(3 if numbered else 2, (len(choices) + 4) // 5)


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
    zoom: int = 1
    braking: bool = False

    def project(self, x, y):
        return 500 + (x - 500) * self.zoom, 350 + (y - 350) * self.zoom

    def update_zoom(self):
        if self.system in MOONS:
            self.zoom = 1
            return
        # FindRadius zooms in inside the next orbit rectangle, but only
        # zooms out at the screen edge. Keep this hysteresis across saves.
        x, y = self.x - 500, self.y - 350
        while self.zoom > 1 and (abs(x) * self.zoom > 500 or abs(y) * self.zoom > 350):
            self.zoom //= 2
        while self.zoom < 8:
            radius = DISPLAY / (2 * self.zoom)
            if abs(x) >= radius or not -radius / 4 < y < radius * .75:
                break
            self.zoom *= 2

    @property
    def destinations(self):
        if self.system != "Sol" and self.system in BY_NAME:
            return tuple(planets(self.system))
        return PLANETS if self.system == "Sol" else (*MOONS[self.system], self.system)

    def validate(self):
        if self.system not in BY_NAME and self.system not in MOONS:
            raise ValueError
        if type(self.zoom) is not int or self.zoom not in ZOOM_STEP or (self.system in MOONS and self.zoom != 1):
            raise ValueError
        if type(self.braking) is not bool or (self.braking and (self.target or self.orbit)):
            raise ValueError
        if self.selected not in self.destinations:
            raise ValueError
        for name in (self.target, self.orbit, self.departed):
            if name is not None and name not in self.destinations:
                raise ValueError
        if self.orbit == "Starbase" or (self.orbit and (self.target or self.orbit not in ANGLES)):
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
        for n, limit in ((self.heading, 64), (self.turn_wait, 18), (self.thrust_wait, 2)):
            if type(n) is not int or not 0 <= n < limit:
                raise ValueError

    def stop(self):
        self.braking = False
        self.vx = self.vy = self.turn_wait = self.thrust_wait = 0
        self.target = None

    def leave_system(self):
        self.stop()
        self.probe = None
        self.departed = self.selected = self.system
        self.system = "Sol"
        self.x, self.y = position(self.selected, self.system)
        self.update_zoom()

    def arrive(self, name):
        self.stop()
        self.selected = self.departed = name
        if self.system == "Sol" and name in MOONS:
            self.system = name
            self.zoom = 1
            dx, dy = vector(self.heading)
            self.x = 500 - dx * 100 * SCALE
            self.y = min(677, max(23, 350 - dy * 100 * SCALE))
            self.departed = None
            self.selected = MOONS[name][0]
        elif name != "Starbase" and name in ANGLES:
            self.orbit = name
        return name

    def contact_radius(self, name):
        return 70 if name == self.system else 22 / self.zoom

    def steer(self, vx, vy):
        """Aim thrust at the change in velocity needed to intercept."""
        ax, ay = vx - self.vx, vy - self.vy
        # At cruise speed, use a shallow correction. The speed limiter
        # removes the forward component of the pulse.
        if not self.braking and hypot(ax, ay) < 1:
            ax, ay = 6 * ax + self.vx, 6 * ay + self.vy
        error = (facing(ax, ay) - self.heading + 32) % 64 - 32
        return error, error == 0

    def _move(self, turn, thrust, maximum, wait, assisted):
        """Advance one flight tick and report whether we crossed an edge."""
        rotate(self, turn, wait, assisted)
        if self.thrust_wait:
            self.thrust_wait -= 1
        elif thrust and self.braking and hypot(self.vx, self.vy) <= 1:
            # A partial final pulse avoids reversing the residual drift.
            self.vx = self.vy = 0
            self.braking = False
            self.thrust_wait = 1
        elif thrust:
            dx, dy = vector(self.heading)
            self.vx += dx
            self.vy += dy
            divisor = max(1, hypot(self.vx, self.vy) / maximum)
            self.vx /= divisor
            self.vy /= divisor
            self.thrust_wait = 1

        self.x += self.vx * ZOOM_STEP[self.zoom]
        self.y += self.vy * ZOOM_STEP[self.zoom]
        if not (0 <= self.x <= 1000 and 0 <= self.y <= 700):
            return True
        self.update_zoom()
        return False

    def _exit_ticks(self, turn, thrust_arc, maximum, wait, limit=inf):
        """Project actual motion through zoom changes without advancing game time."""
        trial = replace(self)
        ticks = 0
        while ticks < limit:
            heading = trial.heading
            ticks += 1
            if trial._move(turn, abs(turn) < thrust_arc, maximum, wait, True):
                return ticks
            turn -= (trial.heading - heading + 32) % 64 - 32
        return inf

    def _earliest_exit(self, maximum):
        """Lower bound at full speed toward the nearest edge of each zoom."""
        zoom = self.zoom
        ticks = distance = 0
        speed = max(maximum, hypot(self.vx, self.vy))
        while zoom:
            edge = min(500 / zoom - abs(self.x - 500), 350 / zoom - abs(self.y - 350))
            step = speed * ZOOM_STEP[zoom]
            count = max(0, int((edge - distance) / step) + 1)
            ticks += count
            distance += count * step
            zoom //= 2
        return ticks

    def departure_controls(self, maximum, wait, bearing):
        # Start with the current heading or drift. If coasting is as
        # fast, use the spare turn time to line up for HyperSpace.
        earliest = self._earliest_exit(maximum)
        aim = 0 if self.system in MOONS else (bearing - self.heading + 32) % 64 - 32
        best = self._exit_ticks(0, 1, maximum, wait)
        controls = 0, True
        if self.vx or self.vy:
            coast = self._exit_ticks(0, 0, maximum, wait, best)
            if coast <= best:
                best, controls = coast, (aim, False)

        # Try accelerating through the turn and waiting to line up to
        # avoid lateral drift. On a half-turn prefer the next leg's side.
        for heading in (0, 16, 32, 48):
            if best <= earliest:
                break
            if heading == self.heading:
                continue
            turn = (heading - self.heading + 32) % 64 - 32
            if turn == -32 and aim > 0:
                turn = 32
            for arc in (16, 1):
                ticks = self._exit_ticks(turn, arc, maximum, wait, best - 1)
                if ticks < best:
                    best = ticks
                    controls = turn, abs(turn) < arc
        return controls

    def tick(self, turn=0, thrust=False, equipment=None, departure_heading=None):
        if self.orbit:
            return
        maximum = 5 + len(equipment.drives) if equipment else 7
        wait = equipment.turn_wait if equipment else 13
        if turn or thrust:
            self.target = None
            self.braking = False
        departing = departure_heading is not None
        if departing:
            turn, thrust = self.departure_controls(maximum, wait, departure_heading)
        elif self.braking:
            turn, thrust = self.steer(0, 0)
        elif self.target:
            x, y = position(self.target, self.system)
            dx, dy = x - self.x, y - self.y
            distance = hypot(dx, dy)
            if distance <= self.contact_radius(self.target):
                return self.arrive(self.target)
            turn, thrust = self.steer(maximum * dx / distance, maximum * dy / distance)

        if self._move(turn, thrust, maximum, wait, departing or self.target or self.braking):
            if self.target or self.braking:
                # A course can start too close to an exit to turn in time.
                # Constrain position at the edge while the engines counter
                # the outward drift. Never erase velocity or change systems.
                self.x = min(1000, max(0, self.x))
                self.y = min(700, max(0, self.y))
                self.update_zoom()
            elif self.system in MOONS:
                self.leave_system()
                return
            else:
                self.stop()
                return "HyperSpace"

        if departing:
            return
        for name in self.destinations:
            x, y = position(name, self.system)
            near = hypot(x - self.x, y - self.y) <= self.contact_radius(name)
            if name == self.departed and not near:
                self.departed = None
            if near and not self.braking and name != self.departed and self.target in (None, name):
                return self.arrive(name)
