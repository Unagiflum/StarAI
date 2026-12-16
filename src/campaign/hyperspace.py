"""HyperSpace flight, fuel meter and transitions between stellar systems."""

from dataclasses import dataclass, field
from math import hypot, isqrt

from .navigation import Flight, facing, rotate
from .sol import vector
from .stars import BY_NAME, BY_POINT, STARS


FPS = 24
DAY_TICKS = FPS * 30  # clock.c base framerate times INTERPLANETARY_CLOCK_RATE
TIME_STEP = DAY_TICKS // (FPS * 5)  # HYPERSPACE_CLOCK_RATE
SPACE = "HyperSpace"
LIMIT = 9999
# units.h, original 320 x 240 playfield. Logical Y increases southward.
X_SCALE = 512 * 195 / 6250
Y_SCALE = 480 * 25 / 625
CONTACT = 4


def logical(point):
    x, y = point
    return round(x * X_SCALE), round((LIMIT - y) * Y_SCALE)


def coordinates(point):
    x, y = point
    return f"{x / 10:.1f} : {y / 10:.1f}"


def label(point):
    star = BY_POINT.get(tuple(point))
    return star.name if star else coordinates(point)


def distance(origin, target):
    return isqrt((origin[0] - target[0]) ** 2 + (origin[1] - target[1]) ** 2)


def estimate(origin, target):
    # UpdateFuelRequirement rounds to tenths of a tank for display.
    return (distance(origin, target) + 5) // 10 / 10


@dataclass
class Travel:
    x: float = 0
    y: float = 0
    vx: float = 0
    vy: float = 0
    heading: int = 0
    turn_wait: int = 0
    thrust_wait: int = 0
    course: list[int] | None = None
    departed: str | None = None
    dx: int = 0
    dy: int = 0
    extra: int = 0
    charged: int = 1
    visited: list[str] = field(default_factory=lambda: ["Sol"])

    @property
    def point(self):
        return int(self.x / X_SCALE + .5), LIMIT - int(self.y / Y_SCALE + .5)

    def validate(self, state):
        if not isinstance(self.visited, list) or any(name not in BY_NAME for name in self.visited):
            raise ValueError
        if self.course is not None:
            if (not isinstance(self.course, list) or len(self.course) != 2
                    or any(type(n) is not int or not 0 <= n <= LIMIT for n in self.course)
                    or state.flight.orbit or state.flight.target or state.flight.braking or state.stage):
                raise ValueError
        for n, maximum in ((self.heading, 63), (self.turn_wait, 17), (self.thrust_wait, 6),
                           (self.dx, 4096), (self.dy, 4916), (self.extra, 15), (self.charged, 255)):
            if type(n) is not int or not 0 <= n <= maximum:
                raise ValueError
        for n, low, high in ((self.x, 0, LIMIT * X_SCALE + 1), (self.y, 0, LIMIT * Y_SCALE + 1),
                             (self.vx, -33, 33), (self.vy, -33, 33)):
            if type(n) not in (int, float) or not low <= n <= high:
                raise ValueError
        if state.location == SPACE:
            if state.stage or state.flight.orbit or state.flight.target or state.ticks % TIME_STEP:
                raise ValueError
            if self.departed is not None and self.departed not in BY_NAME:
                raise ValueError
        elif (self.departed is not None or state.location not in self.visited
              or state.location != (state.flight.system if state.flight.system in BY_NAME else "Sol")
              or (state.location != "Sol" and state.stage)):
            raise ValueError

    def fuel_used(self, dx, dy):
        # MoveSIS accumulates absolute logical components. On byte overflow
        # carry the low four bits into the next measurement.
        self.dx += abs(dx)
        self.dy += abs(dy)
        x = int(self.dx * 16 / X_SCALE + .5)
        y = int(self.dy * 16 / Y_SCALE + .5)
        measured = isqrt(x*x + y*y) + self.extra
        ticks = measured >> 4
        if ticks <= self.charged:
            return 0
        cost = ticks - self.charged
        if ticks > 255:
            self.dx = self.dy = self.charged = 0
            self.extra = measured & 15
        else:
            self.charged = ticks
        return cost

    def steer(self, equipment, turn, thrust, fuel):
        # sis_hyper_preprocess brakes on release. The pilot turns to face
        # the bearing, then drives directly along it between engine pulses.
        aim = None
        if self.course:
            x, y = logical(self.course)
            dx, dy = x - self.x, y - self.y
            turn = (facing(dx, dy) - self.heading + 32) % 64 - 32
            if not turn:
                aim = dx, dy
        rotate(self, turn, equipment.turn_wait, self.course)
        if self.thrust_wait:
            self.thrust_wait -= 1
            return
        # ship.c decrements a wait set by sis_hyper_preprocess on the
        # same frame. Manual thrust is applied after the decrement.
        self.thrust_wait = equipment.thrust_wait - (not (thrust and fuel))
        speed = hypot(self.vx, self.vy)
        maximum = equipment.max_thrust - 4  # init_sis HyperSpace adjustment
        if fuel and aim:
            dx, dy = aim
            scale = min(speed + 4, maximum) / max(1, hypot(dx, dy))
            self.vx, self.vy = dx * scale, dy * scale
        elif fuel and thrust:
            dx, dy = vector(self.heading)
            vx, vy = self.vx + 4 * dx, self.vy + 4 * dy
            divisor = max(1, hypot(vx, vy) / maximum)
            self.vx, self.vy = vx / divisor, vy / divisor
        else:
            divisor = max(0, speed - 4) / max(1, speed)
            self.vx *= divisor
            self.vy *= divisor

    def move(self, state, turn, thrust):
        self.steer(state.equipment, turn, thrust, state.fuel)
        old_x, old_y = round(self.x), round(self.y)
        self.x = min(LIMIT * X_SCALE, max(0, self.x + self.vx))
        self.y = min(LIMIT * Y_SCALE, max(0, self.y + self.vy))
        if state.fuel:
            cost = self.fuel_used(round(self.x) - old_x, round(self.y) - old_y)
            state.fuel = max(0, state.fuel - cost)
        point = self.point
        if self.departed and distance(point, BY_NAME[self.departed].point) > CONTACT:
            self.departed = None
        if self.course:
            star = BY_POINT.get(tuple(self.course))
            if not star and distance(point, self.course) <= 1:
                self.course = None
            return star if star and star.name != self.departed and distance(point, star.point) <= CONTACT else None
        if self.vx or self.vy or turn or thrust:
            for star in STARS:
                if (abs(star.point[1] - point[1]) <= CONTACT and star.name != self.departed
                        and distance(point, star.point) <= CONTACT):
                    return star


def origin(state):
    return state.travel.point if state.location == SPACE else BY_NAME[state.location].point


def tick(state, turn=0, thrust=False):
    travel = state.travel
    if turn or thrust:
        travel.course = None
    if state.location == SPACE:
        state.advance(TIME_STEP)
        star = travel.move(state, turn, thrust)
        if star:
            state.location = star.name
            if star.name not in travel.visited:
                travel.visited.append(star.name)
            state.travel = Travel(visited=travel.visited)
            state.flight = Flight(system=star.name, selected="Earth" if star.name == "Sol" else "I")
            return star.name
        return

    state.advance()
    bearing = None
    if travel.course:
        x, y = logical(origin(state))
        tx, ty = logical(travel.course)
        bearing = facing(tx - x, ty - y)
    result = state.flight.tick(turn, thrust, state.equipment, bearing)
    if result == SPACE:
        x, y = logical(origin(state))
        state.travel = Travel(x, y, heading=state.flight.heading, departed=state.location,
                              course=travel.course, visited=travel.visited)
        state.flight = Flight()
        state.location = SPACE
        # SetGameClockRate truncates the remaining fraction (minimum one
        # tick). Store elapsed time in the checkpoint's original 720ths.
        remaining = max(1, (DAY_TICKS - state.ticks) // TIME_STEP)
        state.ticks = DAY_TICKS - remaining * TIME_STEP
    return result
