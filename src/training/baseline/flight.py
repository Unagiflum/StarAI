"""Frame-by-frame flight of one ship, as the battle simulation moves it.

The baseline rules that look ahead (the planet and incoming shots) fly
the ship forward with the battle's fine turn credits and one thrust
increment every ``thrust_wait + 1`` frames with the
simulation's speed caps, the planet's pull inside its well, a Verlet step
and the speed limit. Positions and headings are in the frame of the ship at
the start: ``x`` forward, ``y`` to the right, bearings clockwise from the
starting nose. Ships without inertia feel no gravity and stop whenever
they do not thrust. Ships of constant speed (the Slylandro) always fly at
top speed along the nose, and thrust turns them about.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import src.const as const
from src.training.baseline.ship_specs import PLANET_GRAVITY, PLANET_RADIUS, ShipSpec
from src.turn_credits import accrue_turn_credits, available_turn_credits, spend_turn_credits


def planet_gravity(x: float, y: float, distance: float, pull: float) -> tuple[float, float]:
    """Pull toward the origin on a body at ``(x, y)``, ``distance`` from it."""

    if pull <= 0.0 or distance < PLANET_RADIUS or distance > const.GRAVITY_RANGE:
        return 0.0, 0.0
    return -pull * x / distance, -pull * y / distance


def thrusted_velocity(
    vx: float,
    vy: float,
    dx: float,
    dy: float,
    increment: float,
    max_speed: float,
    *,
    inside_well: bool,
) -> tuple[float, float]:
    """Velocity after one push of ``increment`` along ``(dx, dy)``, as
    ``apply_thrust`` caps it."""

    nx, ny = vx + dx * increment, vy + dy * increment
    speed = math.hypot(nx, ny)
    scale = 1.0
    if speed > max_speed and not inside_well:
        scale = max_speed / speed
    if speed > const.MAX_GRAV_WHIP:
        scale = const.MAX_GRAV_WHIP / speed
    change_x, change_y = nx * scale - vx, ny * scale - vy
    change = math.hypot(change_x, change_y)
    if change > increment > 0.0:
        change_x *= increment / change
        change_y *= increment / change
    return vx + change_x, vy + change_y


def turn_step_degrees() -> float:
    """Nominal rotation per full cooldown, used for coarse horizons."""

    return float(const.TURN_ANGLE) * const.DIRECTIONS_MULTIPLIER


@dataclass(frozen=True, slots=True)
class FlightTiming:
    credits: int = const.DIRECTIONS_MULTIPLIER
    progress: int = 0
    spend: int | None = None
    held: int = 0
    turn_timer: int = 0
    thrust_timer: int = 0


def turn_command(error: float, held: int, available: int) -> int:
    """Release before a held turn would overshoot, then tap on the next tick."""
    if abs(error) <= const.TURN_ANGLE / 2:
        return 0
    direction = 1 if error > 0 else -1
    if held == direction and abs(error) < (available - 0.5) * const.TURN_ANGLE:
        return 0
    return direction


class _Turn:
    __slots__ = (
        "turn_credit_capacity", "turn_credits", "turn_credit_progress",
        "turn_spend_progress", "_turn_credit_cooldown", "held", "timer", "wait",
    )

    def __init__(self, wait: int, timing: FlightTiming):
        self.wait = wait
        self.turn_credit_capacity = const.DIRECTIONS_MULTIPLIER
        self._turn_credit_cooldown = const.cooldown_frames(wait)
        self.turn_credits = timing.credits
        self.turn_credit_progress = timing.progress
        self.turn_spend_progress = self._turn_credit_cooldown if timing.spend is None else timing.spend
        self.held = timing.held
        self.timer = timing.turn_timer

    def advance(self, error: float | None) -> int:
        if self.timer:
            self.timer -= 1
        if self.turn_credits < self.turn_credit_capacity or self.turn_spend_progress < self._turn_credit_cooldown:
            accrue_turn_credits(self, self.wait)
        available = 0 if self.timer else available_turn_credits(self)
        direction = turn_command(error or 0.0, self.held, available)
        request = available if direction == self.held else 1
        self.held = direction
        return direction * spend_turn_credits(self, request) if direction and available else 0


@lru_cache(maxsize=4096)
def turn_frames(steps: int, wait: int, timing: FlightTiming) -> int:
    """Ticks until the nose reaches a signed number of fine steps."""
    turn = _Turn(wait, timing)
    frames = 0
    while steps:
        steps -= turn.advance(steps * const.TURN_ANGLE)
        frames += 1
    return frames


class ShipFlight:
    """One ship, stepped a frame at a time.

    ``planet`` is the planet's centre in the starting frame, or ``None``
    when it is too far to matter. With ``drifting`` a ship without inertia
    keeps its motion while it does not thrust rather than stopping, which
    projects the path it is already flying.
    """

    __slots__ = (
        "spec",
        "x",
        "y",
        "vx",
        "vy",
        "nose",
        "thrust_angle",
        "frame",
        "hops",
        "last_hop_frame",
        "planet_distance",
        "_has_planet",
        "_planet_x",
        "_planet_y",
        "_pull",
        "_gx",
        "_gy",
        "_turn",
        "_thrust_period",
        "_next_thrust",
        "_drifting",
    )

    def __init__(
        self,
        spec: ShipSpec,
        position: tuple[float, float],
        velocity: tuple[float, float],
        *,
        planet: tuple[float, float] | None = None,
        drifting: bool = False,
        timing: FlightTiming = FlightTiming(),
    ):
        self.spec = spec
        self.x, self.y = float(position[0]), float(position[1])
        self.vx, self.vy = float(velocity[0]), float(velocity[1])
        self.nose = 0.0
        # Degrees off the nose that thrust pushes: the Supox slides.
        self.thrust_angle = 0.0
        self.frame = 0
        # Backward hops made so far, and the frame of the last.
        self.hops = 0
        self.last_hop_frame = -1
        self._has_planet = planet is not None
        if planet is None:
            self._planet_x, self._planet_y, self._pull = 0.0, 0.0, 0.0
        else:
            self._planet_x, self._planet_y = float(planet[0]), float(planet[1])
            self._pull = (
                const.GRAVITY_MULTIPLIER * PLANET_GRAVITY if spec.inertial else 0.0
            )
        self._turn = _Turn(spec.turn_wait, timing)
        self._thrust_period = spec.thrust_wait + 1
        self._next_thrust = max(0, timing.thrust_timer - 1)
        self._drifting = bool(drifting)
        self._update_gravity_source()
        self._gx, self._gy = self._gravity()

    @property
    def inside_well(self) -> bool:
        return self.planet_distance <= const.GRAVITY_RANGE

    def _update_gravity_source(self) -> None:
        self.planet_distance = (
            math.hypot(self.x - self._planet_x, self.y - self._planet_y)
            if self._has_planet
            else math.inf
        )

    def _gravity(self) -> tuple[float, float]:
        if self._pull <= 0.0:
            return 0.0, 0.0
        return planet_gravity(
            self.x - self._planet_x,
            self.y - self._planet_y,
            self.planet_distance,
            self._pull,
        )

    def steering_toward(self, bearing: float) -> float:
        """Degrees from the nose to ``bearing``, wrapped into (-180, 180]."""

        error = (float(bearing) - self.nose + 180.0) % 360.0 - 180.0
        return 180.0 if error == -180.0 else error

    def kick(self, angle: float, increment: float, max_speed: float) -> None:
        """An impulse ``angle`` degrees off the nose, capped as thrust is
        (the Druuge cannon's recoil)."""

        if not self.spec.inertial:
            return
        radians = math.radians(self.nose + float(angle))
        self.vx, self.vy = thrusted_velocity(
            self.vx,
            self.vy,
            math.cos(radians),
            math.sin(radians),
            float(increment),
            float(max_speed),
            inside_well=self.inside_well,
        )

    def step(self, turn_error: float | None, thrust: bool, *, hop: float = 0.0) -> None:
        """Advance one frame, turning toward ``turn_error`` degrees off the
        nose (none when ``None``) and thrusting when ``thrust``.

        With ``hop`` the ship instead jumps that far straight backward,
        after turning, and is left at rest, as the Umgah retropropulsion
        moves it; gravity skips that frame.
        """

        frame = self.frame
        spec = self.spec
        if spec.constant_speed and thrust:
            # A fresh thrust press turns the ship about before it turns.
            self.nose = (self.nose + 360.0) % 360.0 - 180.0
        steps = self._turn.advance(turn_error)
        if steps:
            nose = self.nose + steps * const.TURN_ANGLE
            self.nose = (nose + 180.0) % 360.0 - 180.0
        if hop > 0.0:
            radians = math.radians(self.nose)
            self.x -= math.cos(radians) * hop
            self.y -= math.sin(radians) * hop
            self.vx, self.vy = 0.0, 0.0
            self._update_gravity_source()
            self._gx, self._gy = self._gravity()
            self.hops += 1
            self.last_hop_frame = frame
            self.frame = frame + 1
            return
        if spec.constant_speed:
            radians = math.radians(self.nose)
            self.vx = math.cos(radians) * spec.max_thrust
            self.vy = math.sin(radians) * spec.max_thrust
        elif thrust and frame >= self._next_thrust:
            self._next_thrust = frame + self._thrust_period
            radians = math.radians(self.nose + self.thrust_angle)
            dx, dy = math.cos(radians), math.sin(radians)
            if spec.inertial:
                self.vx, self.vy = thrusted_velocity(
                    self.vx,
                    self.vy,
                    dx,
                    dy,
                    spec.thrust_increment,
                    spec.max_thrust,
                    inside_well=self.inside_well,
                )
            else:
                self.vx, self.vy = dx * spec.max_thrust, dy * spec.max_thrust
        elif not spec.inertial and not thrust and not self._drifting:
            self.vx, self.vy = 0.0, 0.0
        gx, gy = self._gx, self._gy
        self.x += self.vx + 0.5 * gx
        self.y += self.vy + 0.5 * gy
        self._update_gravity_source()
        nx, ny = self._gravity()
        self.vx += 0.5 * (gx + nx)
        self.vy += 0.5 * (gy + ny)
        self._gx, self._gy = nx, ny
        speed = math.hypot(self.vx, self.vy)
        if speed > const.SPEED_LIMIT:
            self.vx *= const.SPEED_LIMIT / speed
            self.vy *= const.SPEED_LIMIT / speed
        self.frame = frame + 1
