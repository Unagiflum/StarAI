"""Nominal movement per tick, before gravity or steering, in world units."""

import math

from src.Objects.Ships.catalog import ABILITY_DEFINITIONS


def _nuke_speeds():
    nuke = ABILITY_DEFINITIONS["EarthlingA1"]
    # human.c: 10 display units at launch, +1 per tick up to 20.
    return tuple(min(80, nuke.speed + 4 * age) for age in range(round(nuke.life_time)))


def _spit_speeds():
    spit = ABILITY_DEFINITIONS["ZoqFotPikA1"]
    # zoqfot.c: wait two ticks, then drop two display units on the third.
    period = int(spit.turn_wait) + 1
    return tuple(spit.speed - 8 * (age // period) for age in range(round(spit.life_time)))


SPEED_CURVES = {"EarthlingA1": _nuke_speeds(), "ZoqFotPikA1": _spit_speeds()}


def collision_ticks(name, timer):
    """Preserve legacy prediction horizons outside the audited projectiles."""
    if name in SPEED_CURVES:
        return max(0, min(len(SPEED_CURVES[name]), round(timer)) - 1)
    if name in ("OrzA1", "MelnormeA2"):
        return max(0, round(timer) - 1)
    return timer


def remaining_speeds(curve, timer):
    """Segments still eligible for collision, starting with the next update.

    The final update moves but removes the shot before the collision pass.
    Observation timers have made a round trip through float32 seconds.
    """
    return curve[max(0, len(curve) - round(timer)):-1]


def coasting_contact(offset, velocity, target_velocity, speeds, reach, limit):
    """First circle contact along the current bearing, in fractional ticks.

    Offset is relative to the target, but both velocities are in world
    space. Only the shot changes speed. No future turn or deflection is
    assumed by this short straight-line projection.
    """
    x, y = offset
    magnitude = math.hypot(*velocity)
    if not magnitude:
        return None
    ux, uy = velocity[0] / magnitude, velocity[1] / magnitude
    for frame, speed in enumerate(speeds):
        if frame >= limit:
            break
        outside = x * x + y * y - reach * reach
        if outside <= 0:
            return float(frame)
        vx = ux * speed - target_velocity[0]
        vy = uy * speed - target_velocity[1]
        closing = -(x * vx + y * vy)
        if closing > 0:
            discriminant = closing * closing - (vx * vx + vy * vy) * outside
            if discriminant >= 0:
                dt = outside / (closing + math.sqrt(discriminant))
                if dt <= 1 and frame + dt <= limit:
                    return frame + dt
        x += vx
        y += vy
    return None
