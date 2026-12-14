"""Nominal movement per tick, before gravity or steering, in world units."""

from src.Objects.Ships.catalog import ABILITY_DEFINITIONS


def _nuke_speeds():
    nuke = ABILITY_DEFINITIONS["EarthlingA1"]
    # human.c: 10 display units at launch, +1 per tick up to 20.
    return tuple(min(80, nuke.speed + 4 * age) for age in range(round(nuke.life_time)))


SPEED_CURVES = {"EarthlingA1": _nuke_speeds()}


def collision_ticks(name, timer):
    """Preserve legacy prediction horizons outside the audited projectiles."""
    if name in SPEED_CURVES or name in ("OrzA1", "MelnormeA2"):
        return max(0, round(timer) - 1)
    return timer


def remaining_speeds(curve, timer):
    """Segments still eligible for collision, starting with the next update.

    The final update moves but removes the shot before the collision pass.
    Observation timers have made a round trip through float32 seconds.
    """
    return curve[max(0, len(curve) - round(timer)):-1]
