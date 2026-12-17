"""UQM PlotIntercept and ship_weapons adapted to StarAI's swept movement.

Coordinates are forward and right in the viewer's initial frame. Estimate
mask contact using measured hull widths. Never spawn a speculative ability
in the real world or consume the simulator's random draws.
"""

from functools import lru_cache
import math

import src.const as const
from src.Objects.Ships.catalog import ABILITY_DEFINITIONS
from src.Objects.Ships.projectile_motion import coasting_contact, collision_ticks
from src.training.baseline.observation_view import bearing_of
from src.training.baseline.ship_specs import weapon_spec


def rotate(x, y, degrees):
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    return c * x - s * y, s * x + c * y


def bearing_after(obj, frames, heading):
    """Lead both ships and wrap on the world axes before turning back."""
    x = obj.forward + frames * obj.velocity_forward
    y = obj.right + frames * obj.velocity_right
    half = const.ARENA_SIZE / 2
    if x*x + y*y < half*half:
        return bearing_of(x, y)
    x, y = rotate(x, y, heading)
    return bearing_of((x + half) % const.ARENA_SIZE - half,
                      (y + half) % const.ARENA_SIZE - half) - heading


def intercept(x, y, vx, vy, radius, frames):
    """First tick of overlap of two coasting circles, or infinity."""
    outside = x*x + y*y - radius*radius
    if frames <= 0:
        return math.inf
    if outside <= 0:
        return 1
    closing = -(x*vx + y*vy)
    if closing <= 0:
        return math.inf
    disc = closing*closing - (vx*vx + vy*vy)*outside
    if disc < 0:
        return math.inf
    t = outside / (closing + math.sqrt(disc))
    return max(1, math.ceil(t)) if t <= frames else math.inf


def contact(obj, radius, frames):
    return intercept(obj.forward, obj.right, obj.velocity_forward, obj.velocity_right, radius, frames)


# Half sides of the heading-zero sprites used by gun_world_position.
# Keep projections usable with a recorded sample and no loaded art.
_CENTERS = {
    "Androsynth": 54, "Arilou": 35, "Chenjesu": 74, "Chmmr": 87, "Druuge": 74,
    "Earthling": 72, "Ilwrath": 84, "KohrAh": 80, "KzerZa": 67, "Melnorme": 67,
    "Mmrnmrhm": 52, "Mycon": 56, "Orz": 71, "Pkunk": 56, "Shofixti": 33,
    "Slylandro": 93, "Spathi": 66, "Supox": 60, "Syreen": 78, "Thraddash": 56,
    "Umgah": 48, "Utwig": 79, "Vux": 49, "Yehat": 57, "ZoqFotPik": 59,
}


@lru_cache(None)
def mounts(name, form, action=1):
    weapon = weapon_spec(name, action, form)
    # The Y-wing uses a 96-unit sprite, the X-form a 104-unit sprite.
    center = 48 if weapon.ability_name == "MmrnmrhmYWingA1" else _CENTERS[name]
    locations = ABILITY_DEFINITIONS[weapon.ability_name].gun_locations
    return tuple((center - y, x - center, weapon.gun_directions[i % len(weapon.gun_directions)])
                 for i, (x, y) in enumerate(locations))


def can_hit(name, form, angle, position, relative_velocity, own_velocity, radius, action=1):
    """Fire on the bearing after the turn, including the Orz turret angle."""
    w = weapon_spec(name, action, form)
    x, y = rotate(*position, -angle)
    if w.auto_aims:
        return math.hypot(x, y) <= w.range + radius
    if w.kind == "area":
        return 0 < x <= w.range + radius and abs(y) <= 0.84 * x + radius
    if w.kind == "laser":
        for fx, fy, _ in mounts(name, form):
            # X-form beams converge, VUX and Chmmr fire down the centreline.
            dx, dy = w.range - fx, -fy
            if intercept(x - fx, y - fy, -dx, -dy, radius, 1) == 1:
                return True
        return False

    # A projectile inherits only its configured share of the ship's motion.
    vx, vy = rotate(relative_velocity[0] + (1 - w.parent_velocity) * own_velocity[0],
                    relative_velocity[1] + (1 - w.parent_velocity) * own_velocity[1], -angle)
    ticks = collision_ticks(w.ability_name, w.life_frames)
    for fx, fy, direction in mounts(name, form, action):
        dx, dy = rotate(w.speed, 0, direction)
        if w.speeds:
            if coasting_contact((fx-x, fy-y), (dx, dy), (vx, vy),
                                w.speeds[:-1], radius + 10, ticks) is not None:
                return True
        elif intercept(x-fx, y-fy, vx-dx, vy-dy, radius + 10, ticks) <= ticks:
            return True
    return False
