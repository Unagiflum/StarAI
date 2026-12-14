"""Ship intelligence callbacks from uqm/ships (Toys for Bob, GPL-2.0-or-later).

Each callback can change concerns before calling ship_intelligence
(Frame.standard) or override its proposed keys afterwards.
"""

import src.const as const
from src.Objects.Ships.catalog import ABILITY_DEFINITIONS
from src.training.baseline.observation_view import wrap_degrees
from src.training.baseline.ship_specs import PLANET_RADIUS
from src.training.baseline.threats import contact_soon
from .cyborg import ENTICE, POINT_DEFENSE, PURSUE, SLOW, Frame, near
from .geometry import contact


def earthling(f: Frame):
    f.special = f.me.a2_ready and (f.ticks <= 4 or f.weapon is not None and f.weapon.ticks <= 2)
    f.weapon = None
    f.standard()
    f.fire = f.enemy is not None and f.me.a1_ready and (not f.turn or f.ticks <= 12)


def spathi(f: Frame):
    f.standard()
    if f.enemy and f.ticks <= 24 and f.me.a2_ready:
        rear = f.enemy.bearing + 180
        f.special = (near(rear, f.rotation, 90)
                     and (f.ticks <= 8 or near(rear, f.enemy_travel, 90))
                     and (not (f.overspeed or f.view.planet and f.view.planet.distance < const.GRAVITY_RANGE)
                          or near(rear, f.travel, 90)))


def orz(f: Frame):
    f.standard()
    if not f.ship:
        return
    if (f.ship.move == ENTICE and f.ticks < 24 and f.full_speed and not f.thrust
            and not near(f.travel, f.enemy.bearing, 67.5)):
        f.turn = 0
    if (not f.fire and f.me.raw("a3_timer") <= 0 and f.me.crew > max(1, f.me.max_crew / 4)
            and f.other.trackable and f.foe not in POINT_DEFENSE
            and f.me.orz_marines < ABILITY_DEFINITIONS["OrzA3"].max_marines
            and (f.enemy_mi < SLOW or f.ticks <= 12 or f.me.orz_marines < 2)):
        f.special = f.fire = True
        f.turn = 0
    elif not f.turn and not f.fire and f.me.a2_ready:
        # The turret still uses 16 positions relative to the 64-heading hull.
        delta = wrap_degrees(f.enemy.bearing - f.me.orz_turret_bearing)
        if abs(delta) > 180 / const.ASSET_SPRITE_DIRECTIONS:
            f.turn = f.rng.choice((-1, 1)) if abs(delta) == 180 else (1 if delta > 0 else -1)
            f.special = True


def shield_threat(f: Frame):
    """Look two ticks ahead, including StarAI's extra blockable contacts."""
    planet = f.view.planet
    if planet and contact(planet, PLANET_RADIUS + f.spec.planet_reach + 4, 2) <= 2:
        return True
    if f.enemy and f.other.androsynth_blazer and contact(f.enemy, f.spec.shot_reach + 35, 2) <= 2:
        return True
    if f.weapon and f.weapon.obj is f.enemy:
        return True
    for obj in f.view.objects("enemy_non_a1"):
        if obj.unit_attack_seconds * const.FPS > 2:
            continue
        if f.foe == "Orz" and not obj.heading_home:
            if contact_soon(obj, f.foe, f.spec.shot_reach, 2, f.velocity):
                return True
        elif f.foe == "KzerZa":
            return True
        elif f.foe == "Chmmr" and obj.distance <= ABILITY_DEFINITIONS["ChmmrSatelliteLaser"].range:
            return True
    return any(t.source.crew_effect < 0 and
               contact_soon(t.source, f.foe, f.spec.shot_reach, 2, f.velocity)
               for t in f.tracks)


def shield_ship(f: Frame):
    utwig = f.name == "Utwig"
    charge = round(f.me.battery + (f.view.pending_shield_energy if utwig else 0), 5)
    paid = f.me.damage_shield_active and (
        f.me.raw("a2_timer") > 0 if utwig else f.shield_age < ABILITY_DEFINITIONS["YehatA2"].life_time
    )
    if charge >= f.spec.a2_cost or paid:
        if f.ship and not f.immediate:
            f.ship.move = PURSUE
        # Awesome still misses one reaction in four. Don't roll again
        # during a paid Utwig cycle or refresh a paid Yehat shield early.
        if paid:
            f.special = utwig
        elif f.me.a2_ready and shield_threat(f):
            f.special = bool(f.rng.getrandbits(2))
        if f.weapon and f.weapon.obj.group == "enemy_non_a1" and f.foe == "Orz":
            f.weapon.move = PURSUE
        else:
            f.weapon = None
    f.standard()
    if f.special and (utwig or charge < f.spec.a1_cost + f.spec.a2_cost):
        f.fire = False


TACTICS = {
    "Earthling": earthling,
    "Orz": orz,
    "Spathi": spathi,
    "Utwig": shield_ship,
    "Yehat": shield_ship,
}
