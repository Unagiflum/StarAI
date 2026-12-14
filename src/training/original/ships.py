"""Ship intelligence callbacks from uqm/ships (Toys for Bob, GPL-2.0-or-later).

Each callback can change concerns before calling ship_intelligence
(Frame.standard) or override its proposed keys afterwards.
"""

import math

import src.const as const
from src.Objects.Ships.catalog import ABILITY_DEFINITIONS, SHIP_DEFINITIONS
from src.training.baseline.observation_view import bearing_of, wrap_degrees
from src.training.baseline.ship_specs import PLANET_RADIUS, ship_spec, weapon_spec
from src.training.baseline.threats import contact_soon, pass_frames
from .cyborg import (
    AVOID, CLOSE, ENTICE, LONG, MEDIUM, POINT_DEFENSE, PURSUE, SLOW, Frame, near, turns,
)
from .geometry import contact


def earthling(f: Frame):
    f.special = f.special_ready and (f.ticks <= 4 or f.weapon is not None and f.weapon.ticks <= 2)
    f.weapon = None
    f.standard()
    f.fire = f.enemy is not None and f.primary_ready and (not f.turn or f.ticks <= 12)


def spathi(f: Frame):
    f.standard()
    if f.enemy and f.ticks <= 24 and f.special_ready:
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
    if (not f.fire and f.combined_ready and f.me.crew > max(1, f.me.max_crew / 4)
            and f.other.trackable and f.foe not in POINT_DEFENSE
            and f.me.orz_marines < ABILITY_DEFINITIONS["OrzA3"].max_marines
            and (f.enemy_mi < SLOW or f.ticks <= 12 or f.me.orz_marines < 2)):
        f.special = f.fire = True
        f.turn = 0
    elif not f.turn and not f.fire and f.special_ready:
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
    # Date actual payments by the cooldown. Tick ten ends before collision.
    if not utwig and f.me.damage_shield_active:
        paid_now = round(f.me.raw("a2_timer") * const.FPS) == SHIP_DEFINITIONS["Yehat"].a2_wait
        f.memory.shield_age = 1 if paid_now else f.memory.shield_age + 1
    else:
        f.memory.shield_age = 0
    charge = round(f.me.battery + (f.view.pending_shield_energy if utwig else 0), 5)
    paid = f.me.damage_shield_active and (
        f.me.raw("a2_timer") > 0 if utwig else f.memory.shield_age < ABILITY_DEFINITIONS["YehatA2"].life_time
    )
    if charge >= f.spec.a2_cost or paid:
        if f.ship and not f.immediate:
            f.ship.move = PURSUE
        # Awesome still misses one reaction in four. Don't roll again
        # during a paid Utwig cycle or refresh a paid Yehat shield early.
        if paid:
            f.special = utwig
        elif f.special_ready and shield_threat(f):
            f.special = bool(f.rng.getrandbits(2))
        if f.weapon and f.weapon.obj.group == "enemy_non_a1" and f.foe == "Orz":
            f.weapon.move = PURSUE
        else:
            f.weapon = None
    f.standard()
    if f.special and (utwig or charge < f.spec.a1_cost + f.spec.a2_cost):
        f.fire = False


def arilou(f: Frame):
    if f.ship:
        f.ship.move = ENTICE
    f.standard()
    f.thrust = True
    if f.me.battery <= 2 * f.spec.a2_cost:
        f.fire = False
    if f.special_ready and f.weapon and f.weapon.ticks <= 6:
        obj = f.weapon.obj
        tracking = f.weapon.move == ENTICE and (f.weapon.ticks == 1 or obj.group == "enemy_non_a1")
        if (obj is f.enemy or tracking or
                contact_soon(obj, f.foe, f.spec.shot_reach, 3, f.velocity)):
            if f.rng.getrandbits(2) == 0:
                f.thrust = f.fire = False
                f.turn = 0
                f.special = True


def chmmr(f: Frame):
    f.standard()
    f.special = (f.special_ready and f.enemy is not None and not f.fire and f.ticks > 12
                 and near(f.travel, f.enemy_travel, 90))


def druuge(f: Frame):
    in_range = f.ticks <= f.reach * 3 // (4 * 64)
    if f.ship:
        if f.overspeed:
            f.ship.move = ENTICE
        elif in_range:
            f.ship.move = PURSUE
    f.standard()
    if not f.overspeed:
        if in_range:
            f.thrust = False
        if f.ticks <= 12 or f.weapon and f.weapon.ticks <= 6:
            f.fire = True
            f.thrust = False
    f.special = f.fire and f.me.battery < f.spec.a1_cost and f.me.crew > 1


def ilwrath(f: Frame):
    if f.ship:
        f.ship.move = PURSUE
    threatened = f.weapon and f.weapon.ticks <= 10
    if f.ticks <= 10:
        f.weapon = None
    f.standard()
    if f.ticks <= 6 or f.ticks <= 10 and threatened:
        f.fire = True
        if not f.me.trackable:
            f.turn = 0
            f.thrust = True
    elif f.special_ready and f.me.trackable and not f.me.cloak_transition_direction and not f.fire:
        f.special = True


def counter_seeker(f: Frame):
    """Turn on deployed units, dodge expendable seekers."""
    if f.weapon and f.weapon.move == ENTICE:
        obj = f.weapon.obj
        f.weapon.move = AVOID if obj.expires and obj.group == "enemy_a1" else PURSUE


def mycon(f: Frame):
    counter_seeker(f)
    f.standard()
    if f.weapon and f.weapon.move == PURSUE:
        f.thrust = False
    injured = f.me.crew < f.me.max_crew
    if f.primary_ready and f.enemy and (f.ticks <= 16 or not injured):
        in_well = f.view.planet and f.view.planet.distance < const.GRAVITY_RANGE
        f.fire = near(f.enemy.bearing, f.rotation, 90) and (
            not (f.overspeed or in_well) or near(f.enemy.bearing, f.travel + 180))
    f.special = injured and f.special_ready and f.me.battery >= f.spec.a2_cost and not f.fire


def pkunk(f: Frame):
    if f.me.battery < f.me.max_battery:
        f.special = f.special_ready or f.rng.getrandbits(8) < 20
    f.standard()


def shofixti(f: Frame):
    f.standard()
    if f.special_ready and not f.me.held("a2"):
        # StarAI arms computer ships on entry and guards the final press.
        f.special = f.ticks <= 4
        if not f.special and f.weapon:
            obj = f.weapon.obj
            f.special = (obj is f.enemy and f.me.crew == 1 or
                         -obj.crew_effect >= f.me.crew and
                         contact_soon(obj, f.foe, f.spec.shot_reach, 2, f.velocity)
                         and bool(f.rng.getrandbits(1)))


def slylandro(f: Frame):
    asteroid = next(iter(f.view.asteroids), None)
    if f.ship and f.ticks <= 6:
        f.ship.move = ENTICE
    f.standard()
    if asteroid and not f.me.battery and not f.planet and f.special_ready:
        f.steer(asteroid.bearing)
    f.thrust = False  # On the Probe a fresh press would reverse travel.
    f.fire = f.ticks <= 14
    f.special = (asteroid is not None and f.me.battery < f.me.max_battery
                 and turns(asteroid) <= 14)


def supox(f: Frame):
    if (f.ship and f.special_ready and near(f.enemy.bearing, 0, 90)
            and near(f.facing, 180) and (f.ticks <= 12 or f.ticks <= 20 and f.me.held("a2"))):
        f.special = True
        f.ship.move = PURSUE
    f.standard()
    if f.special:
        f.fire = f.thrust = True
    if f.special_ready and f.weapon and f.weapon.move == AVOID and f.steps:
        f.thrust = False
        f.special = True
        f.turn = f.held or f.rng.choice((-1, 1))


def syreen(f: Frame):
    f.standard()
    f.special = f.foe != "Slylandro" and f.special_ready and f.other.crew > 1 and f.ticks <= 14


def kzer_za(f: Frame):
    if f.ship:
        f.ship.move = PURSUE
    if f.weapon and f.weapon.move == ENTICE:
        obj = f.weapon.obj
        if ((obj.group == "enemy_a1" or f.weapon.ticks <= 8)
                and (not obj.expires or
                     -obj.crew_effect >= 4 and f.weapon.ticks == 2 and f.ticks > 16)):
            f.weapon.move = PURSUE
    f.standard()
    if f.ship and f.special_ready and f.me.crew > f.me.max_crew / 4 and f.foe not in POINT_DEFENSE:
        f.special = (f.me.kzer_za_fighters < 6 or
                     f.enemy_mi <= SLOW and f.other.speed <= f.other.max_thrust or
                     f.ticks <= 12 and f.turn != 0 and f.me.battery_fraction >= 0.5)


def vux(f: Frame):
    if f.ship:
        f.ship.move = PURSUE
    counter_seeker(f)
    f.standard()
    f.special = f.special_ready and f.ticks <= 12 and f.turn != 0 and f.me.battery_fraction >= 0.5


def zoq_fot_pik(f: Frame):
    tongue = f.special_ready and f.ticks <= 4
    if tongue:
        f.ship.move = PURSUE
    f.standard()
    if tongue:
        f.special = near(f.enemy.bearing, f.rotation, const.TURN_ANGLE / 2)
        f.fire = False
    elif f.primary_ready:
        f.fire = (f.hit(f.enemy, 80) or
                  f.weapon is not None and f.weapon.move != AVOID and f.hit(f.weapon.obj, 80))


def androsynth(f: Frame):
    if f.me.androsynth_blazer:
        f.crew = None
        counter_seeker(f)
        if f.weapon and f.weapon.move == PURSUE:
            f.weapon = None
        f.standard()
        return
    charged = f.me.battery >= int(f.me.max_battery) // 3
    vulnerable = ((f.enemy_reach > CLOSE or f.other.crew <= 3)
                  and (f.other.crew <= 9 or f.enemy_mi <= SLOW))
    if f.ship and f.ticks <= 16 and (not f.special_ready or not charged or not vulnerable):
        f.ship.move = ENTICE
    f.standard()
    if f.special_ready and (f.weapon and f.weapon.ticks <= 4 or
                          f.ship and charged and (f.enemy_reach >= 2 * f.reach
                                                  or f.ticks < 16 and vulnerable)):
        f.special = True
    elif f.primary_ready and f.ship:
        closing = bearing_of(-f.enemy.velocity_forward, -f.enemy.velocity_right)
        f.fire = f.ticks <= 4 or (f.ship.move != PURSUE and f.ticks <= 12
                                  and near(closing, f.enemy.bearing))


def mmrnmrhm(f: Frame):
    f.standard()
    if f.ship and not f.fire and f.special_ready and f.me.battery >= f.spec.a2_cost:
        direction = f.enemy.bearing + 180
        if f.me.mmrnmrhm_ywing:
            travel = bearing_of(f.enemy.velocity_forward, f.enemy.velocity_right)
            f.special = (f.ticks <= 8 or f.ticks < 16 and near(direction, travel)
                         or f.ticks > 32 and not near(direction, travel, 90))
        else:
            retreating = f.other.speed > 0 and not near(direction, f.enemy_travel, 90)
            f.special = f.ticks > 8 and (f.enemy_mi <= SLOW or retreating)
    if f.me.mmrnmrhm_ywing:
        f.fire = f.ship is not None and not f.special


def melnorme(f: Frame):
    charged = f.view.readiness("held_charge") > 0
    reserve = f.me.battery >= f.spec.a2_cost + f.spec.a1_cost
    if f.ship:
        if not reserve and not charged:
            f.ship.move = ENTICE
        elif not f.immediate:
            f.ship.move = PURSUE
    f.standard()
    # The original substitutes an uncharged test shot and inverts fire
    # while charging. In StarAI release is the falling edge of the key.
    if charged:
        f.fire = not (f.hit(f.enemy) or f.weapon and f.weapon.move != AVOID and f.hit(f.weapon.obj))
    elif f.primary_ready:
        f.fire = f.fire or reserve or not f.special_ready
    f.special = f.special_ready and f.me.battery >= f.spec.a2_cost and f.hit(f.enemy, action=2)


def hold_shot(f: Frame, *, crystal):
    """UQM's half-fragment-range test for holding a crystal or buzzsaw."""
    if not f.enemy:
        return False
    hull = ship_spec(f.foe, f.enemy_form).shot_reach
    for shot in f.view.friendly_a1_objects:
        speed = math.hypot(shot.velocity_forward + f.velocity[0], shot.velocity_right + f.velocity[1])
        if speed < weapon_spec(f.name, 1).speed * 0.75:
            continue  # A parked saw.
        limit = shot.remaining_seconds * const.FPS if crystal else 64 - f.memory.saw_ticks
        arrival = pass_frames(shot, f.enemy, 320, limit)
        if arrival is None:
            continue
        if not crystal or arrival > 1 or pass_frames(shot, f.enemy, hull + 15, limit) is not None:
            return True
    return False


def chenjesu(f: Frame):
    if f.ship and (f.ticks <= 16 and f.enemy_mi >= MEDIUM or
                   f.enemy_mi <= SLOW and f.enemy_reach >= LONG * 0.75 and f.seeking):
        f.ship.move = PURSUE
    f.standard()
    target = f.enemy
    if f.me.chenjesu_dogis == 1 and f.weapon and f.weapon.move == ENTICE and f.weapon.ticks <= 8:
        target = f.weapon.obj
    if f.me.held("a1"):
        f.fire = hold_shot(f, crystal=True)
    elif f.primary_ready:
        f.fire = f.hit(target, 320)
    f.special = (target is not None and not f.fire and f.me.chenjesu_dogis < 4
                 and f.me.battery >= f.spec.a2_cost)


def kohr_ah(f: Frame):
    if (f.weapon and f.weapon.move == ENTICE and f.weapon.obj.group == "enemy_non_a1"
            and f.weapon.ticks <= 8):
        f.weapon.move = PURSUE
    f.standard()
    # StarAI's parked saws have infinite life. UQM tests the first
    # quarter of the original 64-tick flight before letting the saw track.
    f.memory.saw_ticks = f.memory.saw_ticks + 1 if f.me.held("a1") else 0
    if f.memory.saw_ticks:
        f.fire = f.memory.saw_ticks < 16 and hold_shot(f, crystal=False)
    elif f.primary_ready and f.enemy:
        f.fire = f.fire or f.hit(f.enemy, 320)
    if f.special_ready and f.me.battery >= f.spec.a2_cost:
        f.special = bool(f.weapon and f.weapon.ticks <= 8 or
                         not f.fire and f.ticks <= 8 and f.turn)


def thraddash(f: Frame):
    if f.ship:
        f.ship.move = PURSUE if f.ticks > 8 or f.other.speed <= 16 else ENTICE
    f.standard()
    if not f.special_ready:
        return
    if f.weapon and f.weapon.move == ENTICE:
        f.special = f.thrust or (f.steps > 0 and not f.turn) or not near(f.weapon.facing + 180, 0)
    elif f.ship:
        if f.ship.move == PURSUE:
            f.special = (f.me.battery >= f.spec.a1_cost + f.spec.a2_cost
                         and f.steps > 0 and not f.turn and
                         (not f.me.held("a2") or not f.full_speed))
        else:
            f.special = near(f.enemy.bearing, 180, 90)
    if f.special and f.me.battery >= f.spec.a2_cost:
        f.thrust = False


def umgah(f: Frame):
    bursting = f.me.held("a2")
    if f.weapon and f.weapon.move == ENTICE:
        if f.weapon.ticks > 3 or bursting:
            f.weapon = None
        else:
            counter_seeker(f)
    behind = f.enemy is not None and near(f.enemy.bearing, 180, 56.25)
    hop = ABILITY_DEFINITIONS["UmgahA2"].backup_speed * const.SPEED_SCALE
    can_reach = hop * f.me.battery / f.spec.a2_cost // 64 > f.ticks
    retro = (f.special_ready and not f.planet and can_reach and
             (bursting or behind or f.ticks > 6 and f.enemy_mi <= SLOW or 16 <= f.ticks <= 24))
    f.reach = LONG * 8 if retro else CLOSE
    if f.ship:
        f.ship.move = ENTICE if retro else PURSUE
    f.standard()
    if retro:
        f.thrust = False
        aligned = f.steps and not f.held
        if (bursting and f.ticks <= f.memory.burst_range or
                not bursting and behind and (aligned or f.ticks < 16)):
            f.special = True
            if f.ticks <= 8 and aligned:
                f.turn = f.rng.choice((-1, 1))
        elif bursting:
            f.turn = 0
            f.thrust = True
    f.memory.burst_range = f.ticks if f.special else math.inf
    if f.ticks < 16 and (not behind or f.planet or not f.special_ready):
        f.fire = True


TACTICS = {
    "Androsynth": androsynth,
    "Arilou": arilou,
    "Chenjesu": chenjesu,
    "Chmmr": chmmr,
    "Druuge": druuge,
    "Earthling": earthling,
    "Ilwrath": ilwrath,
    "KohrAh": kohr_ah,
    "KzerZa": kzer_za,
    "Melnorme": melnorme,
    "Mmrnmrhm": mmrnmrhm,
    "Mycon": mycon,
    "Orz": orz,
    "Pkunk": pkunk,
    "Shofixti": shofixti,
    "Slylandro": slylandro,
    "Spathi": spathi,
    "Supox": supox,
    "Syreen": syreen,
    "Thraddash": thraddash,
    "Umgah": umgah,
    "Utwig": shield_ship,
    "Vux": vux,
    "Yehat": shield_ship,
    "ZoqFotPik": zoq_fot_pik,
}
