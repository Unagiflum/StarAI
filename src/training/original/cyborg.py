"""Awesome tactical_intelligence, ship_intelligence, Pursue and Entice.

Adapted from uqm/cyborg.c (Toys for Bob, GPL-2.0-or-later). UQM's
which_turn is usually a distance class, except for predicted collisions.
Keep those units and the priorities of intel.h. Angles here are degrees
clockwise from the current nose and all times are simulation ticks.
"""

from dataclasses import dataclass
import math

import src.const as const
from src.training.baseline.flight import turn_command
from src.training.baseline.observation_view import ObservedObject, bearing_of, wrap_degrees
from src.training.baseline.ship_specs import (
    FORM_BASE, FORM_BLAZER, FORM_XFORM, FORM_YWING, PLANET_RADIUS, ship_spec, weapon_spec,
)
from src.training.baseline.threats import threat_tracks
from src.training.contracts import ACTION_INDEX_TABLE, PLANET_INPUTS_INDEX
from .geometry import bearing_after, can_hit, contact

PURSUE, ENTICE, AVOID = "pursue", "entice", "avoid"
SLOW, MEDIUM, FAST = 25, 45, 150
CLOSE, LONG = 200, 4000
# Cyborg preferences from the ship descriptors. In particular, some prefer
# to close to point blank even though their guns reach much further.
RANGES = {
    "Androsynth": LONG // 4, "Arilou": 218, "Chenjesu": LONG, "Chmmr": CLOSE,
    "Druuge": 2400, "Earthling": LONG, "Ilwrath": CLOSE, "KohrAh": CLOSE,
    "KzerZa": 1600, "Melnorme": 1800, "Mmrnmrhm": CLOSE, "Mycon": 3200,
    "Orz": 1440, "Pkunk": CLOSE + 1, "Shofixti": 960, "Slylandro": CLOSE * 2,
    "Spathi": 1200, "Supox": 600, "Syreen": 800, "Thraddash": 900,
    "Umgah": LONG * 4, "Utwig": CLOSE, "Vux": CLOSE, "Yehat": 800 // 3,
    "ZoqFotPik": 400,
}
POINT_DEFENSE = {"Earthling", "Chmmr", "Utwig"}
SEEKING = {"Androsynth", "Chenjesu", "Earthling", "Mycon", "Slylandro"}
IMMEDIATE = {"Arilou", "Chmmr", "Mmrnmrhm", "Umgah", "Vux"}
ACTION_INDEX = {a.mask: i for i, a in enumerate(ACTION_INDEX_TABLE)}


def preferred_range(name, block):
    if block.mmrnmrhm_ywing:
        return LONG - 1
    if name == "Mycon" and block.crew < block.max_crew:
        plasma = weapon_spec(name, 1)
        return plasma.speed * plasma.life_frames
    return RANGES.get(name, 0)


def turns(obj):
    return max(1, int(obj.distance / 64))


def maneuverability(block):
    divisor = round(block.turn_wait + block.raw("thrust_wait") * const.FPS)
    return round(block.max_thrust * block.raw("thrust_increment") * 10) // (divisor or 2)


def form(block, name):
    if name == "Mmrnmrhm":
        return FORM_YWING if block.mmrnmrhm_ywing else FORM_XFORM
    return FORM_BLAZER if block.androsynth_blazer else FORM_BASE


def near(angle, target, tolerance=45):
    return abs(wrap_degrees(angle - target)) <= tolerance


@dataclass(slots=True)
class Memory:
    shield_age: int = 0
    burst_range: float = math.inf
    saw_ticks: int = 0


@dataclass(slots=True)
class Concern:
    obj: ObservedObject
    move: str
    ticks: int
    facing: float


class Frame:
    """A private, mutable working copy of the concerns and proposed keys."""

    def __init__(self, name, view, rng, memory=None, *, spec=None, reach=None):
        self.name, self.view, self.rng = name, view, rng
        self.memory = memory or Memory()
        self.me, self.other = me, other = view.me, view.enemy_block
        self.enemy, self.foe = enemy, foe = view.enemy, view.enemy_ship_type
        self.form, self.enemy_form = form(me, name), form(other, foe)
        self.spec = spec if spec is not None else ship_spec(name, self.form)
        self.reach = reach if reach is not None else preferred_range(name, me)
        self.enemy_reach = preferred_range(foe, other)
        self.immediate = foe in IMMEDIATE and not other.mmrnmrhm_ywing
        self.seeking = foe in SEEKING or other.mmrnmrhm_ywing
        self.mi, self.enemy_mi = maneuverability(me), maneuverability(other)
        self.instant = math.isclose(me.raw("thrust_increment") * 10, me.max_thrust, abs_tol=1e-5)
        self.fast_turn = self.instant and self.mi >= MEDIUM
        self.full_speed = me.speed >= me.max_thrust - 1e-5
        self.overspeed = me.speed > me.max_thrust + 1e-5
        self.velocity = me.velocity_forward, me.velocity_right
        self.travel = bearing_of(*self.velocity)
        self.steps = round(view.readiness("turn_steps_next_frame") * const.DIRECTIONS_MULTIPLIER)
        self.held = int(me.held("right")) - int(me.held("left"))
        # process_controls updates timers before it tries the requested
        # action. Utwig's A2 field instead reports a paid shield cycle.
        self.primary_ready = round(me.raw("a1_timer") * const.FPS) <= 1
        self.special_ready = round(me.raw("a2_timer") * const.FPS) <= (0 if name == "Utwig" else 1)
        self.combined_ready = round(me.raw("a3_timer") * const.FPS) <= 1
        self.turn = 0
        self.thrust = self.fire = self.special = False
        self.ship = self.crew = self.planet = self.weapon = None
        self.ticks = math.inf
        self.enemy_travel = 0.0
        self.facing = wrap_degrees(other.heading - me.heading)
        if enemy:
            self.ticks = turns(enemy)
            self.enemy_travel = bearing_of(enemy.velocity_forward + self.velocity[0],
                                           enemy.velocity_right + self.velocity[1])
            chase = self.reach < LONG and (
                self.reach <= CLOSE or self.enemy_reach >= LONG and self.seeking
                or me.max_thrust < other.max_thrust and self.reach < self.enemy_reach
            )
            self.ship = Concern(enemy, PURSUE if chase else ENTICE, self.ticks, self.facing)
            if self.immediate and self.enemy_can_hit():
                self.weapon = Concern(enemy, AVOID, 1, self.facing)

        self.tracks = threat_tracks(view.enemy_objects, self.velocity,
                                    enemy_name=foe, enemy_form=self.enemy_form)
        for track in self.tracks:
            self._consider(track)
        if view.crew_pods and self.ticks > 8:
            pod = view.crew_pods[0]
            self.crew = Concern(pod, PURSUE, turns(pod), 0)
        planet = view.planet
        if planet:
            horizon = 16 if self.fast_turn else (48 if self.mi <= MEDIUM else 32)
            clearance = PLANET_RADIUS + self.spec.planet_reach + 120
            tick = contact(planet, clearance, horizon)
            if tick <= horizon or view.values[PLANET_INPUTS_INDEX] > 0:
                self.planet = Concern(planet, AVOID if self.fast_turn else ENTICE,
                                      int(min(tick, horizon)), planet.bearing + 180)

    def _consider(self, track):
        """Prefer the earliest hazard, breaking ties for a direct intercept."""
        obj = track.source
        if self.weapon and self.weapon.ticks == 1:
            return
        if track.homing or (obj.group == "enemy_a1" and self.seeking):
            ticks, mode = turns(obj), ENTICE
            if ticks > (16 if self.fast_turn or self.mi <= MEDIUM else 8):
                return
            if obj.closing_speed < 0 and ticks > 1:
                return
        else:
            ticks = contact(obj, self.spec.shot_reach + track.radius + 160, track.life)
            if not math.isfinite(ticks):
                return
            mode = AVOID
        if self.weapon and (ticks > self.weapon.ticks or
                            ticks == self.weapon.ticks and mode != AVOID):
            return
        self.weapon = Concern(obj, mode, ticks, bearing_of(track.vx, track.vy))

    def enemy_can_hit(self):
        obj = self.enemy
        return can_hit(self.foe, self.enemy_form, self.facing, (-obj.forward, -obj.right),
                       (-obj.velocity_forward, -obj.velocity_right),
                       (self.velocity[0]+obj.velocity_forward, self.velocity[1]+obj.velocity_right),
                       self.spec.shot_reach)

    @property
    def rotation(self):
        step = self.steps if self.turn == self.held else min(1, self.steps)
        return self.turn * step * const.TURN_ANGLE

    def hit(self, obj, margin=0, action=1):
        if obj is None:
            return False
        # A campaign flagship has no regular opponent ID in this observation.
        radius = 10
        if obj is self.enemy:
            radius = ship_spec(self.foe, self.enemy_form).shot_reach if self.foe else 60
        if obj is self.enemy and not self.other.trackable:
            margin += 160
        angle = self.rotation + (self.me.orz_turret_bearing if self.name == "Orz" else 0)
        return can_hit(self.name, self.form, angle, (obj.forward, obj.right),
                       (obj.velocity_forward, obj.velocity_right), self.velocity, radius + margin, action)

    def steer(self, angle, accelerate=True):
        error = wrap_degrees(angle)
        if abs(error) == 180 and self.steps:
            error *= self.rng.choice((-1, 1))
        self.turn = turn_command(error, self.held, self.steps)
        coasting = (self.full_speed and near(angle, self.travel, const.TURN_ANGLE / 2)
                    and not self.view.values[PLANET_INPUTS_INDEX + 2] and not self.instant)
        self.thrust = accelerate and not coasting and near(
            angle, self.rotation, 90 if self.overspeed else const.TURN_ANGLE / 2
        )

    def move(self, concern):
        obj = concern.obj
        toward = wrap_degrees(bearing_after(obj, concern.ticks, self.me.heading))
        away = wrap_degrees(toward + 180)
        if concern.move == AVOID:
            flank = wrap_degrees(away - concern.facing)
            if abs(flank) < const.TURN_ANGLE / 2:
                flank = wrap_degrees(-concern.facing)
                if flank in (0, 180):
                    flank = self.rng.choice((-1, 1))
            self.steer(concern.facing + (67.5 if flank > 0 else -67.5))
        elif concern.move == PURSUE:
            if obj is self.enemy and (
                self.mi >= FAST and self.reach > CLOSE or self.ticks >= 24 and
                (self.me.max_thrust * 2 / 3 < self.other.max_thrust or
                 self.other.speed > self.other.max_thrust)
            ):
                # Catch a fleeing ship across the opposite side of the wrap.
                following = near(self.enemy_travel, self.travel) and (
                    self.full_speed and not self.overspeed or self.foe == "Spathi")
                if self.mi >= MEDIUM and self.exposed(away, 67.5) or (
                    self.other.speed and self.ticks >= 24 and near(toward, self.enemy_travel)
                    and (following or near(away, 0))
                ):
                    toward = away
            self.steer(toward, obj is self.enemy or obj.group == "syreen_crew")
        elif concern is self.planet:
            # Coast into the well and accelerate on the tangent.
            if abs(toward) > 90:
                self.steer(toward, self.instant)
            elif abs(toward) > 45 and not self.instant:
                self.steer(0 if near(0, self.travel, 90) else self.travel)
            elif near(toward, 0, const.TURN_ANGLE / 2) and not near(toward, self.travel, 3):
                self.steer(self.travel, False)
            else:
                self.steer(away, self.instant)
        else:
            self.entice(concern, toward, away)

    def exposed(self, away, tolerance):
        # Is the enemy coasting backwards with a gun covering us?
        if not self.other.speed or self.foe in ("Arilou", "Slylandro") or self.name == "Druuge":
            return False
        arcs = {"Pkunk": (0, -90, 90), "Spathi": (0, 180)}.get(self.foe, (0,))
        return any(near(away, self.facing + arc) and
                   near(self.enemy_travel + 180, self.facing + arc, tolerance) for arc in arcs)

    def entice(self, concern, toward, away):
        obj = concern.obj
        if obj is self.enemy:
            if self.exposed(away, 45) and self.reach < LONG and self.ticks <= 32:
                self.steer(away)
                return
            if self.ticks <= 8 and self.me.max_thrust <= self.other.max_thrust:
                self.steer(toward)
                return
        if not self.full_speed and contact(obj, CLOSE * 2, 40) <= 40:
            self.steer(away if near(toward, 0) or not near(away, concern.facing) else 0)
        elif (tick := contact(obj, 0.75 * self.reach, 10)) <= 10:
            if not self.instant and self.full_speed and (
                near(away, self.travel, 56.25) or contact(obj, CLOSE * 2, 30) > 30
            ):
                self.steer(toward, False)
            elif tick == 1 or not self.instant:
                self.steer(away)
                if near(toward, self.travel, 56.25):
                    self.thrust = True
            else:
                self.steer(toward)
        else:
            self.steer(toward)

    def standard(self):
        """Choose movement once. Shooting has its own priority and target."""
        threat = self.weapon
        if threat and self.mi < MEDIUM and threat.move != PURSUE and not (
            self.foe == "Orz" and threat.obj.group == "enemy_non_a1"
        ):
            threat = None
        top = self.planet or threat or self.crew or self.ship
        if top:
            self.move(top)
        if self.name not in SEEKING and not self.me.mmrnmrhm_ywing and self.primary_ready:
            self.fire = bool(self.weapon and self.weapon.move != AVOID and self.hit(self.weapon.obj)
                             or self.ship and self.hit(self.ship.obj))

    def action(self):
        mask = (int(self.thrust) | (2 if self.turn < 0 else 4 if self.turn > 0 else 0)
                | (8 if self.fire else 0) | (16 if self.special else 0))
        return ACTION_INDEX[mask]
