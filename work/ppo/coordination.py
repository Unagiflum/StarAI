"""Stage 15 trial. Compare complete control masks using only pilot inputs.

The incumbent supplies a proposal, including all the ship's special rules.
Try alternatives only for nearby threats. Fly one real input, then project
straight on for a short horizon and replan at the next observation.
"""

from dataclasses import dataclass
import math

from src import const
from src.Objects.Ships.catalog import ABILITY_DEFINITIONS, SHIP_DEFINITIONS
from src.training.baseline.controller import BaselineController
from src.training.baseline.engine import (
    ACTION_INDEX_BY_MASK, BaselineContext, DRUUGE_RECOIL, HELD_WEAPON_SHIPS,
    SUPOX_SLIDES, UMGAH_HOP_DISTANCE,
)
from src.training.baseline.flight import ShipFlight
from src.training.baseline.observation_view import wrap_degrees
from src.training.baseline.strategies import _worth_intercepting, may_evade
from src.training.baseline.threats import (
    FlownPath, SHIELD_BYPASSING_PROJECTILES, first_contact, shot_meets,
    straight_line_danger, threat_path, threat_tracks,
)
from src.training.contracts import (
    ACTION_INDEX_TABLE, OMITTED_ATTACK_INDEX, STATUS_INPUTS_INDEX, action_for_index,
)

HORIZON = 10
MOTION = 7
SPECIAL = 16
SLIDES = {(turn, backward): angle for turn, backward, angle in SUPOX_SLIDES}
DEFENSE = {"Arilou": "teleport", "Earthling": "point", "Supox": "slide",
           "Thraddash": "burn", "Umgah": "zip", "Yehat": "shield", "Utwig": "shield"}


class Coordinated(BaselineController):
    """Stage 14's full decision is always available and wins close calls."""

    def context_type(self, **kwargs):
        self.context = BaselineContext(**kwargs)
        return self.context

    def decide(self, observation):
        incumbent = super().decide(observation)
        self.choice = None
        selected = choose(self.context, action_for_index(incumbent))
        if selected is None:
            return incumbent
        self.choice = selected.kind
        if (selected.mask ^ self.context.plan.mask()) & (MOTION | SPECIAL):
            # Do not tie-break next tick in favour of a dodge we never flew.
            self.memory.sides.pop("evade", None)
            self.memory.sides.pop("evade_heading", None)
        return ACTION_INDEX_BY_MASK[selected.mask]


@dataclass(frozen=True)
class Choice:
    mask: int
    kind: str
    loss: float
    cost: float

    @property
    def score(self):
        return self.loss + self.cost


def hazards(ctx):
    """Defer to established tactics on ambiguous inputs or committed manoeuvres."""
    view = ctx.view
    if (ctx.enemy is None or not view.enemy_objects or ctx.enemy_cloaked()
            or not view.has_readiness or ctx.memory.confused or view.values[STATUS_INPUTS_INDEX]
            or view.readiness("entry_time_left") or view.readiness("entry_time_left", enemy=True)
            or view.readiness("teleport_time_left") or view.readiness("teleport_time_left", enemy=True)
            or 0 < view.values[OMITTED_ATTACK_INDEX] * const.FPS <= HORIZON + 1
            or ctx.seeking_planet or "avoid_planet" in ctx.memory.sides
            or "skirt_planet" in ctx.memory.sides or ctx.me.androsynth_blazer
            or not may_evade(ctx)):
        return []
    # Leave gravity assists, escape headings and the Arilou skirt untouched.
    if ctx.planet and ctx.planet.distance < const.GRAVITY_RANGE + HORIZON * max(
            ctx.planet.relative_speed, ctx.spec.max_thrust, 80):
        return []
    if not any(ctx.imminent(obj, (HORIZON - 1) / const.FPS)
               or (ctx.enemy_name == "KzerZa" and obj.group == "enemy_non_a1"
                   and ctx.fighter_due(obj, HORIZON)) for obj in view.enemy_objects):
        return []
    seen = list(view.enemy_objects)
    if ctx.behaviour.dodge_unseen:
        seen.extend(ctx.unseen_shots())
    tracks = threat_tracks(seen, (ctx.me.velocity_forward, ctx.me.velocity_right),
                           enemy_name=ctx.enemy_name, enemy_form=ctx.enemy_form)
    stopped = ctx.stopped_threats(tracks)
    return [t for i, t in enumerate(tracks) if i not in stopped and straight_line_danger(
        t, HORIZON, ctx.spec.shot_reach + t.radius + 250)]


def project(ctx, action, special, fire):
    """Match turn, thrust, then ability order outside the gravity well."""
    velocity = ctx.me.velocity_forward, ctx.me.velocity_right
    flight = ShipFlight(ctx.spec, (0, 0), velocity, timing=ctx.timing)
    turn = int(action.turn_right) - int(action.turn_left)
    thrust = action.thrust
    if special == "slide":
        flight.thrust_angle = SLIDES[turn, thrust]
        turn, thrust = 0, True
    elif special == "zip":
        thrust = False
    elif ctx.spec.constant_speed and ctx.held("thrust"):
        thrust = False
    # A steering proposal already names its destination. A single tap
    # followed by straight flight can badly underestimate an ongoing dodge.
    target = ctx.plan.bearing if turn and turn == ctx.plan.turn else None
    path = FlownPath([0.], [0.], [flight.vx], [flight.vy], [0.])
    for tick in range(HORIZON):
        hop = UMGAH_HOP_DISTANCE if not tick and special == "zip" else 0
        error = flight.steering_toward(target) if target is not None else None
        flight.step(turn * 90 if not tick else error, thrust, hop=hop)
        if not tick:
            if special == "burn":
                burn = ABILITY_DEFINITIONS["ThraddashA2"]
                flight.kick(0, burn.reunk_increment, burn.reunk_thrust)
                flight.x, flight.y = flight.vx, flight.vy
            elif fire and ctx.ship_name == "Druuge":
                flight.kick(180, *DRUUGE_RECOIL)
                flight.x, flight.y = flight.vx, flight.vy
            if ctx.spec.constant_speed:
                thrust = False
        path.xs.append(flight.x)
        path.ys.append(flight.y)
        path.vxs.append(flight.vx)
        path.vys.append(flight.vy)
        path.noses.append(flight.nose)
    return path


class Comparison:
    def __init__(self, ctx, incumbent, tracks):
        self.ctx, self.incumbent, self.tracks = ctx, incumbent, tracks
        self.ship = ctx.ship_name
        self.definition = SHIP_DEFINITIONS[self.ship]
        self.primary = ctx.weapon(1)
        self.energy = ctx.shield_battery
        if (self.definition.energy_regen > 0 and
                round(ctx.me.timer_seconds("energy_wait_timer") * const.FPS) >= self.definition.energy_wait):
            self.energy = min(round(ctx.me.max_battery), self.energy + self.definition.energy_regen)
        self.special = DEFENSE.get(self.ship)
        self.ready = not ctx._ready_frame(1) and self.energy >= ctx.spec.a1_cost
        self.reserve = ctx.spec.a1_cost
        self.can_fire = (self.ready and ctx.behaviour.shoot_down
                         and self.ship not in HELD_WEAPON_SHIPS
                         and self.primary.kind in ("laser", "projectile")
                         and not self.primary.tracking and self.primary.damage > 0)
        self.can_use = (self.special is not None and not ctx._ready_frame(2)
                        and self.energy >= ctx.spec.a2_cost)
        if self.special == "zip":
            self.can_use &= ctx.timing.thrust_timer <= 1
        if self.ship == "Yehat":
            self.can_use &= not ctx.yehat_protected
        self.aim = None if self.primary.auto_aims or self.primary.tracking else ctx.aim_error(1)
        self.attack = ctx.in_range(1) and ctx.pointing(1)
        self.paths = {}

    def options(self):
        """Keep held releases, form changes, turret controls and launch specials intact."""
        base = self.incumbent
        if (base.a2 and self.special is None) or (self.ship == "Ilwrath" and not self.ctx.me.trackable):
            return
        for action in ACTION_INDEX_TABLE:
            if (not self.ctx.behaviour.evade_headings
                    and action.mask & MOTION not in (0, base.mask & MOTION)):
                continue
            special = self.special if action.a2 else None
            if action.a1 != base.a1 and not self.can_fire and special != "teleport":
                continue
            if action.a2 and not self.can_use:
                # A held Utwig cycle is paid even at zero remaining energy.
                if not (self.ship == "Utwig" and self.ctx.me.damage_shield_active
                        and self.ctx.utwig_can_shield()):
                    continue
            if special == "teleport" and action.mask != SPECIAL:
                continue
            if special == "slide" and not action.mask & MOTION:
                continue
            if special == "zip" and action.mask & MOTION:
                continue
            if self.ship == "Utwig":
                if (action.a2 and action.a1) or (base.a2 and not action.a2):
                    continue
            if self.ship == "Yehat" and base.a2 and not action.a2:
                # Preserve renewal and off-slot coverage.
                continue
            fire = action.a1 and self.ready and self.ship not in HELD_WEAPON_SHIPS
            spend = self.ctx.spec.a1_cost if fire else 0
            if action.a2 and special != "slide":
                if self.ship != "Utwig" or not self.ctx.me.damage_shield_active:
                    spend += self.ctx.spec.a2_cost
            if spend > self.energy:
                continue
            yield action, special, fire, spend

    def exposure(self, action, special, fire):
        motion = special if special in ("slide", "zip", "burn") else None
        key = action.mask & MOTION, motion, fire and self.ship == "Druuge"
        if key not in self.paths:
            ctx = self.ctx
            path = project(ctx, action, special, fire)
            hits = []
            for t in self.tracks:
                xs, ys = threat_path(t, path, planet=None)
                tick, _ = first_contact(xs, ys, path, t.contact(ctx.spec.shot_reach))
                if tick is None:
                    continue
                if t.standoff:
                    if not math.isfinite(t.source.unit_attack_seconds):
                        continue
                    tick = max(tick, math.ceil(t.source.unit_attack_seconds * const.FPS - 1e-5))
                    if tick > HORIZON:
                        continue
                hits.append((tick, t, xs, ys))
            self.paths[key] = path, sorted(hits, key=lambda hit: hit[0])
        return self.paths[key]

    def blocked(self, special, tick, track, xs, ys, nose):
        ctx = self.ctx
        if self.ship in ("Yehat", "Utwig"):
            bypass = ctx.enemy_name in SHIELD_BYPASSING_PROJECTILES and track.source.group == "enemy_non_a1"
            paid = 0
            if self.ship == "Yehat" and ctx.yehat_protected:
                paid = ABILITY_DEFINITIONS["YehatA2"].life_time - ctx.memory.yehat_shield_age
            if not bypass and (special == "shield" or 0 < paid and tick <= paid):
                return True
        if (special == "point" and track.source.distance <= ctx.weapon(2).range
                and track.hit_points <= ctx.weapon(2).damage + 1e-5 and _worth_intercepting(ctx, track.source)):
            return True
        if special == "burn" and track.hit_points <= ctx.weapon(2).damage + 1e-5:
            # One stationary exhaust patch just behind the nozzle.
            angle = math.radians(nose)
            return any(math.hypot(x + 40 * math.cos(angle), y + 40 * math.sin(angle)) < 25
                       for x, y in zip(xs[1:tick], ys[1:tick]))
        return False

    def cost(self, spend, fire, nose, action):
        """Price missed fire now and delay until the next useful shot."""
        ctx, spec = self.ctx, self.definition
        missing = max(0, self.reserve + spend - self.energy)
        reload = const.cooldown_frames(spec.a1_wait) if fire else ctx._ready_frame(1)
        recover = 0
        if missing:
            recover = (math.ceil(missing / spec.energy_regen) * (spec.energy_wait + 1)
                       if spec.energy_regen > 0 else const.FPS)
        error = wrap_degrees(self.aim - nose) if self.aim is not None else 0
        turn = ctx._turn_frames(error)
        delay = max(reload, recover, turn)
        price = .5 * spend / max(1, ctx.me.max_battery) + min(delay, 2 * const.FPS) / (4 * const.FPS)
        if self.ship == "Druuge" and fire:
            price += self.reserve / ABILITY_DEFINITIONS["DruugeA2"].energy_gain
            if missing and ctx.me.crew < 2:
                price += 1
        if self.attack and self.incumbent.a1 and self.ready:
            if not action.a1 or abs(error) > self.primary.pointing_tolerance:
                price += .35 * min(4, self.primary.damage)
        if (action.mask ^ self.incumbent.mask) & MOTION:
            price += .08
        return price

    def evaluate(self, action, special, fire, spend):
        ctx = self.ctx
        if special == "teleport":
            # Random destination and four lost turns. Do not predict its RNG.
            return Choice(action.mask, special, 0, .65 + self.cost(spend, False, 0, action))
        path, hits = self.exposure(action, special, fire)
        nose = path.noses[1]
        shot, trail = False, False
        loss = crew = 0
        for tick, track, xs, ys in hits:
            if not trail and self.blocked(special, tick, track, xs, ys, nose):
                trail = special == "burn"
                continue
            if fire and self.can_fire and not shot and track.hit_points <= self.primary.damage + 1e-5:
                # Use the post-turn nose. Credit at most one interception per volley.
                for gun in ctx._gun_offsets(1):
                    met = shot_meets(xs, ys, path, 0, self.primary, nose + gun)
                    if met is not None and met < tick:
                        shot = True
                        break
                if shot:
                    continue
            loss += track.weight * (1 - .035 * tick)
            crew += max(0, -track.source.crew_effect)
        if crew >= ctx.me.crew - 1e-5:
            loss += 4
        if fire and not self.incumbent.a1 and not shot and self.ship != "Druuge":
            return None
        kind = special or ("intercept" if shot else "recoil" if self.ship == "Druuge" and fire
                           else "accept" if loss else "move" if action.mask & MOTION else "coast")
        return Choice(action.mask, kind, loss, self.cost(spend, fire, nose, action))


def choose(ctx, incumbent):
    tracks = hazards(ctx)
    if not tracks:
        return None
    trial = Comparison(ctx, incumbent, tracks)
    choices = [c for args in trial.options() if (c := trial.evaluate(*args)) is not None]
    # Teleport cancels all other commands. Compare against what executes.
    mask = SPECIAL if trial.special == "teleport" and incumbent.a2 and trial.can_use else incumbent.mask
    base = next((c for c in choices if c.mask == mask), None)
    if base is None:
        return None
    best = min(choices, key=lambda c: c.score)
    return best if best.score + .12 < base.score else None
