"""Stage 13. Run python -m work.ppo.blast_trials --help."""

from dataclasses import dataclass, replace
from functools import partial
import math

from src import const
from src.Objects.Ships.catalog import ABILITY_DEFINITIONS, SHIP_DEFINITIONS
from src.toroidal import wrapped_distance
from src.training import event_ledger as events
from src.training.baseline.behaviours import Band
from src.training.baseline.controller import BaselineController
from src.training.baseline.engine import DRUUGE_RECOIL, UMGAH_HOP_DISTANCE, planet_contact_distance
from src.training.baseline.observation_view import wrap_degrees
from src.training.baseline.ship_specs import ship_spec, shofixti_blast_damage, shofixti_kill_distance
from src.training.baseline.strategies import (
    SHOFIXTI_FATAL_HIT_SECONDS, UMGAH_CONE_HALF_ANGLE, _umgah_path_clear, shared,
)
from src.training.baseline.threats import fly_move, pass_frames
from src.training.contracts import STATUS_INPUTS_INDEX
from src.training.harm import HARM_DAMAGE_ENEMY, HARM_KILL_ENEMY
from work.ppo import defense_trials as trials


REACH = ABILITY_DEFINITIONS["ShofixtiA2"].range
STANDOFF = Band(740, 865)
RULES = {
    "Arilou": ("escape", "follow"),
    "ZoqFotPik": ("range", "no_lunge", "ranged", "reserve", "stock", "lead", "saved"),
    "Syreen": ("range", "song"),
    "Pkunk": ("cross", "side"),
    "Umgah": ("zip", "cone"),
}


@dataclass(frozen=True)
class Blast:
    lethal: float
    now: float
    next_pass: float
    closing: float

    def within(self, radius, frames):
        return min(self.now, self.now - self.closing * frames) <= radius + 1e-4


def danger(ctx):
    # The (33, 33) mounting point is exactly at the Scout's sprite
    # centre. A detonation stops the Scout before movement. The target
    # still moves before the damage check. Future approaches use relative
    # motion until that decision, then only the defender's final movement.
    enemy = ctx.enemy
    x, y = enemy.forward - ctx.me.velocity_forward, enemy.right - ctx.me.velocity_right
    return Blast(shofixti_kill_distance(round(ctx.me.crew)), math.hypot(x, y),
                 math.hypot(x + enemy.velocity_forward, y + enemy.velocity_right),
                 enemy.closing_speed)


def fatal_attack(ctx):
    """Could our visible fire trigger a last-moment blast anywhere in range?"""
    enemy = ctx.enemy
    horizon = SHOFIXTI_FATAL_HIT_SECONDS * const.FPS + 1
    incoming = 0
    for obj in ctx.view.friendly_a1_objects:
        limit = min(horizon, obj.remaining_seconds * const.FPS) if obj.expires else horizon
        if pass_frames(obj, enemy, ship_spec("Shofixti").shot_reach + 10, limit) is not None:
            incoming += max(0, -obj.crew_effect)
    weapon = ctx.weapon(1)
    if (weapon.kind in ("laser", "area") and ctx.in_range(1) and ctx.pointing(1)
            and not ctx._ready_frame(1) and ctx.me.battery >= ctx.spec.a1_cost):
        incoming += weapon.damage
    return incoming + 1e-5 >= ctx.enemy_block.crew


def arilou(ctx, threat, rule):
    # The table already reserves three on ordinary aimed fire. Evasion
    # can claim the gun first, so also enforce the reserve on final input.
    shared(ctx)
    battery = round(ctx.me.battery)
    if battery < ctx.spec.a2_cost + ctx.spec.a1_cost:
        ctx.plan.a1 = False
    if ctx.view.readiness("teleport_time_left") > 0:
        ctx.memory.values["after_jump"] = True
        return
    # Test one committed attack on the next pass after teleport, even
    # when that trades safety for the opportunity to score a hit.
    if (rule == "follow" and ctx.memory.values.get("after_jump")
            and not ctx._ready_frame(1) and battery >= ctx.spec.a2_cost + ctx.spec.a1_cost):
        if ctx.in_range(1):
            ctx.plan.a1, ctx.plan.a2 = True, False
            ctx.memory.values["after_jump"] = False
            return
        if not ctx.plan.a2 and ctx.distance <= REACH + ctx.spec.max_thrust:
            return
    risk = ctx.distance <= threat.lethal + 1e-4 or threat.now <= threat.lethal + 1e-4
    if ctx.distance <= REACH + 1e-4 and (risk or fatal_attack(ctx)):
        if battery >= ctx.spec.a2_cost and not ctx._ready_frame(2):
            ctx.plan.a1, ctx.plan.a2 = False, True


def spit(ctx, rule):
    # The settled Shofixti matchup already removed the base seven-point
    # reserve. Restore it on each of two otherwise identical approaches.
    b = ctx.behaviour
    if rule in ("range", "ranged", "reserve", "lead", "saved"):
        b = replace(b, band=STANDOFF)
    if rule in ("no_lunge", "ranged", "reserve", "lead", "saved"):
        b = replace(b, specials=tuple(s for s in b.specials if s != "zoq_fot_pik_lunge"))
    if rule in ("reserve", "stock", "saved"):
        b = replace(b, weapons=(replace(b.weapons[0], reserve=ctx.spec.a2_cost), None))
    ctx.behaviour = b
    if rule in ("lead", "saved"):
        # A full turn away can start outside firing distance and keep
        # the nose pointed away for the entire pass. Take aim before
        # reaching the band, then allow the retreat inside its near edge.
        enemy = ctx.enemy
        aim = ctx.aim_bearing(1)
        if STANDOFF.near <= ctx.distance < 1350:
            ctx.point_at(aim)
            ctx.plan.claim_thrust(ctx.distance > STANDOFF.far and enemy.closing_speed < 10)
        speeds = ctx.weapon(1).speeds[:-1]
        x = enemy.forward + len(speeds) * (enemy.velocity_forward + ctx.me.velocity_forward)
        y = enemy.right + len(speeds) * (enemy.velocity_right + ctx.me.velocity_right)
        # The live launch centre is 31 ahead, with no inherited drift.
        reach = 31 + sum(speeds) + ship_spec("Shofixti").shot_reach
        if (abs(aim) <= 12 and math.hypot(x, y) <= reach
                and round(ctx.me.battery) >= ctx.spec.a1_cost + b.weapons[0].reserve):
            ctx.a1(True)
    shared(ctx)


def syreen(ctx, threat, rule):
    band = STANDOFF
    if rule == "song":
        # At 720 the song can still take two. Close only with spare
        # crew and a ready song, without steering into a lethal pass.
        ready = (ctx.enemy_block.crew >= 2.5 and ctx.me.battery >= ctx.spec.a2_cost
                 and not ctx._ready_frame(2))
        safe = (not threat.within(threat.lethal, ctx._turn_frames(ctx.enemy.bearing + 180) + 1)
                and shofixti_blast_damage(610) < round(ctx.me.crew))
        if ready and safe:
            band = Band(610, 720)
            if ctx.distance <= 728:
                ctx.a2(True)
                if ctx.me.battery < ctx.spec.a1_cost + ctx.spec.a2_cost:
                    ctx.plan.a1 = False
        else:
            ctx.a2(False)
    ctx.behaviour = replace(ctx.behaviour, band=band)
    shared(ctx)


def pkunk(ctx, threat, rule):
    across = ctx.side("blast_cross", ctx.enemy.bearing, 100)
    if threat.within(REACH, ctx._turn_frames(across) + 4) and ctx.enemy.closing_speed > 0:
        ctx.steer(across)
    if rule == "side":
        lead = ctx.aim_bearing(1)
        # With inherited drift, the target closes at relative velocity.
        # Four swept segments remain for collision after launch.
        if (abs(abs(lead) - 90) <= 20 and
                ctx.distance <= ctx.weapon(1).range + max(0, ctx.enemy.closing_speed) * 4):
            ctx.a1(True)
    shared(ctx)


def displacement(ctx, hop):
    """Closest planet approach and blast distances on an immediate retreat."""
    planet = (ctx.planet.forward, ctx.planet.right) if ctx.planet else None
    path, _ = fly_move(
        ctx.spec, (ctx.me.velocity_forward, ctx.me.velocity_right), 3,
        lambda f: (None, False, not hop and not f.frame, UMGAH_HOP_DISTANCE if hop and not f.frame else 0),
        planet=planet, timing=ctx.timing, recoil=DRUUGE_RECOIL,
    )
    distances = []
    for tick in range(1, len(path.xs)):
        x, y = path.xs[tick], path.ys[tick]
        if planet and math.hypot(x - planet[0], y - planet[1]) < planet_contact_distance(ctx.spec):
            return None
        dx = ctx.enemy.forward + (tick - 1) * (ctx.enemy.velocity_forward + ctx.me.velocity_forward)
        dy = ctx.enemy.right + (tick - 1) * (ctx.enemy.velocity_right + ctx.me.velocity_right)
        distances.append(math.hypot(dx - x, dy - y))
    return distances


def umgah(ctx, threat, rule):
    enemy = ctx.enemy
    ahead = abs(enemy.bearing) <= 90
    covered = abs(enemy.bearing) <= UMGAH_CONE_HALF_ANGLE
    limit = REACH if rule == "zip" else max(threat.lethal + 80, 480)
    if (not ctx.plan.steering_claimed and threat.within(REACH, ctx._turn_frames(enemy.bearing) + 1)
            and (enemy.closing_speed > 0 or ctx.distance <= REACH)):
        # Disengage from the backwards attack run. Release thrust in
        # time to pay for a zip, including on consecutive decisions.
        ctx.memory.values["umgah_running"] = False
        ctx.plan.claim_thrust(False)
        path = displacement(ctx, True) if ahead else None
        if (path and path[0] > threat.now and threat.within(limit, 1)
                and ctx.timing.thrust_timer <= 1 and not ctx._ready_frame(2)
                and round(ctx.me.battery) >= ctx.spec.a2_cost and _umgah_path_clear(ctx, 1)):
            ctx._hop()
        else:
            ctx.point_at_opponent()
            ctx.a2(False)
        if rule == "cone" and covered and (
                ctx.distance <= ctx.weapon(1).range + ship_spec("Shofixti").shot_reach
                or any(abs(obj.bearing) <= UMGAH_CONE_HALF_ANGLE and ctx.imminent(obj, .15)
                       for obj in ctx.view.enemy_objects)):
            ctx.a1(True)
        return
    shared(ctx)


def guard(ctx, threat):
    if ctx.ship_name in ("Yehat", "Utwig"):
        yehat = ctx.ship_name == "Yehat"
        paid = yehat and ctx.yehat_protected
        can_pay = ctx.shield_battery >= ctx.spec.a2_cost if yehat else ctx.utwig_can_shield()
        if not paid and can_pay and ctx.distance <= REACH + 1e-4 and (
                min(threat.now, threat.next_pass) <= threat.lethal + 1e-4 or fatal_attack(ctx)):
            ctx.plan.a2 = True
    elif ctx.ship_name == "Druuge":
        if (not ctx.plan.steering_claimed and not ctx._ready_frame(1)
                and ctx.me.battery >= ctx.spec.a1_cost and threat.within(REACH, 3)):
            path = displacement(ctx, False)
            if path and min(path) > min(threat.now, threat.next_pass) + 10:
                ctx._evade_coast()
                ctx.a1(True)
    elif threat.within(REACH, 16) and ctx.enemy.closing_speed > 0:
        if ctx.weapon(1).range > REACH:
            ctx.hold_band(STANDOFF, key="blast")
        elif threat.within(threat.lethal, 16):
            ctx.steer(ctx.side("blast_turn", ctx.enemy.bearing, 120))
    shared(ctx)


def strategy(ctx, *, rule):
    # Only the exposed hull can detonate. Never infer a hidden successor
    # from the trial pairing or use information from the scoring observer.
    if (ctx.enemy_name != "Shofixti" or ctx.view.readiness("entry_time_left", enemy=True)
            or ctx.view.values[STATUS_INPUTS_INDEX]):
        shared(ctx)
        return
    threat = danger(ctx)
    if ctx.ship_name == "Arilou":
        arilou(ctx, threat, rule)
    elif ctx.ship_name == "ZoqFotPik":
        spit(ctx, rule)
    elif ctx.ship_name == "Syreen":
        syreen(ctx, threat, rule)
    elif ctx.ship_name == "Pkunk":
        pkunk(ctx, threat, rule)
    elif ctx.ship_name == "Umgah":
        umgah(ctx, threat, rule)
    else:
        guard(ctx, threat)


def variants(ship):
    return ("control", *RULES.get(ship, ("guard",)))


def pilot(ship, rule):
    if ship == "Shofixti" and rule == "dive":
        return BaselineController(ship, "glory_dive")
    if rule not in variants(ship):
        raise ValueError((ship, rule))
    controller = BaselineController(ship)
    if rule != "control":
        controller._strategy = partial(strategy, rule=rule)
    return controller


class BlastWatch(trials.Watch):
    """Distinguish a sacrifice, surviving it and earning later output."""

    follow = None
    teleport = None
    distance = math.inf
    inside = False

    def step(self, sim):
        super().step(sim)
        watch = self.tracker.watch
        if watch.can_fight and not self.tracker.lost and watch.before.enemy_ship.name == "Shofixti":
            me, enemy = watch.before.self_ship, watch.before.enemy_ship
            self.distance = wrapped_distance(me.position, enemy.position)
            inside = self.distance <= shofixti_kill_distance(me.current_hp) + 1e-5
            self.counts["lethal_entries"] += int(inside and not self.inside)
            self.inside = inside
        else:
            self.distance = math.inf
            self.inside = False

    def measure(self, ship, frame):
        c = self.counts
        clock = self.tracker.pace.active
        if any(e.component in (HARM_DAMAGE_ENEMY, HARM_KILL_ENEMY) and e.amount > 0
               for e in self.tracker.watch.effects):
            for field in ("follow", "teleport"):
                start = getattr(self, field)
                if start is not None:
                    c[field + "_hits"] += 1
                    c[field + "_ticks"] += clock - start
                    setattr(self, field, None)
        for e in frame:
            if e.event_type == events.EVENT_ACTION_USED and e.target is ship:
                if e.action == "A1" and REACH < self.distance < math.inf:
                    c["outside"] += 1
                if e.action == "A2" and ship.name == "Arilou":
                    self.teleport = clock
            if e.event_type != events.EVENT_CREW_CHANGED or e.magnitude >= 0:
                continue
            if e.target is ship and e.metadata.get("launched_crew_loss"):
                # Deployed crew settle against their carrier in the ledger.
                # One explosion may destroy many units and hit the hull once.
                key = "blast_unit_crew" if e.ability_name == "ShofixtiA2" else "other_unit_crew"
                c[key] -= e.magnitude
                continue
            if e.ability_name != "ShofixtiA2":
                if e.target is ship and type(e.obj).__name__ != "Planet":
                    c["other_crew"] -= e.magnitude
                continue
            if e.obj.parent is ship:
                if e.target is ship:
                    c["own_sacrifices"] += 1
            elif e.target is ship:
                c["blast_hits"] += 1
                c["blast_crew"] -= e.magnitude
            elif e.obj.parent is e.target:
                c["blasts"] += 1
                if ship.current_hp > 0:
                    c["survived_blast"] += 1
                    self.follow = clock
                    if ship.damage_shield_is_active():
                        c["shield_on_blast"] += 1
                    if getattr(ship, "teleport_frame", 0):
                        c["teleport_on_blast"] += 1
                else:
                    c["lost_on_blast"] += 1


def main():
    p = trials.parser(__doc__)
    p.add_argument("--ships", nargs="+", choices=SHIP_DEFINITIONS, default=list(SHIP_DEFINITIONS))
    args = p.parse_args()
    if not set(args.rosters) <= {"coded", "user", "guard", "dive", "rotate"}:
        p.error("Choose coded, user, guard (changed mirror), dive or rotate.")
    if "guard" in args.rosters and args.ships != ["Shofixti"]:
        p.error("Use the changed mirror against Shofixti.")
    pairs = []
    for ship in args.ships:
        rules = args.variants or variants(ship)
        if not set(rules) <= set(variants(ship)):
            p.error(f"Choose from {variants(ship)} for {ship}")
        pairs.append((ship, "Shofixti", rules))
    trials.run(args, pairs, pilot, BlastWatch, [__file__])


if __name__ == "__main__":
    main()
