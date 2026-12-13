"""Observation-only candidate steering for the stage 5 gravity trials."""

from dataclasses import dataclass
import math

import src.const as const
from src.Objects.Ships.catalog import ABILITY_DEFINITIONS
from src.training.baseline.engine import planet_contact_distance
from src.training.baseline.flight import ShipFlight
from src.training.baseline.observation_view import bearing_of, wrap_degrees
from src.training.baseline.ship_specs import PLANET_RADIUS, ability_spec, ship_spec, weapon_spec
from src.training.baseline.strategies import mycon_crossing_ready

OFFENSE = ("Mycon", "Earthling", "Chenjesu")
PURSUERS = ("KzerZa", "Vux", "Chenjesu")
ESCAPES = ("direct", "left", "right", "escape")
WELL = const.GRAVITY_RANGE
STRIDE = 4  # sample the opponent every four ticks, fly our hull every tick


def units(ctx):
    if ctx.enemy_name not in PURSUERS:
        return ()
    return tuple(
        u for u in ctx.view.objects("enemy_non_a1")
        if not u.heading_home
        and (ctx.enemy_name != "KzerZa" or math.isfinite(u.unit_attack_seconds))
        and (ctx.enemy_name != "Chenjesu" or u.battery_effect < 0)
    )


def wrap(x, y, sine, cosine):
    """Shortest vector in the original nose frame, even after crossing an edge."""
    size = const.ARENA_SIZE
    if x * x + y * y <= (size / 2) ** 2:
        return x, y
    east = round((x * sine + y * cosine) / size) * size
    south = round((y * sine - x * cosine) / size) * size
    return x - east * sine + south * cosine, y - east * cosine - south * sine


@dataclass
class Route:
    heading: float
    side: int
    exit_frame: int
    speed: float
    closest: float
    useful: int
    danger: int
    exit_gap: float
    contact: float = math.inf
    blocked: int = 0
    open_contact: float = math.inf
    clearance: float = math.inf


def chase(ctx, unit, path, axes, *, obstacle):
    """Estimate first attack and final gap using only observed pursuit.

    Repeat on the same ship path with an unobstructed pursuer to isolate
    time bought by obstruction from the effect of the exit velocity.
    """
    name = ctx.enemy_name
    p = ctx.planet
    x, y = unit.forward, unit.right
    vx = unit.velocity_forward + ctx.me.velocity_forward
    vy = unit.velocity_right + ctx.me.velocity_right
    speed = weapon_spec(name, 2).speed
    fighter = name == "KzerZa"
    radius = ability_spec("KzerZaA2Laser").range if fighter else ctx.spec.shot_reach + 22
    ready = unit.unit_attack_seconds * const.FPS if fighter else 0
    life = unit.remaining_seconds * const.FPS if unit.expires else math.inf
    if fighter:
        life -= ABILITY_DEFINITIONS["KzerZaA2"].one_way_flight
    hit = math.inf
    wait = 0
    blocked = False
    for t, tx, ty in path:
        if t > life:
            return hit, math.inf, blocked
        dx, dy = wrap(tx - x, ty - y, *axes)
        dist = max(1, math.hypot(dx, dy))
        if t > STRIDE and wait <= 0:
            vx, vy = dx * speed / dist, dy * speed / dist
        wait -= STRIDE
        x += STRIDE * vx
        y += STRIDE * vy
        if obstacle:
            nx, ny = wrap(x - p.forward, y - p.right, *axes)
            length = max(1, math.hypot(nx, ny))
            if length < PLANET_RADIUS + 20:
                blocked = True
                if name == "Vux":
                    return hit, math.inf, blocked
                nx, ny = nx / length, ny / length
                if fighter:
                    # A fighter follows the tangent until the path clears.
                    direction = 1 if nx * dy > ny * dx else -1
                    vx, vy = -ny * direction * speed, nx * direction * speed
                    wait = STRIDE
                else:
                    # A DOGI bounces and cannot immediately redirect.
                    inward = min(0, nx * vx + ny * vy)
                    vx -= 2 * inward * nx
                    vy -= 2 * inward * ny
                    wait = ABILITY_DEFINITIONS["ChenjesuA2"].collision_wait
                x += nx * (PLANET_RADIUS + 21 - length)
                y += ny * (PLANET_RADIUS + 21 - length)
        gap = math.hypot(*wrap(tx - x, ty - y, *axes))
        if gap <= radius and t >= ready:
            hit = min(hit, t)
    return hit, gap, blocked


def project(ctx, heading, side, threats=()):
    """Burn on a fixed world heading through the well, then turn while coasting.

    Sample a pursuer steering towards our near future position, accelerating
    out of its observed drift. Continue two seconds past the exit to catch
    a wraparound intercept. Reject paths through the collision margin.
    """
    p, e = ctx.planet, ctx.enemy
    vx, vy = ctx.me.velocity_forward, ctx.me.velocity_right
    flight = ShipFlight(ctx.spec, (0, 0), (vx, vy), planet=(p.forward, p.right), timing=ctx.timing)
    angle = math.radians(ctx.me.heading)
    axes = math.sin(angle), math.cos(angle)
    ex, ey = e.forward, e.right
    dx, dy = ex, ey
    evx, evy = e.velocity_forward + vx, e.velocity_right + vy
    opponent = ship_spec(ctx.enemy_name, ctx.enemy_form)
    speed = ctx.enemy_block.max_thrust
    push = STRIDE * opponent.thrust_increment / (1 + opponent.thrust_wait)
    limit = planet_contact_distance(ctx.spec) + 24
    reach = max(240, ctx.enemy_reach() + ctx.spec.shot_reach)
    shoot = ctx.weapon(1).range
    inside = flight.inside_well
    exit_frame = 0
    closest = math.inf
    useful = danger = 0
    exit_speed = exit_gap = 0
    path = []
    horizon = 160 if side else 96
    while flight.frame < horizon:
        error = flight.steering_toward(heading if not exit_frame else bearing_of(dx, dy))
        flight.step(error, not exit_frame and not ctx.spec.constant_speed and abs(error) <= 32)
        if flight.planet_distance < limit:
            return None
        if flight.inside_well:
            inside = True
        elif inside and not exit_frame:
            exit_frame = flight.frame
            exit_speed = math.hypot(flight.vx, flight.vy)
            horizon = exit_frame + 48
        if flight.frame % STRIDE:
            continue
        if threats:
            path.append((flight.frame, flight.x, flight.y))
        dx, dy = wrap(ex - flight.x, ey - flight.y, *axes)
        lead = min(24, math.hypot(dx, dy) / max(1, speed))
        ax, ay = wrap(flight.vx * lead - dx, flight.vy * lead - dy, *axes)
        scale = speed / max(1, math.hypot(ax, ay))
        ax, ay = ax * scale - evx, ay * scale - evy
        gain = min(1, push / max(1, math.hypot(ax, ay)))
        ex += STRIDE * (evx + 0.5 * gain * ax)
        ey += STRIDE * (evy + 0.5 * gain * ay)
        evx, evy = evx + gain * ax, evy + gain * ay
        dx, dy = wrap(ex - flight.x, ey - flight.y, *axes)
        gap = math.hypot(dx, dy)
        if exit_frame and flight.frame - exit_frame < STRIDE:
            exit_gap = gap
        closest = min(closest, gap)
        danger += STRIDE * (gap < reach)
        useful += STRIDE * (reach < gap < shoot)
    if side and not exit_frame:
        return None
    route = Route(heading, side, exit_frame, exit_speed, closest, useful, danger, exit_gap)
    for unit in threats:
        hit, gap, blocked = chase(ctx, unit, path, axes, obstacle=True)
        route.contact = min(route.contact, hit)
        route.clearance = min(route.clearance, gap)
        route.blocked += blocked
        if blocked:
            hit, _, _ = chase(ctx, unit, path, axes, obstacle=False)
        route.open_contact = min(route.open_contact, hit)
    return route


def courses(ctx, direct, threats=()):
    """Try both tangent families. Drift and turn delay can invalidate either."""
    yield project(ctx, direct, 0, threats)
    p = ctx.planet
    for side in (-1, 1):
        for offset in (560, 800):
            angle = math.degrees(math.asin(min(.96, offset / p.distance)))
            yield project(ctx, wrap_degrees(p.bearing + side * angle), side, threats)


def attack_route(ctx):
    if ctx.planet.distance > 3750 or ctx.distance < 950:
        return None
    results = courses(ctx, wrap_degrees(ctx.enemy.bearing + 180))
    direct = next(results)
    # Long-range opponents may already be able to fire before the pass.
    # Don't trade an uncontested course for an easy short-range intercept.
    floor = min(ctx.enemy_reach() + 90, 950, ctx.distance * .75)
    allowed = direct.danger if direct else 96
    choices = [
        r for r in results if r and r.speed > ctx.spec.max_thrust + 4
        and r.closest > floor and r.danger <= allowed + 8 and r.useful
    ]
    return max(choices, key=lambda r: (r.useful - .5 * r.exit_frame, r.closest), default=None)


def escape_route(ctx, policy, threats):
    """Test each flank separately with the existing defence as fallback."""
    nearest = min(threats, key=lambda u: u.distance / max(10, u.closing_speed))
    away = wrap_degrees(nearest.bearing + 180)
    options = courses(ctx, away, threats)
    direct = next(options)
    if policy == "direct":
        return direct
    if ctx.planet.distance > 2700:
        return None
    side = {"left": -1, "right": 1}.get(policy)
    choices = []
    for route in options:
        if not route or side and side != route.side:
            continue
        # An early contact is tolerable only with enough room to recover,
        # and never at the cost of handing the hull an easy intercept.
        floor = min(750, ctx.enemy_reach() + 60, ctx.distance * .6)
        if route.closest < floor or route.exit_gap < floor + 100:
            continue
        if route.contact < route.exit_frame and (route.clearance < 450 or ctx.me.crew <= 2):
            continue
        if direct and route.contact < min(direct.contact, route.exit_frame):
            continue
        choices.append(route)
    return max(choices, key=lambda r: (r.contact, r.clearance, -r.exit_frame), default=None)


class Trial:
    """One deployment. Neither the arena seed nor the frame cap is available."""

    def __init__(self, policy, opponent):
        self.policy = policy
        self.opponent = opponent
        self.age = self.retry = self.remaining = self.coast = 0
        self.route = None
        self.heading = 0
        self.entered = False
        self.chosen = []

    def steer(self, ctx):
        self.age += 1
        if self.policy == "control" or ctx.enemy_name != self.opponent or not ctx.planet:
            self.remaining = self.coast = 0
            return
        if self.policy == "off":
            ctx.allow_assist = False
            return
        if self.policy == "no_pd":
            if units(ctx):
                ctx.a2(False)
            return
        # The shared table flies the confirmed close crossing. Test
        # opportunistic passes only while it leaves steering free.
        if self.policy == "pair":
            return
        if self.policy == "pair_pass" and mycon_crossing_ready(ctx):
            self.remaining = self.coast = 0
            return
        if ctx.plan.steering_claimed:
            # The normal planet and projectile rules always have first claim.
            self.remaining = 0
            return
        inside = ctx.planet.distance <= WELL
        if self.remaining and self.entered and not inside:
            self.remaining = 0
            self.coast = 96
        defensive = self.policy in ESCAPES
        if self.coast:
            self.coast -= 1
            if ctx.overspeed() and (ctx.in_range(1) or ctx.enemy.closing_speed > 0):
                ctx.plan.claim_thrust(False)
                ctx.point_weapon(1)
                return
            self.coast = 0
        if defensive and self.remaining and not units(ctx):
            self.remaining = 0
        if not self.remaining and self.age >= self.retry:
            opening = self.policy == "opening" and self.age == 1
            opportunistic = self.policy in ("opportunity", "pair_pass") and self.age > const.FPS
            if defensive:
                threats = [u for u in units(ctx) if u.distance < 2200]
                if not threats:
                    return
            if opening or opportunistic or defensive:
                self.retry = self.age + 36
                route = escape_route(ctx, self.policy, threats) if defensive else attack_route(ctx)
                if route:
                    self.route = route
                    self.remaining = route.exit_frame + 10 if route.side else 24
                    self.heading = ctx.me.heading + route.heading
                    self.entered = inside
                    self.chosen.append(route)
        if self.remaining:
            self.remaining -= 1
            error = wrap_degrees(self.heading - ctx.me.heading)
            self.entered |= inside
            ctx.steer(error, thrust=abs(error) <= 32 and not ctx.spec.constant_speed, brake=True)
            ctx.seeking_planet = bool(self.route.side)
            if defensive:
                return
            # Retain the table's regeneration, crystal hold/burst, DOGIs and
            # point defence. Don't overrun a forward shot or spend the reserve.
            if ctx.ship_name == "Mycon" and (abs(ctx.enemy.bearing) > 75 or ctx.me.velocity_forward > 25):
                ctx.a1(False)
            if ctx.ship_name == "Earthling" and ctx.me.battery < ctx.spec.a1_cost + ctx.spec.a2_cost:
                ctx.a1(False)
