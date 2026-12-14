"""Short, observation-only projections for the Stage 14 gun trials.

Coordinates start at the viewer, forward and right. Positions are indexed
after movement, starting at zero. Fire on tick t uses position t-1 and
heading t. Fighters may shoot *before* that tick's projectile collisions.
"""

from dataclasses import dataclass
from functools import lru_cache
import math
from types import SimpleNamespace

import pygame

from src import const
from src.Battle.collision_geometry import objects_overlap_during_frame
from src.Objects.Ships.catalog import ABILITY_DEFINITIONS, SHIP_DEFINITIONS
from src.Objects.Ships.KzerZa.A2.KzerZaA2 import KzerZaA2
from src.Objects.Ships.launch_geometry import place_projectile_at_gun
from src.resources import HeadlessAssetManager
from src.toroidal import wrapped_delta
from src.training.baseline.flight import turn_frames
from src.training.baseline.observation_view import bearing_of
from src.training.baseline.ship_specs import PLANET_RADIUS, ship_spec
from src.training.baseline.threats import (
    _segment_closest, enemy_weapon_for, first_contact, fly_move, threat_path, threat_tracks,
)

FIGHTER = ABILITY_DEFINITIONS["KzerZaA2"]
REACH = ABILITY_DEFINITIONS["KzerZaA2Laser"].range
SPEED = FIGHTER.speed * const.SPEED_SCALE
WAIT = KzerZaA2.OFF_STATION_WAIT
HORIZON = 10
INF = math.inf


@lru_cache(maxsize=2)
def _assets(layout):
    # Static masks only. The compact workers and interpolated display have
    # different sprite indices even though gameplay headings are identical.
    return HeadlessAssetManager()


def _rotate(x, y, angle):
    a = math.radians(angle)
    c, s = math.cos(a), math.sin(a)
    return c * x - s * y, s * x + c * y


@lru_cache(maxsize=256)
def muzzles(ship, heading, layout):
    """Projectile centres in the firing ship's own axes, including rear gap."""
    assets = _assets(layout)
    name = ship + "A1"
    gun = ABILITY_DEFINITIONS[name]
    mount = SimpleNamespace(sprites=assets.ship(ship).sprites, rotation=heading,
                            sprite_scale=SHIP_DEFINITIONS[ship].sprite_scale, position=(0., 0.))
    shot = SimpleNamespace(parent=mount, masks=assets.ability(name).masks,
                           omnidirectional=False, speed=gun.speed, parent_vel=gun.parent_vel)
    offsets = []
    for location, direction in zip(gun.gun_locations, gun.gun_directions):
        place_projectile_at_gun(shot, location, direction, inherit_parent_velocity=False)
        dx, dy = wrapped_delta(mount.position, shot.position)
        offsets.append(_rotate(-dy, dx, -heading))
    return tuple(offsets)


@lru_cache(maxsize=512)
def _mask(name, heading, layout):
    assets = _assets(layout)
    if name in ("OrzA3", "ChenjesuA1Shard"):
        file = "Orz/A3/OrzA3Red.png" if name == "OrzA3" else "Chenjesu/A1/ChenjesuA1shard.png"
        sprite = assets.image(const.source_path("Objects/Ships/" + file)).image
        return pygame.mask.from_surface(sprite)
    masks = assets.ability(name).masks
    return masks[const.heading_to_sprite_index(heading) % len(masks)]


@dataclass(slots=True)
class Body:
    mask: pygame.Mask
    previous_position: tuple
    position: tuple

    def get_collision_mask(self):
        return self.mask


@dataclass(slots=True)
class Path:
    name: str
    points: list
    attack: float = INF
    hp: int = 1
    start: int = 0
    nose: float | None = None

    def body(self, tick, heading):
        a, b = self.points[tick-1], self.points[tick]
        angle = self.nose if self.nose is not None else bearing_of(b[0]-a[0], b[1]-a[1])
        index = round((heading + angle) / const.TURN_ANGLE) % const.SHIP_DIRECTIONS
        mask = _mask(self.name, index, const.VIDEO_FPS_MULTIPLIER)
        return Body(mask, _rotate(*a, heading - 90), _rotate(*b, heading - 90))


def _station(track):
    """Infer a spread from the last visible flight line near the flank.

    The exact slot, tie break and jitter switches are private. Refit every
    decision. At an ambiguous nose crossing use the nearer nominal flank.
    """
    x, y, vx, vy = track.x, track.y, track.vx, track.vy
    radius = REACH - 2.5
    side = math.copysign(90, y if abs(y) > 1e-4 else vy)
    speed = math.hypot(vx, vy)
    if speed > 1e-4:
        along = -(x * vx + y * vy) / speed
        across = (x * vy - y * vx) / speed
        width = math.sqrt(max(0, radius ** 2 - across ** 2))
        for d in (along - width, along + width):
            if d >= 0:
                aim = bearing_of(x + d * vx / speed, y + d * vy / speed)
                if abs(aim - side) <= 35:
                    return aim - side, radius
    if abs(math.hypot(x, y) - radius) <= 3 and abs(bearing_of(x, y) - side) <= 35:
        return bearing_of(x, y) - side, math.hypot(x, y)
    return 0., radius


def fighter_path(ctx, track, hull):
    obj = track.source
    delay = obj.unit_attack_seconds * const.FPS
    left = round(track.life)
    x, y = track.x, track.y
    points = [(x, y)]
    spread, radius = _station(track)
    station = math.hypot(x, abs(y) - radius) / SPEED
    # D15 combines stationary approach, cooldown and the off-station wait.
    # A launch has a separate travel phase before its initial cooldown ticks.
    launch = max(0, FIGHTER.launch_time - (FIGHTER.life_time - left))
    if delay < launch + FIGHTER.launch_time - 1e-5 or obj.heading_home:
        launch = 0
    wait = WAIT
    ready = delay
    if not obj.heading_home and delay < station + launch - 1e-5:
        ready = delay - WAIT
        if obj.distance <= REACH + 1e-4 and delay < WAIT:
            wait = max(0, math.ceil(delay - 1e-5))
    if launch:
        ready = launch + FIGHTER.launch_time
    attack = INF
    for tick in range(1, min(len(hull.xs), left + 1)):
        if tick <= launch:
            x, y = x + track.vx, y + track.vy
            points.append((x, y))
            continue
        home = obj.heading_home or left - tick + 1 < FIGHTER.one_way_flight
        hx, hy = hull.xs[tick], hull.ys[tick]
        if home:
            carrier = ctx.enemy
            if carrier is None:
                break
            dx = carrier.forward + tick * (carrier.velocity_forward + ctx.me.velocity_forward) - x
            dy = carrier.right + tick * (carrier.velocity_right + ctx.me.velocity_right) - y
        else:
            nose = hull.noses[tick]
            _, lateral = _rotate(x - hx, y - hy, -nose)
            flank = math.copysign(90, lateral if abs(lateral) > 1e-4 else track.vy)
            sx, sy = _rotate(radius, 0, nose + flank + spread)
            dx, dy = hx + sx - x, hy + sy - y
        dist = math.hypot(dx, dy)
        fraction = min(1., SPEED / dist) if dist else 0.
        x, y = x + dx * fraction, y + dy * fraction
        points.append((x, y))
        if math.hypot(x - hx, y - hy) > REACH + 1e-4:
            wait = WAIT
        elif tick >= ready - 1e-5:
            if home or dist <= SPEED + .5 or wait == 0:
                attack = tick
                break
            wait -= 1
        if home and dist <= SPEED + ship_spec("KzerZa").shot_reach:
            break
    return Path("KzerZaA2", points, attack)


def target_path(ctx, track, hull, planet):
    if track.standoff:
        return fighter_path(ctx, track, hull)
    name = enemy_weapon_for(ctx.enemy_name, track.source.group, ctx.enemy_form).ability_name
    if name == "ChenjesuA2" and track.source.expires:
        # Shards occupy non-primary slots like DOGIs but fly straight.
        name = "ChenjesuA1Shard"
    xs, ys = threat_path(track, hull, planet=planet)
    hit, _ = first_contact(xs, ys, hull, track.contact(ctx.spec.shot_reach))
    return Path(name, list(zip(xs, ys)), INF if hit is None else max(1, hit), round(track.hit_points))


def _bolt(ctx, x, y, vx, vy, start, life, planet):
    # Ordinary A1 expires before the final collision pass. Both guns have
    # zero inherited speed. Only Yehat bolts feel the planet's pull.
    points = [None] * start + [(x, y)]
    weapon = ctx.weapon(1)
    angle = bearing_of(vx, vy)
    if planet and weapon.inertial:
        # Use the same inertial Verlet step as the hull, without thrust.
        path, _ = fly_move(ctx.spec, (vx, vy), min(HORIZON-start, life-1),
                           lambda f: (None, False, False),
                           planet=(planet[0]-x, planet[1]-y))
        points.extend((x + dx, y + dy) for dx, dy in zip(path.xs[1:], path.ys[1:]))
    else:
        points.extend((x + t*vx, y + t*vy) for t in range(1, min(HORIZON-start+1, life)))
    return Path(weapon.ability_name, points, start=start, nose=angle)


def volley(ctx, hull, fire, planet=None):
    """Launch after turning, before translating. Tick 1 is the next input."""
    nose = hull.noses[fire]
    heading = round((ctx.me.heading + nose) / const.TURN_ANGLE) * const.TURN_ANGLE
    weapon = ctx.weapon(1)
    vx, vy = _rotate(weapon.speed, 0, nose)
    for offset in muzzles(ctx.ship_name, heading % 360, const.VIDEO_FPS_MULTIPLIER):
        dx, dy = _rotate(*offset, nose)
        yield _bolt(ctx, hull.xs[fire-1] + dx, hull.ys[fire-1] + dy, vx, vy,
                    fire-1, round(weapon.life_frames), planet)


def flying(ctx, planet):
    shots = ctx.view.friendly_a1_objects
    for shot in shots:
        yield _bolt(ctx, shot.forward, shot.right, shot.velocity_forward + ctx.me.velocity_forward,
                    shot.velocity_right + ctx.me.velocity_right, 0,
                    round(shot.remaining_seconds * const.FPS), planet)
    # Five friendly slots for six parallel bolts. Infer the farthest only
    # immediately after a volley, with all five siblings observed in place.
    if ctx.ship_name != "Utwig" or len(shots) != 5:
        return
    remaining = round(ctx.weapon(1).life_frames) - 1
    if any(round(s.remaining_seconds * const.FPS) != remaining for s in shots):
        return
    offsets = muzzles("Utwig", round(ctx.me.heading / const.TURN_ANGLE) * const.TURN_ANGLE % 360,
                      const.VIDEO_FPS_MULTIPLIER)
    speed = ctx.weapon(1).speed
    missing = []
    for dx, dy in offsets:
        x, y = dx + speed - ctx.me.velocity_forward, dy - ctx.me.velocity_right
        if not any(math.hypot(s.forward-x, s.right-y) < 2 for s in shots):
            missing.append((x, y))
    if len(missing) == 1 and math.hypot(*missing[0]) >= shots[-1].distance - 1e-4:
        yield _bolt(ctx, *missing[0], speed, 0, 0, remaining, planet)


def contact(shot, target, heading):
    """First swept overlap, including the last live segment of either path."""
    limit = min(len(shot.points), len(target.points))
    if shot.start + 1 >= limit:
        return INF
    ax, ay = shot.points[shot.start]
    bx, by = target.points[shot.start]
    px, py = ax-bx, ay-by
    bound = 30 if target.name in ("KzerZaA2", "VuxA2") else 90
    for tick in range(shot.start+1, limit):
        ax, ay = shot.points[tick]
        bx, by = target.points[tick]
        x, y = ax-bx, ay-by
        # Loose bound around the largest pair here (nuke and bolt).
        if not ((px > bound and x > bound) or (px < -bound and x < -bound)
                or (py > bound and y > bound) or (py < -bound and y < -bound)):
            if _segment_closest(px, py, x, y) <= bound and objects_overlap_during_frame(
                    shot.body(tick, heading), target.body(tick, heading)):
                return tick
        px, py = x, y
    return INF


def blocked(ctx, shot, tick):
    # Observation slots omit the asteroid sprite and hull silhouette.
    obstacles = [(obj, 45) for obj in ctx.view.asteroids]
    if ctx.planet:
        obstacles.append((ctx.planet, PLANET_RADIUS))
    if ctx.enemy:
        obstacles.append((ctx.enemy, ship_spec(ctx.enemy_name).shot_reach))
    for obj, radius in obstacles:
        vx = obj.velocity_forward + ctx.me.velocity_forward
        vy = obj.velocity_right + ctx.me.velocity_right
        for t in range(shot.start, tick):
            x, y = shot.points[t]
            nx, ny = shot.points[t+1]
            ox, oy = obj.forward + vx*t, obj.right + vy*t
            if _segment_closest(x-ox, y-oy, nx-ox-vx, ny-oy-vy) <= radius + 5:
                return True
    return False


@dataclass(frozen=True)
class Choice:
    nose: float
    fire: int | None
    stopped: tuple
    first: float
    hits: int


def resolve(ctx, targets, shots, nose, fire):
    """Resolve simultaneous lanes. A fragile fighter or limpet doesn't
    consume the bolt. A DOGI, marine or projectile does.
    """
    pairs = []
    for j, shot in enumerate(shots):
        for i, (_, target) in enumerate(targets):
            tick = contact(shot, target, ctx.me.heading)
            if tick < INF and not blocked(ctx, shot, tick):
                pairs.append((tick, j, i))
    hp = [p.hp for _, p in targets]
    spent = set()
    stopped = []
    first = INF
    hits = 0
    for tick, j, i in sorted(pairs):
        if j in spent or hp[i] <= 0:
            continue
        obj, path = targets[i]
        if path.name not in ("KzerZaA2", "VuxA2"):
            spent.add(j)
        hp[i] -= 1
        if tick < path.attack < INF:
            hits += 1
            if not hp[i]:
                first = min(first, tick)
                stopped.append(obj)
    return Choice(nose, fire, tuple(stopped), first, hits)


def options(ctx, turns):
    velocity = ctx.me.velocity_forward, ctx.me.velocity_right
    objects = []
    for obj in ctx.view.enemy_objects:
        weapon = enemy_weapon_for(ctx.enemy_name, obj.group, ctx.enemy_form)
        if weapon and weapon.kind in ("special_object", "projectile"):
            if weapon.ability_name != "KzerZaA2" or obj.crew_effect == 0:
                objects.append(obj)
    tracks = threat_tracks(objects, velocity, enemy_name=ctx.enemy_name, enemy_form=ctx.enemy_form)
    # Keep the carrier's cannon as a possible blocker even when an
    # individual volley can't destroy it.
    for track in tracks:
        if track.life < INF:
            name = enemy_weapon_for(ctx.enemy_name, track.source.group, ctx.enemy_form).ability_name
            if name == "ChenjesuA2":
                track.turn_period = 0
                track.inertial = False
            if name in ("YehatA1", "UtwigA1", "VuxA2", "KzerZaA1", "ChenjesuA2"):
                track.life = max(0, round(track.life) - 1)
    if not any(t.source.distance < 600 and t.x > -90 and t.hit_points < 4 for t in tracks):
        return
    planet = None
    if ctx.planet and ctx.planet.distance < const.GRAVITY_RANGE + HORIZON * const.SPEED_LIMIT:
        planet = (ctx.planet.forward, ctx.planet.right)
    bullets = list(flying(ctx, planet))
    ready = ctx._ready_frame(1) + 1
    if ctx.shield_battery < ctx.spec.a1_cost:
        ready = INF
    for step in ((0, -1, 1, -2, 2, -3, 3, -4, 4) if turns else (0,)):
        nose = step * const.TURN_ANGLE
        earliest = max(ready, turn_frames(step, ctx.spec.turn_wait, ctx.timing))
        if step and earliest > 3:
            continue
        hull, _ = fly_move(ctx.spec, velocity, HORIZON,
                           lambda f: (f.steering_toward(nose), False, False),
                           planet=planet, timing=ctx.timing)
        targets = [(t.source, target_path(ctx, t, hull, planet)) for t in tracks]
        if not any(1 < p.attack < INF and p.hp < 4 for _, p in targets):
            continue
        covered = resolve(ctx, targets, bullets, nose, None)
        if covered.stopped:
            yield covered
        if earliest > 3:
            continue
        for fire in range(earliest, 4 if turns else 2):
            if not any(fire < p.attack < INF and obj not in covered.stopped and p.hp < 4
                       for obj, p in targets):
                break
            shots = [*bullets, *volley(ctx, hull, fire, planet)]
            choice = resolve(ctx, targets, shots, nose, fire)
            if choice.hits > covered.hits:
                yield choice


def choose(ctx, turns):
    return min(options(ctx, turns), default=None, key=lambda option: (
        -len(option.stopped), option.first, -option.hits, option.fire or 0, abs(option.nose),
    ))
