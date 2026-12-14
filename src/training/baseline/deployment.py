"""Fleet-deployment measurement for every ship and opponent (D12).

A ship's score is the lasting harm one starting ship deals before it is
destroyed for good. Natural Pkunk rebirths, on either side, are the same
ship. Harm uses the Phase 5 formulas (``src/training/harm.py``). A survivor
keeps its condition when the next opponent enters with its side's starting
condition. Pace is each deployment's longest stretch of active frames
without a credible attack.

Credible attack. A frame is under pressure when one of these holds for the
evaluated ship's starting hull:

- **harm**: the step credited it with damage or kill harm, which covers
  every weapon that connects, including lasers, area weapons, the Syreen
  song, limpets, boarding marines, fighter lasers, rams and satellite
  damage;
- **defended**: a hit from it reached the opponent and a shield or the
  Arilou teleport took it to nothing (``take_damage`` returned 0);
- **attempt**: a launch judged when it is fired (``attack_frames``) is
  still on its way. An attempt counts from launch until its predicted
  contact, whatever the opponent does afterwards:

  - an **aimed** shot (damaging, non-homing) whose straight flight would
    touch the opponent's hull or a live Chmmr satellite before it expires,
    with the opponent on its launch-time course and the satellites on their
    orbits. A Kohr-Ah saw or Chenjesu crystal never expires and flies,
    wrapping, until released: it is judged over one pass, the frames to
    cross half the arena, so a wrap-around never makes it count;
  - a **homing** launch (Vux limpets included) whose pursuit, flown at its
    speed and turn rate toward the opponent on its launch-time course,
    makes contact within its life. An off-angle launch therefore needs a
    nearer opponent, and a slow turner nearer still;
  - an Orz **marine** or Kzer-Za **fighter** launch, for
    ``LAUNCH_CREDIT_SECONDS``; after that only the harm it deals counts, so
    a ship cannot launch and then idle. A launch at an untrackable (cloaked)
    opponent earns nothing: marines and fighters can't steer for it;
- **ramming**: the Androsynth blazer is on course to touch the opponent or
  a live satellite within ``PRESSURE_LOOKAHEAD`` frames;
- **wounding**: it cost the opponent crew at any level, even above the
  starting crew where no harm is credited;
- **regenerating**: the crew of a ship in ``REGENERATING_SHIPS`` (the
  Mycon) rose;
- **crew pickup**: the evaluated ship picked up crew from a Syreen pod
  (``CREW_PICKUP_OBJECTS``), its own crew or the opponent's, credited on
  the frame its crew rises. The opponent's pickups gain the evaluated ship
  nothing;
- **draining**: the battery of an opponent in ``BATTERY_PRESSURE_SHIPS``
  (the Utwig) fell over the frame. A Utwig can't regenerate; it raises its
  shield when threatened, and the shield's upkeep or a Dogi drain empties
  it for good.

Lasers and area weapons strike in the frame they fire, so only harm and
defence count for them. Effects that cause no Phase 5 harm (Chenjesu Dogi
battery drain on any ship but the Utwig, Melnorme confusion, the Chmmr
tractor, Slylandro asteroid harvest) are not attacks. Launches while either
side is out of play earn nothing.

The quiet clock pauses while either side is out of play: dead, awaiting a
rebirth, entering, or the forced wait for the next opponent.

Decisions, by cell (``compare``, ``decide``):

- each starting cell is compared separately; the pooled mean weighs the
  four cells equally whatever their seed counts;
- a clear pooled gain in output is required. A clear loss in one cell
  calls for review. Pressure and progress are reported separately;
- cells whose deployments are short fly more seeds (``seeds_for_cell``),
  stopped at the deployment's end.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
import statistics
from types import SimpleNamespace
from typing import Iterable, Mapping, Sequence

import src.const as const
from src.Battle.collision_geometry import distance_from_segment_to_point, radius
from src.Objects.Ships.projectile_motion import (
    SPEED_CURVES, coasting_contact, collision_ticks, remaining_speeds,
)
from src.toroidal import wrapped_delta
from src.training.baseline import arena
from src.training.event_ledger import EVENT_BATTERY_CHANGED, EVENT_CREW_CHANGED
from src.training.harm import (
    HARM_DAMAGE_ENEMY,
    HARM_DAMAGE_TAKEN,
    HARM_KILL_ENEMY,
    HARM_OWN_DEATH,
    HARM_VERSION,
    HarmTracker,
    caused_by,
    is_escrow_event,
)
from src.training.observation import QUIET_CLOCK_ATTRIBUTE

PRESSURE_LOOKAHEAD = const.FPS / 2
PACE_LIMIT = 15 * const.FPS
# Ships with their own deployment cap or pace limit. None now: the Mycon
# had 100 s and 30 s until 2026-12-05, when the user put it on 50 s and
# 15 s like every ship, since its regeneration counts as pressure.
DEPLOYMENT_FRAMES: dict[str, int] = {}
PACE_LIMITS: dict[str, int] = {}
# Ships whose own regeneration counts as pressure: it makes the opponent
# press the attack.
REGENERATING_SHIPS = frozenset({"Mycon"})
# Objects whose crew a ship picks up (the Syreen's pods): the evaluated
# ship's own pickups count as pressure, for they gain it crew for good.
CREW_PICKUP_OBJECTS = frozenset({"SyreenCrew"})
# Opponents whose falling battery counts as pressure. The Utwig regenerates
# none; it refills only by absorbing hits, and with none left its shield is
# gone for good (user decision, 2026-12-08).
BATTERY_PRESSURE_SHIPS = frozenset({"Utwig"})
# Pilot effectiveness, stages 2 and 3. Neither warning ends a deployment.
PROGRESS_LIMIT = 30 * const.FPS
CONFIRMATION_FRAMES = 100 * const.FPS
HARM_EPSILON = 1e-9
PACE_QUANTILE = 0.9


def pace_limit(ship: str) -> int:
    """The longest quiet spell the ship's P90 may reach."""

    return PACE_LIMITS.get(ship, PACE_LIMIT)


def deployment_frames(ship: str) -> int:
    """The frame cap of the ship's deployments."""

    return DEPLOYMENT_FRAMES.get(ship, arena.DEFAULT_FRAMES)
# A marine or fighter launch counts this long; afterwards only its harm.
LAUNCH_CREDIT_SECONDS = 3
LAUNCH_CREDIT_FRAMES = LAUNCH_CREDIT_SECONDS * const.FPS
# The longest flight a launch is judged over.
MAX_PREDICTION_FRAMES = 400
# Flag near-zero cells for diagnosis, about 8% of a full cheap kill.
NEAR_ZERO_HARM = 0.05
# Cells whose opponent starts strong.
HARD_CELLS = ("SS", "WS")
CELL_ORDER = tuple(arena.CELL_CODES.values())
# Short-deployment cells fly up to this many times the base seeds.
MAX_SEED_FACTOR = 8

AIMED = "aimed"
HOMING = "homing"
BOARDING = "boarding"
FIGHTER = "fighter"
ATTACK_OBJECT_TYPES = ("projectile", "special_object")


def root_owner(obj):
    owner = None
    parent = getattr(obj, "parent", None)
    seen = set()
    while parent is not None and id(parent) not in seen:
        seen.add(id(parent))
        owner = parent
        parent = getattr(parent, "parent", None)
    return owner


def attack_kind(obj) -> str | None:
    """How a launch of the evaluated ship is judged, or None if only its
    harm or a defence counts."""

    name = getattr(obj, "name", None)
    if name == "MelnormeA1" and getattr(obj, "held", False):
        return None
    if name == "OrzA3":
        return BOARDING
    if name == "KzerZaA2":
        return FIGHTER
    if name == "VuxA2":
        return HOMING
    if getattr(obj, "type", None) not in ATTACK_OBJECT_TYPES:
        return None
    damage = getattr(obj, "current_damage", 0) or 0
    if not isinstance(damage, (int, float)) or damage <= 0:
        return None
    return HOMING if getattr(obj, "tracking", False) else AIMED


def _closes(position, velocity, reach_radius, target, frames) -> bool:
    if frames <= 0:
        return False
    x, y = position
    vx, vy = velocity
    tx, ty = getattr(target, "velocity", (0.0, 0.0))
    end = (x + (vx - tx) * frames, y + (vy - ty) * frames)
    separation = distance_from_segment_to_point(position, end, target.position)
    return separation <= reach_radius + radius(target)


def on_intercept(shot, target) -> bool:
    """Could these moving collision circles touch within the lookahead?"""

    name = getattr(shot, "name", None)
    life = max(0.0, shot.expiration_timer)
    if math.isfinite(life):
        life = collision_ticks(name, life)
    frames = min(PRESSURE_LOOKAHEAD, life)
    if name in SPEED_CURVES:
        return coasting_contact(
            wrapped_delta(target.position, shot.position), shot.velocity,
            getattr(target, "velocity", (0, 0)), remaining_speeds(SPEED_CURVES[name], shot.expiration_timer),
            radius(shot) + radius(target), frames,
        ) is not None
    return _closes(shot.position, shot.velocity, radius(shot), target, frames)


def live_satellites(world, enemy):
    return [
        obj for obj in world.objects
        if getattr(obj, "name", None) == "ChmmrSatellite"
        and getattr(obj, "parent", None) is enemy
        and getattr(obj, "current_hp", 0) > 0
    ]


def straight_path(obj):
    """Position after t frames on the launch-time course."""

    x, y = obj.position
    vx, vy = getattr(obj, "velocity", (0.0, 0.0))
    return lambda t: (x + vx * t, y + vy * t)


def satellite_path(satellite):
    """A satellite's position after t frames: its Chmmr on its launch-time
    course, the satellite on its orbit (``ChmmrSatellite._orbit_target``)."""

    needed = ("orbit_phase", "orbit_direction", "orbit_period", "orbit_distance")
    if not all(hasattr(satellite, name) for name in needed):
        return straight_path(satellite)
    centre = straight_path(satellite.parent)
    phase, step = satellite.orbit_phase, satellite.orbit_direction
    period, distance = satellite.orbit_period, satellite.orbit_distance

    def at(t):
        cx, cy = centre(t)
        angle = 2 * math.pi * (((phase + step * t) % period) / period)
        return (cx + math.sin(angle) * distance, cy - math.cos(angle) * distance)

    return at


def flight_frames(obj) -> int:
    """Frames a launch is judged over: its remaining life, or, for one that
    never expires (a Kohr-Ah saw, a Chenjesu crystal), one pass of half the
    arena at its speed."""

    life = getattr(obj, "expiration_timer", math.inf)
    if math.isfinite(life):
        life = collision_ticks(getattr(obj, "name", None), life)
    else:
        speed = max(math.hypot(*obj.velocity), float(getattr(obj, "speed", 0.0) or 0.0))
        life = (const.ARENA_SIZE / 2) / speed if speed > 0 else 0
    return int(max(0, min(MAX_PREDICTION_FRAMES, life)))


def turn_rate(obj) -> float:
    """Degrees a homing weapon can turn per frame: one 16-direction step
    every ``turn_wait + 1`` frames (``Ability.update_heading``)."""

    return 360.0 / const.ASSET_SPRITE_DIRECTIONS / const.cooldown_frames(getattr(obj, "turn_wait", 0))


def _bearing(dx, dy):
    return math.degrees(math.atan2(dx, -dy))


def _segment_to_origin(sx, sy, ex, ey):
    dx, dy = ex - sx, ey - sy
    length = dx * dx + dy * dy
    ratio = 0.0 if length == 0 else max(0.0, min(1.0, -(sx * dx + sy * dy) / length))
    return math.hypot(sx + dx * ratio, sy + dy * ratio)


def predicted_contact(obj, enemy, targets, frames, turn=0.0) -> int | None:
    """Frames until the launch would touch one of ``targets``, a list of
    (target, path), or None. With ``turn``, it steers toward the enemy's
    path at up to that many degrees a frame, then moves, as the game does."""

    x, y = obj.position
    vx, vy = obj.velocity
    speed = max(math.hypot(vx, vy), float(getattr(obj, "speed", 0.0) or 0.0)) if turn else 0.0
    enemy_path = next(path for target, path in targets if target is enemy)
    reach = {id(target): radius(obj) + radius(target) for target, _ in targets}
    curve = SPEED_CURVES.get(getattr(obj, "name", None))
    if curve:
        speeds = remaining_speeds(curve, obj.expiration_timer)
        frames = min(frames, len(speeds))
    for t in range(frames):
        if turn or curve:
            if curve:
                speed = speeds[t]
            dx, dy = wrapped_delta((x, y), enemy_path(t))
            heading = _bearing(vx, vy) if (vx or vy) else _bearing(dx, dy)
            diff = (_bearing(dx, dy) - heading + 180.0) % 360.0 - 180.0
            change = max(-turn, min(turn, diff))
            if curve and turn:
                change = round(change / const.TURN_ANGLE) * const.TURN_ANGLE
            angle = math.radians(heading + change)
            vx, vy = math.sin(angle) * speed, -math.cos(angle) * speed
        for target, path in targets:
            start, end = path(t), path(t + 1)
            rx, ry = wrapped_delta(start, (x, y))
            mx, my = vx - (end[0] - start[0]), vy - (end[1] - start[1])
            if _segment_to_origin(rx, ry, rx + mx, ry + my) <= reach[id(target)]:
                return t + 1
        x, y = x + vx, y + vy
    return None


def attack_frames(obj, ship, enemy, world) -> int | None:
    """Frames a fresh launch of ``ship`` counts as an attempt, from launch to
    its predicted contact, or None if it is not a credible attack."""

    kind = attack_kind(obj)
    if kind is None:
        return None
    if kind in (BOARDING, FIGHTER):
        # Marines and fighters only steer for a trackable opponent.
        return LAUNCH_CREDIT_FRAMES if getattr(enemy, "trackable", True) else None
    targets = [(enemy, straight_path(enemy))]
    if getattr(enemy, "name", None) == "Chmmr":
        targets.extend((s, satellite_path(s)) for s in live_satellites(world, enemy))
    turn = 0.0
    if kind == HOMING and getattr(enemy, "trackable", True):
        turn = turn_rate(obj)
    return predicted_contact(obj, enemy, targets, flight_frames(obj), turn)


def rams(world, ship, enemy) -> bool:
    """Whether the Androsynth blazer is on course to touch the opponent or
    a live satellite within the lookahead."""

    if not getattr(ship, "is_blazer", False):
        return False
    targets = [enemy]
    if getattr(enemy, "name", None) == "Chmmr":
        targets.extend(live_satellites(world, enemy))
    return any(_closes(ship.position, ship.velocity, radius(ship), t, PRESSURE_LOOKAHEAD) for t in targets)


@dataclass
class Pace:
    active: int = 0
    pressure: int = 0
    quiet: int = 0
    longest: int = 0
    without_progress: int = 0
    longest_without_progress: int = 0

    def step(self, can_fight, under_pressure, advanced=False):
        if can_fight:
            self.active += 1
            self.without_progress = 0 if advanced else self.without_progress + 1
            self.longest_without_progress = max(self.longest_without_progress, self.without_progress)
            if under_pressure:
                self.pressure += 1
                self.quiet = 0
            else:
                self.quiet += 1
                self.longest = max(self.longest, self.quiet)


def crew_picked_up(events, ships) -> bool:
    """Whether one of ``ships`` picked up crew (``CREW_PICKUP_OBJECTS``)
    among ``events``."""

    return any(
        event.event_type == EVENT_CREW_CHANGED
        and event.magnitude > 0
        and type(event.obj).__name__ in CREW_PICKUP_OBJECTS
        and any(event.target is ship for ship in ships)
        for event in events
    )


def wounded(events, ship, enemy) -> bool:
    """Whether ``ship`` cost ``enemy`` crew among ``events``, at any crew
    level; launched crew leaving or coming home is no loss."""

    return any(
        event.event_type == EVENT_CREW_CHANGED
        and event.magnitude < 0
        and event.target is enemy
        and not is_escrow_event(event)
        and caused_by(event, ship)
        for event in events
    )


def battery_drained(events, enemy) -> bool:
    """Whether ``enemy``, a ship in ``BATTERY_PRESSURE_SHIPS``, ended
    ``events`` with less battery than it began them."""

    if getattr(enemy, "name", None) not in BATTERY_PRESSURE_SHIPS:
        return False
    change = sum(
        float(event.magnitude)
        for event in events
        if event.event_type == EVENT_BATTERY_CHANGED and event.target is enemy
    )
    return change < 0.0


def _in_play(simulation, ship, player) -> bool:
    if not getattr(ship, "currently_alive", False):
        return False
    absent = getattr(simulation, "training_ship_absent", None)
    if absent is not None and absent(player):
        return False
    return getattr(simulation, "entry", None) is None


class PressureWatch:
    """Whether one side presses its opponent, frame by frame, and how long
    it has gone without (the module's credible attack).

    Call ``on_step`` with the simulation before the first frame and after
    every frame, as ``arena.run_match`` calls ``on_step``; ``observe`` and
    ``snapshot`` are its halves, for a caller that acts between them. The
    simulation needs an event ledger. The quiet clock (``pace.quiet``:
    frames since the last pressure, paused while either side is out of
    play) is written to the watched ship, where its observation reads it
    (``observation.QUIET_CLOCK_ATTRIBUTE``). A new ship starts it afresh;
    a rebirth is the same ship.
    """

    def __init__(self, player: int = 1):
        self.player = int(player)
        self.harm = HarmTracker()
        self.pace = Pace()
        self.ship = None
        self.before = None
        self.event_offset = 0
        self.can_fight = False
        self.ram = False
        self.defended = False
        self.frames = 0
        self.attempts = 0
        # The last step an attempt in flight covers.
        self.pressure_until = 0
        # Scoring only. The ledger can contain information hidden from a pilot.
        self._peak_harm = 0.0
        # The frame last judged: whether it was in play without pressure,
        # and the harm it dealt and took (``HarmTracker.contributions``).
        self.quiet_frame = False
        self.effects = ()
        self._guarded = {}
        self._seen = ()

    def ships(self, simulation):
        """The watched ship and its opponent."""

        if self.player == 1:
            return simulation.player1, simulation.player2
        return simulation.player2, simulation.player1

    def on_step(self, simulation) -> None:
        self.observe(simulation)
        self.snapshot(simulation)

    def _from_ship(self, source) -> bool:
        return source is not None and (source is self.ship or root_owner(source) is self.ship)

    def _guard(self, enemy):
        """Note hits from the ship that a defence took to nothing."""

        if id(enemy) in self._guarded or not hasattr(enemy, "take_damage"):
            return
        self._guarded[id(enemy)] = enemy
        original = enemy.take_damage
        observer = self

        # The battle passes ``source`` only to a handler that names it
        # (collision_responses._take_damage), so the signature is spelled out.
        def take_damage(damage, *, shieldable=True, non_lethal=False, source=None):
            alive = enemy.current_hp > 0
            applied = original(damage, shieldable=shieldable, non_lethal=non_lethal, source=source)
            if alive and damage > 0 and applied <= 0 and observer._from_ship(source):
                observer.defended = True
            return applied

        enemy.take_damage = take_damage

    def _judge_launches(self, simulation, step):
        """Judge the ship's launches that first appear after ``step``."""

        seen = {id(obj) for obj in self._seen}
        ship, enemy = self.before.self_ship, self.before.enemy_ship
        for obj in simulation.world.objects:
            if id(obj) in seen or not getattr(obj, "currently_alive", False):
                continue
            if attack_kind(obj) is None or root_owner(obj) is not ship:
                continue
            frames = attack_frames(obj, ship, enemy, simulation.world)
            if frames is not None:
                self.attempts += 1
                self.pressure_until = max(self.pressure_until, step + frames)

    def observe(self, simulation) -> bool:
        """Judge the frame flown since the last snapshot; False if there
        was none to judge."""

        if self.before is None:
            return False
        ledger = simulation.training_event_ledger
        step = self.frames + 1
        events = ledger.events[self.event_offset:]
        effects = self.harm.contributions(self.before, SimpleNamespace(events=events))
        dealt = any(
            effect.amount > 0 and effect.component in (HARM_DAMAGE_ENEMY, HARM_KILL_ENEMY)
            for effect in effects
        )
        if self.can_fight:
            self._judge_launches(simulation, step)
        attempting = step <= self.pressure_until
        ship = self.before.self_ship
        regenerated = (
            self.ships(simulation)[0] is ship
            and getattr(ship, "name", None) in REGENERATING_SHIPS
            and ship.current_hp > self.before.self_crew
        )
        enemy = self.before.enemy_ship
        picked_up = crew_picked_up(events, (ship,))
        pressed = (
            dealt or self.defended or self.ram or attempting or regenerated or picked_up
            or wounded(events, ship, enemy) or battery_drained(events, enemy)
        )
        advanced = False
        if dealt:
            # Repeatedly taking crew the target repairs is pressure, but
            # does not advance the best lasting output of this deployment.
            total = self.harm.totals[HARM_DAMAGE_ENEMY] + self.harm.totals[HARM_KILL_ENEMY]
            if total > self._peak_harm + HARM_EPSILON:
                self._peak_harm = total
                advanced = True
        self.pace.step(self.can_fight, pressed, advanced)
        self.quiet_frame = self.can_fight and not pressed
        self.effects = effects
        self.frames = step
        return True

    def snapshot(self, simulation) -> None:
        """Note the state the next frame starts from."""

        ship, enemy = self.ships(simulation)
        if ship is None or enemy is None:
            # Between ships in a battle: nothing to watch.
            self.before = None
            self.can_fight = False
            return
        if ship is not self.ship:
            if self.ship is not None:
                self.pace.quiet = 0
                self.pace.without_progress = 0
                self._peak_harm = self.harm.totals[HARM_DAMAGE_ENEMY] + self.harm.totals[HARM_KILL_ENEMY]
                self.pressure_until = 0
            self.ship = ship
        self._guard(enemy)
        # A Melnorme releases the same object it charged. Until release
        # it moves with the ship and has no shot trajectory to judge.
        held = getattr(ship, "held_a1", None)
        self._seen = tuple(obj for obj in simulation.world.objects if obj is not held)
        self.defended = False
        self.event_offset = len(simulation.training_event_ledger.events)
        self.before = SimpleNamespace(
            self_ship=ship, enemy_ship=enemy,
            self_crew=ship.current_hp, enemy_crew=enemy.current_hp,
            self_limpets=ship.limpets_attached, enemy_limpets=enemy.limpets_attached,
        )
        self.can_fight = _in_play(simulation, ship, self.player) and _in_play(simulation, enemy, 3 - self.player)
        self.ram = self.can_fight and rams(simulation.world, ship, enemy)
        try:
            setattr(ship, QUIET_CLOCK_ATTRIBUTE, self.pace.quiet)
        except AttributeError:
            pass

    def events_trimmed(self, count: int) -> None:
        """The ledger dropped its first ``count`` events."""

        self.event_offset = max(0, self.event_offset - int(count))


class Deployment:
    """Follow the initial player-1 ship, through its rebirths, until an
    ordinary replacement takes its place. Pass ``on_step`` to
    ``arena.run_match``."""

    def __init__(self):
        self.watch = PressureWatch(1)
        self.ship = None
        self.lost = False
        self.kills = 0
        self.lingering = 0
        self._start_rebirths = 0

    @property
    def harm(self) -> HarmTracker:
        return self.watch.harm

    @property
    def pace(self) -> Pace:
        return self.watch.pace

    @property
    def frames(self) -> int:
        return self.watch.frames

    @property
    def attempts(self) -> int:
        return self.watch.attempts

    @property
    def rebirths(self) -> int:
        return int(getattr(self.ship, "rebirth_count", 0) or 0) - self._start_rebirths

    def on_step(self, simulation):
        if self.lost:
            return
        if self.watch.observe(simulation):
            if 2 in simulation.training_episode_deaths and 1 in simulation.training_episode_kills:
                self.kills += 1
            if simulation.player1 is not self.ship:
                self.lost = True
                self.lingering = sum(
                    1 for obj in simulation.world.objects
                    if obj is self.ship or root_owner(obj) is self.ship
                )
                return
        if self.ship is None:
            self.ship = simulation.player1
            self._start_rebirths = int(getattr(self.ship, "rebirth_count", 0) or 0)
        self.watch.snapshot(simulation)


@dataclass(frozen=True)
class DeploymentResult:
    ship: str
    opponent: str
    variant: str
    seed: int
    cell: str
    legacy_harm: float
    legacy_score: float
    deployment_harm: float
    deployment_kills: int
    frames: int
    active_frames: int
    pressure_frames: int
    longest_gap: int
    survived_cap: bool
    # False for a fight stopped at the deployment's end: its respawn score
    # (legacy_*) is then NaN.
    full_fight: bool = True
    rebirths: int = 0
    # Objects of the lost hull still in the world when it was replaced;
    # their later harm would go unscored.
    lingering: int = 0
    # Launches judged credible.
    attempts: int = 0
    harm_version: int = HARM_VERSION
    frame_limit: int = arena.DEFAULT_FRAMES
    harm_taken: float = 0.0
    longest_without_progress: int = 0

    @property
    def empty(self) -> bool:
        return self.deployment_harm <= HARM_EPSILON

    @property
    def early_empty_loss(self) -> bool:
        return self.empty and not self.survived_cap and self.active_frames <= PACE_LIMIT


def measure(
    match, full=True, *, controllers=None, on_step=None, frames=None,
    opponent_factory=None, tracker: Deployment | None = None,
):
    """Fly one fight with rebirth on; with ``full`` False, stop when the
    deployment ends. ``controllers`` is passed to ``arena.run_match``;
    ``on_step``, if given, follows the fight after the deployment does.
    Supply a fresh ``tracker`` to sample that same ledger in the callback."""

    limit = deployment_frames(match.ship) if frames is None else int(frames)
    if limit <= 0:
        raise ValueError("A deployment requires a positive frame limit.")
    deployment = Deployment() if tracker is None else tracker
    if deployment.ship is not None:
        raise ValueError("Use a fresh deployment tracker for each fight.")
    stop = None if full else (lambda: deployment.lost)

    def step(simulation):
        deployment.on_step(simulation)
        if on_step is not None:
            on_step(simulation)

    legacy = arena.run_match(
        match,
        frames=limit,
        on_step=step,
        rebirth=True,
        stop=stop,
        controllers=controllers,
        opponent_factory=opponent_factory,
    )
    totals = deployment.harm.totals
    full_fight = full or not deployment.lost
    return DeploymentResult(
        ship=match.ship, opponent=match.opponent, variant=match.variant,
        seed=match.seed, cell=legacy.cell,
        legacy_harm=legacy.harm_dealt if full_fight else math.nan,
        legacy_score=legacy.score if full_fight else math.nan,
        deployment_harm=totals[HARM_DAMAGE_ENEMY] + totals[HARM_KILL_ENEMY],
        deployment_kills=deployment.kills, frames=deployment.frames,
        active_frames=deployment.pace.active, pressure_frames=deployment.pace.pressure,
        longest_gap=deployment.pace.longest, survived_cap=not deployment.lost,
        full_fight=full_fight, rebirths=deployment.rebirths, lingering=deployment.lingering,
        attempts=deployment.attempts,
        frame_limit=limit,
        harm_taken=totals[HARM_DAMAGE_TAKEN] + totals[HARM_OWN_DEATH],
        longest_without_progress=deployment.pace.longest_without_progress,
    )


def measure_job(job, *, frames=None):
    """``measure`` for ``ProcessPoolExecutor.map``: ``(match, full)``."""

    match, full = job
    return measure(match, full, frames=frames)


# ----- statistics --------------------------------------------------------


def by_cell(rows: Iterable) -> dict[str, list]:
    cells = defaultdict(list)
    for row in rows:
        cells[row.cell].append(row)
    return {cell: sorted(cells[cell], key=lambda r: r.seed) for cell in CELL_ORDER if cell in cells}


def _cell_weights(rows):
    counts = defaultdict(int)
    for row in rows:
        counts[row.cell] += 1
    return {cell: 1.0 / count for cell, count in counts.items()}


def p90_gap(rows, value=lambda row: row.longest_gap) -> float:
    """The nearest-rank 90th percentile of the longest quiet spells, each
    cell weighing the same whatever its seed count."""

    rows = list(rows)
    if not rows:
        return 0
    weights = _cell_weights(rows)
    ordered = sorted(rows, key=value)
    total = sum(weights[r.cell] for r in ordered)
    cumulative = 0.0
    for row in ordered:
        cumulative += weights[row.cell]
        if cumulative >= PACE_QUANTILE * total - 1e-9:
            return value(row)
    return value(ordered[-1])


def cell_share(rows, test) -> float:
    """Share of deployments passing ``test``, cells weighed equally."""

    rows = list(rows)
    if not rows:
        return 0.0
    weights = _cell_weights(rows)
    total = sum(weights[r.cell] for r in rows)
    return sum(weights[r.cell] for r in rows if test(r)) / total


def cell_mean(rows, value) -> float:
    """Mean of ``value`` over the cells' means."""

    cells = by_cell(rows)
    if not cells:
        return 0.0
    return statistics.fmean(statistics.fmean(value(r) for r in group) for group in cells.values())


def mean_harm(rows) -> float:
    return cell_mean(rows, lambda r: r.deployment_harm)


def _paired(base, other, value):
    def keys(rows):
        return [(r.ship, r.opponent, r.seed, r.cell) for r in rows]

    if keys(base) != keys(other) or len(set(keys(base))) != len(base):
        raise ValueError("A paired comparison requires matching, unique starts in each cell.")
    return arena.paired_difference([value(r) for r in base], [value(r) for r in other])


@dataclass(frozen=True)
class CellVerdict:
    cell: str
    harm: arena.PairedDifference
    pressure: arena.PairedDifference
    # Both settings below NEAR_ZERO_HARM.
    near_zero: bool
    # +1: the other setting is clearly ahead in this cell; -1: behind.
    lead: int


@dataclass(frozen=True)
class Verdict:
    cells: tuple[CellVerdict, ...]
    pooled: arena.PairedDifference

    @property
    def ahead(self) -> tuple[str, ...]:
        return tuple(c.cell for c in self.cells if c.lead > 0)

    @property
    def behind(self) -> tuple[str, ...]:
        return tuple(c.cell for c in self.cells if c.lead < 0)

    @property
    def outcome(self) -> str:
        """better, worse, tied or mixed (ahead in one cell, behind in another)."""

        if self.ahead and self.behind:
            return "mixed"
        if self.ahead:
            return "better"
        if self.behind:
            return "worse"
        return "tied"


def _check_measurements(rows):
    if any(r.harm_version != HARM_VERSION for r in rows) or len({r.frame_limit for r in rows}) > 1:
        raise ValueError("Use the current harm version and a single frame limit per comparison.")


def pooled_difference(base, other, *, value=lambda r: r.deployment_harm) -> arena.PairedDifference:
    """An equal-cell-weight paired mean difference with its 95% interval."""

    _check_measurements([*base, *other])
    base_cells, other_cells = by_cell(base), by_cell(other)
    if not base_cells or set(base_cells) != set(other_cells):
        raise ValueError("Both settings must fly the same nonempty set of cells.")
    means, variance, base_mean, other_mean, count = [], 0.0, [], [], 0
    for cell, b in base_cells.items():
        o = other_cells[cell]
        delta = _paired(b, o, value)
        diffs = [value(y) - value(x) for x, y in zip(b, o)]
        means.append(delta.mean)
        base_mean.append(delta.base_mean)
        other_mean.append(delta.other_mean)
        if len(diffs) > 1:
            variance += statistics.variance(diffs) / len(diffs)
        count += len(diffs)
    k = len(means)
    mean = statistics.fmean(means)
    half = 1.96 * math.sqrt(variance) / k
    return arena.PairedDifference(
        count=count, base_mean=statistics.fmean(base_mean), other_mean=statistics.fmean(other_mean),
        mean=mean, low=mean - half, high=mean + half,
    )


def compare(base, other) -> Verdict:
    """Compare ``other`` with ``base`` cell by cell, paired by seed."""

    base_cells, other_cells = by_cell(base), by_cell(other)
    verdicts = []
    for cell, b in base_cells.items():
        o = other_cells.get(cell)
        if o is None:
            raise ValueError("Both settings must fly the same cells.")
        harm = _paired(b, o, lambda r: r.deployment_harm)
        pressure = _paired(b, o, lambda r: r.pressure_frames)
        near_zero = max(harm.base_mean, harm.other_mean) < NEAR_ZERO_HARM
        verdicts.append(CellVerdict(cell, harm, pressure, near_zero, harm.lead))
    return Verdict(tuple(verdicts), pooled_difference(base, other))


def decide(incumbent, challenger) -> str:
    """Require a paired output gain and review tradeoffs in competence."""

    verdict = compare(incumbent, challenger)
    if verdict.pooled.low <= HARM_EPSILON:
        return "keep"
    # A single observation has no estimate of the paired variance.
    if verdict.behind or any(cell.harm.count < 2 for cell in verdict.cells):
        return "review"
    # A few excellent starts can mask many more empty early deaths.
    failures = pooled_difference(incumbent, challenger, value=lambda r: float(r.early_empty_loss))
    return "review" if failures.low > 0 else "promote"


def seeds_for_cell(mean_frames: float, base_seeds: int, frames: int = arena.DEFAULT_FRAMES) -> int:
    """Seeds to fly in a cell whose deployments last ``mean_frames`` on
    average: enough to observe about as many deployment frames as
    ``base_seeds`` full-length deployments, up to MAX_SEED_FACTOR times."""

    factor = math.floor(frames / max(1.0, float(mean_frames)))
    return int(base_seeds) * max(1, min(MAX_SEED_FACTOR, factor))


def cell_seed_counts(rows: Iterable, base_seeds: int, *, frame_limit=None) -> dict[str, int]:
    """Seeds per cell from the base rows of every setting flown in one
    pairing, so all settings fly the same extra seeds."""

    frames = defaultdict(list)
    cap = arena.DEFAULT_FRAMES
    for row in rows:
        frames[row.cell].append(row.frames)
        cap = deployment_frames(row.ship) if frame_limit is None else frame_limit
    return {cell: seeds_for_cell(statistics.fmean(values), base_seeds, cap) for cell, values in frames.items()}


@dataclass(frozen=True)
class Summary:
    deployments: int
    frame_limit: int
    harm: float
    cell_harm: Mapping[str, float]
    cell_pressure: Mapping[str, float]
    cell_seconds: Mapping[str, float]
    p90_gap_seconds: float
    p90_progress_gap_seconds: float
    over_progress: float
    empty: float
    early_empty_loss: float
    empty_survivor: float
    harm_taken: float
    pressure_frames: float
    active_seconds: float
    over_limit: float
    no_threat: float
    alive_at_cap: float
    seconds: float
    kills: float
    rebirths: int
    lingering: int
    # Mean respawn-score harm over full-length fights, NaN without any.
    legacy_harm: float


def summarise(rows: Sequence) -> Summary:
    _check_measurements(rows)
    cells = by_cell(rows)
    full = [r for r in rows if r.full_fight and not math.isnan(r.legacy_harm)]
    return Summary(
        deployments=len(rows),
        frame_limit=rows[0].frame_limit if rows else 0,
        harm=mean_harm(rows),
        cell_harm={c: statistics.fmean(r.deployment_harm for r in g) for c, g in cells.items()},
        cell_pressure={c: statistics.fmean(r.pressure_frames for r in g) for c, g in cells.items()},
        cell_seconds={c: statistics.fmean(r.frames for r in g) / const.FPS for c, g in cells.items()},
        p90_gap_seconds=p90_gap(rows) / const.FPS,
        p90_progress_gap_seconds=p90_gap(rows, lambda r: r.longest_without_progress) / const.FPS,
        over_progress=cell_share(rows, lambda r: r.longest_without_progress > PROGRESS_LIMIT),
        empty=cell_share(rows, lambda r: r.empty),
        early_empty_loss=cell_share(rows, lambda r: r.early_empty_loss),
        empty_survivor=cell_share(rows, lambda r: r.empty and r.survived_cap),
        harm_taken=cell_mean(rows, lambda r: r.harm_taken),
        pressure_frames=cell_mean(rows, lambda r: r.pressure_frames),
        active_seconds=cell_mean(rows, lambda r: r.active_frames) / const.FPS,
        over_limit=cell_share(rows, lambda r: r.longest_gap > pace_limit(r.ship)),
        no_threat=cell_share(rows, lambda r: r.pressure_frames == 0),
        alive_at_cap=cell_share(rows, lambda r: r.survived_cap),
        seconds=cell_mean(rows, lambda r: r.frames) / const.FPS,
        kills=cell_mean(rows, lambda r: r.deployment_kills),
        rebirths=sum(r.rebirths for r in rows),
        lingering=sum(r.lingering for r in rows),
        legacy_harm=cell_mean(full, lambda r: r.legacy_harm) if full else math.nan,
    )
