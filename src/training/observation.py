"""Read-only training observation encoder."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import src.const as const
from src.Objects.Ships.catalog import ABILITY_DEFINITIONS
from src.Objects.Ships.projectile_motion import (
    SPEED_CURVES, coasting_contact, collision_ticks, remaining_speeds,
)
from src.toroidal import wrapped_delta
from src.turn_credits import turn_readiness
from src.training.contracts import (
    OBJECT_SLOT_GROUPS,
    OBJECT_SLOT_OFFSET,
    OBJECT_SLOT_SIZE,
    OBSERVATION_INPUT_SIZE,
    PERCEPTION_DELAY_INDEX,
    PLANET_INPUT_COUNT,
    PLANET_INPUTS_INDEX,
    HEADING_HOME_INDEX,
    QUIET_CLOCK_INDEX,
    READINESS_INDEX,
    READINESS_FIELDS,
    OMITTED_ATTACK_INDEX,
    VISIBLE_PROGRESS_INDEX,
    SHIELD_BYPASS_LOSS_INDEX,
    SHIP_BLOCK_SIZE,
    SHIP_TYPE_CATALOG_ORDER,
    STATUS_INPUTS_INDEX,
    STATUS_INPUTS_PER_SHIP,
    UNIT_ATTACK_DELAY_INDEX,
)


_CONTROL_ATTRIBUTES = {
    "thrust": "thrust_active",
    "turn_left": "turn_left_active",
    "turn_right": "turn_right_active",
    "action1": "action1_active",
    "action2": "action2_active",
}

_CONTROL_REPEAT_FIELDS = (
    "thrust",
    "turn_left",
    "turn_right",
    "action1",
    "action2",
)

_SHIP_TYPE_INDEX = {
    ship_name: index for index, ship_name in enumerate(SHIP_TYPE_CATALOG_ORDER)
}
_FLOAT32_MAX = 3.4028234663852886e38
# The quiet clock input (spec D11): frames since the viewer last pressed its
# opponent, in units of the pace limit (15 s), up to twice that. A pressure
# watch (``deployment.PressureWatch``) keeps it on the ship.
QUIET_CLOCK_ATTRIBUTE = "pressure_quiet_frames"
QUIET_CLOCK_UNIT_FRAMES = 15 * const.FPS
QUIET_CLOCK_CAP = 2.0
# The planet inputs (schema 10): pass closeness falls from 1, with the hull
# on the surface, to 0 with this much space between them.
PLANET_PASS_SCALE = 300.0
# A confusion's time left is a share of a Melnorme's full confusion.
CONFUSION_FRAMES = ABILITY_DEFINITIONS["MelnormeA2"].effect_duration


@dataclass(frozen=True, slots=True)
class _ObservedObject:
    obj: object
    name: str
    position: tuple[float, float]
    velocity: tuple[float, float]
    has_position: bool
    alive: bool
    is_planet: bool
    is_asteroid: bool
    is_syreen_crew: bool
    is_positional_ability: bool
    owner: object | None
    player_sort: float
    action_group: str
    # The world frame the object entered on, or None when unknown (then it
    # is never held back by the perception delay).
    entry_frame: int | None = None


@dataclass(frozen=True, slots=True)
class ObservationFrameContext:
    """Immutable derived values shared by both observation perspectives."""

    objects: tuple
    observed_objects: tuple[_ObservedObject, ...]
    owned_live_counts: dict[tuple[int, str], int]
    floating_orz_counts: dict[int, int]
    # The world's current frame, which ages objects for the perception delay.
    frame_id: int | None = None
    # Values that don't depend on who is looking, worked out by the first
    # observation of the frame and reused by the other: a ship block without
    # its object counts, keyed ("ship", id(ship), id(opponent)), and an object
    # slot's own values, keyed id(object). A context lives for one frame, and
    # a viewer's context (``_context_for_viewer``) shares its frame's.
    shared: dict = field(default_factory=dict, compare=False, repr=False)

    def owned_live_count(self, ship, name: str, *, floating_orz: bool = False) -> float:
        counts = self.floating_orz_counts if floating_orz else self.owned_live_counts
        key = id(ship) if floating_orz else (id(ship), name)
        return float(counts.get(key, 0))


def build_observation_context(self_ship, enemy_ship, game_objects=None) -> ObservationFrameContext:
    objects = _object_snapshot(self_ship, enemy_ship, game_objects)
    observed = []
    owned_live_counts: dict[tuple[int, str], int] = {}
    floating_orz_counts: dict[int, int] = {}
    for obj in objects:
        name = str(getattr(obj, "name", ""))
        has_position = _has_position(obj)
        alive = _object_alive(obj)
        owner = _root_owner(obj)
        if alive and owner is not None:
            count_key = (id(owner), name)
            owned_live_counts[count_key] = owned_live_counts.get(count_key, 0) + 1
            if name == "OrzA3" and getattr(obj, "mode", None) != "boarded":
                owner_id = id(owner)
                floating_orz_counts[owner_id] = floating_orz_counts.get(owner_id, 0) + 1
        observed.append(
            _ObservedObject(
                obj=obj,
                name=name,
                position=_vector(obj, "position") if has_position else (0.0, 0.0),
                velocity=_observed_velocity(obj) if has_position else (0.0, 0.0),
                has_position=has_position,
                alive=alive,
                is_planet=_is_planet(obj),
                is_asteroid=_is_asteroid(obj),
                is_syreen_crew=_is_syreen_crew(obj),
                is_positional_ability=_is_positional_ability(obj),
                owner=owner,
                player_sort=_number(obj, "player", 0.0),
                action_group="a1" if _is_a1_object(obj) else "non_a1",
                entry_frame=_entry_frame(obj),
            )
        )
    return ObservationFrameContext(
        objects=objects,
        observed_objects=tuple(observed),
        owned_live_counts=owned_live_counts,
        floating_orz_counts=floating_orz_counts,
        frame_id=_world_frame(game_objects),
    )


def _entry_frame(obj) -> int | None:
    frame = getattr(obj, "world_entry_frame", None)
    if isinstance(frame, int) and not isinstance(frame, bool):
        return frame
    return None


def _world_frame(game_objects) -> int | None:
    frame = getattr(game_objects, "frame_id", None)
    if isinstance(frame, int) and not isinstance(frame, bool):
        return frame
    return None


def _context_for_viewer(
    context: ObservationFrameContext,
    self_ship,
    enemy_ship,
    *,
    frame_id: int | None,
    delay: int,
) -> ObservationFrameContext:
    """Leave out enemy objects ``self_ship`` hasn't yet had time to see.

    An object owned by the enemy side is absent from the slots and from the
    enemy's object counts until it has been in the world for the viewer's
    perception delay (``const.perception_delay_for``). Ships, own objects and
    neutral objects are never held back. With no delay the shared context is
    returned as is.
    """

    now = context.frame_id if context.frame_id is not None else frame_id
    if delay <= 0 or now is None:
        return context
    hidden = [
        observed
        for observed in context.observed_objects
        if _held_back(observed, self_ship, enemy_ship, now=int(now), delay=delay)
    ]
    if not hidden:
        return context
    hidden_ids = {id(observed.obj) for observed in hidden}
    owned_live_counts = dict(context.owned_live_counts)
    floating_orz_counts = dict(context.floating_orz_counts)
    for observed in hidden:
        if not observed.alive or observed.owner is None:
            continue
        count_key = (id(observed.owner), observed.name)
        owned_live_counts[count_key] = owned_live_counts.get(count_key, 0) - 1
        if observed.name == "OrzA3" and getattr(observed.obj, "mode", None) != "boarded":
            owner_id = id(observed.owner)
            floating_orz_counts[owner_id] = floating_orz_counts.get(owner_id, 0) - 1
    return ObservationFrameContext(
        objects=tuple(obj for obj in context.objects if id(obj) not in hidden_ids),
        observed_objects=tuple(
            observed
            for observed in context.observed_objects
            if id(observed.obj) not in hidden_ids
        ),
        owned_live_counts=owned_live_counts,
        floating_orz_counts=floating_orz_counts,
        frame_id=context.frame_id,
        shared=context.shared,
    )


def _held_back(
    observed: _ObservedObject,
    self_ship,
    enemy_ship,
    *,
    now: int,
    delay: int,
) -> bool:
    if observed.entry_frame is None:
        return False
    age = now - observed.entry_frame
    if age < 0 or age >= delay:
        return False
    obj = observed.obj
    if obj is self_ship or obj is enemy_ship:
        return False
    if observed.is_planet or observed.is_asteroid or observed.is_syreen_crew:
        return False
    # Marines aboard the viewer are part of its own state, and a shield is
    # part of its ship's (the ship block's shield flag shows it at once).
    if getattr(obj, "mode", None) == "boarded" or getattr(obj, "type", None) == "shield":
        return False
    return _enemy_side(observed, self_ship, enemy_ship)


def _enemy_side(observed: _ObservedObject, self_ship, enemy_ship) -> bool:
    """Whether an object belongs to the viewer's enemy, as the slots sort it."""

    owner = observed.owner
    if owner is self_ship:
        return False
    if owner is not None:
        if enemy_ship is not None and owner is enemy_ship:
            return True
        # An earlier life of either ship.
        return not _same_player(owner, self_ship)
    return observed.is_positional_ability and not _same_player(observed.obj, self_ship)

def pilot_observation(self_ship, enemy_ship, *, frame_id, game_objects, context=None, validate=True):
    """Take a decision sample, advancing only the viewer's observation history."""

    from src.training.visible_progress import VisibleProgress

    values = encode_observation(
        self_ship, enemy_ship, frame_id=frame_id, game_objects=game_objects,
        context=context, validate=validate,
    )
    history = getattr(self_ship, "_pilot_progress", None)
    if history is None:
        history = self_ship._pilot_progress = VisibleProgress()
    values[VISIBLE_PROGRESS_INDEX:] = history.update(values, frame_id)
    return values


def encode_observation(
    self_ship,
    enemy_ship,
    *,
    frame_id: int | None = None,
    game_objects=None,
    context: ObservationFrameContext | None = None,
    validate: bool = True,
    perception_delay: int | None = None,
) -> list[float]:
    """Return the canonical observation for ``self_ship``.

    The function only reads ship/object attributes and never calls gameplay
    methods that can update timers, RNG, physics, controls, or collisions.
    ``validate`` checks every value is a finite float32; the baseline arena,
    whose observations never reach a network, skips it.
    """
    values = [0.0] * OBSERVATION_INPUT_SIZE
    context = context or build_observation_context(
        self_ship,
        enemy_ship,
        game_objects,
    )
    # Original requests immediate perception for this sample alone. A fallback
    # controller on the same hull must still get the ship's configured delay.
    delay = const.perception_delay_for(self_ship) if perception_delay is None else perception_delay
    context = _context_for_viewer(context, self_ship, enemy_ship, frame_id=frame_id, delay=delay)
    # Hide the whole target until its first silhouette at the destination.
    # This also masks our own bearing to it and the relative object slot.
    hidden = getattr(enemy_ship, "entry_frames_left", 0) > const.ENTRY_REVEAL_FRAMES_LEFT
    observed_enemy = enemy_ship if not hidden and _object_alive(enemy_ship) else None
    enemy_type_index = _SHIP_TYPE_INDEX.get(getattr(observed_enemy, "name", None))
    if enemy_type_index is not None:
        values[enemy_type_index] = 1.0

    values[len(SHIP_TYPE_CATALOG_ORDER):OBJECT_SLOT_OFFSET] = (
        _ship_block(self_ship, observed_enemy, context=context, frame_id=frame_id)
        + (
            _ship_block(
                observed_enemy,
                self_ship,
                context=context,
                frame_id=frame_id,
            )
            if observed_enemy is not None
            else [0.0] * SHIP_BLOCK_SIZE
        )
    )
    _write_object_slots(self_ship, observed_enemy, context, values)
    values[PERCEPTION_DELAY_INDEX] = perception_delay_input(delay)
    values[QUIET_CLOCK_INDEX] = quiet_clock_input(
        getattr(self_ship, QUIET_CLOCK_ATTRIBUTE, 0)
    )
    values[PLANET_INPUTS_INDEX:PLANET_INPUTS_INDEX + PLANET_INPUT_COUNT] = planet_inputs(
        self_ship,
        next(
            (observed.obj for observed in context.observed_objects if observed.is_planet),
            None,
        ),
    )
    values[STATUS_INPUTS_INDEX:SHIELD_BYPASS_LOSS_INDEX] = status_inputs(self_ship) + status_inputs(observed_enemy)
    values[SHIELD_BYPASS_LOSS_INDEX] = _number(self_ship, "shield_bypassing_crew_loss") / 50.0

    if validate:
        _validate_observation(values)
    return values


def perception_delay_input(frames: int) -> float:
    """The observation input for a perception delay of ``frames``."""

    return float(frames) / float(const.PERCEPTION_DELAY_MAX_FRAMES)


def quiet_clock_input(frames) -> float:
    """The observation input for a quiet clock of ``frames`` (0 when no
    watch keeps one)."""

    try:
        frames = float(frames or 0)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(frames) or frames <= 0.0:
        return 0.0
    return min(frames / QUIET_CLOCK_UNIT_FRAMES, QUIET_CLOCK_CAP)


def status_inputs(ship) -> list[float]:
    """What the battle shows of ``ship`` that its ship block lacks (spec
    D14), all 0 for no ship:

    - confusion time left: the share of a Melnorme's full confusion still to
      run, 0 when it isn't confused;
    - confusion turn: the way confusion turns it, -1 left and 1 right;
    - rebirth chance: the Pkunk's chance of rebirth if it dies now, the
      heart on its status panel, 0 for every other ship.
    """

    if ship is None:
        return [0.0] * STATUS_INPUTS_PER_SHIP
    timer = max(0.0, _number(ship, "confused_timer"))
    direction = _number(ship, "confused_turn_direction")
    turn = math.copysign(1.0, direction) if timer > 0.0 and direction else 0.0
    return [
        min(1.0, timer / CONFUSION_FRAMES),
        turn,
        min(1.0, max(0.0, _number(ship, "current_rebirth_chance"))),
    ]


def planet_inputs(ship, planet) -> list[float]:
    """The planet inputs for ``ship`` (all 0 with no planet):

    - impact urgency: 0 when the path the ship is coasting on doesn't reach
      the planet within the horizon rule 0 looks ahead
      (``engine.planet_horizon_frames``), rising to 1 for a hit next frame;
    - pass closeness: how close that path comes to the surface, 1 touching
      it and 0 at ``PLANET_PASS_SCALE`` or more away;
    - well depth: 0 outside the gravity well, rising to 1 at the centre;
    - hit crew effect: the crew a hit would cost now, negative, over 10 as
      the object slots give it (a quarter of the crew aboard, at least 1).

    The path follows the baseline's rule 0 (``engine.simulate_planet_pass``):
    the planet's pull, the speed caps and the hull's reach. Rule 0's own
    clearance margin counts toward urgency, so urgency starts slightly
    before contact.
    """

    if planet is None or not _has_position(ship) or not _has_position(planet):
        return [0.0] * PLANET_INPUT_COUNT
    dx, dy = wrapped_delta(_vector(ship, "position"), _vector(planet, "position"))
    distance = math.hypot(dx, dy)
    well_depth = max(0.0, 1.0 - distance / float(const.GRAVITY_RANGE))
    crew = _number(ship, "current_hp")
    hit = (
        -max(1, math.floor(crew * const.PLANET_IMPACT_DAMAGE_PERCENT)) / 10.0
        if crew > 0
        else 0.0
    )
    urgency = closeness = 0.0
    velocity = _vector(ship, "velocity")
    speed = math.hypot(*velocity)
    # Rule 0's test: a path that can't reach the well within the horizon
    # can't reach the planet either. The longest horizon first, which spares
    # most frames the ship's own.
    spec = (
        _flight_spec(ship)
        if distance - speed * _planet_pass().longest_horizon <= const.GRAVITY_RANGE
        else None
    )
    if spec is not None:
        planet_pass = _planet_pass()
        frames = planet_pass.horizon_frames(spec)
        if distance - speed * frames <= const.GRAVITY_RANGE:
            forward_unit, right_unit = _ship_axes(math.radians(_rotation_degrees(ship)))
            # The ship's offset from the planet and its motion, in its own
            # frame, as rule 0 passes them.
            passed = planet_pass.simulate(
                (-_dot((dx, dy), forward_unit), -_dot((dx, dy), right_unit)),
                (_dot(velocity, forward_unit), _dot(velocity, right_unit)),
                frames,
                spec,
            )
            if math.isfinite(passed.impact_frame):
                urgency = 1.0 - (passed.impact_frame - 1.0) / frames
            gap = passed.closest - planet_pass.radius - spec.planet_reach
            closeness = min(1.0, max(0.0, 1.0 - gap / PLANET_PASS_SCALE))
    return [float(urgency), float(closeness), float(well_depth), float(hit)]


@dataclass(frozen=True, slots=True)
class _PlanetPass:
    """The baseline's planet prediction, imported on first use: the
    baseline engine is too heavy, and too entangled, to import with this
    module."""

    simulate: object
    horizon_frames: object
    radius: float
    longest_horizon: int
    ship_names: frozenset
    ship_spec: object
    forms: tuple


_PLANET_PASS: _PlanetPass | None = None


def _planet_pass() -> _PlanetPass:
    global _PLANET_PASS
    if _PLANET_PASS is None:
        from src.Objects.Ships.catalog import SHIP_DEFINITIONS
        from src.training.baseline import engine, ship_specs

        _PLANET_PASS = _PlanetPass(
            simulate=engine.simulate_planet_pass,
            horizon_frames=engine.planet_horizon_frames,
            radius=float(ship_specs.PLANET_RADIUS),
            longest_horizon=int(round(engine.PLANET_HORIZON_MAX_SECONDS * const.FPS)),
            ship_names=frozenset(SHIP_DEFINITIONS),
            ship_spec=ship_specs.ship_spec,
            forms=(
                ship_specs.FORM_BASE,
                ship_specs.FORM_BLAZER,
                ship_specs.FORM_XFORM,
                ship_specs.FORM_YWING,
            ),
        )
    return _PLANET_PASS


def _flight_spec(ship):
    """The baseline's flight spec for ``ship`` in its current form, or None
    for a ship the catalog doesn't know."""

    planet_pass = _planet_pass()
    name = getattr(ship, "name", None)
    if name not in planet_pass.ship_names:
        return None
    base, blazer, xform, ywing = planet_pass.forms
    form = base
    if _is_androsynth_blazer(ship):
        form = blazer
    elif name == "Mmrnmrhm":
        form = ywing if _is_mmrnmrhm_alternate_form(ship) else xform
    return planet_pass.ship_spec(name, form)


def perception_delay_from_input(value: float) -> int:
    """The perception delay an observation input stands for."""

    return int(round(float(value) * const.PERCEPTION_DELAY_MAX_FRAMES))


def _ship_block(
    ship,
    opponent,
    *,
    context: ObservationFrameContext,
    frame_id: int | None,
) -> list[float]:
    # Both observations of a frame hold both ship blocks; all but the object
    # counts (which the perception delay may thin for one viewer) are the
    # same in each.
    key = ("ship", id(ship), id(opponent), frame_id)
    own = context.shared.get(key)
    if own is None:
        own = context.shared[key] = _ship_block_own(ship, opponent, frame_id=frame_id)
    block = [
        *own[0],
        context.owned_live_count(ship, "OrzA3", floating_orz=True) / 8.0,
        own[1],
        context.owned_live_count(ship, "KzerZaA2") / 25.0,
        context.owned_live_count(ship, "ChmmrSatellite") / 3.0,
        context.owned_live_count(ship, "ChenjesuA2") / 4.0,
        context.owned_live_count(ship, "KohrAhA1") / 8.0,
    ]
    if len(block) != SHIP_BLOCK_SIZE:
        raise RuntimeError(f"ship block must contain {SHIP_BLOCK_SIZE} values")
    return block


def _ship_block_own(ship, opponent, *, frame_id: int | None) -> tuple[list[float], float]:
    """A ship block's values that don't depend on the viewer: those before
    the object counts, and the marines it has aboard ``opponent``."""

    velocity = _vector(ship, "velocity")
    speed = math.hypot(velocity[0], velocity[1])
    rotation = _rotation_degrees(ship)
    rotation_radians = math.radians(rotation)
    forward_unit, right_unit = _ship_axes(rotation_radians)
    velocity_scale = _velocity_scale()
    opponent_bearing_sine, opponent_bearing_cosine = _opponent_bearing_components(
        ship,
        opponent,
        rotation,
    )
    repeat_countdowns = [
        _repeat_countdown(ship, control_name, frame_id=frame_id)
        for control_name in _CONTROL_REPEAT_FIELDS
    ]
    cloak_transition_direction = _cloak_transition_direction(ship)

    block = [
        _number(ship, "max_hp") / 50.0,
        _number(ship, "max_energy") / 50.0,
        _number(ship, "current_hp") / 50.0,
        _number(ship, "current_energy") / 50.0,
        _number(ship, "thrust_wait") / const.FPS,
        _number(ship, "thrust_timer") / const.FPS,
        _number(ship, "turn_wait") / const.FPS,
        _number(ship, "turn_timer") / const.FPS,
        _number(ship, "max_thrust") / velocity_scale,
        _number(ship, "thrust_increment") / 10.0,
        _number(ship, "a1_wait") / const.FPS,
        _number(ship, "action1_timer") / const.FPS,
        _number(ship, "a2_wait") / const.FPS,
        _a2_timer_observation(ship) / const.FPS,
        _number(ship, "a3_wait") / const.FPS,
        _number(ship, "action3_timer") / const.FPS,
        _number(ship, "energy_timer") / const.FPS,
        math.sin(rotation_radians),
        math.cos(rotation_radians),
        speed / velocity_scale,
        velocity[0] / velocity_scale,
        velocity[1] / velocity_scale,
        _dot(velocity, forward_unit) / velocity_scale,
        _dot(velocity, right_unit) / velocity_scale,
        opponent_bearing_sine,
        opponent_bearing_cosine,
        *repeat_countdowns,
        _flag(getattr(ship, "trackable", True)),
        *(_flag(_control_held(ship, control_name)) for control_name in _CONTROL_REPEAT_FIELDS),
        _flag(_is_androsynth_blazer(ship)),
        _flag(_is_mmrnmrhm_alternate_form(ship)),
        _number(ship, "limpets_attached") / 64.0,
        _flag(_damage_shield_active(ship)),
        _flag(cloak_transition_direction != 0),
        float(cloak_transition_direction),
        *_orz_turret_relative_angle(ship),
    ]
    return (
        [float(value) for value in block],
        float(_boarded_marines_on_opponent(ship, opponent) / 8.0),
    )


def _object_snapshot(self_ship, enemy_ship, game_objects) -> tuple:
    candidates = []
    if game_objects is not None:
        if hasattr(game_objects, "objects"):
            candidates.extend(list(game_objects.objects))
        else:
            candidates.extend(list(game_objects))
    else:
        for ship in (self_ship, enemy_ship):
            candidates.extend(_optional_iterable(getattr(ship, "friendly_objects", ())))
            candidates.extend(_optional_iterable(getattr(ship, "enemy_objects", ())))
            candidates.extend(_optional_iterable(getattr(ship, "asteroids", ())))

    candidates.extend([self_ship, enemy_ship])
    for ship in (self_ship, enemy_ship):
        planet = getattr(ship, "planet", None)
        if planet is not None:
            candidates.append(planet)

    seen = set()
    objects = []
    for obj in candidates:
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        objects.append(obj)
    return tuple(objects)


def _optional_iterable(value) -> tuple:
    if value is None or isinstance(value, (str, bytes)):
        return ()
    try:
        return tuple(value)
    except TypeError:
        return (value,)


def _write_object_slots(
    self_ship,
    enemy_ship,
    context: ObservationFrameContext,
    values: list[float],
) -> None:
    """Fill the occupied slots in the already zeroed observation."""
    groups = _classify_object_slots(self_ship, enemy_ship, context.observed_objects)
    values[READINESS_INDEX:OMITTED_ATTACK_INDEX] = (
        _readiness_inputs(self_ship, groups["friendly_a1"], groups["friendly_non_a1"])
        + _readiness_inputs(enemy_ship, groups["enemy_a1"], groups["enemy_non_a1"])
    )
    offset = OBJECT_SLOT_OFFSET
    self_position = _vector(self_ship, "position")
    self_velocity = _vector(self_ship, "velocity")
    self_rotation = _rotation_degrees(self_ship)
    axes = _ship_axes(math.radians(self_rotation))
    velocity_scale = _velocity_scale()
    shared = context.shared
    for group_name, count in OBJECT_SLOT_GROUPS:
        start = offset
        offset += OBJECT_SLOT_SIZE * count
        group = groups[group_name]
        if not group:
            continue
        selected = _nearest_objects(self_position, group, count)
        if group_name in ("enemy_a1", "enemy_non_a1") and len(group) > count:
            shown = {id(o) for o, _ in selected}
            # Keep the original world order for ties between omitted attacks.
            for other in group:
                if id(other) not in shown:
                    _consider_omitted_attack(values, other, self_ship, self_position, self_velocity, self_rotation)
        home_index = HEADING_HOME_INDEX.get(group_name)
        for index, (observed, delta) in enumerate(selected):
            if group_name == "enemy_non_a1":
                values[UNIT_ATTACK_DELAY_INDEX + index] = _unit_attack_delay(observed, self_ship)
            if home_index is not None:
                values[home_index + index] = _heading_home(observed.obj)
            own = shared.get(id(observed.obj))
            if own is None:
                own = shared[id(observed.obj)] = _object_slot_own(observed.obj)
            values[start:start + OBJECT_SLOT_SIZE] = _encode_object_slot(
                observed, delta, self_velocity, self_rotation, axes, velocity_scale, own
            )
            start += OBJECT_SLOT_SIZE


def _readiness_inputs(ship, primary, other):
    """Facts about both ships, using only objects visible to this viewer."""
    if ship is None:
        return [0.0] * len(READINESS_FIELDS)
    charge = 0.0
    if getattr(ship, "name", None) == "Melnorme":
        for shot in primary:
            obj = shot.obj
            if shot.name == "MelnormeA1" and getattr(obj, "held", False):
                # Include a nonzero indication on the first frame and cap
                # the timer, which keeps ticking at maximum charge.
                period = obj.gun_level_timer
                ticks = obj.level * period + obj.level_timer
                charge = min(1.0, (1 + ticks) / (1 + (obj.gun_levels - 1) * period))
                break
    active = returning = 0
    for unit in other:
        if unit.name not in ("OrzA3", "KzerZaA2"):
            continue
        mode = getattr(unit.obj, "mode", None)
        if mode == "returning":
            returning += 1
        elif mode != "boarded":
            active += 1
    return [
        *turn_readiness(ship),
        charge,
        _number(ship, "_pending_shield_energy") / 50.0,
        _number(ship, "entry_frames_left") / const.FPS,
        _number(ship, "teleport_frames_left") / const.FPS,
        active / 8.0,
        returning / 8.0,
    ]


def _consider_omitted_attack(values, observed, viewer, position, velocity, rotation):
    """Keep the earliest off-slot laser or predicted coasting contact.

    Shots and marines use circular bounds and the current wrapped path.
    A fighter may fire remotely, even during recovery.
    """
    obj = observed.obj
    if observed.name != "KzerZaA2" and getattr(obj, "mode", None) in ("returning", "boarded"):
        return
    dx, dy = wrapped_delta(position, observed.position)
    if observed.name in ("KzerZaA2", "ChmmrSatellite"):
        delay = _unit_attack_delay(observed, viewer)
        if not delay:
            return
    else:
        crew, battery = _expected_contact_effects(obj, self_ship=None, enemy_ship=None)
        if crew >= 0 and battery >= 0 and observed.name not in ("OrzA3", "VuxA2", "MelnormeA2"):
            return
        vx = (observed.velocity[0] - velocity[0]) * const.SPEED_SCALE
        vy = (observed.velocity[1] - velocity[1]) * const.SPEED_SCALE
        reach = (max(_vector(viewer, "size")) + max(_vector(obj, "size"))) / 2
        outside = dx * dx + dy * dy - reach * reach
        frames = 0.0
        timer = _number(obj, "expiration_timer") if _object_expires(obj) else math.inf
        curve = SPEED_CURVES.get(observed.name)
        if curve and math.isfinite(timer):
            frames = coasting_contact(
                (dx, dy), observed.velocity, velocity, remaining_speeds(curve, timer), reach, timer
            )
            if frames is None:
                return
        elif outside > 0:
            closing = -(dx * vx + dy * vy)
            speed_squared = vx * vx + vy * vy
            discriminant = closing * closing - speed_squared * outside
            if closing <= 0 or discriminant < 0:
                return
            frames = outside / (closing + math.sqrt(discriminant))
        if math.isfinite(timer) and frames > collision_ticks(observed.name, timer):
            return
        delay = (1 + frames) / const.FPS
    previous = values[OMITTED_ATTACK_INDEX]
    if not previous or delay < previous:
        bearing = math.radians(_vector_angle(dx, dy) - rotation)
        values[OMITTED_ATTACK_INDEX:VISIBLE_PROGRESS_INDEX] = [delay, math.sin(bearing), math.cos(bearing)]


def _unit_attack_delay(observed, viewer):
    """Zero for inactive units. Otherwise (frames to board or fire + 1) / FPS."""
    obj = observed.obj
    if observed.name == "OrzA3" and getattr(obj, "mode", None) in ("launching", "outbound"):
        frames = 0
    elif observed.name == "KzerZaA2" and hasattr(obj, "frames_until_laser"):
        frames = obj.frames_until_laser(viewer)
    elif observed.name == "ChmmrSatellite":
        frames = _number(obj, "laser_timer")
    else:
        return 0.0
    return (1.0 + frames) / const.FPS if math.isfinite(frames) else 0.0


def _heading_home(obj) -> float:
    """Recovery is independent of whether a fighter can fire on the way."""

    recover = getattr(obj, "can_recover_with_parent", None)
    return _flag(callable(recover) and recover())


def _classify_object_slots(
    self_ship,
    enemy_ship,
    objects: tuple[_ObservedObject, ...],
) -> dict[str, list]:
    groups = {group_name: [] for group_name, _ in OBJECT_SLOT_GROUPS}
    for observed in objects:
        obj = observed.obj
        if not observed.has_position or not observed.alive:
            continue
        if obj is enemy_ship:
            groups["enemy_ship"].append(observed)
        elif obj is self_ship:
            continue
        elif observed.is_planet:
            groups["planet"].append(observed)
        elif observed.is_asteroid:
            groups["asteroid"].append(observed)
        elif observed.is_syreen_crew:
            groups["syreen_crew"].append(observed)
        elif observed.is_positional_ability:
            if _same_owner(observed.owner, self_ship):
                group_prefix = "friendly"
            elif _same_owner(observed.owner, enemy_ship):
                group_prefix = "enemy"
            else:
                group_prefix = "friendly" if _same_player(obj, self_ship) else "enemy"
            groups[f"{group_prefix}_{observed.action_group}"].append(observed)
    return groups


def _slot_order(item):
    observed, (dx, dy) = item
    return (
        dx * dx + dy * dy,
        observed.name or type(observed.obj).__name__,
        observed.player_sort,
        observed.position,
    )


def _nearest_objects(
    self_position: tuple[float, float],
    objects: list[_ObservedObject],
    count: int,
) -> list[tuple[_ObservedObject, list[float]]]:
    # Sort stably so equal keys keep world order. The encoder needs the
    # same wrapped displacement for bearings and relative speeds.
    nearby = [(obj, wrapped_delta(self_position, obj.position)) for obj in objects]
    if len(nearby) > 1:
        nearby.sort(key=_slot_order)
        del nearby[count:]
    return nearby


def _encode_object_slot(
    observed: _ObservedObject,
    delta: list[float],
    self_velocity: tuple[float, float],
    self_rotation: float,
    axes: tuple[tuple[float, float], tuple[float, float]],
    velocity_scale: float,
    own: tuple[float, float, float, float, float],
) -> list[float]:
    dx, dy = delta
    distance = math.hypot(dx, dy)
    relative_bearing = math.radians(
        (_vector_angle(dx, dy) - self_rotation) % 360.0
    )
    object_velocity = observed.velocity
    relative_velocity = (
        object_velocity[0] - self_velocity[0],
        object_velocity[1] - self_velocity[1],
    )
    # Ship-local components make steering effects direct: positive values mean
    # forward and right relative to the observing ship. Line-of-sight components
    # make interception direct: closing is positive toward the ship and lateral
    # is positive in the direction of increasing clockwise bearing.
    forward_unit, right_unit = axes
    relative_forward_velocity = _dot(relative_velocity, forward_unit)
    relative_right_velocity = _dot(relative_velocity, right_unit)
    if distance > 0.0:
        radial_unit = (dx / distance, dy / distance)
        clockwise_tangent_unit = (-radial_unit[1], radial_unit[0])
        relative_closing_speed = -_dot(relative_velocity, radial_unit)
        relative_lateral_velocity = _dot(
            relative_velocity,
            clockwise_tangent_unit,
        )
    else:
        relative_closing_speed = 0.0
        relative_lateral_velocity = 0.0
    expiry, timer, crew, battery, hit_points = own
    return [
        1.0,
        expiry,
        timer,
        math.sin(relative_bearing),
        math.cos(relative_bearing),
        5.0 if distance <= 0 else min(5.0, 100.0 / distance),
        relative_forward_velocity / velocity_scale,
        relative_right_velocity / velocity_scale,
        relative_closing_speed / velocity_scale,
        relative_lateral_velocity / velocity_scale,
        crew,
        battery,
        hit_points,
    ]


def _object_slot_own(obj) -> tuple[float, float, float, float, float]:
    """An object slot's values that don't depend on the viewer: expiry flag,
    time left, crew and battery effects of contact, and crew aboard."""

    expires = _object_expires(obj)
    # The contact effects are the object's own, whoever touches it.
    crew_effect, battery_effect = _expected_contact_effects(obj, self_ship=None, enemy_ship=None)
    return (
        _flag(expires),
        _remaining_timer_value(obj) if expires else 5.0,
        crew_effect / 10.0,
        battery_effect / 10.0,
        _number(obj, "current_hp", 0.0) / 50.0,
    )


def _is_vector(value) -> bool:
    # Avoid the abstract base class check for the game's usual lists and tuples.
    return (type(value) is list or type(value) is tuple or isinstance(value, Sequence)) and len(value) >= 2


def _has_position(obj) -> bool:
    return _is_vector(getattr(obj, "position", None))


def _object_alive(obj) -> bool:
    return bool(getattr(obj, "currently_alive", True)) and _number(obj, "current_hp", 1.0) > 0


def _is_planet(obj) -> bool:
    return hasattr(obj, "gravity") and hasattr(obj, "diameter") and not _is_asteroid(obj)


def _is_asteroid(obj) -> bool:
    return getattr(obj, "name", None) == "Asteroid"


def _is_syreen_crew(obj) -> bool:
    return getattr(obj, "name", None) == "SyreenCrew"


def _is_positional_ability(obj) -> bool:
    return getattr(obj, "parent", None) is not None or getattr(obj, "type", None) in {
        "projectile",
        "special_object",
        "laser",
        "area",
    }


def _observed_velocity(obj) -> tuple[float, float]:
    """Return frame displacement for satellites and runtime velocity otherwise."""
    if getattr(obj, "name", None) != "ChmmrSatellite":
        return _vector(obj, "velocity")

    position = getattr(obj, "position", None)
    previous_position = getattr(obj, "previous_position", None)
    if not (
        isinstance(position, Sequence)
        and len(position) >= 2
        and isinstance(previous_position, Sequence)
        and len(previous_position) >= 2
    ):
        return 0.0, 0.0

    displacement = wrapped_delta(
        (_finite_float(previous_position[0]), _finite_float(previous_position[1])),
        (_finite_float(position[0]), _finite_float(position[1])),
    )
    speed_scale = _finite_float(const.SPEED_SCALE)
    if speed_scale == 0.0:
        return 0.0, 0.0
    return displacement[0] / speed_scale, displacement[1] / speed_scale


def _is_a1_object(obj) -> bool:
    action_number = getattr(obj, "action_number", None)
    if action_number is not None:
        return action_number == 1
    name = str(getattr(obj, "name", ""))
    return name.endswith("A1")


def _root_owner(obj):
    parent = getattr(obj, "parent", None)
    seen = set()
    while parent is not None and id(parent) not in seen:
        seen.add(id(parent))
        grandparent = getattr(parent, "parent", None)
        if grandparent is None:
            return parent
        parent = grandparent
    return parent


def _same_owner(owner, ship) -> bool:
    return owner is ship


def _same_player(obj, ship) -> bool:
    obj_player = getattr(obj, "player", None)
    ship_player = getattr(ship, "player", None)
    return obj_player is not None and obj_player == ship_player


def _distance_squared(from_obj, to_obj) -> float:
    dx, dy = wrapped_delta(_vector(from_obj, "position"), _vector(to_obj, "position"))
    return dx * dx + dy * dy


def _vector_angle(dx: float, dy: float) -> float:
    if dx == 0 and dy == 0:
        return 0.0
    return math.degrees(math.atan2(dx, -dy)) % 360.0


def _ship_axes(
    rotation_radians: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    return (
        (math.sin(rotation_radians), -math.cos(rotation_radians)),
        (math.cos(rotation_radians), math.sin(rotation_radians)),
    )


def _velocity_scale() -> float:
    scale = float(const.SPEED_LIMIT)
    return scale if scale > 0.0 else 1.0


def _opponent_bearing_components(
    ship,
    opponent,
    ship_rotation: float,
) -> tuple[float, float]:
    if not _has_position(ship) or not _has_position(opponent):
        return 0.0, 0.0
    dx, dy = wrapped_delta(
        _vector(ship, "position"),
        _vector(opponent, "position"),
    )
    if dx == 0.0 and dy == 0.0:
        return 0.0, 0.0
    bearing = math.radians((_vector_angle(dx, dy) - ship_rotation) % 360.0)
    return math.sin(bearing), math.cos(bearing)


def _dot(left: tuple[float, float], right: tuple[float, float]) -> float:
    return left[0] * right[0] + left[1] * right[1]


def _object_expires(obj) -> bool:
    timer = getattr(obj, "expiration_timer", None)
    return bool(getattr(obj, "can_expire", False)) and _is_finite_number(timer)


def _remaining_timer_value(obj) -> float:
    return max(0.0, _finite_float(getattr(obj, "expiration_timer", 0.0))) / const.FPS


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _expected_contact_effects(obj, *, self_ship, enemy_ship) -> tuple[float, float]:
    if _is_syreen_crew(obj):
        return 1.0, 0.0
    crew_effect = -max(0.0, _number(obj, "current_damage"))
    battery_effect = 0.0
    drain = getattr(obj, "drain", None)
    if _is_finite_number(drain):
        battery_effect -= max(0.0, float(drain))
    battery_gain = getattr(obj, "battery_gain", getattr(obj, "energy_gain", None))
    if _is_finite_number(battery_gain):
        battery_effect += float(battery_gain)
    return crew_effect, battery_effect


def _owned_live_count(objects: tuple, ship, name: str, predicate=None) -> float:
    count = 0
    for obj in objects:
        if getattr(obj, "name", None) != name or not _object_alive(obj):
            continue
        if not _same_owner(_root_owner(obj), ship):
            continue
        if predicate is not None and not predicate(obj):
            continue
        count += 1
    return float(count)


def _number(obj, attribute: str, default: float = 0.0) -> float:
    value = getattr(obj, attribute, default)
    if type(value) is float:
        return value if math.isfinite(value) else float(default)
    if type(value) is int or isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return float(default)


def _vector(obj, attribute: str) -> tuple[float, float]:
    value = getattr(obj, attribute, (0.0, 0.0))
    if not _is_vector(value):
        return 0.0, 0.0
    x, y = value[0], value[1]
    if type(x) is float and type(y) is float and math.isfinite(x) and math.isfinite(y):
        return x, y
    return _finite_float(x), _finite_float(y)


def _finite_float(value) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return 0.0


def _rotation_degrees(ship) -> float:
    rotation = getattr(ship, "rotation", None)
    if isinstance(rotation, (int, float)) and math.isfinite(rotation):
        return float(rotation)
    return _number(ship, "heading") * const.TURN_ANGLE


def _flag(value) -> float:
    return 1.0 if value else 0.0


def _control_held(ship, control_name: str) -> bool:
    return bool(getattr(ship, _CONTROL_ATTRIBUTES[control_name], False))


def _repeat_countdown(ship, control_name: str, *, frame_id: int | None) -> float:
    if not _control_held(ship, control_name):
        return 0.0
    newly_pressed = getattr(ship, "newly_pressed_controls", set())
    if control_name in newly_pressed:
        return 0.0
    pressed_frames = getattr(ship, "input_pressed_frames", {})
    pressed_frame = pressed_frames.get(control_name) if pressed_frames else None
    if frame_id is None or pressed_frame is None:
        return 0.0
    elapsed = max(0, int(frame_id) - int(pressed_frame))
    return float(max(0, const.input_repeat_delay_for(ship) - elapsed))


def _is_androsynth_blazer(ship) -> bool:
    return getattr(ship, "name", None) == "Androsynth" and getattr(ship, "form", None) == "A2"


def _is_mmrnmrhm_alternate_form(ship) -> bool:
    return getattr(ship, "name", None) == "Mmrnmrhm" and getattr(ship, "form", None) == "YWing"


def _damage_shield_active(ship) -> bool:
    shield = getattr(ship, "_active_damage_shield", None)
    return bool(
        shield is not None
        and getattr(shield, "currently_alive", False)
        and getattr(shield, "blocks_damage", False)
    )


def _a2_timer_observation(ship) -> float:
    if getattr(ship, "name", None) == "Utwig":
        return _number(ship, "_shield_drain_timer")
    return _number(ship, "action2_timer")


def _cloak_transition_direction(ship) -> int:
    direction = getattr(ship, "fade_direction", 0)
    if not isinstance(direction, (int, float)) or not math.isfinite(direction):
        return 0
    if direction < 0:
        return -1
    if direction > 0:
        return 1
    return 0


def _orz_turret_relative_angle(ship) -> tuple[float, float]:
    if getattr(ship, "name", None) != "Orz":
        return 0.0, 0.0
    turret_heading = getattr(ship, "turret_heading", None)
    if not isinstance(turret_heading, (int, float)) or not math.isfinite(turret_heading):
        turret = getattr(ship, "turret", None)
        turret_heading = getattr(turret, "absolute_heading", None)
    if not isinstance(turret_heading, (int, float)) or not math.isfinite(turret_heading):
        return 0.0, 0.0
    # The turret heading counts ship directions, like the hull heading.
    turret_degrees = float(turret_heading) * const.TURN_ANGLE
    relative = math.radians((turret_degrees - _rotation_degrees(ship)) % 360.0)
    return math.sin(relative), math.cos(relative)


def _boarded_marines_on_opponent(ship, opponent) -> float:
    marines = getattr(opponent, "boarded_marines", ())
    if marines is None:
        return 0.0
    count = 0
    for marine in marines:
        if getattr(marine, "parent", None) is ship and getattr(marine, "currently_alive", True):
            count += 1
    return float(count)


def _validate_observation(values: list[float]) -> None:
    if len(values) != OBSERVATION_INPUT_SIZE:
        raise RuntimeError(f"observation must contain {OBSERVATION_INPUT_SIZE} values")
    for value in values:
        if not math.isfinite(value) or value < -_FLOAT32_MAX or value > _FLOAT32_MAX:
            raise RuntimeError("observation contains values not representable as float32")
