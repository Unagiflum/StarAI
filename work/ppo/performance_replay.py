"""Opt-in fight diagnostics. Import in the private environment only."""

from contextlib import contextmanager
from dataclasses import fields
from unittest.mock import patch

from src.Battle import collisions, computer_control
from src.training import observation, original
from src.training.baseline import arena
from work.ppo.performance_inputs import identity


TRACE_FRAMES = 32
STATE_FIELDS = ("player", "position", "previous_position", "velocity", "heading", "animation_frame",
                "current_hp", "current_energy", "currently_alive", "entry_frames_left", "limpets_attached")


class Occurrences:
    """Number objects on first sight and retain them to prevent ID reuse."""

    def __init__(self):
        self.seen = {}

    def ref(self, obj):
        if obj is None:
            return None
        key = id(obj)
        if key not in self.seen:
            self.seen[key] = (obj, len(self.seen))
        return [self.seen[key][1], type(obj).__name__, getattr(obj, "name", None)]

    def value(self, obj):
        if obj is None or isinstance(obj, (str, int, bool, float)):
            return obj
        if isinstance(obj, (tuple, list)):
            return [self.value(item) for item in obj]
        if isinstance(obj, dict):
            return {key: self.value(item) for key, item in obj.items()}
        return self.ref(obj)

    def state(self, obj):
        return dict(ref=self.ref(obj), parent=self.ref(getattr(obj, "parent", None)),
                    **{key: self.value(getattr(obj, key)) for key in STATE_FIELDS if hasattr(obj, key)})

    def event(self, event):
        return {f.name: self.value(getattr(event, f.name)) for f in fields(event)}


def rng_state(rng):
    """Hash the actual state without advancing either kind of generator."""
    return identity(rng.getstate() if hasattr(rng, "getstate") else rng.bit_generator.state)


@contextmanager
def trace_frames(limit=TRACE_FRAMES, *, marker_counts=None):
    """Record full state by default. For effects comparisons count thrust markers separately."""
    from src.Objects.object import ThrustMarker

    refs = Occurrences()
    rows, contacts = [], []
    raw, controls = {}, {}
    run = arena.run_match
    guard = computer_control.guard_computer_controls
    dispatch = collisions._dispatch_collision_pair
    laser_hit = collisions.responses.resolve_laser_hit
    area_hit = collisions.AREA_TARGET_REGISTRY.apply_damage

    def observe(function):
        def capture(ship, enemy, **kwargs):
            values = function(ship, enemy, **kwargs)
            raw[str(ship.player)] = list(map(float, values))
            return values
        return capture

    def guarded(action, ship, enemy):
        result = guard(action, ship, enemy)
        controls[str(ship.player)] = dict(chosen=action.mask, applied=result.mask)
        return result

    def physical(first, second, *args, **kwargs):
        outcome = dispatch(first, second, *args, **kwargs)
        if outcome.handled:
            contacts.append([outcome.name, refs.ref(first), refs.ref(second)])
        return outcome

    def impact(kind, function):
        def record(first, second, *args, **kwargs):
            contacts.append([kind, refs.ref(first), refs.ref(second)])
            return function(first, second, *args, **kwargs)
        return record

    def traced(match, *, on_step, controllers, **kwargs):
        last_event = 0
        seen_contact = False

        def step(sim):
            nonlocal last_event, seen_contact
            on_step(sim)
            events = sim.training_event_ledger.events
            if sim.frame_id <= limit or (contacts and not seen_contact):
                rng = {"battle": rng_state(sim.rng)}
                for side, pilot in controllers.items():
                    stream = pilot.random if isinstance(pilot, original.OriginalController) else pilot.rng
                    rng[str(side)] = rng_state(stream)
                objects = sim.world
                if marker_counts is not None:
                    # Omit only decorative markers, before numbering gameplay objects.
                    objects = [obj for obj in sim.world if type(obj) is not ThrustMarker]
                    marker_counts.append(len(sim.world) - len(objects))
                rows.append(dict(
                    frame=sim.frame_id, raw=raw.copy(),
                    visible_progress={k: v[observation.VISIBLE_PROGRESS_INDEX:] for k, v in raw.items()},
                    controls=controls.copy(), state=[refs.state(obj) for obj in objects],
                    contacts=contacts.copy(), ledger=[refs.event(e) for e in events[last_event:]], rng=rng,
                ))
                seen_contact |= bool(contacts)
            last_event = len(events)
            raw.clear()
            controls.clear()
            contacts.clear()

        return run(match, on_step=step, controllers=controllers, **kwargs)

    with (
        patch.object(arena, "run_match", traced),
        patch.object(observation, "pilot_observation", observe(observation.pilot_observation)),
        patch.object(original, "encode_observation", observe(original.encode_observation)),
        patch.object(computer_control, "guard_computer_controls", guarded),
        patch.object(collisions, "_dispatch_collision_pair", physical),
        patch.object(collisions.responses, "resolve_laser_hit", impact("laser", laser_hit)),
        patch.object(collisions.AREA_TARGET_REGISTRY, "apply_damage", impact("area", area_hit)),
    ):
        yield rows


def difference(left, right, path=""):
    """Return a single precise difference, including signed zero and missing elements."""
    if type(left) is type(right):
        if isinstance(left, dict):
            for key in dict.fromkeys([*left, *right]):
                name = f"{path}.{key}" if path else str(key)
                if key not in left or key not in right:
                    return dict(field=name, missing="expected" if key not in left else "actual")
                delta = difference(left[key], right[key], name)
                if delta:
                    return delta
            return None
        if isinstance(left, list):
            for i, (a, b) in enumerate(zip(left, right)):
                delta = difference(a, b, f"{path}[{i}]")
                if delta:
                    return delta
            return difference(len(left), len(right), f"{path}.length")
        if (left.hex() == right.hex() if isinstance(left, float) else left == right):
            return None
    return dict(field=path, expected=left, actual=right)


def first_difference(expected, actual):
    for i, (left, right) in enumerate(zip(expected, actual)):
        if identity(left) == identity(right):
            continue
        for a, b in zip(left.get("trace", []), right.get("trace", [])):
            delta = difference(a, b)
            if delta:
                return dict(job=i, frame=a["frame"], **delta)
        return dict(job=i, frame=None, **difference(left, right))
    if len(expected) != len(actual):
        return dict(job=min(len(expected), len(actual)), frame=None, field="job count",
                    expected=len(expected), actual=len(actual))
