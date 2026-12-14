"""Numerical checks for phase 14. Import after selecting private data and game modules."""

import hashlib
import math
from types import SimpleNamespace

import numpy as np

from src import const
from src.Objects.object import PlayerObject
from src.training import contracts as c
from work.ppo.performance_geometry import errors
from work.ppo.performance_projection import Arrays, rank

# (input and final storage, arithmetic and pre-storage results)
MODES = {"double": (np.float64, np.float64), "mixed": (np.float32, np.float64),
         "single": (np.float32, np.float32)}
MOTION = ("x", "y", "vx", "vy", "gravity_before", "gravity_after")
LIMITS = (0.01, 0.01, 0.001, 0.001, 0, 0)
TICKS = 4800


def checksum(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


class Buffer:
    """The same typed loop for all three modes, including a separate mixed output cast."""

    def __init__(self, extension, mode, count, *, motion=False):
        storage, arithmetic = MODES[mode]
        kernel = extension.move if motion else extension.project
        names = {np.float64: "double", np.float32: "float"}
        self.kernel = kernel[names[storage], names[arithmetic]]
        self.args = (const.ARENA_SIZE, const.GRAVITY_RANGE, const.SPEED_SCALE) if motion else ()
        self.inputs = np.empty((count, 8 if motion else 17), storage)
        self.raw = np.empty((count, 6 if motion else c.OBJECT_SLOT_SIZE), arithmetic)
        self.stored = self.raw if arithmetic == storage else np.empty(self.raw.shape, storage)

    def compute(self, n):
        self.kernel(self.inputs[:n], self.raw[:n], *self.args)
        if self.raw is not self.stored:
            np.copyto(self.stored[:n], self.raw[:n])
        return self.stored[:n]


class Projection(Arrays):
    """Reuse phase 13 ranking, list preparation and export, packing viewer data with each row."""

    def __init__(self, extension, mode):
        self.buffer = Buffer(extension, mode, c.OBJECT_SLOT_COUNT)

    def pack(self, ranked, velocity, rotation, axes, scale):
        viewer = (*velocity, rotation, *axes[0], *axes[1], scale)
        i = 0
        for _, selected in ranked:
            for item, delta in selected:
                self.buffer.inputs[i] = (*delta, *item.velocity, *item.own, *viewer)
                i += 1
        return self.buffer.inputs[:i]

    def write(self, values, *args):
        rows = self.pack(*args)
        self.export(values, args[0], rows, self.buffer.compute(len(rows)))

    def slot(self, item, delta, velocity, rotation, axes, scale, own):
        """Untimed flight adapter. Leave real selection, timing and history in Python."""
        self.buffer.inputs[0] = (*delta, *item.velocity, *own, *velocity, rotation, *axes[0], *axes[1], scale)
        return self.buffer.compute(1)[0].tolist()


def compare(a, b, labels, *, motion=False, standardized=False):
    """Measure signed error in double, retaining small differences near a seam."""
    left, right = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if (left.ndim != 2 or left.shape != right.shape or not len(left) or left.shape[1] != len(labels)
            or not np.isfinite(left).all() or not np.isfinite(right).all()):
        raise ValueError("Non-finite or malformed comparison")
    diff = right - left
    if motion:
        xy = diff[:, :2]
        xy[xy > const.ARENA_SIZE / 2] -= const.ARENA_SIZE
        xy[xy < -const.ARENA_SIZE / 2] += const.ARENA_SIZE
        violations = np.abs(diff) > LIMITS
    else:
        violations = np.abs(diff) > 1e-5 + 1e-5 * np.abs(left)
        if tuple(labels) == c.OBJECT_SLOT_FIELDS:
            violations[:, :2] = diff[:, :2] != 0

    def first(mask):
        if not mask.any():
            return None
        i, j = map(int, np.unravel_index(mask.argmax(), mask.shape))
        return dict(row=i, field=labels[j], reference=float(left[i, j]), actual=float(right[i, j]))

    zero = np.zeros(len(left))
    fields = {name: errors(zero, d) for name, d in zip(labels, diff.T, strict=True)}
    if not standardized and tuple(labels) == c.OBJECT_SLOT_FIELDS:
        # Only the original sine and cosine encode a direction. Per-field
        # standardization shifts and scales them independently.
        angle = np.arctan2(right[:, 3], right[:, 4]) - np.arctan2(left[:, 3], left[:, 4])
        fields["radians"] = errors(zero, np.arctan2(np.sin(angle), np.cos(angle)))
    return dict(rows=len(left), fields=fields,
                first=first(diff != 0), excess=int(violations.sum()), first_excess=first(violations),
                changed=int(np.count_nonzero(diff)), digest=checksum(np.asarray(b)))


def slot_report(writer, samples, pilot):
    """Independently compare packed math, exported lists, standardization and trajectory casts."""
    reference = np.array([f[-1] for f in samples], np.float64)
    actual = np.array([writer.encode(f) for f in samples], np.float64)
    region = slice(c.OBJECT_SLOT_OFFSET, c.CONTEXT_OFFSET)
    width = c.OBJECT_SLOT_SIZE

    def slots(values):
        return values[:, region].reshape(-1, width)

    used = slots(reference)[:, 0] == 1
    fixed = np.ones(reference.shape, bool)
    fixed[:, region] = np.repeat(~used, width).reshape(len(samples), -1)
    if reference[fixed].tobytes() != actual[fixed].tobytes():
        raise ValueError("Empty slot or non-slot input changed")

    packed = np.concatenate([writer.pack(*rank(f, writer.nearest)).copy() for f in samples])
    if len(packed) != used.sum():
        raise ValueError("Changed slot count")
    expected = slots(reference)[used]
    stored = slots(actual)[used]
    if not np.array_equal(stored[:, :2], expected[:, :2]):
        raise ValueError("Changed presence or expiry flags")
    normalized = pilot.standardize(reference)
    projected = pilot.standardize(actual)
    if projected.dtype != np.float32 or not np.isfinite(projected).all():
        raise ValueError("Invalid standardized input")
    result = dict(stored=compare(expected, stored, c.OBJECT_SLOT_FIELDS),
                  standardized=compare(slots(normalized)[used], slots(projected)[used], c.OBJECT_SLOT_FIELDS,
                                       standardized=True),
                  recorded=compare(slots(normalized.astype(np.float16))[used],
                                   slots(projected.astype(np.float16))[used], c.OBJECT_SLOT_FIELDS,
                                   standardized=True),
                  full=checksum(actual), policy=checksum(projected), trajectory=checksum(projected.astype(np.float16)))
    return packed, expected, stored, result


def movement_input(body):
    planet = body.planet
    fields = (*planet.position, planet.diameter / 2, const.GRAVITY_MULTIPLIER * planet.gravity) if planet else (
        0.0, 0.0, -1.0, 0.0)
    return (*body.position, *body.velocity, *fields)


def branch(body):
    if not body.planet:
        return 0
    _, distance = body.distance_to(body.planet)
    if distance < body.planet.diameter / 2:
        return 1
    return 2 if distance > const.GRAVITY_RANGE else 3


def movement_step(body, move):
    before = branch(body)
    move(body)
    return (*body.position, *body.velocity, before, branch(body))


def integrate(rows, ticks):
    """Direct production control with no collisions, steering, or speed limit."""
    bodies = []
    for x, y, vx, vy, cx, cy, radius, force in rows:
        body = PlayerObject("probe", None, (1, 1), 1, 1)
        body.position, body.velocity = [x, y], [vx, vy]
        if radius >= 0:
            body.planet = SimpleNamespace(position=(cx, cy), diameter=radius * 2,
                                          gravity=force / const.GRAVITY_MULTIPLIER)
        bodies.append(body)
    return np.array([[movement_step(body, PlayerObject.apply_verlet) for body in bodies] for _ in range(ticks)])


def boundaries():
    # The original two-Chmmr placement at seed 533074, both sides of each
    # gravity threshold and the second evaluation after an initially free step.
    cx, cy = const.PLANET_POSITION
    outer = cx + const.GRAVITY_RANGE
    inner = cx + 100
    planet = (cx, cy, 100.0, 1.0)
    return [(4432.0, 3076.0, 0., 0., *planet),
            *((math.nextafter(x, direction), cy, 0., 0., *planet)
              for x in (outer, inner) for direction in (0., x, math.inf)),
            (outer + 1.00001, cy, -1., 0., *planet),
            (0.00001, const.ARENA_SIZE - 0.00001, -0.1, 0.1, *planet),
            (cx, cy, 0., -0., *planet)]


def drift(extension, mode):
    # Deliberately include displacement smaller than a float32 ULP at the far seam.
    rows = [(7999., 7000., 0.0001, -0.0002, 0., 0., -1., 0.),
            (7900., 0., 7.3, -3.1, 0., 0., -1., 0.),
            (4500., 4000., 0., math.sqrt(500.), 4000., 4000., 100., 1.)]
    expected = integrate(rows, TICKS)
    buf = Buffer(extension, mode, len(rows), motion=True)
    buf.inputs[:] = rows
    actual = np.empty_like(expected)
    for t in range(TICKS):
        actual[t] = buf.compute(len(rows))
        buf.inputs[:, :4] = buf.stored[:, :4]
    return [compare(expected[:, i], actual[:, i], MOTION, motion=True) for i in range(len(rows))]
