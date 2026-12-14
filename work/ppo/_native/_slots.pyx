"""Private float64 slot experiment. All inputs have already passed the viewer filter."""

import numpy as np
from src.const import ARENA_SIZE
from src.training import observation as obs
from src.training.contracts import (
    CONTEXT_OFFSET, HEADING_HOME_INDEX, OBJECT_SLOT_GROUPS, OBJECT_SLOT_OFFSET,
    OBJECT_SLOT_SIZE, OMITTED_ATTACK_INDEX, READINESS_INDEX, UNIT_ATTACK_DELAY_INDEX,
)

include "wrapped.pxi"

if OBJECT_SLOT_SIZE != 13:
    raise ImportError("Expected thirteen fields per object slot")


def nearest(position, objects, count):
    """Keep the full stable key and use the same deltas in the projection."""
    cdef double x = position[0], y = position[1], size = ARENA_SIZE
    cdef list nearby = []
    for item in objects:
        point = item.position
        nearby.append((item, (axis(x, point[0], size), axis(y, point[1], size))))
    if len(nearby) > 1:
        nearby.sort(key=obs._slot_order)
        del nearby[count:]
    return nearby


def project(list rows, velocity, double rotation, axes, double scale):
    """Pack occupied rows into a new contiguous block, including the empty slots."""
    result = np.zeros(CONTEXT_OFFSET - OBJECT_SLOT_OFFSET, dtype=np.float64)
    cdef double[::1] out = result
    cdef double vx = velocity[0], vy = velocity[1]
    cdef double fx = axes[0][0], fy = axes[0][1], rx = axes[1][0], ry = axes[1][1]
    cdef double dx, dy, length, angle, bearing, u, v, nx, ny
    cdef Py_ssize_t i
    for i, delta, speed, own in rows:
        if i < 0 or i > out.shape[0] - 13 or i % 13:
            raise ValueError("Invalid observation slot offset")
        dx, dy = delta
        length = distance(dx, dy)
        # Match Python's two separate angle reductions, including negative bearings.
        angle = 0.0 if dx == 0 and dy == 0 else math.degrees(math.atan2(dx, -dy)) % 360.0
        bearing = math.radians((angle - rotation) % 360.0)
        u = <double>speed[0] - vx
        v = <double>speed[1] - vy
        out[i] = 1.0
        out[i+1] = own[0]
        out[i+2] = own[1]
        out[i+3] = math.sin(bearing)
        out[i+4] = math.cos(bearing)
        out[i+5] = 5.0 if length <= 0 else min(5.0, 100.0 / length)
        out[i+6] = (u * fx + v * fy) / scale
        out[i+7] = (u * rx + v * ry) / scale
        if length > 0:
            nx, ny = dx / length, dy / length
            out[i+8] = -(u * nx + v * ny) / scale
            out[i+9] = (u * -ny + v * nx) / scale
        out[i+10] = own[2]
        out[i+11] = own[3]
        out[i+12] = own[4]
    return result


def export_rows(list rows, const double[::1] out not None, list values):
    """Leave the existing zeroes alone. Reuse the viewer-independent Python floats."""
    cdef Py_ssize_t i, start = OBJECT_SLOT_OFFSET
    if out.shape[0] != CONTEXT_OFFSET - start or len(values) < CONTEXT_OFFSET:
        raise ValueError("Invalid observation block size")
    for i, _, _, own in rows:
        if i < 0 or i > out.shape[0] - 13 or i % 13:
            raise ValueError("Invalid observation slot offset")
        values[start+i:start+i+13] = [
            1.0, own[0], own[1], out[i+3], out[i+4], out[i+5], out[i+6],
            out[i+7], out[i+8], out[i+9], own[2], own[3], own[4],
        ]


def write_object_slots(viewer, enemy, context, list values):
    groups = obs._classify_object_slots(viewer, enemy, context.observed_objects)
    values[READINESS_INDEX:OMITTED_ATTACK_INDEX] = (
        obs._readiness_inputs(viewer, groups["friendly_a1"], groups["friendly_non_a1"])
        + obs._readiness_inputs(enemy, groups["enemy_a1"], groups["enemy_non_a1"])
    )
    position = obs._vector(viewer, "position")
    velocity = obs._vector(viewer, "velocity")
    rotation = obs._rotation_degrees(viewer)
    axes = obs._ship_axes(math.radians(rotation))
    scale = obs._velocity_scale()
    shared = context.shared
    rows = []
    offset = 0
    for name, count in OBJECT_SLOT_GROUPS:
        start = offset
        offset += count * OBJECT_SLOT_SIZE
        group = groups[name]
        if not group:
            continue
        selected = nearest(position, group, count)
        if name in ("enemy_a1", "enemy_non_a1") and len(group) > count:
            shown = {id(o) for o, _ in selected}
            for other in group:
                if id(other) not in shown:
                    obs._consider_omitted_attack(values, other, viewer, position, velocity, rotation)
        home = HEADING_HOME_INDEX.get(name)
        for index, (item, delta) in enumerate(selected):
            if name == "enemy_non_a1":
                values[UNIT_ATTACK_DELAY_INDEX + index] = obs._unit_attack_delay(item, viewer)
            if home is not None:
                values[home + index] = obs._heading_home(item.obj)
            key = id(item.obj)
            own = shared.get(key)
            if own is None:
                own = shared[key] = obs._object_slot_own(item.obj)
            rows.append((start, delta, item.velocity, own))
            start += OBJECT_SLOT_SIZE
    export_rows(rows, project(rows, velocity, rotation, axes, scale), values)
