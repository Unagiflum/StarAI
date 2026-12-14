"""Private phase 13 slot calculations. Import only after configuring the worker."""

import math

import numpy as np

from src.training import contracts as c, observation as obs


def serial(rows, velocity, rotation, axes, scale, out):
    """Serial njit body. Keep the undecorated function usable in source tests."""
    vx, vy = velocity
    (fx, fy), (rx, ry) = axes
    for i in range(len(rows)):
        dx, dy = rows[i, 0], rows[i, 1]
        u, v = rows[i, 2] - vx, rows[i, 3] - vy
        length = math.hypot(dx, dy)
        angle = 0.0 if dx == 0 and dy == 0 else math.degrees(math.atan2(dx, -dy)) % 360.0
        bearing = math.radians((angle - rotation) % 360.0)
        out[i, 0] = 1.0
        out[i, 1] = rows[i, 4]
        out[i, 2] = rows[i, 5]
        out[i, 3] = math.sin(bearing)
        out[i, 4] = math.cos(bearing)
        out[i, 5] = 5.0 if length <= 0 else min(5.0, 100.0 / length)
        out[i, 6] = (u * fx + v * fy) / scale
        out[i, 7] = (u * rx + v * ry) / scale
        if length > 0:
            nx, ny = dx / length, dy / length
            out[i, 8] = -(u * nx + v * ny) / scale
            out[i, 9] = (u * -ny + v * nx) / scale
        else:
            out[i, 8] = out[i, 9] = 0.0
        out[i, 10] = rows[i, 6]
        out[i, 11] = rows[i, 7]
        out[i, 12] = rows[i, 8]


def vectorized(rows, velocity, rotation, axes, scale, out):
    """Use occupied rows only. Reuse result columns as scratch until their final write."""
    dx, dy, vx, vy, expiry, timer, crew, battery, hp = rows.T
    present, expires, remaining, sine, cosine, inverse, forward, right, closing, lateral, a, b, h = out.T
    length = np.hypot(dx, dy, out=present)
    zero = length == 0.0
    angle = np.arctan2(dx, -dy, out=expires)
    np.degrees(angle, out=angle)
    angle %= 360.0
    angle[zero] = 0.0
    angle -= rotation
    angle %= 360.0
    np.radians(angle, out=angle)
    np.sin(angle, out=sine)
    np.cos(angle, out=cosine)
    # A coincident point saturates inverse distance and has no radial velocity.
    length[zero] = 1.0
    np.divide(100.0, length, out=inverse)
    np.minimum(inverse, 5.0, out=inverse)
    nx = np.divide(dx, length, out=a)
    ny = np.divide(dy, length, out=b)
    u = np.subtract(vx, velocity[0], out=remaining)
    v = np.subtract(vy, velocity[1], out=h)
    (fx, fy), (rx, ry) = axes
    forward[:] = (u * fx + v * fy) / scale
    right[:] = (u * rx + v * ry) / scale
    closing[:] = -(u * nx + v * ny) / scale
    lateral[:] = (u * -ny + v * nx) / scale
    closing[zero] = lateral[zero] = 0.0
    present.fill(1.0)
    expires[:], remaining[:] = expiry, timer
    a[:], b[:], h[:] = crew, battery, hp


def rank(frame, nearest):
    position, velocity, rotation, groups, _ = frame
    selected = [(offset, nearest(position, group, limit)) for offset, limit, group in groups]
    return selected, velocity, rotation, obs._ship_axes(math.radians(rotation)), obs._velocity_scale()


class Python:
    nearest = staticmethod(obs._nearest_objects)

    def encode(self, frame):
        raw = frame[-1]
        values = [0.0] * len(raw)
        values[:c.OBJECT_SLOT_OFFSET] = raw[:c.OBJECT_SLOT_OFFSET]
        values[c.CONTEXT_OFFSET:] = raw[c.CONTEXT_OFFSET:]
        self.write(values, *rank(frame, self.nearest))
        return values

    def write(self, values, ranked, velocity, rotation, axes, scale):
        for offset, selected in ranked:
            i = c.OBJECT_SLOT_OFFSET + offset
            for item, delta in selected:
                values[i:i+c.OBJECT_SLOT_SIZE] = obs._encode_object_slot(
                    item, delta, velocity, rotation, axes, scale, item.own)
                i += c.OBJECT_SLOT_SIZE


class Packed(Python):
    def write(self, values, ranked, velocity, rotation, axes, scale):
        rows = self.pack(ranked)
        block = self.project(rows, velocity, rotation, axes, scale)
        self.export(values, ranked, rows, block)


class Cython(Packed):
    def __init__(self, extension):
        self.nearest = extension.nearest
        self.project = extension.project
        self.export_rows = extension.export_rows

    def pack(self, ranked):
        return [(offset + i * c.OBJECT_SLOT_SIZE, delta, item.velocity, item.own)
                for offset, selected in ranked for i, (item, delta) in enumerate(selected)]

    def export(self, values, ranked, rows, block):
        self.export_rows(rows, block, values)


class Arrays(Packed):
    """One pair of scratch buffers per worker. Only detached lists escape encode()."""

    def __init__(self, kernel):
        if c.OBJECT_SLOT_SIZE != 13:
            raise ValueError("Expected thirteen fields per slot")
        self.kernel = kernel
        self.inputs = np.empty((c.OBJECT_SLOT_COUNT, 9), dtype=np.float64)
        self.outputs = np.empty((c.OBJECT_SLOT_COUNT, c.OBJECT_SLOT_SIZE), dtype=np.float64)

    def pack(self, ranked):
        i = 0
        for _, selected in ranked:
            for item, (dx, dy) in selected:
                self.inputs[i] = (dx, dy, *item.velocity, *item.own)
                i += 1
        return self.inputs[:i]

    def project(self, rows, velocity, rotation, axes, scale):
        out = self.outputs[:len(rows)]
        if len(rows):
            self.kernel(rows, velocity, rotation, axes, scale, out)
        return out

    def export(self, values, ranked, rows, block):
        flat = block.ravel().tolist()
        cursor = 0
        for offset, selected in ranked:
            n = len(selected) * c.OBJECT_SLOT_SIZE
            start = c.OBJECT_SLOT_OFFSET + offset
            values[start:start+n] = flat[cursor:cursor+n]
            cursor += n
