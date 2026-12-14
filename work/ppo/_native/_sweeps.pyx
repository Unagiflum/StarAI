"""Private float64 experiment for first swept contact. No state survives a pair."""

from builtins import round as pixel_round
from src import const
from src.Battle import collision_geometry as geometry

include "wrapped.pxi"


cdef inline double wrap(double value, double size) except -1:
    # Python's remainder for a positive divisor also canonicalizes negative zero.
    cdef double result = value % size
    return result if result != 0.0 else 0.0


def swept_overlap_positions(obj, other):
    a = geometry.sweep_previous_position(obj)
    b = geometry.sweep_previous_position(other)
    da = geometry.wrapped_delta(a, obj.position)
    db = geometry.wrapped_delta(b, other.position)
    cdef double dax = da[0], day = da[1], dbx = db[0], dby = db[1]
    cdef double length = distance(dax - dbx, day - dby)
    if length <= 0 or not geometry.swept_paths_can_overlap(obj, other, a, b, da, db):
        return None, None

    cdef Py_ssize_t steps = max(1, math.ceil(length / geometry.sweep_step_size(obj, other)))
    cdef double size = const.ARENA_SIZE
    cdef double ax = a[0], ay = a[1], bx = b[0], by = b[1]
    cdef double reach = geometry.radius(obj) + geometry.radius(other)
    first = geometry.get_collision_mask(obj)
    second = geometry.get_collision_mask(other)
    cdef bint masked = first is not None and second is not None
    cdef double aw = 0, ah = 0, bw = 0, bh = 0
    if masked:
        # Only two masks permit the second, diagonal-radius test.
        reach = max(reach, geometry.mask_radius(obj) + geometry.mask_radius(other))
        aw, ah = geometry.collision_mask_size(obj, first)
        bw, bh = geometry.collision_mask_size(other, second)

    cdef Py_ssize_t step
    cdef double t, x, y, u, v, dx, dy
    for step in range(steps):
        t = (step + 1) / <double>steps
        x = wrap(ax + dax * t, size)
        y = wrap(ay + day * t, size)
        u = wrap(bx + dbx * t, size)
        v = wrap(by + dby * t, size)
        dx = axis(u, x, size)
        dy = axis(v, y, size)
        if fabs(dx) >= reach or fabs(dy) >= reach or distance(dx, dy) >= reach:
            continue
        if masked:
            offset = (pixel_round(-dx + aw / 2 - bw / 2), pixel_round(-dy + ah / 2 - bh / 2))
            if first.overlap(second, offset) is None:
                continue
        return [x, y], [u, v]
    return None, None
