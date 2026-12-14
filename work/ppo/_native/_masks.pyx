"""Private small-frame collision index. Buckets and responses stay in Python."""

from libc.math cimport floor
from libc.stdint cimport int64_t, uint64_t, UINT64_MAX
from src import const
from src.Battle import collision_spatial_index as grid, collisions

include "wrapped.pxi"


cdef double arena = const.ARENA_SIZE
cdef double step = grid._AXIS_STEP
cdef int cells = grid._AXIS_COUNT
cdef uint64_t one = 1
# Keep the range comparisons in C too. A large Python int boxes both indices.
cdef double index_limit = 2.0**52


cdef inline uint64_t axis_mask(double low, double high) except? 0:
    if not 1 <= cells <= 63:
        raise ValueError("Unsupported mask width")
    cdef double a = floor(low / step)
    cdef double b = floor(high / step)
    # Limit both casts and their difference. Python can handle arbitrary indices.
    if not (-index_limit <= a <= b <= index_limit):
        return grid._axis_mask(low, high)
    cdef int64_t first = <int64_t>a
    cdef int64_t count = <int64_t>b - first + 1
    if count >= cells:
        return (one << cells) - one
    # Cython's signed modulo gives the nonnegative Python remainder.
    cdef int start = <int>(first % cells)
    cdef int tail = cells - start
    if count <= tail:
        return ((one << count) - one) << start
    # Neither range crosses the word boundary, even for a start at bit 62.
    return (((one << tail) - one) << start) | ((one << (count - tail)) - one)


cdef struct Membership:
    uint64_t columns
    uint64_t rows


cdef inline Membership swept_cell_masks(obj) except *:
    previous = grid.sweep_previous_position(obj)
    current = obj.position
    cdef double x = previous[0], y = previous[1]
    cdef double end_x = x + axis(x, current[0], arena)
    cdef double end_y = y + axis(y, current[1], arena)
    cdef double ex, ey
    ex, ey = grid.collision_extents(obj)
    if x > end_x:
        x, end_x = end_x, x
    if y > end_y:
        y, end_y = end_y, y
    return Membership(axis_mask(x - ex, end_x + ex), axis_mask(y - ey, end_y + ey))


cdef class Body:
    cdef readonly object obj
    cdef Membership mask
    cdef bint intangible

    def __init__(self, obj):
        self.obj = obj
        self.intangible = collisions._is_intangible(obj)
        if self.intangible:
            self.mask = Membership(UINT64_MAX, UINT64_MAX)
        else:
            self.mask = swept_cell_masks(obj)

    @property
    def columns(self):
        if self.intangible:
            return -1
        return self.mask.columns

    @property
    def rows(self):
        if self.intangible:
            return -1
        return self.mask.rows


class PhysicalCellMasks:
    @classmethod
    def from_groups(cls, groups, categories):
        # Let the existing caller choose the bucket index on unsupported layouts.
        if not 1 <= cells <= 63 or grid._AXIS_COUNT != cells or grid._AXIS_STEP != step:
            return None
        cdef dict bodies = {}
        for name, objects in groups.items():
            for obj in objects:
                identity = id(obj)
                position = getattr(obj, "position", None)
                if name not in categories.get(identity, ()) or position is None or len(position) < 2:
                    return None
                if identity not in bodies:
                    bodies[identity] = Body(obj)
        index = cls()
        index.bodies = bodies
        return index

    def update(self, obj):
        cdef Body body = self.bodies.get(id(obj))
        if body is None or body.intangible:
            return False
        cdef Membership old = body.mask
        body.mask = swept_cell_masks(obj)
        return old.columns != body.mask.columns or old.rows != body.mask.rows


def dispatch_masked_pairs(phase, groups, context, index):
    cdef bint unique = phase.unique_pairs
    cdef bint stop = not unique and phase.stop_after_handled
    cdef list outer = groups[phase.first_group]
    cdef list inner = outer if unique else groups[phase.second_group]
    cdef Py_ssize_t i, j
    cdef Body first, second
    active = phase.first_is_active
    for i in range(len(outer)):
        first = outer[i]
        if active and not active(first.obj):
            continue
        for j in range(i + 1 if unique else 0, len(inner)):
            second = inner[j]
            # Both objects are shared across phases and duplicate references.
            # Read both masks again after every Python response.
            if first.mask.columns & second.mask.columns and first.mask.rows & second.mask.rows:
                outcome, _ = collisions._dispatch_and_refresh(first.obj, second.obj, context, index)
                if outcome.handled and stop:
                    break
