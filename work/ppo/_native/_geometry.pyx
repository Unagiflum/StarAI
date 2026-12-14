"""Private phase 10 wrappers. The game does not import this extension."""

import numpy as np
from libc.math cimport hypot, isfinite
from src.const import ARENA_SIZE

include "wrapped.pxi"


cdef inline void check_size(double size) except *:
    if not isfinite(size) or size <= 0:
        raise ValueError("Expected a positive finite arena size")


cdef inline double checked_axis(double start, double end, double size) except? -1:
    cdef double d = axis(start, end, size)
    if not isfinite(d):
        raise ValueError("Expected finite displacement")
    return d


def wrapped_delta(from_position, to_position, double arena_size=ARENA_SIZE):
    check_size(arena_size)
    return [checked_axis(from_position[0], to_position[0], arena_size),
            checked_axis(from_position[1], to_position[1], arena_size)]


def wrapped_distance(from_position, to_position, double arena_size=ARENA_SIZE):
    check_size(arena_size)
    cdef double dx = checked_axis(from_position[0], to_position[0], arena_size)
    cdef double dy = checked_axis(from_position[1], to_position[1], arena_size)
    return distance(dx, dy)


def batch(const double[:, ::1] pairs not None, double arena_size=ARENA_SIZE,
          bint distances=False, bint test_libc=False):
    """Read rows of x0,y0,x1,y1. Always own the output, even for empty batches."""
    check_size(arena_size)
    if pairs.shape[1] != 4 or (test_libc and not distances):
        raise ValueError("Expected four columns and a valid output mode")
    cdef Py_ssize_t i, n = pairs.shape[0]
    result = np.empty((n, 1 if distances else 2), dtype=np.float64)
    cdef double[:, ::1] out = result
    cdef double dx, dy
    for i in range(n):
        dx = checked_axis(pairs[i, 0], pairs[i, 2], arena_size)
        dy = checked_axis(pairs[i, 1], pairs[i, 3], arena_size)
        if distances:
            out[i, 0] = hypot(dx, dy) if test_libc else distance(dx, dy)
        else:
            out[i, 0] = dx
            out[i, 1] = dy
    return result[:, 0] if distances else result
