"""Private distance-only D20 experiment. Leave all other geometry in Python."""

from libc.math cimport hypot, isfinite
from src.const import ARENA_SIZE

include "wrapped.pxi"


def wrapped_distance(from_position, to_position, double arena_size=ARENA_SIZE):
    if not isfinite(arena_size) or arena_size <= 0:
        raise ValueError("Expected a positive finite arena size")
    cdef double dx = axis(from_position[0], to_position[0], arena_size)
    cdef double dy = axis(from_position[1], to_position[1], arena_size)
    if not isfinite(dx) or not isfinite(dy):
        raise ValueError("Expected finite displacement")
    return hypot(dx, dy)
