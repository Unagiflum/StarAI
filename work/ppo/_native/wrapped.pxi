# Scalar helpers for private Cython callers with finite arena coordinates.

import math
from libc.math cimport fabs


cdef inline double axis(double start, double end, double size) noexcept nogil:
    cdef double d = end - start
    # One correction, with the original direction retained at either tie.
    if fabs(d) > size / 2.0:
        d += -size if d > 0 else size
    return d


cdef inline double distance(double dx, double dy) except -1:
    # Keep Python rounding at range thresholds. MSVC hypot can differ by an ulp.
    return math.hypot(dx, dy)
