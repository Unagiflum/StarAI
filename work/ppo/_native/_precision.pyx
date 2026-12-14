"""Private phase 14 probes. Input and arithmetic precision vary independently."""

from libc.math cimport (atan2, atan2f, cos, cosf, fmod, fmodf, hypot, hypotf,
                        isfinite, sin, sinf, sqrt, sqrtf)


ctypedef fused Storage:
    double
    float


ctypedef fused Real:
    double
    float


cdef inline Real wrap(Real value, Real size) noexcept:
    cdef Real result
    if Real is float:
        result = fmodf(value, size)
    else:
        result = fmod(value, size)
    if result < 0:
        return result + size
    return result if result != 0 else <Real>0


def project(const Storage[:, ::1] rows not None, Real[:, ::1] out not None):
    """Phase 13 inputs followed by the two velocities' common viewer data.

    Emit results at arithmetic precision, before any narrower storage.
    """
    if rows.shape[1] != 17 or out.shape[0] != rows.shape[0] or out.shape[1] != 13:
        raise ValueError("Expected N x 17 inputs and N x 13 outputs")
    cdef Py_ssize_t i, j
    cdef Real dx, dy, length, angle, bearing, u, v, nx, ny, scale
    cdef Real fx, fy, rx, ry
    cdef Real degrees = 57.29577951308232
    cdef Real radians = 0.017453292519943295
    for i in range(rows.shape[0]):
        for j in range(17):
            if not isfinite(rows[i, j]):
                raise ValueError("Non-finite slot")
        dx, dy = rows[i, 0], rows[i, 1]
        u = <Real>rows[i, 2] - rows[i, 9]
        v = <Real>rows[i, 3] - rows[i, 10]
        fx, fy, rx, ry, scale = rows[i, 12], rows[i, 13], rows[i, 14], rows[i, 15], rows[i, 16]
        if scale <= 0:
            raise ValueError("Invalid velocity scale")
        if Real is float:
            length = hypotf(dx, dy)
            angle = atan2f(dx, -dy) * degrees
        else:
            length = hypot(dx, dy)
            angle = atan2(dx, -dy) * degrees
        angle = <Real>0 if dx == 0 and dy == 0 else wrap(angle, <Real>360)
        bearing = wrap(angle - rows[i, 11], <Real>360) * radians
        out[i, 0] = 1
        out[i, 1] = rows[i, 4]
        out[i, 2] = rows[i, 5]
        if Real is float:
            out[i, 3] = sinf(bearing)
            out[i, 4] = cosf(bearing)
        else:
            out[i, 3] = sin(bearing)
            out[i, 4] = cos(bearing)
        out[i, 5] = <Real>5 if length <= 0 else min(<Real>5, <Real>100 / length)
        out[i, 6] = (u * fx + v * fy) / scale
        out[i, 7] = (u * rx + v * ry) / scale
        if length > 0:
            nx, ny = dx / length, dy / length
            out[i, 8] = -(u * nx + v * ny) / scale
            out[i, 9] = (u * -ny + v * nx) / scale
        else:
            out[i, 8] = out[i, 9] = 0
        out[i, 10] = rows[i, 6]
        out[i, 11] = rows[i, 7]
        out[i, 12] = rows[i, 8]


cdef inline Real axis(Real start, Real end, Real size) noexcept:
    cdef Real d = end - start
    if d > size * <Real>0.5:
        return d - size
    if d < -size * <Real>0.5:
        return d + size
    return d


cdef inline int gravity(Real x, Real y, Real cx, Real cy, Real radius, Real force,
                        Real size, Real reach, Real *ax, Real *ay) except -1:
    cdef Real dx, dy, distance
    ax[0] = ay[0] = 0
    if radius < 0:  # No planet
        return 0
    dx, dy = axis(x, cx, size), axis(y, cy, size)
    if Real is float:
        distance = sqrtf(dx * dx + dy * dy)
    else:
        distance = sqrt(dx * dx + dy * dy)
    if distance < radius:
        return 1
    if distance > reach:
        return 2
    ax[0] = force * dx / distance
    ay[0] = force * dy / distance
    return 3


def move(const Storage[:, ::1] rows not None, Real[:, ::1] out not None,
         double arena_size, double gravity_range, double speed_scale):
    """One independent PlayerObject Verlet step per row, including both gravity branches."""
    if rows.shape[1] != 8 or out.shape[0] != rows.shape[0] or out.shape[1] != 6:
        raise ValueError("Expected N x 8 inputs and N x 6 outputs")
    cdef Py_ssize_t i, j
    cdef Real x, y, vx, vy, cx, cy, radius, force, ax, ay, bx, by
    cdef Real size = arena_size, reach = gravity_range, scale = speed_scale, half = 0.5
    if not (isfinite(size) and size > 0 and isfinite(reach) and reach > 0 and isfinite(scale)):
        raise ValueError("Invalid movement constants")
    for i in range(rows.shape[0]):
        for j in range(8):
            if not isfinite(rows[i, j]):
                raise ValueError("Non-finite movement")
        x, y, vx, vy = rows[i, 0], rows[i, 1], rows[i, 2], rows[i, 3]
        cx, cy, radius, force = rows[i, 4], rows[i, 5], rows[i, 6], rows[i, 7]
        if radius == 0:
            raise ValueError("Invalid planet radius")
        out[i, 4] = gravity(x, y, cx, cy, radius, force, size, reach, &ax, &ay)
        x = wrap(x + (vx + half * ax) * scale, size)
        y = wrap(y + (vy + half * ay) * scale, size)
        out[i, 5] = gravity(x, y, cx, cy, radius, force, size, reach, &bx, &by)
        out[i, 0] = x
        out[i, 1] = y
        out[i, 2] = vx + (ax + bx) * half
        out[i, 3] = vy + (ay + by) * half
