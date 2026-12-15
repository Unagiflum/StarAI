"""Phase 18 private scalar rollout. Keep Python hypot and ties-to-even rounding."""

from builtins import round as nearest
from libc.math cimport atan2, copysign, cos, sin

from src import const
from src.training.baseline.flight import turn_step_degrees
from src.training.baseline.observation_view import bearing_of
from src.training.baseline.ship_specs import PLANET_GRAVITY, PLANET_RADIUS

include "wrapped.pxi"


def threat_path(track, path, *, planet):
    cdef Py_ssize_t frame, last = len(path.xs) - 1
    if track.life < last:
        last = int(track.life)
    cdef bint homing = track.homing
    if not homing and track.fixed_path is not None and track.fixed_path[0] == last:
        return track.fixed_path[1], track.fixed_path[2]

    cdef double x = track.x, y = track.y, vx = track.vx, vy = track.vy
    cdef list xs = [x], ys = [y]
    cdef double pull = 0.0, planet_x = 0.0, planet_y = 0.0
    if track.inertial and planet is not None:
        pull = const.GRAVITY_MULTIPLIER * PLANET_GRAVITY
        planet_x, planet_y = planet
    speeds = track.speeds
    cdef bint curved = bool(speeds)
    if not homing and pull <= 0.0 and not curved:
        for frame in range(1, last + 1):
            xs.append(x + vx * frame)
            ys.append(y + vy * frame)
        track.fixed_path = (last, xs, ys)
        return xs, ys

    cdef double speed = distance(vx, vy), heading = bearing_of(vx, vy)
    cdef double step = turn_step_degrees(), fine = const.TURN_ANGLE
    cdef double radius = PLANET_RADIUS, limit = const.GRAVITY_RANGE
    cdef Py_ssize_t period = track.turn_period, next_turn = 0
    if homing and curved:
        step /= period
        period = 1
    cdef bint steers = homing and speed > 0.0
    px, py = path.xs, path.ys
    cdef double dx, dy, target, error, change, angle, r, previous_heading = 0.0
    cdef double degrees = math.degrees(1.0), radians = math.radians(1.0)
    for frame in range(last):
        if steers and frame >= next_turn:
            dx = <double>px[frame] - x
            dy = <double>py[frame] - y
            target = 0.0 if dx == 0.0 and dy == 0.0 else degrees * atan2(dy, dx)
            error = (target - heading + 180.0) % 360.0 - 180.0
            if fabs(error) >= fine / 2.0:
                change = min(step, fabs(error))
                if curved:
                    change = nearest(change / fine) * fine
                heading += copysign(change, error)
                next_turn = frame + period
        if curved or (steers and (frame == 0 or pull > 0.0 or heading != previous_heading)):
            if curved:
                speed = speeds[frame]
            angle = radians * heading
            vx, vy = speed * cos(angle), speed * sin(angle)
            previous_heading = heading
        if pull > 0.0:
            dx, dy = x - planet_x, y - planet_y
            r = distance(dx, dy)
            if radius <= r <= limit:
                vx += -pull * dx / r
                vy += -pull * dy / r
        x += vx
        y += vy
        xs.append(x)
        ys.append(y)
    if not homing:
        track.fixed_path = (last, xs, ys)
    return xs, ys


def first_contact(txs, tys, path, double reach):
    px, py = path.xs, path.ys
    cdef double ax = <double>txs[0] - <double>px[0], ay = <double>tys[0] - <double>py[0]
    cdef double closest = distance(ax, ay)
    if closest <= reach:
        return 0, closest
    cdef Py_ssize_t frame
    cdef double bx, by, dx, dy, length_squared, t, gap
    for frame in range(1, len(txs)):
        bx = <double>txs[frame] - <double>px[frame]
        by = <double>tys[frame] - <double>py[frame]
        dx, dy = bx - ax, by - ay
        length_squared = dx * dx + dy * dy
        if length_squared <= 1e-12:
            gap = distance(ax, ay)
        else:
            t = -(ax * dx + ay * dy) / length_squared
            t = 0.0 if t <= 0.0 else (1.0 if t > 1.0 else t)
            gap = distance(ax + dx * t, ay + dy * t)
        if gap < closest:
            closest = gap
        if gap <= reach:
            return frame, closest
        ax, ay = bx, by
    return None, closest
