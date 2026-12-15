"""Private Python alternative for constant-speed homing outside gravity."""

import math

from src import const
from src.training.baseline.flight import turn_step_degrees
from src.training.baseline.observation_view import bearing_of
from src.training.baseline.threats import first_contact, threat_path as general_path


def threat_path(track, path, *, planet):
    if not track.homing or track.speeds or (track.inertial and planet is not None):
        return general_path(track, path, planet=planet)
    speed = math.hypot(track.vx, track.vy)
    if not speed:
        return general_path(track, path, planet=planet)

    x, y = track.x, track.y
    xs, ys = [x], [y]
    px, py = path.xs, path.ys
    frames = len(px) - 1
    last = frames if math.isinf(track.life) else min(frames, int(track.life))
    period, step, half = track.turn_period, turn_step_degrees(), const.TURN_ANGLE / 2.0
    heading = bearing_of(track.vx, track.vy)
    next_turn = 0
    atan2, degrees, radians = math.atan2, math.degrees, math.radians
    cos, sin, copysign = math.cos, math.sin, math.copysign
    # Reuse the velocity between turns. Even without a turn the first
    # frame must reconstruct it from the heading, as the reference does.
    for frame in range(last):
        if frame >= next_turn:
            dx, dy = px[frame] - x, py[frame] - y
            target = 0.0 if dx == 0.0 and dy == 0.0 else degrees(atan2(dy, dx))
            error = (target - heading + 180.0) % 360.0 - 180.0
            size = abs(error)
            if size >= half:
                heading += copysign(min(step, size), error)
                next_turn = frame + period
            if frame == 0 or size >= half:
                angle = radians(heading)
                vx, vy = speed * cos(angle), speed * sin(angle)
        x += vx
        y += vy
        xs.append(x)
        ys.append(y)
    return xs, ys
