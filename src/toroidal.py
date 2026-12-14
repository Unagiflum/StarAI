"""Geometry helpers for the wrapped battle arena."""

import math

import src.const as const


def wrapped_delta(from_position, to_position, arena_size=const.ARENA_SIZE):
    """Return the shortest signed displacement from one position to another."""
    dx = to_position[0] - from_position[0]
    dy = to_position[1] - from_position[1]
    half_size = arena_size / 2

    if abs(dx) > half_size:
        dx += -arena_size if dx > 0 else arena_size
    if abs(dy) > half_size:
        dy += -arena_size if dy > 0 else arena_size

    return [dx, dy]


def wrapped_distance(from_position, to_position, arena_size=const.ARENA_SIZE):
    delta = wrapped_delta(from_position, to_position, arena_size)
    return math.hypot(delta[0], delta[1])


def nearest_position(position, reference, arena_size=const.ARENA_SIZE):
    """Return the wrapped image of position nearest to reference."""
    delta = wrapped_delta(reference, position, arena_size)
    return [reference[0] + delta[0], reference[1] + delta[1]]


def wrapped_midpoint(first, second, arena_size=const.ARENA_SIZE):
    delta = wrapped_delta(first, second, arena_size)
    return [
        (first[0] + delta[0] / 2) % arena_size,
        (first[1] + delta[1] / 2) % arena_size,
    ]


def view_center_and_size(
    positions,
    screen_height=const.SCREEN_HEIGHT,
    max_zoom=const.MAX_ZOOM,
    arena_size=const.ARENA_SIZE,
):
    """Return the battle camera's center and world-space side length."""
    minimum_size = screen_height / max_zoom
    if len(positions) == 1:
        return positions[0], minimum_size * 1.5

    first, second = positions
    center = wrapped_midpoint(first, second, arena_size)
    distance = wrapped_distance(first, second, arena_size)
    requested_size = min(max(distance / 0.8, minimum_size), arena_size / 2)
    scale = min(max_zoom, screen_height / requested_size)
    return center, screen_height / scale


def swept_view_bounds(previous, current):
    """Cover the interpolated camera with wrapped (center, width, height) boxes."""
    center, size = view_center_and_size(previous)
    _, end_size = view_center_and_size(current)
    size = max(size, end_size)
    motion = [wrapped_delta(a, b) for a, b in zip(previous, current)]
    dx, dy = (sum(axis) / len(motion) for axis in zip(*motion))

    # The midpoint moves at the mean velocity. When the shorter path between
    # ships switches sides, the camera jumps half an arena along that axis.
    # Cover each side of the jump, without blocking the space in between.
    jumps = []
    half = const.ARENA_SIZE / 2
    if len(current) == 2:
        before = wrapped_delta(*previous)
        after = wrapped_delta(*current)
        for axis in range(2):
            if abs(after[axis] - before[axis]) > half:
                distance = half - abs(before[axis])
                travel = abs(motion[1][axis] - motion[0][axis])
                # Equidistant ships moving together can switch at the seam.
                jumps.append((distance / travel if travel else 0, axis))
                size = half

    midpoint = [
        (center[0] + dx / 2) % const.ARENA_SIZE,
        (center[1] + dy / 2) % const.ARENA_SIZE,
    ]
    bounds = [(midpoint, size + abs(dx), size + abs(dy))]
    for _, axis in sorted(jumps):
        midpoint = midpoint.copy()
        midpoint[axis] = (midpoint[axis] + half) % const.ARENA_SIZE
        bounds.append((midpoint, size + abs(dx), size + abs(dy)))
    return bounds
