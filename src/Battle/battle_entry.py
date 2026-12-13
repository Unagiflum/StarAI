"""State, geometry, and rendering for ships entering a battle round."""

from dataclasses import dataclass, field
import math

import pygame

import src.const as const
from src.entry_styles import EntryTrailStyle, STANDARD_ENTRY_TRAIL

YELLOW = (255, 255, 0)
RED = (255, 0, 0)
BLACK = (0, 0, 0)


def _interpolate_color(start, end, progress):
    return tuple(
        round(start_channel + (end_channel - start_channel) * progress)
        for start_channel, end_channel in zip(start, end)
    )


def silhouette_color(age):
    """Return the yellow-to-red-to-black color for a trail silhouette."""
    if age < 0 or age > const.ENTRY_TRAIL_FADE_FRAMES:
        return None

    midpoint = const.ENTRY_TRAIL_FADE_FRAMES / 2
    if age <= midpoint:
        return _interpolate_color(YELLOW, RED, age / midpoint)
    return _interpolate_color(
        RED,
        BLACK,
        (age - midpoint) / midpoint,
    )


def silhouette_positions(ship, arrival_position=None):
    """Return the standard trail ordered from farthest to nearest."""
    return silhouette_lines(ship, STANDARD_ENTRY_TRAIL, arrival_position)[0]


def silhouette_lines(ship, style=STANDARD_ENTRY_TRAIL, arrival_position=None):
    """Return styled trail lines ordered from farthest to nearest."""
    arrival_position = arrival_position or ship.position
    count = const.ENTRY_TRAIL_SILHOUETTES
    distances = tuple(style.spacing * index for index in range(count - 1, -1, -1))

    return tuple(
        tuple(
            (
                (arrival_position[0] - direction_x * distance) % const.ARENA_SIZE,
                (arrival_position[1] - direction_y * distance) % const.ARENA_SIZE,
            )
            for distance in distances
        )
        for direction_x, direction_y in (
            _direction(ship.rotation + angle) for angle in style.angles
        )
    )


def _direction(rotation):
    angle = math.radians(rotation)
    direction_x = math.sin(angle)
    direction_y = -math.cos(angle)
    if abs(direction_x) < 1e-12:
        direction_x = 0.0
    if abs(direction_y) < 1e-12:
        direction_y = 0.0
    return direction_x, direction_y


@dataclass(frozen=True)
class FixedCameraTarget:
    position: tuple[float, float]


@dataclass
class EntryState:
    started_frames: dict[object, int]
    entering_ships: tuple
    arrival_targets: dict
    camera_targets: tuple
    trackable_states: dict
    trail_styles: dict = field(default_factory=dict)
    render_cache_frame: int | None = field(default=None, repr=False)
    silhouette_cache: dict = field(default_factory=dict, repr=False)
    scaled_silhouette_cache: dict = field(default_factory=dict, repr=False)

    @property
    def started_frame(self):
        return min(self.started_frames.values())


def _camera_targets(player1, player2, arrivals):
    return tuple(
        FixedCameraTarget(arrivals[ship]) if ship in arrivals else ship
        for ship in (player1, player2)
    )


def start_entry(
    entering_ships,
    player1,
    player2,
    frame_id,
    *,
    trail_styles=None,
    previous=None,
):
    entering_ships = tuple(entering_ships)
    if not entering_ships:
        return previous

    entering_set = set(entering_ships)
    started_frames = {ship: frame_id for ship in entering_ships}
    trail_styles = {
        ship: style
        for ship, style in (trail_styles or {}).items()
        if ship in entering_set
    }
    arrival_targets = {ship: tuple(ship.position) for ship in entering_ships}
    trackable_states = {
        ship: getattr(ship, "trackable", True) for ship in entering_ships
    }
    for ship in entering_ships:
        ship.trackable = False
        ship.entry_frames_left = entry_duration_frames()
    if previous is not None:
        # A survivor can die while its opponent is still materializing.
        entering_ships = previous.entering_ships + entering_ships
        started_frames.update(previous.started_frames)
        arrival_targets.update(previous.arrival_targets)
        trackable_states.update(previous.trackable_states)
        trail_styles.update(previous.trail_styles)
    return EntryState(
        started_frames=started_frames,
        entering_ships=entering_ships,
        arrival_targets=arrival_targets,
        camera_targets=_camera_targets(player1, player2, arrival_targets),
        trackable_states=trackable_states,
        trail_styles=trail_styles,
    )


def finish_entry(entry, ships=None):
    if ships is None:
        ships = entry.entering_ships
    for ship in ships:
        ship.trackable = entry.trackable_states[ship]
        ship.entry_frames_left = 0


def advance_entry(entry, frame_id, player1, player2):
    """Return the remaining trails and the ships that just materialized."""
    finished = []
    for ship in entry.entering_ships:
        elapsed = frame_id - entry.started_frames[ship]
        ship.entry_frames_left = max(0, entry_duration_frames() - elapsed)
        if not ship.entry_frames_left:
            finished.append(ship)
    if not finished:
        return entry, finished
    finish_entry(entry, finished)
    if len(finished) == len(entry.entering_ships):
        return None, finished
    for ship in finished:
        del entry.started_frames[ship]
        del entry.arrival_targets[ship]
        del entry.trackable_states[ship]
        entry.trail_styles.pop(ship, None)
    entry.entering_ships = tuple(entry.started_frames)
    entry.camera_targets = _camera_targets(player1, player2, entry.arrival_targets)
    return entry, finished


def entry_duration_frames():
    return (
        (const.ENTRY_TRAIL_SILHOUETTES - 1) * const.ENTRY_TRAIL_STAGGER_FRAMES
        + const.ENTRY_REVEAL_FRAMES_LEFT
    )


def entry_complete(entry, frame_id):
    return all(
        frame_id - start >= entry_duration_frames()
        for start in entry.started_frames.values()
    )


def visible_silhouettes(entry, ship, frame_id):
    visible = []
    elapsed = frame_id - entry.started_frames[ship]
    style = entry.trail_styles.get(ship, STANDARD_ENTRY_TRAIL)
    lines = silhouette_lines(ship, style, entry.arrival_targets[ship])
    for index in range(const.ENTRY_TRAIL_SILHOUETTES):
        age = elapsed - index * const.ENTRY_TRAIL_STAGGER_FRAMES
        color = (
            YELLOW
            if index == const.ENTRY_TRAIL_SILHOUETTES - 1 and age >= 0
            else silhouette_color(age)
        )
        if color is not None:
            visible.extend((line[index], color) for line in lines)
    return visible


def draw_entry_silhouettes(
    screen,
    entry,
    frame_id,
    scale_factor,
    translation,
):
    if entry.render_cache_frame != frame_id:
        entry.render_cache_frame = frame_id
        entry.silhouette_cache.clear()
        entry.scaled_silhouette_cache.clear()

    for ship in entry.entering_ships:
        mask = ship.get_collision_mask()
        for position, color in visible_silhouettes(entry, ship, frame_id):
            mask_size = mask.get_size()
            scaled_size = (
                max(1, int(mask_size[0] * scale_factor)),
                max(1, int(mask_size[1] * scale_factor)),
            )
            destinations = _wrapped_destinations(
                scaled_size,
                position,
                scale_factor,
                translation,
            )
            if not destinations:
                continue

            silhouette_key = (id(mask), color)
            silhouette = entry.silhouette_cache.get(silhouette_key)
            if silhouette is None:
                silhouette = mask.to_surface(
                    setcolor=(*color, 255),
                    unsetcolor=(0, 0, 0, 0),
                )
                entry.silhouette_cache[silhouette_key] = silhouette

            if scaled_size == mask_size:
                scaled = silhouette
            else:
                scaled_key = (*silhouette_key, scaled_size)
                scaled = entry.scaled_silhouette_cache.get(scaled_key)
                if scaled is None:
                    scaled = pygame.transform.smoothscale(silhouette, scaled_size)
                    entry.scaled_silhouette_cache[scaled_key] = scaled

            for destination in destinations:
                screen.blit(scaled, destination)


def _wrapped_destinations(image_size, position, scale_factor, translation):
    width, height = image_size
    screen_x = int((position[0] + translation[0]) * scale_factor)
    screen_y = int((position[1] + translation[1]) * scale_factor)
    destinations = []

    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            pos_x = screen_x + dx * const.ARENA_SIZE * scale_factor
            pos_y = screen_y + dy * const.ARENA_SIZE * scale_factor
            if (
                -width <= pos_x <= const.SCREEN_HEIGHT + width
                and -height <= pos_y <= const.SCREEN_HEIGHT + height
            ):
                destinations.append(
                    (
                        const.SCREEN_LEFT + pos_x - width // 2,
                        pos_y - height // 2,
                    )
                )
    return destinations
