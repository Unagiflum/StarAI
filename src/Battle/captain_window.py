"""The captain's window under each battle viewport, after Star Control II's.

Each ship's captain art is a background picture (frame 0) and overlays for
the controls: frames 1 to 5 turn (1 right, 3 centred, 5 left), 6 to 8 thrust,
9 to 11 weapon and 12 to 14 special, each resting on its first frame and held
on its last (the ship may choose other special frames). A control that
changes shows the frame between for one game frame. When the ship dies the
window flashes, closes to a line and then a dot, as UQM's status.c draws
it, and then shows static, as it does when there is no captain to show.
"""

import random
from collections import OrderedDict
from dataclasses import dataclass, field

import pygame

TURN_RIGHT = 1
TURN_CENTRE = 3
TURN_LEFT = 5
THRUST_REST, THRUST_HELD = 6, 8
WEAPON_REST, WEAPON_HELD = 9, 11

# UQM's captain window, in its own pixels: the death effect is drawn on this
# grid and scaled to the window, and the window keeps its shape.
SOURCE_WIDTH = 55
SOURCE_HEIGHT = 30


def window_height(width):
    """The height of a captain window the given width wide."""
    return round(width * SOURCE_HEIGHT / SOURCE_WIDTH)


def held_frames(ship):
    """The overlay frames the ship's held controls call for: turn, thrust,
    weapon and special. Turning left wins when both turns are held, as the
    ship itself turns."""
    if getattr(ship, "turn_left_active", False):
        turn = TURN_LEFT
    elif getattr(ship, "turn_right_active", False):
        turn = TURN_RIGHT
    else:
        turn = TURN_CENTRE
    special_rest, special_held = ship.captain_special_frames()
    return (
        turn,
        THRUST_HELD if getattr(ship, "thrust_active", False) else THRUST_REST,
        WEAPON_HELD if getattr(ship, "action1_active", False) else WEAPON_REST,
        special_held if getattr(ship, "action2_active", False) else special_rest,
    )


def frame_between(previous, target):
    """The frame next to the target on the side it came from."""
    if previous == target:
        return target
    return target + (1 if previous > target else -1)


@dataclass
class CaptainWindow:
    """What one player's window shows: the frames its ship's controls last
    called for, when each changed, and when the ship died."""

    ship: object
    targets: tuple | None = None
    previous: list = field(default_factory=list)
    changed_frames: list = field(default_factory=list)
    death_frame: int | None = None

    def frames(self, frame_id):
        """The overlay frames to show this game frame."""
        targets = held_frames(self.ship)
        if self.targets is None:
            self.targets = targets
            self.previous = list(targets)
            self.changed_frames = [None] * len(targets)
        for index, target in enumerate(targets):
            if target != self.targets[index]:
                self.previous[index] = self.targets[index]
                self.changed_frames[index] = frame_id
        self.targets = targets
        return tuple(
            frame_between(self.previous[index], target)
            if self.changed_frames[index] == frame_id
            else target
            for index, target in enumerate(targets)
        )

    def death_step(self, alive, frame_id):
        """Game frames since the ship died, or None while it lives."""
        if alive:
            self.death_frame = None
            return None
        if self.death_frame is None:
            self.death_frame = frame_id
            self.targets = None
        return max(0, frame_id - self.death_frame)


_windows = {}


def captain_window(player_id, ship):
    """The player's window, started afresh when a new ship flies for them."""
    window = _windows.get(player_id)
    if window is None or window.ship is not ship:
        window = CaptainWindow(ship)
        _windows[player_id] = window
    return window


_PICTURE_CACHE_LIMIT = 256
_pictures = OrderedDict()


def captain_picture(assets, cache_name, frames, size):
    """The background with the given overlays on it, scaled to size."""
    key = (cache_name, size, frames)
    picture = _pictures.get(key)
    if picture is not None:
        _pictures.move_to_end(key)
        return picture
    picture = assets.frames[0].copy()
    for index in frames:
        picture.blit(assets.frames[index], assets.offsets[index])
    if picture.get_size() != size:
        picture = pygame.transform.smoothscale(picture, size)
    _pictures[key] = picture
    if len(_pictures) > _PICTURE_CACHE_LIMIT:
        _pictures.popitem(last=False)
    return picture


def _rgb15(red, green, blue):
    """A colour from UQM's 5-bit channels."""
    return tuple(round(min(channel, 31) * 255 / 31) for channel in (red, green, blue))


_FLASH = tuple(
    _rgb15(*colour)
    for colour in (
        (0x0F, 0x00, 0x00),
        (0x1F, 0x19, 0x19),
        (0x1F, 0x11, 0x00),
        (0x1F, 0x1C, 0x00),
        (0x1F, 0x1F, 0x1F),
    )
)
_CLOSING = tuple(
    _rgb15(*colour)
    for colour in (
        (0x1E, 0x1F, 0x12),
        (0x1F, 0x1F, 0x0A),
        (0x1F, 0x1F, 0x00),
        (0x1F, 0x1C, 0x00),
        (0x1F, 0x18, 0x00),
        (0x1F, 0x15, 0x00),
        (0x1F, 0x11, 0x00),
        (0x1F, 0x0E, 0x00),
        (0x1F, 0x0A, 0x00),
        (0x1F, 0x07, 0x00),
        (0x1F, 0x03, 0x00),
        (0x1B, 0x00, 0x00),
        (0x17, 0x00, 0x00),
        (0x13, 0x00, 0x00),
        (0x0F, 0x00, 0x00),
    )
)
# The line's last colour is (0x1F, 0x50, 0x05) in UQM, past the 5-bit range.
_LINE = tuple(
    _rgb15(*colour)
    for colour in (
        (0x13, 0x00, 0x00),
        (0x07, 0x00, 0x00),
        (0x1B, 0x00, 0x00),
        (0x1F, 0x00, 0x00),
        (0x1F, 0x1F, 0x05),
    )
)
# Where the line's lit part starts and how long it is.
_LINE_SPANS = ((16, 23), (18, 19), (21, 13), (25, 5), (27, 1))
_DOT = tuple(
    _rgb15(*colour)
    for colour in ((0x17, 0x00, 0x00), (0x0F, 0x00, 0x00), (0x0B, 0x00, 0x00))
)
_LINE_ROW = 15
_DOT_COLUMN = SOURCE_WIDTH // 2

DEATH_STEPS = len(_FLASH) + len(_CLOSING) + len(_LINE) + len(_DOT)


def death_shape(step):
    """What the death effect lights at a step: a colour and a rectangle in
    UQM's 55 by 30 window, or None once it has gone dark. Everything else is
    black from the first closing step on."""
    if step < len(_FLASH):
        return _FLASH[step], (0, 0, SOURCE_WIDTH, SOURCE_HEIGHT)
    step -= len(_FLASH)
    if step < len(_CLOSING):
        inset = step + 1
        height = SOURCE_HEIGHT - 2 * inset
        return _CLOSING[step], (
            inset,
            inset,
            SOURCE_WIDTH - 2 * inset,
            max(1, height),
        )
    step -= len(_CLOSING)
    if step < len(_LINE):
        left, width = _LINE_SPANS[step]
        return _LINE[step], (left, _LINE_ROW, width, 1)
    step -= len(_LINE)
    if step < len(_DOT):
        return _DOT[step], (_DOT_COLUMN, _LINE_ROW, 1, 1)
    return None


def _scaled_rect(rect, shape):
    left, top, width, height = shape
    scale_x = rect.width / SOURCE_WIDTH
    scale_y = rect.height / SOURCE_HEIGHT
    x0 = rect.left + round(left * scale_x)
    y0 = rect.top + round(top * scale_y)
    x1 = rect.left + round((left + width) * scale_x)
    y1 = rect.top + round((top + height) * scale_y)
    return pygame.Rect(x0, y0, max(1, x1 - x0), max(1, y1 - y0))


def draw_death(surface, rect, step):
    """The death effect's step in the window: lit shape on black."""
    shape = death_shape(step)
    if step >= len(_FLASH) or shape is None:
        surface.fill((0, 0, 0), rect)
    if shape is not None:
        colour, source_rect = shape
        surface.fill(colour, _scaled_rect(rect, source_rect))


# Static: a short loop of frames of random grey grains, each grain this many
# pixels a side, one frame a game frame. The greys stay a little short of
# black and white, so the static doesn't outshine the HUD around it.
STATIC_FRAMES = 4
STATIC_GRAIN = 2
STATIC_DARKEST = 16
STATIC_LIGHTEST = 200
_STATIC_SEED = 0x57A71C
_static_loops = {}


def static_frames(size):
    """The static loop's frames at size, made once for each size."""
    size = (max(1, size[0]), max(1, size[1]))
    frames = _static_loops.get(size)
    if frames is None:
        grains = (-(-size[0] // STATIC_GRAIN), -(-size[1] // STATIC_GRAIN))
        rng = random.Random(_STATIC_SEED)
        span = STATIC_LIGHTEST - STATIC_DARKEST + 1
        frames = []
        for _ in range(STATIC_FRAMES):
            greys = bytes(
                STATIC_DARKEST + byte * span // 256
                for byte in rng.randbytes(grains[0] * grains[1])
            )
            rgb = bytes(channel for grey in greys for channel in (grey, grey, grey))
            grain = pygame.image.frombytes(rgb, grains, "RGB")
            enlarged = pygame.transform.scale(
                grain, (grains[0] * STATIC_GRAIN, grains[1] * STATIC_GRAIN)
            )
            frames.append(enlarged.subsurface((0, 0, *size)).copy())
        frames = tuple(frames)
        _static_loops[size] = frames
    return frames


def draw_static(surface, rect, frame_id):
    """The static loop's frame for this game frame in the window."""
    rect = pygame.Rect(rect)
    frames = static_frames(rect.size)
    surface.blit(frames[frame_id % len(frames)], rect.topleft)


def draw_captain_window(surface, rect, player_id, ship, alive, frame_id, border_color=None):
    """Draw the player's captain in rect, bordered in border_color if one is
    given. With no ship, no art for it, or once its death has played out,
    the window shows static."""
    rect = pygame.Rect(rect)
    assets = None
    if ship is not None:
        resources = getattr(ship, "resources", None)
        if resources is not None:
            assets = resources.captain(ship.name)
    if assets is None:
        draw_static(surface, rect, frame_id)
    else:
        window = captain_window(player_id, ship)
        step = window.death_step(alive, frame_id)
        if step is None:
            picture = captain_picture(
                assets, ship.name, window.frames(frame_id), rect.size
            )
            surface.blit(picture, rect.topleft)
        elif step >= DEATH_STEPS:
            draw_static(surface, rect, frame_id)
        else:
            draw_death(surface, rect, step)
    if border_color is not None:
        pygame.draw.rect(surface, border_color, rect, 2)
