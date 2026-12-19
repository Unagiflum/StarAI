"""Training status shared by menus and gameplay.

Quitting the game goes through ``quit_game``: while training runs it asks
first, then pauses training and waits while it stops, which takes a few
seconds.
"""

from __future__ import annotations

from functools import lru_cache
import sys

import pygame

import src.const as const
from src.frame_timing import PresentationClock
from src.resources import default_assets
from src.training.ppo import session as training_session
from src.UI import ui
from src.UI.confirm_dialog import ConfirmDialog

CUE_COLOR = (130, 205, 255)
CUE_SPRITE_SIZE = 30
NARROW_SPRITE_SIZE = 20
SPRITE_OUTER_COLOR = (208, 236, 255)
SUPERSAMPLE = 4
OUTLINE_WIDTH = 2
QUIT_MESSAGE = "Quit current training and exit program? Training can be resumed again with Start."
PAUSING_TITLE = "Pausing Training..."
SCRIM_ALPHA = 170


def _cue_sprite(ship, size):
    # Start with the original fleet art so the outline sees the full silhouette.
    try:
        source = default_assets().menu_ship_sprite(ship)
    except (OSError, pygame.error, KeyError):
        return None
    scale = size / max(source.size)
    target = tuple(max(1, round(side * scale)) * SUPERSAMPLE for side in source.size)
    return pygame.transform.smoothscale(source.premul_alpha(), target)


def _cue_text(label, font_size, available):
    # Match the display font's footprint despite hinting at the larger size.
    native = pygame.font.SysFont(None, font_size).render(label, True, CUE_COLOR)
    width = min(native.width, available)
    height = native.get_bounding_rect(min_alpha=128).height
    large = pygame.font.SysFont(None, font_size * SUPERSAMPLE).render(label, True, CUE_COLOR)
    ink = large.subsurface(large.get_bounding_rect())
    return pygame.transform.smoothscale(ink.premul_alpha(), (width * SUPERSAMPLE, height * SUPERSAMPLE))


def _outline(silhouette, width, color):
    outline = pygame.mask.Mask(silhouette.get_size())
    radius = width * SUPERSAMPLE
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            if dx * dx + dy * dy <= radius * radius:
                outline.draw(silhouette, (dx, dy))
    return outline.to_surface(setcolor=color, unsetcolor=(0, 0, 0, 0))


def outlined_overlay(layer, size, sprite_mask=None):
    """Outline a supersampled corner overlay and keep premultiplied alpha."""
    outlined = _outline(pygame.mask.from_surface(layer), OUTLINE_WIDTH, "black")
    if sprite_mask is not None:
        # Keep a black rim against the hull and a pale edge against dark scenes.
        outlined.blit(_outline(sprite_mask, OUTLINE_WIDTH, SPRITE_OUTER_COLOR), (0, 0))
        outlined.blit(_outline(sprite_mask, 1, "black"), (0, 0))
    outlined.blit(layer, (0, 0), special_flags=pygame.BLEND_PREMULTIPLIED)
    return pygame.transform.smoothscale(outlined, size)


def _outlined_cue(layer, size, sprite_mask):
    image = outlined_overlay(layer, size, sprite_mask)
    # Filter premultiplied colors to avoid dark fringes. Restore straight
    # alpha once per cached image for normal screen blits.
    for y in range(image.height):
        for x in range(image.width):
            r, g, b, a = image.get_at((x, y))
            if 0 < a < 255:
                rgb = tuple(min(255, round(255 * c / a)) for c in (r, g, b))
                image.set_at((x, y), (*rgb, a))
    return image


@lru_cache(maxsize=64)
def _cue_image(label, ship, size):
    """Render the entire indicator at 4× before reducing it to display size."""
    width, height = size
    layer = pygame.Surface((width * SUPERSAMPLE, height * SUPERSAMPLE), pygame.SRCALPHA)
    narrow = width < 96
    available = width - 2 * OUTLINE_WIDTH
    sprite = _cue_sprite(ship, NARROW_SPRITE_SIZE if narrow else CUE_SPRITE_SIZE) if ship else None
    sprite_mask = None
    if sprite is not None:
        gap = 3 if narrow else 6
        sprite_width = sprite.width // SUPERSAMPLE
        text = _cue_text(label, 14 if narrow else 23, available - sprite_width - gap)
        left = (width - text.width // SUPERSAMPLE - gap - sprite_width) // 2 * SUPERSAMPLE
        # Ignore uneven transparent padding and faint pixels at the hull edges.
        for part, x in ((text, left), (sprite, layer.width - left - sprite.width)):
            y = layer.height // 2 - part.get_bounding_rect(min_alpha=128).centery
            layer.blit(part, (x, y), special_flags=pygame.BLEND_PREMULTIPLIED)
            if part is sprite:
                sprite_mask = pygame.mask.Mask(layer.size)
                sprite_mask.draw(pygame.mask.from_surface(sprite), (x, y))
    else:
        if ship:
            label = f"{label} {ship}"
        lines = label.split(" ", 1) if narrow else [label]
        for i, line in enumerate(lines):
            text = _cue_text(line, 16 if narrow else 18, available)
            offset = (2 * i - len(lines) + 1) * 7 * SUPERSAMPLE
            rect = text.get_rect(center=layer.get_rect().center).move(0, offset)
            layer.blit(text, rect, special_flags=pygame.BLEND_PREMULTIPLIED)
    return _outlined_cue(layer, size, sprite_mask)


def draw_training_cue(screen, *, session=None) -> None:
    """Train AI passes the session it already polled for table updates."""
    if session is None:
        session = training_session.current()
        session.poll()
    cue = session.cue()
    if cue is None:
        return
    rect = ui.top_corner_rect(screen.get_width(), right=True)
    screen.blit(_cue_image(*cue, rect.size), rect)


def quit_game(screen, menu_sound_manager=None, *, confirm=None, fixed_pointer=False) -> None:
    """Quit the game, which pauses training first: while it runs, ask, and
    return to the screen if the player cancels."""

    session = training_session.current()
    session.poll()
    if session.running:
        if not _confirm_quit(screen, menu_sound_manager, fixed_pointer=fixed_pointer):
            return
        _pause_training(screen, session)
    elif confirm and not confirm():
        # F10 needs only one prompt. The running session has its own.
        return
    pygame.quit()
    sys.exit()


def _confirm_quit(screen, menu_sound_manager, *, fixed_pointer=False) -> bool:
    """Ask before quitting while training runs; closing the window again
    quits."""

    background = screen.copy()
    confirmed = []
    # In UQM's StarCon font, as the menus are; either player's keys work it.
    font = ui.uqm_font(int(0.028 * const.SCREEN_HEIGHT))
    dialog = ConfirmDialog(
        screen.get_rect(),
        QUIT_MESSAGE,
        "Quit",
        lambda: confirmed.append(True),
        font,
        player_keys=True,
        fixed_pointer=fixed_pointer,
    )
    clock = PresentationClock(const.FPS, const.VIDEO_FPS_MULTIPLIER)
    while not dialog.closed:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return True
            dialog.handle_event(event, menu_sound_manager)
            if dialog.closed:
                break
        # Preserve the underlying screen, including overlay-free cinematics.
        training_session.current().poll()
        screen.blit(background, (0, 0))
        dialog.draw(screen)
        pygame.display.flip()
        clock.tick()
    return bool(confirmed)


def _pause_training(screen, session) -> None:
    """Pause training and wait, showing so, until it has stopped."""

    background = screen.copy()
    scrim = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
    scrim.fill((0, 0, 0, SCRIM_ALPHA))
    title_font = ui.uqm_font(int(0.05 * const.SCREEN_HEIGHT))
    center = screen.get_rect().center
    clock = PresentationClock(const.FPS, const.VIDEO_FPS_MULTIPLIER)
    session.pause()
    while session.running:
        # Events are read only so the window stays responsive.
        pygame.event.get()
        screen.blit(background, (0, 0))
        screen.blit(scrim, (0, 0))
        title = title_font.render(PAUSING_TITLE, True, ui.WHITE)
        screen.blit(title, title.get_rect(center=center))
        pygame.display.flip()
        clock.tick()
        session.poll()
    session.poll()
