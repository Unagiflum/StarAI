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
from src.Battle.fleet_hud import ship_sprite
from src.frame_timing import PresentationClock
from src.training.ppo import session as training_session
from src.UI import ui
from src.UI.confirm_dialog import ConfirmDialog

CUE_COLOR = (130, 205, 255)
CUE_SPRITE_SIZE = 24
QUIT_MESSAGE = "Quit current training and exit program? Training can be resumed again with Start."
PAUSING_TITLE = "Pausing Training..."
SCRIM_ALPHA = 170


@lru_cache(maxsize=64)
def _cue_image(label, ship, size):
    """Keep the label and sprite legible over both black margins and artwork."""
    image = pygame.Surface(size, pygame.SRCALPHA)
    rect = image.get_rect()
    narrow = rect.width < 96
    sprite = ship_sprite(ship, 16 if narrow else CUE_SPRITE_SIZE) if ship else None
    if sprite is not None:
        font = pygame.font.SysFont(None, 14 if narrow else 23)
        text = font.render(label, True, CUE_COLOR)
        gap = 3 if narrow else 6
        available = rect.width - sprite.width - gap - 2
        if text.width > available:
            text = pygame.transform.smoothscale(text, (available, text.height))
        left = (rect.width - text.width - gap - sprite.width) // 2
        image.blit(text, text.get_rect(midleft=(left, rect.centery)))
        image.blit(sprite, sprite.get_rect(midright=(rect.width - left, rect.centery)))
    else:
        # Keep the ship identifiable if its art is unavailable.
        if ship:
            label = f"{label} {ship}"
        font = pygame.font.SysFont(None, 16 if narrow else 18)
        lines = label.split(" ", 1) if narrow else [label]
        for i, line in enumerate(lines):
            text = font.render(line, True, CUE_COLOR)
            if text.width > rect.width - 2:
                text = pygame.transform.smoothscale_by(text, (rect.width - 2) / text.width)
            offset = (2 * i - len(lines) + 1) * 7
            image.blit(text, text.get_rect(center=rect.center).move(0, offset))
    # Expand the combined silhouette one screen pixel in every direction.
    silhouette = pygame.mask.from_surface(image)
    outlined = pygame.Surface(size, pygame.SRCALPHA)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx or dy:
                silhouette.to_surface(outlined, setcolor="black", unsetcolor=None, dest=(dx, dy))
    outlined.blit(image, (0, 0))
    return outlined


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


def quit_game(screen, menu_sound_manager=None, *, confirm=None) -> None:
    """Quit the game, which pauses training first: while it runs, ask, and
    return to the screen if the player cancels."""

    session = training_session.current()
    session.poll()
    if session.running:
        if not _confirm_quit(screen, menu_sound_manager):
            return
        _pause_training(screen, session)
    elif confirm and not confirm():
        # F10 needs only one prompt. The running session has its own.
        return
    pygame.quit()
    sys.exit()


def _confirm_quit(screen, menu_sound_manager) -> bool:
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
