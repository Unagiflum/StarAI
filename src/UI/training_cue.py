"""Training in the background, as the other screens see it.

While training runs, every screen but the training screen shows a small
cue in its lower right: "Currently Training: Orz"; battle hangs it under
the Exit button instead, clear of the fleet plate. Leaving the training
screen while it runs adds a notice above the cue for a few seconds, except
in battle. Drawing the cue also reads the
training's messages (``TrainingSession.poll``).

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
from src.training.ppo import session as training_session
from src.UI import ui
from src.UI.confirm_dialog import ConfirmDialog

# The training screen's colour for the row training now.
CUE_COLOR = (130, 205, 255)
NOTICE_COLOR = ui.LIGHT_GREY
CUE_MARGIN = 20
CUE_LINE_GAP = 4
CUE_FONT_FRACTION = 0.024
LEFT_IN_BACKGROUND = "Training continues in the background. Quitting the game pauses it."
QUIT_MESSAGE = "Quit current training and exit program? Training can be resumed again with Start."
PAUSING_TITLE = "Pausing Training..."
SCRIM_ALPHA = 170


@lru_cache(maxsize=None)
def _font(size: int):
    return pygame.font.SysFont(None, size)


def cue_font():
    return _font(max(12, int(CUE_FONT_FRACTION * const.SCREEN_HEIGHT)))


def draw_training_cue(
    screen, *, top: int | None = None, with_notice: bool = True
) -> None:
    """Read the training's messages and draw its cue, with any notice
    above it unless ``with_notice`` is false, right-aligned at the screen's
    lower right, or hung from ``top`` if given. Nothing shows while no
    training runs."""

    session = training_session.current()
    session.poll()
    notice = session.notice_text() if with_notice else None
    lines = [
        (text, color)
        for text, color in ((notice, NOTICE_COLOR), (session.cue(), CUE_COLOR))
        if text
    ]
    if not lines:
        return
    font = cue_font()
    right = screen.get_width() - CUE_MARGIN
    if top is not None:
        for text, color in lines:
            rendered = font.render(text, True, color)
            rect = rendered.get_rect(topright=(right, top))
            screen.blit(rendered, rect)
            top = rect.bottom + CUE_LINE_GAP
        return
    y = screen.get_height() - CUE_MARGIN
    for text, color in reversed(lines):
        rendered = font.render(text, True, color)
        rect = rendered.get_rect(bottomright=(right, y))
        screen.blit(rendered, rect)
        y = rect.top - CUE_LINE_GAP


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
        # The screen beneath already shows the cue.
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
