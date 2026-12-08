"""Training in the background, as the other screens see it.

While training runs, every screen but the training screen shows a small
cue in its lower right (above "Press Esc to Exit" in battle): "Currently
Training: Orz". Leaving the training screen while it runs adds a notice
above the cue for a few seconds. Drawing the cue also reads the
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
QUIT_MESSAGE = (
    "Training is running. Quitting the game pauses it: the fights under way are given up "
    "and the step not yet saved is dropped. Start on the Train AI screen carries on from the "
    "last save."
)
PAUSING_TITLE = "Pausing Training..."
PAUSING_DETAIL = "Dropping the step not yet saved."
SCRIM_ALPHA = 170


@lru_cache(maxsize=None)
def _font(size: int):
    return pygame.font.SysFont(None, size)


def cue_font():
    return _font(max(12, int(CUE_FONT_FRACTION * const.SCREEN_HEIGHT)))


def draw_training_cue(screen, *, bottom: int | None = None) -> None:
    """Read the training's messages and draw its cue, with any notice
    above it, right-aligned at the screen's lower right (its bottom at
    ``bottom`` if given). Nothing shows while no training runs."""

    session = training_session.current()
    session.poll()
    lines = [
        (text, color)
        for text, color in ((session.notice_text(), NOTICE_COLOR), (session.cue(), CUE_COLOR))
        if text
    ]
    if not lines:
        return
    font = cue_font()
    right = screen.get_width() - CUE_MARGIN
    y = screen.get_height() - CUE_MARGIN if bottom is None else bottom
    for text, color in reversed(lines):
        rendered = font.render(text, True, color)
        rect = rendered.get_rect(bottomright=(right, y))
        screen.blit(rendered, rect)
        y = rect.top - CUE_LINE_GAP


def quit_game(screen, menu_sound_manager=None) -> None:
    """Quit the game, which pauses training first: while it runs, ask, and
    return to the screen if the player cancels."""

    session = training_session.current()
    session.poll()
    if session.running:
        if not _confirm_quit(screen, menu_sound_manager):
            return
        _pause_training(screen, session)
    pygame.quit()
    sys.exit()


def _confirm_quit(screen, menu_sound_manager) -> bool:
    """Ask before quitting while training runs; closing the window again
    quits."""

    background = screen.copy()
    confirmed = []
    font = _font(int(0.024 * const.SCREEN_HEIGHT))
    dialog = ConfirmDialog(screen.get_rect(), QUIT_MESSAGE, "Quit", lambda: confirmed.append(True), font)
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
    title_font = _font(int(0.05 * const.SCREEN_HEIGHT))
    detail_font = _font(int(0.03 * const.SCREEN_HEIGHT))
    center = screen.get_rect().center
    clock = PresentationClock(const.FPS, const.VIDEO_FPS_MULTIPLIER)
    session.pause()
    while session.running:
        # Events are read only so the window stays responsive.
        pygame.event.get()
        screen.blit(background, (0, 0))
        screen.blit(scrim, (0, 0))
        title = title_font.render(PAUSING_TITLE, True, ui.WHITE)
        screen.blit(title, title.get_rect(midbottom=center))
        detail = detail_font.render(PAUSING_DETAIL, True, ui.LIGHT_GREY)
        screen.blit(detail, detail.get_rect(midtop=(center[0], center[1] + 10)))
        pygame.display.flip()
        clock.tick()
        session.poll()
    session.poll()
