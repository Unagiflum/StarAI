"""Keyboard and pointer choices for Game, deployment and starbase services."""

from textwrap import wrap

import pygame

from src.UI import menu_keys
from src.UI.training_cue import draw_training_cue, quit_game
from .frame import GOLD, INK, MINT, PANEL, WHITE
from .state import OPTIONS, SaveError, save_game


def choose(game, title, labels, details=(), *, first=0, picture=None, layout=None, required=False,
           adjust=None):
    view = game.view
    screen = game.screen
    clock = pygame.time.Clock()
    focus = min(first, len(labels) - 1)
    if layout:
        rects, draw_background = layout
    else:
        step = min(74, 648 // len(labels))
        top = 441 - step * len(labels) // 2
        rects = [pygame.Rect(662, top + i * step, 636, step - 5) for i in range(len(labels))]
        background = pygame.transform.smoothscale(view.sky, view.canvas.size)
    while True:
        view.canvas.fill(INK)
        if layout:
            draw_background()
        else:
            view.canvas.blit(background, (0, 0))
        view.mouse = view.local(pygame.mouse.get_pos())
        view.buttons.clear()
        if not layout:
            view.text(title, (672, 57), 52, GOLD, 1250)
        if picture is not None:
            image = picture() if callable(picture) else picture
            rect = image.get_rect().fit((34, 132, 590, 385))
            view.canvas.blit(pygame.transform.smoothscale(image, rect.size), rect)
        for i, line in enumerate(details):
            view.text(line, (330, 550 + i * 42), 29, MINT if i == 0 else WHITE, 595)
        for i, (rect, label) in enumerate(zip(rects, labels)):
            view.button(i, label, 0, i == focus, rect)
        view.present()
        draw_training_cue(screen)
        pygame.display.flip()
        clock.tick(30)
        for event in view.controls.events(game.sounds):
            if event.type == pygame.QUIT:
                quit_game(screen, game.sounds)
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for i, rect in enumerate(rects):
                    if rect.collidepoint(view.local(event.pos)):
                        return i
            if event.type == pygame.MOUSEWHEEL:
                focus = (focus - event.y) % len(labels)
            if event.type == pygame.KEYDOWN:
                command = game.keys.get(event.key, (None, None))[1]
                if command == menu_keys.BACK and not required:
                    return None
                if command == menu_keys.SELECT:
                    return focus
                if adjust and focus < len(labels) - 1 and command in (menu_keys.LEFT, menu_keys.RIGHT):
                    adjust(focus, 1 if command == menu_keys.RIGHT else -1)
                    continue
                if command in menu_keys.DIRECTIONS:
                    focus = (focus + (1 if command in (menu_keys.DOWN, menu_keys.RIGHT) else -1)) % len(labels)


def game_menu(game):
    """Keep the current scene and music alive while the corner owns input."""
    view = game.view
    frozen = view.canvas.copy()
    settings = game.state.settings
    names = tuple(OPTIONS)
    message = ""

    def adjust(index, direction):
        name = names[index]
        values = OPTIONS[name]
        settings[name] = values[(values.index(settings[name]) + direction) % len(values)]

    def background():
        view.canvas.blit(frozen, (0, 0))
        view.canvas.fill(INK, PANEL)
        if editing:
            for i, name in enumerate(names):
                view.text(settings[name], (PANEL.centerx, rects[i].bottom + 16), 30, MINT, PANEL.w - 8)
        else:
            view.text("Game", (PANEL.centerx, 648), 39, GOLD)
            for i, line in enumerate(wrap(message, 19)):
                view.text(line, (PANEL.centerx, 693 + 31 * i), 30, MINT, PANEL.w - 8)

    editing = False
    focus = 0
    while True:
        labels = (*names, "Back") if editing else ("Save Game", "Settings", "Exit Campaign", "Back")
        step = 82 if editing else 44
        rects = [pygame.Rect(PANEL.x, PANEL.bottom - 44 - step * i, PANEL.w, 44)
                 for i in reversed(range(len(labels)))]
        index = choose(game, "", labels, first=focus, layout=(rects, background),
                       adjust=adjust if editing else None)
        if index is None or labels[index] == "Back":
            if not editing:
                return
            editing, focus = False, 1
            continue
        focus = index
        message = ""
        if editing:
            adjust(index, 1)
        elif labels[index] == "Settings":
            editing, focus = True, 0
        elif labels[index] == "Exit Campaign":
            view.controls.suspend(game.sounds, exiting=True)
        else:
            try:
                save_game(game.state)
                message = "Campaign saved."
            except SaveError as exc:
                message = str(exc)
