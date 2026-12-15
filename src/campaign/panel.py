"""Keyboard and pointer choices for deployment and starbase services."""

import pygame

from src.UI import menu_keys
from src.UI.training_cue import draw_training_cue, quit_game
from .sol_view import GOLD, ICE, INK, MINT, WHITE


def choose(game, title, labels, details=(), *, first=0, picture=None, layout=None):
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
        if not layout:
            view.text("Up / Down select     Enter confirms     Esc goes back", (672, 829), 26, ICE)
        screen.fill("black")
        screen.blit(pygame.transform.smoothscale(view.canvas, view.frame.size), view.frame)
        draw_training_cue(screen)
        pygame.display.flip()
        clock.tick(30)
        for event in pygame.event.get():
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
                if event.key == pygame.K_ESCAPE or command == menu_keys.BACK:
                    return None
                if event.key == pygame.K_RETURN or command == menu_keys.SELECT:
                    return focus
                if command in menu_keys.DIRECTIONS:
                    focus = (focus + (1 if command in (menu_keys.DOWN, menu_keys.RIGHT) else -1)) % len(labels)
