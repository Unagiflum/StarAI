"""Keyboard and pointer choices for Game, deployment and starbase services."""

from textwrap import wrap

import pygame

from src.UI import menu_keys
from src.UI.training_cue import draw_training_cue, quit_game
from .frame import GOLD, ICE, INK, MINT, MOTION, PANEL, STATUS, WHITE, button_face, font_for
from .naming import edit_name
from .state import (DESCRIPTION_LIMIT, OPTIONS, SAVE_SLOTS, SaveError, save_date, save_game,
                    save_summary, slot_path)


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


def edit_save(game, frozen, number, previous):
    view = game.view
    clock = pygame.time.Clock()
    name = previous[1] if previous and previous[0] else game.state.location
    cursor = None
    focus = 0
    field = pygame.Rect(PANEL.x, 786, PANEL.w, 53)
    while True:
        view.canvas.blit(frozen, (0, 0))
        view.canvas.fill(INK, PANEL)
        view.mouse = view.local(pygame.mouse.get_pos())
        view.buttons.clear()
        view.menu_title(f"Save Game   {number}")
        if previous:
            saved = f"Saved   {previous[0]}" if previous[0] else previous[1]
            view.text(saved, (PANEL.centerx, 676), 30, ICE, PANEL.w - 10)
        view.text(f"Now   {save_date(game.state.day)}", (PANEL.centerx, 713), 32, MINT, PANEL.w - 10)
        view.text("Name", (PANEL.centerx, 765), 32, GOLD)
        view.buttons[0] = field
        button_face(view.canvas, field, focus == 0, field.collidepoint(view.mouse))
        font = font_for(name, 33)
        width = font.size(name)[0]
        scale = min(1, (field.w - 16) / max(1, width))
        if focus == 0:
            if cursor is None:
                view.canvas.fill(INK, field.inflate(-10, -10))
            else:
                x = field.centerx + round((font.size(name[:cursor])[0] - width / 2) * scale)
                view.canvas.fill(GOLD, (x, field.centery - 14, 2, 28))
        view.text(name, field.center, 33, WHITE, field.w - 16)
        view.command_button(1, "Replace save" if previous else "Save", 904, focus == 1)
        view.command_button(2, "Back", 948, focus == 2)
        view.present()
        draw_training_cue(game.screen)
        pygame.display.flip()
        clock.tick(30)
        for event in view.controls.events(game.sounds):
            if event.type == pygame.QUIT:
                quit_game(game.screen, game.sounds)
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                point = view.local(event.pos)
                hit = next((i for i, rect in view.buttons.items() if rect.collidepoint(point)), None)
                if hit is None:
                    continue
                focus = hit
                if focus == 0:
                    cursor = None
                    continue
            elif event.type == pygame.KEYDOWN:
                key = event.key
                command = game.keys.get(key, (None, None))[1]
                if key == pygame.K_ESCAPE or (command == menu_keys.BACK and
                        (focus or not getattr(event, "unicode", "").isprintable())):
                    return None
                if focus == 0:
                    if key in (pygame.K_DOWN, pygame.K_TAB, pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_RCTRL):
                        focus = 1
                    elif key == pygame.K_UP:
                        focus = 2
                    else:
                        name, cursor = edit_name(name, cursor, event, max_chars=DESCRIPTION_LIMIT)
                    continue
                if command in menu_keys.DIRECTIONS:
                    focus = (focus + (-1 if command in (menu_keys.UP, menu_keys.LEFT) else 1)) % 3
                    cursor = None
                    continue
                if command != menu_keys.SELECT:
                    continue
            else:
                continue
            return name if focus == 1 else None


def save_menu(game, frozen):
    view = game.view
    slots = [save_summary(slot_path(i)) if slot_path(i).exists() else None for i in SAVE_SLOTS]
    labels = [f"{i}   {summary[1]}\n{summary[0]}" if summary else f"{i}   Empty"
              for i, summary in zip(SAVE_SLOTS, slots)]
    labels.append("Back")
    rects = [pygame.Rect(PANEL.x, 646 + i * 60, PANEL.w, 60) for i in range(len(slots))]
    rects.append(pygame.Rect(PANEL.x, 948, PANEL.w, 44))

    def background():
        view.canvas.blit(frozen, (0, 0))
        view.canvas.fill(INK, PANEL)
        view.menu_title("Save Game")

    focus = slots.index(None) if None in slots else 0
    while True:
        focus = choose(game, "", labels, first=focus, layout=(rects, background))
        if focus is None or focus == len(slots):
            return ""
        number = SAVE_SLOTS[focus]
        name = edit_save(game, frozen, number, slots[focus])
        if name is not None:
            save_game(game.state, slot=number, description=name)
            return "Campaign saved."


def game_menu(game):
    """Keep the current scene and music alive while the corner owns input."""
    view = game.view
    frozen = view.canvas.copy()
    if not game.state.stage:
        # The Pause key can open Game directly from moving flight.
        frozen.fill(INK, MOTION.move(STATUS.topleft))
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
            view.menu_title("Settings")
            for i, name in enumerate(names):
                view.text(settings[name], (PANEL.centerx, rects[i].bottom + 16), 30, MINT, PANEL.w - 8)
        else:
            view.menu_title("Game")
            for i, line in enumerate(wrap(message, 19)):
                view.text(line, (PANEL.centerx, 693 + 31 * i), 30, MINT, PANEL.w - 8)

    editing = False
    focus = 0
    while True:
        labels = (*names, "Back") if editing else ("Save Game", "Settings", "Exit Campaign", "Back")
        step = 75 if editing else 44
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
                message = save_menu(game, frozen)
            except SaveError as exc:
                message = str(exc)
