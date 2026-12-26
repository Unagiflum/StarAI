"""Keyboard and pointer choices for Game and starbase services."""

from textwrap import wrap
from typing import NamedTuple

import pygame

from src.UI import menu_keys
from src.UI.training_cue import draw_training_cue, quit_game
from .frame import (CYAN, GOLD, ICE, INK, MENU_TOP, MINT, MOTION, PANEL, STATUS, WHITE,
                    button_face, menu_size, value_size)
from .naming import edit_name
from .starmap import FIELD
from .state import (DESCRIPTION_LIMIT, OPTIONS, SAVE_SLOTS, SaveError, checkpoints, delete_game, load_game,
                    save_date, save_game, save_summary, slot_path)


SETTING_LABELS = {"Escort pilot": "Escort", "Flagship pilot": "Flagship",
                  "Enemy pilot": "Enemy", "Ship selection": "Selection"}


class SaveRow(NamedTuple):
    number: str
    description: str
    date: str = ""
    timestamp: str = ""

    def draw_corner(self, view, rect, focused=False):
        color = WHITE if focused else CYAN
        x, y = rect.left + 9, rect.centery - (24 if self.timestamp else 12)
        view.text(self.number, (x, y), 32, color, 22, align="left")
        x += 28
        width = rect.right - x - 9
        view.text(self.description, (x, y), 32, color, width, align="left")
        view.text(self.date, (x, y + 24), 32, MINT, width, align="left")
        if self.timestamp:
            view.text(self.timestamp, (x, y + 48), 26, ICE, width, align="left")


def save_action_rect(row, action, gap):
    """Share the More saves row without covering the fifth save or moving Back."""
    rect = row.copy()
    rect.width = (row.width - gap) // 2
    if action == "Delete":
        rect.right = row.right
    return rect


def choose(game, title, labels, details=(), *, first=0, layout=None, adjust=None, plates=False, scroll=False):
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
    grid = len({rect.y for rect in rects}) < len(rects)
    paging = scroll and "More saves" in labels
    size = menu_size((s for s in labels if isinstance(s, str)), min(rect.w for rect in rects), 49 if plates else 39)
    if adjust:
        # Reserve room for the widest choice so changing pilots never resizes the rows.
        size = value_size((SETTING_LABELS[name], value) for name in OPTIONS for value in OPTIONS[name])
    while True:
        view.canvas.fill(INK)
        if layout:
            draw_background()
        else:
            view.canvas.blit(background, (0, 0))
        view.reset_buttons()
        if not layout:
            view.text(title, (672, 57), 52, GOLD, 1250)
        for i, line in enumerate(details):
            view.text(line, (330, 550 + i * 42), 29, MINT if i == 0 else WHITE, 595)
        for i, (rect, label) in enumerate(zip(rects, labels)):
            if isinstance(label, SaveRow):
                view.button(i, "", 0, i == focus, rect)
                label.draw_corner(view, rect, i == focus)
            elif plates:
                view.plate_button(i, label, rect, i == focus, size)
            elif adjust and label in OPTIONS:
                view.button(i, SETTING_LABELS[label], 0, i == focus, rect, size=size,
                            value=game.state.settings[label])
            else:
                view.button(i, label, 0, i == focus, rect, size=size)
        view.present()
        draw_training_cue(screen)
        pygame.display.flip()
        clock.tick(30)
        for event in view.controls.events(game.sounds, wheel_select=not paging):
            if event.type == pygame.QUIT:
                quit_game(screen, game.sounds)
            if menu_keys.back_click(event):
                return None
            if event.type == pygame.MOUSEWHEEL and event.y:
                if paging:
                    return -1, -event.y
                focus = (focus - event.y) % len(labels)
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for i, rect in enumerate(rects):
                    if rect.collidepoint(view.local(event.pos)):
                        if i == focus:
                            return i
                        focus = i
                        break
            if event.type == pygame.KEYDOWN:
                command = game.keys.get(event.key, (None, None))[1]
                if command == menu_keys.BACK:
                    return None
                if command == menu_keys.SELECT:
                    return focus
                if adjust and focus < len(labels) - 1 and command in (menu_keys.LEFT, menu_keys.RIGHT):
                    adjust(focus, 1 if command == menu_keys.RIGHT else -1)
                    continue
                if command in menu_keys.DIRECTIONS:
                    if grid:
                        focus = menu_keys.next_focus(view.buttons, focus, command)
                    else:
                        focus = (focus + (1 if command in (menu_keys.DOWN, menu_keys.RIGHT) else -1)) % len(labels)


def edit_save(game, frozen, number, previous):
    view = game.view
    clock = pygame.time.Clock()
    name = previous[1] if previous and previous[0] else game.state.location
    cursor = None
    blink_start = pygame.time.get_ticks()
    focus = 0
    field = pygame.Rect(PANEL.x, MENU_TOP, PANEL.w, 53)
    while True:
        view.canvas.blit(frozen, (0, 0))
        view.canvas.fill(INK, PANEL)
        view.reset_buttons()
        view.menu_title("Save Name")
        view.text(f"Slot {number}", (PANEL.centerx, 834), 36, GOLD)
        if previous:
            saved = f"Saved   {previous[0]}" if previous[0] else previous[1]
            view.text(saved, (PANEL.centerx, 870), 30, ICE, PANEL.w - 10)
        view.text(f"Now   {save_date(game.state.day)}", (PANEL.centerx, 908), 32, MINT, PANEL.w - 10)
        view.buttons[0] = field
        view.canvas.fill("black", field)
        edge = GOLD if focus == 0 else WHITE if field.collidepoint(view.mouse) else ICE
        pygame.draw.rect(view.canvas, edge, field, 2)
        if focus == 0:
            view.outline(field, True)
            view.edit_text(name, field.center, 33, field.w - 16, cursor, blink_start)
        else:
            view.text(name, field.center, 33, WHITE, field.w - 16)
        view.command_button(1, "Replace save" if previous else "Save", field.bottom, focus == 1)
        view.command_button(2, "Back", field.bottom + 44, focus == 2)
        view.present()
        draw_training_cue(game.screen)
        pygame.display.flip()
        clock.tick(30)
        for event in view.controls.events(game.sounds):
            if event.type == pygame.QUIT:
                quit_game(game.screen, game.sounds)
            if menu_keys.back_click(event):
                return None
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                point = view.local(event.pos)
                hit = next((i for i, rect in view.buttons.items() if rect.collidepoint(point)), None)
                if hit is None:
                    continue
                changed = focus != hit
                focus = hit
                if changed or focus == 0:
                    blink_start = pygame.time.get_ticks()
                    cursor = None
                    continue
            elif event.type == pygame.KEYDOWN:
                blink_start = pygame.time.get_ticks()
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
    labels = [SaveRow(str(i), summary[1], summary[0]) if summary else SaveRow(str(i), "Empty")
              for i, summary in zip(SAVE_SLOTS, slots)]
    labels.append("Back")
    rects = [pygame.Rect(PANEL.x, MENU_TOP + i * 58, PANEL.w, 58) for i in range(len(slots))]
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


class LoadCampaign(Exception):
    """Leave nested scenes only after the chosen checkpoint has loaded."""

    def __init__(self, state):
        super().__init__()
        self.state = state


def browse_saves(prompt):
    """Keep the selected entry in place until Load, confirmed Delete or Back."""
    numbers = {slot_path(i): i for i in SAVE_SLOTS}
    page = focus = 0
    while True:
        paths = checkpoints()
        if not paths:
            raise SaveError("No saved campaigns yet.")
        slots = sorted((path for path in paths if path in numbers), key=numbers.get)
        older = [path for path in paths if path not in numbers]
        pages = [slots] if slots else []
        pages.extend(older[i:i + 3] for i in range(0, len(older), 3))
        page = min(page, len(pages) - 1)
        visible = pages[page]
        labels = []
        for path in visible:
            day, name = save_summary(path)
            timestamp = "" if path in numbers else path.stem.rsplit("-", 1)[0]
            labels.append(SaveRow(str(numbers.get(path, "")), name, day, timestamp))
        if len(pages) > 1:
            labels.append("More saves")
        labels.append("Back")
        details = (f"Page {page + 1} of {len(pages)}",)
        selected, direction = prompt("Load Game", labels, details,
                                     first=min(focus, len(visible) - 1), scroll=True)
        if selected is None or selected == len(labels) - 1:
            return None
        if selected == -1 or selected == len(visible):
            page = (page + direction) % len(pages)
            focus = 0
            continue
        focus = selected
        path = visible[selected]
        row = labels[selected]
        action, _ = prompt("Load Game", ["Load", "Delete", "Back"], details, selected_save=(selected, row))
        if action == 0:
            return load_game(path)
        if action == 1:
            details = (f"{row.number}   {row.description}".strip(), row.date, row.timestamp)
            confirm, _ = prompt("Delete save?", ["Yes", "No"], details, first=1)
            if confirm != 0:
                continue
            delete_game(path)
            if len(paths) == 1:
                return None


def load_menu(game, frozen):
    view = game.view

    def row_rect(index, row):
        height = 50 if row.number else 80
        return pygame.Rect(PANEL.x, MENU_TOP + index * height, PANEL.w, height)

    def prompt(title, labels, details, *, first=0, scroll=False, selected_save=None):
        rects = []
        actions = pygame.Rect(PANEL.x, PANEL.bottom - 84, PANEL.w, 42)
        for i, label in enumerate(labels):
            if isinstance(label, SaveRow):
                rects.append(row_rect(i, label))
            elif label == "Back":
                rects.append(actions.move(0, 42))
            elif label == "More saves":
                rects.append(actions)
            elif selected_save:
                # Separate the two rows so Right from Load cannot pick Back.
                rects.append(save_action_rect(actions.inflate(0, -2), label, 4))
            else:
                rects.append(pygame.Rect(PANEL.x, MENU_TOP + i * 42, PANEL.w, 42))

        def background():
            view.canvas.blit(frozen, (0, 0))
            view.canvas.fill(INK, PANEL)
            view.menu_title(title)
            if selected_save:
                index, row = selected_save
                rect = row_rect(index, row)
                button_face(view.canvas, rect, False, False)
                row.draw_corner(view, rect)
            elif not scroll:
                for i, line in enumerate(details):
                    view.text(line, (PANEL.centerx, rects[-1].bottom + 36 + i * 38), 32, MINT, PANEL.w - 12)

        index = choose(game, "", labels, first=first, layout=(rects, background), scroll=scroll)
        if isinstance(index, tuple):
            return index
        return index, 1

    state = browse_saves(prompt)
    if state is not None:
        raise LoadCampaign(state)


def game_menu(game):
    """Keep the current scene and music alive while the corner owns input."""
    view = game.view
    # The Pause shortcut can bypass Commands while the local grid is up.
    if "brake" in view.buttons and "cancel" in view.buttons:
        view.canvas.blit(view.sky, FIELD)
        view.draw_system(game, game.state.flight)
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
        else:
            view.menu_title("Game")
            for i, line in enumerate(wrap(message, 19)):
                view.text(line, (PANEL.centerx, 899 + 31 * i), 30, MINT, PANEL.w - 8)

    editing = False
    focus = 0
    while True:
        labels = (*names, "Back") if editing else ("Save Game", "Load Game", "Settings", "Exit Campaign", "Back")
        rects = [pygame.Rect(PANEL.x, MENU_TOP + 44 * i, PANEL.w, 44) for i in range(len(labels))]
        index = choose(game, "", labels, first=focus, layout=(rects, background),
                       adjust=adjust if editing else None)
        if index is None or labels[index] == "Back":
            if not editing:
                return
            editing, focus = False, 2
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
                if labels[index] == "Load Game":
                    load_menu(game, frozen)
                else:
                    message = save_menu(game, frozen)
            except SaveError as exc:
                message = str(exc)
