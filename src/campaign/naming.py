"""Captain and SIS names for a new campaign."""

from dataclasses import replace

import pygame

from src.UI import menu_keys
from src.UI.training_cue import draw_training_cue, quit_game
from .controls import campaign_keys
from .frame import CampaignFrame, GOLD, ICE, LILAC, WHITE, button_face, font_for
from .state import NAME_LIMIT


def edit_name(text, cursor, event, *, max_chars=None):
    """A missing cursor means the whole name is selected."""
    key = event.key
    if key == pygame.K_HOME:
        return text, 0
    if key == pygame.K_END:
        return text, len(text)
    if key == pygame.K_LEFT:
        return text, 0 if cursor is None else max(0, cursor - 1)
    if key == pygame.K_RIGHT:
        return text, len(text) if cursor is None else min(len(text), cursor + 1)
    if key in (pygame.K_BACKSPACE, pygame.K_DELETE):
        if cursor is None:
            return "", 0
        if key == pygame.K_DELETE:
            return text[:cursor] + text[cursor + 1:], cursor
        if cursor:
            return text[:cursor - 1] + text[cursor:], cursor - 1
    char = getattr(event, "unicode", "")
    if char and char.isprintable():
        if cursor is None:
            text, cursor = "", 0
        value = text[:cursor] + char + text[cursor:]
        # Crew names have a byte limit. Save descriptions use a character count.
        fits = len(value.encode()) <= NAME_LIMIT if max_chars is None else len(value) <= max_chars
        if fits:
            return value, cursor + len(char)
    return text, cursor


def name_crew(content, screen, sounds, state):
    view = CampaignFrame(content, screen)
    keys = campaign_keys()
    clock = pygame.time.Clock()
    defaults = [state.captain_name, state.flagship_name]
    names = defaults.copy()

    def values():
        return [name.strip() or default for name, default in zip(names, defaults)]

    focus = 0
    cursor = None  # Whole field selected on entry, ready to replace.
    fields = [pygame.Rect(222, y, 620, 85) for y in (345, 568)]
    while True:
        captain, ship = values()
        view.begin(replace(state, captain_name=captain, flagship_name=ship))
        view.text("New Game", (532, 164), 74, GOLD)
        for i, (title, rect) in enumerate(zip(("Captain", "Flagship"), fields)):
            view.text(title, (532, rect.y - 47), 49, ICE)
            view.buttons[i] = rect
            button_face(view.canvas, rect, i == focus, rect.collidepoint(view.mouse))
            text = names[i]
            font = font_for(text, 53)
            width = font.size(text)[0]
            x, y = rect.center
            if focus == i:
                if cursor is None:
                    view.canvas.fill((23, 21, 111), (x - width // 2 - 6, y - 24, width + 12, 48))
                else:
                    left = x - width // 2 + font.size(text[:cursor])[0]
                    view.canvas.fill(GOLD, (left, y - 21, 3, 42))
            view.text(text, rect.center, 53, WHITE if i == focus else LILAC, rect.w - 18)
        view.button(2, "Start campaign", 0, focus == 2, pygame.Rect(222, 764, 395, 70))
        view.button(3, "Back", 0, focus == 3, pygame.Rect(634, 764, 208, 70))
        view.present()
        draw_training_cue(screen)
        pygame.display.flip()
        clock.tick(30)
        for event in view.controls.events(sounds):
            if event.type == pygame.QUIT:
                quit_game(screen, sounds)
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                point = view.local(event.pos)
                hit = next((i for i, rect in view.buttons.items() if rect.collidepoint(point)), None)
                if hit is None:
                    continue
                if hit == focus and focus < 2 and cursor is not None:
                    text = names[focus]
                    font = font_for(text, 53)
                    left = fields[focus].centerx - font.size(text)[0] // 2
                    cursor = min(range(len(text) + 1), key=lambda i: abs(left + font.size(text[:i])[0] - point[0]))
                    continue
                focus = hit
                cursor = None
                if focus < 2:
                    continue
            elif event.type == pygame.KEYDOWN:
                key = event.key
                command = keys.get(key, (None, None))[1]
                editing = focus < 2
                if key == pygame.K_ESCAPE or (not editing and command == menu_keys.BACK):
                    return False
                if ((editing and key in (pygame.K_UP, pygame.K_DOWN, pygame.K_TAB))
                        or (not editing and command in (menu_keys.UP, menu_keys.DOWN))):
                    reverse = (key == pygame.K_UP or (not editing and command == menu_keys.UP)
                               or (key == pygame.K_TAB and getattr(event, "mod", 0) & pygame.KMOD_SHIFT))
                    focus = (focus + (-1 if reverse else 1)) % 4
                    cursor = None
                    continue
                if ((editing and key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_RCTRL))
                        or (not editing and command == menu_keys.SELECT)):
                    if focus < 2:
                        focus += 1
                        cursor = None
                        continue
                elif focus >= 2:
                    if command in (menu_keys.LEFT, menu_keys.RIGHT):
                        focus = 5 - focus
                    continue
                else:
                    names[focus], cursor = edit_name(names[focus], cursor, event)
                    continue
            else:
                continue
            if focus == 2:
                state.captain_name, state.flagship_name = values()
                return True
            return False
