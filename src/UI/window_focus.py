"""Keyboard traversal for the training window and its dialogs."""

import pygame

from src.UI import menu_keys, ui, ui_slider


class WindowFocus:
    """Controls are keyed by a stable name or widget, in tab order.

    Ordinary clicks act directly. A keyboard selection follows its control
    when the table moves. Removing or disabling a control drops its focus.
    """

    def __init__(self):
        self.target = None

    def handle(self, event, rects, sounds=None):
        if self.target not in rects:
            self.target = None
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.target = menu_keys.target_at(rects, event.pos)
            return self.target
        if event.type != pygame.KEYDOWN or not rects:
            return None
        if event.key == pygame.K_TAB:
            step = -1 if getattr(event, "mod", 0) & pygame.KMOD_SHIFT else 1
            order = list(rects)
            i = order.index(self.target) if self.target is not None else (-1 if step > 0 else 0)
            self.target = order[(i + step) % len(order)]
            if sounds:
                sounds.play_sound(ui.MOVE_SOUND)
        elif isinstance(self.target, ui_slider.Slider):
            if event.key in (pygame.K_LEFT, pygame.K_DOWN):
                menu_keys.step_slider(self.target, -1, sounds)
            elif event.key in (pygame.K_RIGHT, pygame.K_UP):
                menu_keys.step_slider(self.target, 1, sounds)
        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and not getattr(event, "repeat", False):
            return self.target
        return None

    def draw(self, surface, rects, mouse):
        if self.target not in rects:
            self.target = None
        hover = menu_keys.target_at(rects, mouse)
        if hover is not None and hover != self.target:
            menu_keys.draw_hover(surface, rects[hover])
        if self.target is not None:
            # The dense table has no space between successive rows.
            pygame.draw.rect(surface, menu_keys.FOCUS_COLOR, rects[self.target], 2)
