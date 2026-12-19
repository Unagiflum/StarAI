"""Shared battle and campaign controls for drawing and mouse input."""

import pygame

from src.UI import menu_pointer, ui
from src.resources import TINY_FONT


BUTTON_GAP = 6
YELLOW = (255, 210, 30)
RED = (190, 32, 36)


def button_rects(width):
    pause = ui.top_corner_rect(width)
    exit_rect = pause.move(0, pause.height + BUTTON_GAP)
    return {pygame.K_F1: pause, pygame.K_F10: exit_rect}


class BattleButtons:
    def __init__(self, width, *, split_shortcuts=False):
        self.rects = button_rects(width)
        self.pressed = None
        self.split_shortcuts = split_shortcuts

    def handle_event(self, event):
        """Return the shortcut for a left click completed on the same button."""
        if event.type == pygame.WINDOWFOCUSLOST:
            self.pressed = None
        if event.type not in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP) or event.button != 1:
            return None
        hit = next((key for key, rect in self.rects.items() if rect.collidepoint(event.pos)), None)
        if event.type == pygame.MOUSEBUTTONDOWN:
            self.pressed = hit
            return None
        pressed, self.pressed = self.pressed, None
        return hit if hit == pressed else None

    def draw(self, screen, paused):
        mouse = menu_pointer.position(screen)
        stacked = self.rects[pygame.K_F1].w < 99
        if self.split_shortcuts:
            width = self.rects[pygame.K_F1].w - 10
            widest = ui.uqm_font(30, TINY_FONT).size("Resume F1")[0]
            font = ui.uqm_font(min(31, round(30 * width / widest)), TINY_FONT)
        else:
            font = ui.uqm_font(20 if stacked else 27)
        for key, action, shortcut, fill, hover, ink in (
            (pygame.K_F1, "Resume" if paused else "Pause", "F1", YELLOW, (255, 235, 92), ui.BLACK),
            (pygame.K_F10, "Exit", "F10", RED, (218, 45, 49), ui.WHITE),
        ):
            rect = self.rects[key]
            over = rect.collidepoint(mouse)
            down = over and self.pressed == key
            ui.draw_embossed(screen, rect, hover if over else fill, 2, pressed=down)
            if self.split_shortcuts:
                text = font.render(action, True, ink)
                hint = font.render(shortcut, True, (38, 49, 146) if key == pygame.K_F1 else (255, 236, 96))
                y = rect.centery + int(down)
                screen.blit(text, text.get_rect(midleft=(rect.left + 4, y)))
                screen.blit(hint, hint.get_rect(midright=(rect.right - 4, y)))
                continue
            lines = (action, f"({shortcut})") if stacked else (f"{action} ({shortcut})",)
            for i, line in enumerate(lines):
                text = font.render(line, True, ink)
                if text.width > rect.w - 8:
                    text = pygame.transform.smoothscale_by(text, (rect.w - 8) / text.width)
                offset = (2 * i - len(lines) + 1) * 7 + int(down)
                screen.blit(text, text.get_rect(center=rect.center).move(0, offset))
