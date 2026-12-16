"""Shared battle and campaign controls for drawing and mouse input."""

import pygame

from src.UI import ui


BUTTON_GAP = 6
YELLOW = (255, 210, 30)
RED = (190, 32, 36)


def button_rects(width):
    pause = ui.top_corner_rect(width)
    exit_rect = pause.move(0, pause.height + BUTTON_GAP)
    return {pygame.K_F1: pause, pygame.K_F10: exit_rect}


class BattleButtons:
    def __init__(self, width):
        self.rects = button_rects(width)
        self.pressed = None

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
        mouse = pygame.mouse.get_pos()
        stacked = self.rects[pygame.K_F1].w < 99
        font = ui.uqm_font(20 if stacked else 27)
        for key, label, fill, hover, ink in (
            (pygame.K_F1, "Resume (F1)" if paused else "Pause (F1)", YELLOW, (255, 235, 92), ui.BLACK),
            (pygame.K_F10, "Exit (F10)", RED, (218, 45, 49), ui.WHITE),
        ):
            rect = self.rects[key]
            over = rect.collidepoint(mouse)
            down = over and self.pressed == key
            ui.draw_embossed(screen, rect, hover if over else fill, 2, pressed=down)
            lines = label.split() if stacked else (label,)
            for i, line in enumerate(lines):
                text = font.render(line, True, ink)
                if text.width > rect.w - 8:
                    text = pygame.transform.smoothscale_by(text, (rect.w - 8) / text.width)
                offset = (2 * i - len(lines) + 1) * 7 + int(down)
                screen.blit(text, text.get_rect(center=rect.center).move(0, offset))
