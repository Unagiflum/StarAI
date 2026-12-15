"""Battle controls share their layout between drawing and mouse input."""

import pygame

import src.const as const
from src.UI import ui
from src.UI.training_cue import draw_training_cue


BUTTON_SIZE = (190, 50)
TOP_MARGIN = 20
CUE_GAP = 8
YELLOW = (255, 210, 30)
RED = (190, 32, 36)


def button_rects(width, margin=None):
    if margin is None:
        pause = pygame.Rect((0, TOP_MARGIN), BUTTON_SIZE)
        pause.centerx = const.SCREEN_LEFT // 2
    else:
        if margin < 48:
            return {}
        pause = pygame.Rect(0, min(16, margin // 7), min(152, margin - 10), 38)
        pause.centerx = margin // 2
    exit_rect = pause.copy()
    exit_rect.right = width - pause.left
    return {pygame.K_F1: pause, pygame.K_F10: exit_rect}


class BattleButtons:
    def __init__(self, width, *, margin=None):
        self.rects = button_rects(width, margin)
        self.compact = margin is not None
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
        if not self.rects:
            return
        mouse = pygame.mouse.get_pos()
        stacked = self.rects[pygame.K_F1].w < 99
        font_size = 27 if self.compact else 36
        font = ui.uqm_font(20 if stacked else font_size)
        for key, label, fill, hover, ink in (
            (pygame.K_F1, "Resume (F1)" if paused else "Pause (F1)", YELLOW, (255, 235, 92), ui.BLACK),
            (pygame.K_F10, "Exit (F10)", RED, (218, 45, 49), ui.WHITE),
        ):
            rect = self.rects[key]
            over = rect.collidepoint(mouse)
            down = over and self.pressed == key
            ui.draw_embossed(screen, rect, hover if over else fill, 2 if self.compact else 4, pressed=down)
            lines = label.split() if stacked else (label,)
            for i, line in enumerate(lines):
                text = font.render(line, True, ink)
                if text.width > rect.w - 8:
                    text = pygame.transform.smoothscale_by(text, (rect.w - 8) / text.width)
                offset = (2 * i - len(lines) + 1) * 7 + int(down)
                screen.blit(text, text.get_rect(center=rect.center).move(0, offset))
        if not self.compact:
            draw_training_cue(screen, top=self.rects[pygame.K_F10].bottom + CUE_GAP, with_notice=False)
