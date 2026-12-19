"""A confirmation popup drawn over a screen, which keeps running beneath it.

The screen passes events to ``handle_event`` while the dialog is open and
draws it last. With ``typed`` the confirm button only works once that word
has been typed (case aside), for actions that can't be undone. With
``player_keys`` (never with ``typed``, whose word the keys would type) either
player's keys move a focus between the buttons, starting on Cancel.
"""

from __future__ import annotations

from collections.abc import Callable

import pygame

from src.UI import menu_keys, ui, ui_button

SCRIM_ALPHA = 170
PANEL_COLOR = (35, 35, 35)
PANEL_BORDER_COLOR = (190, 190, 190)
ENTRY_COLOR = (15, 15, 15)
MAX_TYPED = 20


def _wrapped(font, text: str, width: int) -> list[str]:
    lines = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split():
            trial = f"{line} {word}".strip()
            if line and font.size(trial)[0] > width:
                lines.append(line)
                line = word
            else:
                line = trial
        lines.append(line)
    return lines


class ConfirmDialog:
    def __init__(
        self,
        screen_rect: pygame.Rect,
        message: str,
        confirm_text: str,
        on_confirm: Callable[[], None],
        font,
        *,
        typed: str | None = None,
        player_keys: bool = False,
        fixed_pointer: bool = True,
    ):
        self.message = message
        self.on_confirm = on_confirm
        self.font = font
        self.typed = typed
        self.entry = ""
        self.closed = False
        width = min(int(screen_rect.width * 0.42), 760)
        text_width = width - 60
        self.lines = _wrapped(font, message, text_width)
        line_height = font.get_linesize()
        button_height = max(40, int(line_height * 1.9))
        entry_height = button_height if typed else 0
        height = 30 + len(self.lines) * line_height + 20 + (entry_height + 16 if typed else 0) + button_height + 30
        self.rect = pygame.Rect(0, 0, width, height)
        self.rect.center = screen_rect.center
        self.entry_rect = pygame.Rect(
            self.rect.x + 30, self.rect.y + 30 + len(self.lines) * line_height + 20, text_width, entry_height
        )
        button_width = int(width * 0.36)
        button_y = self.rect.bottom - 30 - button_height
        self.confirm_button = ui_button.Button(
            self.rect.centerx - 12 - button_width, button_y, button_width, button_height, confirm_text,
            self._confirm, ui.CAN_RED, ui.CAN_RED_HI,
        )
        self.cancel_button = ui_button.Button(
            self.rect.centerx + 12, button_y, button_width, button_height, "Cancel",
            self.close, ui.MENU_BUTTON_COLOR, ui.MENU_BUTTON_COLOR_HI,
        )
        self.player_keys = player_keys and not typed
        keys = None if self.player_keys else {
            pygame.K_LEFT: (1, menu_keys.LEFT), pygame.K_RIGHT: (1, menu_keys.RIGHT),
            pygame.K_RETURN: (1, menu_keys.SELECT), pygame.K_KP_ENTER: (1, menu_keys.SELECT),
        }
        self.focus = menu_keys.MenuFocus(
            {"cancel": self.cancel_button.rect}, "cancel", key_map=keys, fixed_pointer=fixed_pointer,
        )
        self._update_confirm()
        self.scrim = pygame.Surface(screen_rect.size, pygame.SRCALPHA)
        self.scrim.fill((0, 0, 0, SCRIM_ALPHA))
        if typed:
            self.blink_start = pygame.time.get_ticks()
            pygame.key.start_text_input()

    @property
    def can_confirm(self) -> bool:
        return self.typed is None or self.entry.strip().lower() == self.typed.lower()

    def _update_confirm(self) -> None:
        self.confirm_button.enabled = self.can_confirm
        if self.confirm_button.enabled:
            self.focus.rects["confirm"] = self.confirm_button.rect
        else:
            self.focus.rects.pop("confirm", None)
            self.focus.focus = "cancel"

    def close(self) -> None:
        self.closed = True

    def _confirm(self) -> None:
        if self.can_confirm:
            self.closed = True
            self.on_confirm()

    def handle_event(self, event, sounds=None) -> None:
        if self.typed and event.type == pygame.TEXTINPUT:
            self.blink_start = pygame.time.get_ticks()
            self.entry = (self.entry + event.text)[:MAX_TYPED]
            self._update_confirm()
        if event.type == pygame.KEYDOWN:
            if self.typed and event.key == pygame.K_BACKSPACE:
                self.blink_start = pygame.time.get_ticks()
                self.entry = self.entry[:-1]
                self._update_confirm()
            if not self.player_keys and event.key == pygame.K_TAB and self.can_confirm:
                self.focus.focus = "confirm" if self.focus.focus == "cancel" else "cancel"
                if sounds:
                    sounds.play_sound(ui.MOVE_SOUND)
                return
        command = self.focus.handle(event, sounds)
        if command is not None:
            if command == (menu_keys.SELECT, "confirm"):
                if sounds:
                    sounds.play_sound(ui.SUCCESS_SOUND)
                self._confirm()
            else:
                if sounds:
                    sounds.play_sound(ui.MOVE_SOUND)
                self.close()

    def draw(self, surface) -> None:
        surface.blit(self.scrim, (0, 0))
        pygame.draw.rect(surface, PANEL_COLOR, self.rect, border_radius=8)
        pygame.draw.rect(surface, PANEL_BORDER_COLOR, self.rect, 3, border_radius=8)
        y = self.rect.y + 30
        for line in self.lines:
            surface.blit(self.font.render(line, True, ui.WHITE), (self.rect.x + 30, y))
            y += self.font.get_linesize()
        if self.typed:
            pygame.draw.rect(surface, ENTRY_COLOR, self.entry_rect, border_radius=4)
            pygame.draw.rect(surface, ui.LIGHT_GREY, self.entry_rect, 2, border_radius=4)
            text = self.font.render(self.entry, True, ui.WHITE)
            rect = text.get_rect(midleft=(self.entry_rect.x + 10, self.entry_rect.centery))
            surface.blit(text, rect)
            if ui.caret_visible(self.blink_start):
                surface.fill(ui.WHITE, (rect.right, rect.top, 2, rect.height))
        self.confirm_button.draw(surface, self.font)
        self.cancel_button.draw(surface, self.font)
        self.focus.draw(surface)
