import pygame

from src.UI import menu_pointer
from . import ui
import src.const as Const


class Button:
    def __init__(
        self,
        x,
        y,
        width,
        height,
        text,
        callback,
        bg_color=ui.GREY,
        hover_color=ui.LIGHT_GREY,
        text_color=ui.WHITE,
        text_offset=(0, 0),
    ):
        self.rect = pygame.Rect(x, y, width, height)
        self.text = text
        self.callback = callback
        self.bg_color = (*bg_color, 255) if len(bg_color) == 3 else bg_color
        self.hover_color = (*hover_color, 255) if len(hover_color) == 3 else hover_color
        self.text_color = text_color
        self.text_offset = text_offset
        self.enabled = True

    def handle_event(self, event, sound_manager=None):
        if not self.enabled:
            return

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                if sound_manager:
                    sound_manager.play_sound(ui.SUCCESS_SOUND)
                self.callback()

    def draw(self, surface, font, mouse_pos=None):
        if not self.enabled:
            color = (*ui.DARK_GREY, 255)
        else:
            if mouse_pos is None:
                mouse_pos = menu_pointer.position(surface)
            color = (
                self.hover_color if self.rect.collidepoint(mouse_pos) else self.bg_color
            )

        button_surface = pygame.Surface(
            (self.rect.width, self.rect.height), pygame.SRCALPHA
        )
        pygame.draw.rect(
            button_surface, color, button_surface.get_rect(), border_radius=5
        )

        text_color = self.text_color if self.enabled else ui.LIGHT_GREY
        text_surf = font.render(self.text, True, text_color)
        text_rect = text_surf.get_rect(
            center=(
                button_surface.get_rect().centerx + self.text_offset[0],
                button_surface.get_rect().centery + self.text_offset[1],
            )
        )
        button_surface.blit(text_surf, text_rect)

        surface.blit(button_surface, self.rect)


class ToggleButton(Button):
    def __init__(
        self,
        x,
        y,
        width,
        height,
        text,
        callback=None,
        initial_state=False,
        bg_color=ui.MENU_BUTTON_COLOR,
        active_color=ui.BRIGHT_GREEN,
        text_color=ui.WHITE,
        hover_color=ui.MENU_BUTTON_COLOR_HI,
    ):
        super().__init__(
            x, y, width, height, text, callback, bg_color, hover_color, text_color
        )
        self.is_on = initial_state
        self.active_color = (
            (*active_color, 255) if len(active_color) == 3 else active_color
        )

        self.switch_width = int(0.025 * Const.SCREEN_HEIGHT)
        self.switch_height = int(0.025 * Const.SCREEN_HEIGHT)
        self.switch_rect = pygame.Rect(
            self.rect.right - self.switch_width - int(0.005 * Const.SCREEN_WIDTH),
            self.rect.y + int(0.005 * Const.SCREEN_WIDTH),
            self.switch_width,
            self.switch_height,
        )

        self.button_width = self.switch_width // 2
        self.button_height = self.switch_height

    def draw(self, surface, font):
        # Create background surface with alpha
        button_surface = pygame.Surface(
            (self.rect.width, self.rect.height), pygame.SRCALPHA
        )

        if not self.enabled:
            color = (*ui.DARK_GREY, 255)
        else:
            mouse_pos = menu_pointer.position(surface)
            color = (
                self.hover_color if self.rect.collidepoint(mouse_pos) else self.bg_color
            )

        pygame.draw.rect(
            button_surface, color, button_surface.get_rect(), border_radius=5
        )
        surface.blit(button_surface, self.rect)

        text_surf = font.render(self.text, True, self.text_color)
        text_rect = text_surf.get_rect(midleft=(self.rect.x + 10, self.rect.centery))
        surface.blit(text_surf, text_rect)

        switch_color = (
            self.active_color
            if self.is_on
            else (*ui.DARK_RED, 255) if len(ui.DARK_RED) == 3 else ui.DARK_RED
        )
        switch_surface = pygame.Surface(
            (self.switch_rect.width, self.switch_rect.height), pygame.SRCALPHA
        )
        pygame.draw.rect(
            switch_surface,
            switch_color,
            switch_surface.get_rect(),
            border_radius=self.switch_height // 2,
        )
        surface.blit(switch_surface, self.switch_rect)

        button_x = (
            self.switch_rect.right - self.button_width - 2
            if self.is_on
            else self.switch_rect.x + 2
        )
        button_rect = pygame.Rect(0, 0, self.button_width - 2, self.button_height - 4)
        button_surface = pygame.Surface(
            (button_rect.width, button_rect.height), pygame.SRCALPHA
        )
        button_color = (
            self.active_color
            if self.is_on
            else (*ui.DARK_RED, 255) if len(ui.DARK_RED) == 3 else ui.DARK_RED
        )
        pygame.draw.rect(
            button_surface,
            button_color,
            button_rect,
            border_radius=self.button_height // 2,
        )
        surface.blit(button_surface, (button_x, self.switch_rect.y + 2))

    def handle_event(self, event, sound_manager=None):
        if not self.enabled:
            return

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                if sound_manager:
                    sound_manager.play_sound(ui.SUCCESS_SOUND)
                self.is_on = not self.is_on
                if self.callback:
                    self.callback(self.is_on)

    @property
    def value(self):
        return self.is_on


class RadioButton(Button):
    # Its text is centred in the room right of its circle.
    TEXT_OFFSET = (15, 0)

    def __init__(self, x, y, width, height, text, callback, selected=False):
        super().__init__(
            x, y, width, height, text, callback,
            ui.MENU_BUTTON_COLOR, ui.MENU_BUTTON_COLOR_HI,
            text_offset=self.TEXT_OFFSET,
        )
        self.selected = selected

    def draw(self, surface, font, mouse_pos=None):
        super().draw(surface, font, mouse_pos)
        center = (self.rect.x + 20, self.rect.centery)
        color = ui.WHITE if self.enabled else ui.GREY
        selected_color = ui.BRIGHT_GREEN if self.enabled else ui.GREY
        pygame.draw.circle(surface, color, center, 9, 2)
        if self.selected:
            pygame.draw.circle(surface, selected_color, center, 5)


class Checkbox(Button):
    def __init__(
        self,
        x,
        y,
        width,
        height,
        text,
        initial_state=False,
        *,
        text_offset=(0, 0),
        box_offset=(0, 0),
    ):
        super().__init__(
            x, y, width, height, text, None,
            ui.MENU_BUTTON_COLOR, ui.MENU_BUTTON_COLOR_HI,
            text_offset=text_offset,
        )
        self.is_checked = initial_state
        self.box_offset = box_offset

    def handle_event(self, event, sound_manager=None):
        if not self.enabled:
            return
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.rect.collidepoint(event.pos):
            if sound_manager:
                sound_manager.play_sound(ui.SUCCESS_SOUND)
            self.is_checked = not self.is_checked

    def draw(self, surface, font, mouse_pos=None):
        super().draw(surface, font, mouse_pos)
        box = pygame.Rect(
            self.rect.x + 11 + self.box_offset[0],
            self.rect.centery - 9 + self.box_offset[1],
            18,
            18,
        )
        color = ui.WHITE if self.enabled else ui.GREY
        checked_color = ui.BRIGHT_GREEN if self.enabled else ui.GREY
        pygame.draw.rect(surface, color, box, 2)
        if self.is_checked:
            pygame.draw.lines(
                surface,
                checked_color,
                False,
                [(box.left + 3, box.centery), (box.centerx - 1, box.bottom - 4),
                 (box.right - 3, box.top + 3)],
                3,
            )

    @property
    def value(self):
        return self.is_checked


class KeyBinding(Button):
    """One control's key on the Input Keys page: the control's name to the
    left of a box showing its key, or "Press a key..." while it waits for
    one. The page decides which binding waits and what a key press does;
    a key the binding may not keep is shown in red, and a binding whose
    key another took in a swap is lit up a moment (``flash_seconds``)."""

    def __init__(
        self,
        x,
        y,
        width,
        height,
        label,
        key_code,
        name=None,
        bg_color=ui.DARK_GREY,
        hover_color=ui.DARK_GREEN,
        text_color=ui.WHITE,
        border_color=ui.WHITE,
    ):
        super().__init__(
            x,
            y,
            width,
            height,
            text="",
            callback=None,
            bg_color=bg_color,
            hover_color=hover_color,
            text_color=text_color,
        )
        # The key settings' name for the control, and the name shown.
        self.label = label
        self.name = label if name is None else name
        self.key = key_code
        self.waiting_for_key = False
        self.conflict = False
        self.flash_seconds = 0.0
        self.border_color = border_color

    def clicked(self, event):
        return (
            event.type == pygame.MOUSEBUTTONDOWN
            and event.button == 1
            and self.rect.collidepoint(event.pos)
        )

    def key_text(self):
        return pygame.key.name(self.key).upper()

    def draw(self, surface, font, label_font=None):
        label_font = label_font or font
        label_surf = label_font.render(self.name, True, ui.WHITE)
        label_rect = label_surf.get_rect(
            midright=(
                self.rect.x - int(0.01 * Const.SCREEN_WIDTH),
                self.rect.y + self.rect.height // 2,
            )
        )
        surface.blit(label_surf, label_rect)

        lit = self.flash_seconds > 0 or self.rect.collidepoint(menu_pointer.position(surface))
        color = self.hover_color if lit else self.bg_color

        # Alpha-blend the fill while keeping the border fully opaque.
        button_surface = pygame.Surface(self.rect.size, pygame.SRCALPHA)
        pygame.draw.rect(
            button_surface,
            color,
            button_surface.get_rect(),
            border_radius=5,
        )
        surface.blit(button_surface, self.rect)
        border_color = ui.RED if self.conflict and not self.waiting_for_key else self.border_color
        pygame.draw.rect(surface, border_color, self.rect, 2, border_radius=5)

        if self.waiting_for_key:
            display_text = "Press a key..."
            text_color = ui.RED
        else:
            display_text = self.key_text()
            text_color = ui.RED if self.conflict else self.text_color
        key_surf = font.render(display_text, True, text_color)
        surface.blit(key_surf, key_surf.get_rect(center=self.rect.center))
