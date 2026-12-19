import pygame
from . import menu_pointer, ui
import src.const as Const


class Slider:
    def __init__(
        self,
        x,
        y,
        width,
        min_val,
        max_val,
        start_val,
        label,
        is_int=False,
        step=1,
        bg_color=ui.SLIDER_BG,
        hover_color=ui.SLIDER_BG_HI,
        values=None,
        height=None,
        decimal_places=None,
        value_suffix="",
        max_label=None,
        display_value=None,
    ):
        self.bg_rect_height = height if height is not None else int(0.07 * Const.SCREEN_HEIGHT)
        self.rect = pygame.Rect(x, y, width, self.bg_rect_height)
        self.line_width = int(self.bg_rect_height / 15)
        self.padding_x = int(self.bg_rect_height / 5)
        self.padding_y = int(self.bg_rect_height / 5)
        self.handle_radius = int(self.bg_rect_height / 8)
        self.handle_offset = int(self.bg_rect_height * 0.75)
        self.bg_rect = pygame.Rect(
            self.rect.x, self.rect.y, self.rect.width, self.bg_rect_height
        )
        self.line_rect = pygame.Rect(
            self.rect.x + self.padding_x,
            self.rect.y + self.handle_offset - self.line_width,
            self.rect.width - 2 * self.padding_x,
            2 * self.line_width,
        )

        self.min_val = min_val
        self.max_val = max_val
        self.value = start_val
        self.label = label
        self.is_int = is_int
        self.step = step
        self.values = tuple(values) if values is not None else None
        if self.values is not None:
            if len(self.values) < 2 or start_val not in self.values:
                raise ValueError("Slider values must contain the starting value")

        # The lowest value the slider can be moved to, when it can't go as
        # low as its scale: the scale stays, and the part below is shaded.
        self.floor = None
        self.dragging = False
        self.bg_color = (*bg_color, 255) if len(bg_color) == 3 else bg_color
        self.hover_color = (*hover_color, 255) if len(hover_color) == 3 else hover_color
        self.enabled = True
        if decimal_places is not None:
            self.decimal_places = decimal_places
        else:
            self.decimal_places = (
                abs(len(str(self.step).split(".")[-1])) if "." in str(self.step) and "e" not in str(self.step) else 0
            )
        self.value_suffix = value_suffix
        self.display_value = display_value
        # Shown in place of the value at the top of the scale, such as a
        # setting with no limit.
        self.max_label = max_label
        # The label's colour in place of white, such as red for a warning;
        # disabled, it is shown halfway to grey.
        self.label_color = None
        self.handle_x = self.value_to_position(self.value)

    def value_to_position(self, value):
        if self.values is not None:
            ratio = self.values.index(value) / (len(self.values) - 1)
            return self.line_rect.x + int(ratio * self.line_rect.width)
        ratio = (value - self.min_val) / (self.max_val - self.min_val)
        return self.line_rect.x + int(ratio * self.line_rect.width)

    def position_to_value(self, pos_x):
        # The line's last pixel is its top, which a click can't reach past.
        ratio = min(1.0, (pos_x - self.line_rect.x) / max(1, self.line_rect.width - 1))
        if self.values is not None:
            index = round(ratio * (len(self.values) - 1))
            index = max(0, min(len(self.values) - 1, index))
            return self.values[index]
        value = self.min_val + ratio * (self.max_val - self.min_val)
        value = round(value / self.step) * self.step
        return self._above_floor(max(self.min_val, min(self.max_val, value)))

    def _above_floor(self, value):
        return value if self.floor is None else max(self.floor, value)

    def adjust_value(self, increment):
        if self.values is not None:
            index = self.values.index(self.value) + (1 if increment else -1)
            index = max(0, min(len(self.values) - 1, index))
            self.value = self.values[index]
            self.handle_x = self.value_to_position(self.value)
            return
        new_value = self.value + (self.step if increment else -self.step)
        self.value = self._above_floor(max(self.min_val, min(self.max_val, new_value)))
        self.handle_x = self.value_to_position(self.value)

    def handle_event(self, event, sound_manager=None):
        if not self.enabled:
            self.dragging = False
            return
        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:  # Left click
                handle_rect = self.get_handle_rect()
                if handle_rect.collidepoint(event.pos):
                    if sound_manager:
                        sound_manager.play_sound(ui.MOVE_SOUND)
                    self.dragging = True
                elif self.line_rect.collidepoint(event.pos):
                    if sound_manager:
                        sound_manager.play_sound(ui.MOVE_SOUND)
                    self.value = self.position_to_value(event.pos[0])
                    self.handle_x = self.value_to_position(self.value)
            elif event.button in (4, 5) and self.bg_rect.collidepoint(event.pos):
                if sound_manager:
                    sound_manager.play_sound(ui.MOVE_SOUND)
                self.adjust_value(event.button == 4)
        elif event.type == pygame.MOUSEWHEEL and event.y:
            pos = event.pos if hasattr(event, "pos") else pygame.mouse.get_pos()
            if self.bg_rect.collidepoint(pos):
                if sound_manager:
                    sound_manager.play_sound(ui.MOVE_SOUND)
                for _ in range(abs(event.y)):
                    self.adjust_value(event.y > 0)
        elif event.type == pygame.WINDOWFOCUSLOST or event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = False
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            mouse_x = max(self.rect.left, min(self.rect.right, event.pos[0]))
            self.value = self.position_to_value(mouse_x)
            self.handle_x = self.value_to_position(self.value)

    def get_handle_rect(self):
        return pygame.Rect(
            self.handle_x - self.handle_radius,
            self.rect.y - self.handle_radius + self.handle_offset,
            self.handle_radius * 2,
            self.handle_radius * 2,
        )

    def draw(self, surface, font, mouse_pos=None):
        # Create background surface with alpha
        bg_surface = pygame.Surface(self.bg_rect.size, pygame.SRCALPHA)
        if not self.enabled:
            bg_color = (*ui.DARK_GREY, 255)
        else:
            if mouse_pos is None:
                mouse_pos = menu_pointer.position(surface)
            bg_color = self.hover_color if self.bg_rect.collidepoint(mouse_pos) else self.bg_color
        pygame.draw.rect(bg_surface, bg_color, bg_surface.get_rect(), border_radius=5)
        surface.blit(bg_surface, self.bg_rect.topleft)

        # Draw slider line and handle
        pygame.draw.rect(surface, ui.SLIDER_LINE, self.line_rect)
        if self.floor is not None and self.values is None and self.floor > self.min_val:
            below = self.line_rect.copy()
            below.width = max(0, min(self.line_rect.width, self.value_to_position(self.floor) - self.line_rect.x))
            pygame.draw.rect(surface, ui.DARK_GREY, below)
        pygame.draw.circle(
            surface,
            ui.HANDLE_COLOR if self.enabled else ui.GREY,
            (self.handle_x, self.rect.y + self.handle_offset),
            self.handle_radius,
        )

        # Draw label
        label_text = f"{self.label}: {self.format_value()}"
        label_surf = font.render(label_text, True, self._label_color())
        label_rect = label_surf.get_rect(
            topleft=(self.line_rect.x, self.rect.y + self.padding_y)
        )
        surface.blit(label_surf, label_rect)

    def _label_color(self):
        if self.label_color is None:
            return ui.WHITE if self.enabled else ui.GREY
        if self.enabled:
            return self.label_color
        return tuple((own + grey) // 2 for own, grey in zip(self.label_color, ui.GREY))

    def format_value(self):
        if self.max_label is not None and self.values is None and self.value >= self.max_val:
            return self.max_label
        value = self.display_value(self.value) if self.display_value else self.value
        if self.is_int:
            return f"{int(value)}{self.value_suffix}"
        return f"{value:.{self.decimal_places}f}{self.value_suffix}"
