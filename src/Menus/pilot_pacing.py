"""Pacing controls shared by the training strip and the ship dialog."""

import pygame

from src.training.ppo.display import HARM_PER_DAMAGE, damage
from src.training.ppo.pace import COST_RANGE, DEFAULT_COST_PER_10_SECONDS, LIMIT_SECONDS_RANGE, PaceRule
from src.UI import ui, ui_button, ui_slider
from src.UI.confirm_dialog import PANEL_BORDER_COLOR, PANEL_COLOR, SCRIM_ALPHA


OFF_LABEL = "Off"
OVERRIDE_LABEL = "Override Default Pacing Settings"
PACE_PAST_FIGHT_WARNING = "The fight ends before any quiet cost applies."


def _cost_values(current):
    """One stop per displayed hundredth, with values in training harm."""

    maximum = COST_RANGE[1]
    values = [round(i * HARM_PER_DAMAGE / 100, 4) for i in range(round(damage(maximum) * 100) + 1)]
    # Keep the exact default (0.25), ceiling (1.0) and saved cost even
    # when their two-decimal labels round to a different amount of harm.
    for cost in (DEFAULT_COST_PER_10_SECONDS, maximum, current):
        displayed = round(damage(cost), 2)
        values[round(displayed * 100)] = cost
    return tuple(values)


def slider_specs(pace):
    """Attribute, slider arguments, formatting and widest value."""

    return (
        ("pace_slider", (*LIMIT_SECONDS_RANGE, pace.limit_seconds, "Pace Limit"),
         dict(is_int=True, value_suffix=" s"), LIMIT_SECONDS_RANGE[1]),
        ("cost_slider", (*COST_RANGE, pace.cost_per_10_seconds, "Quiet Cost"),
         dict(values=_cost_values(pace.cost_per_10_seconds), decimal_places=2,
              value_suffix=" / 10 s", display_value=damage), COST_RANGE[1]),
    )


def slider_rule(limit, cost, off):
    return PaceRule(limit_seconds=int(limit.value), on=not off, cost_per_10_seconds=round(float(cost.value), 4))


def off_rects(slider, font):
    size = max(10, font.get_height() - 6)
    right = slider.rect.right - slider.padding_x
    box = pygame.Rect(right - font.size(OFF_LABEL)[0] - 5 - size, slider.rect.y + slider.padding_y + 1, size, size)
    return box, pygame.Rect(box.x - 3, box.y - 3, right - box.x + 6, size + 6)


def draw_box(surface, box, state, enabled=True):
    """A check box with an optional mixed state for the fleet selector."""

    pygame.draw.rect(surface, ui.WHITE if enabled else ui.GREY, box, 2)
    if state is True:
        pygame.draw.rect(surface, ui.BRIGHT_GREEN if enabled else ui.GREY, box.inflate(-8, -8))
    elif state is None:
        inner = box.inflate(-8, -8)
        pygame.draw.rect(surface, ui.BRIGHT_GREEN, inner.inflate(0, -inner.height + 3))


def draw_off(surface, font, box, off, editable, hovered):
    draw_box(surface, box, off, editable)
    color = (ui.WHITE if hovered or off else ui.LIGHT_GREY) if editable else ui.GREY
    label = font.render(OFF_LABEL, True, color)
    surface.blit(label, label.get_rect(midleft=(box.right + 5, box.centery + 1)))


class PaceDialog:
    """Keep edits local until OK, including when switching back to the default."""

    def __init__(self, screen_rect, font, ship, plan, on_apply):
        self.font = font
        self.ship = ship
        self.on_apply = on_apply
        self.closed = False
        self.default = plan.pace
        self.fight_seconds = plan.fight_seconds
        self.override = ship in plan.pace_overrides
        self.draft = plan.pace_for(ship)
        self.scrim = pygame.Surface(screen_rect.size, pygame.SRCALPHA)
        self.scrim.fill((0, 0, 0, SCRIM_ALPHA))
        line = font.get_linesize()
        pad = line + 4
        width = max(int(screen_rect.width * 0.30), font.size(PACE_PAST_FIGHT_WARNING)[0] + 2 * pad)
        height = max(48, int(screen_rect.height * 0.06))
        button_height = max(40, 2 * line)
        self.rect = pygame.Rect(0, 0, width, 5 * pad + 2 * line + 2 * height + button_height)
        self.rect.center = screen_rect.center
        left, top = self.rect.x + pad, self.rect.y + pad
        self.title = font.render(ship, True, ui.WHITE)
        self.title_rect = self.title.get_rect(midtop=(self.rect.centerx, top))
        self.override_box = pygame.Rect(left, top + line + pad, line, line)
        self.override_rect = self.override_box.copy()
        self.override_rect.width += 10 + font.size(OVERRIDE_LABEL)[0]
        y = self.override_rect.bottom + pad // 2
        for name, args, options, _ in slider_specs(self.draft):
            slider = ui_slider.Slider(left, y, width - 2 * pad, *args, height=height, **options)
            setattr(self, name, slider)
            y += height + pad // 2
        self.pace_off_box, self.pace_off_rect = off_rects(self.pace_slider, font)
        # A disabled slider blends an explicit label colour with grey.
        # Inherited values should remain easy to read.
        self.cost_slider.label_color = ui.WHITE
        self._show(self.draft)
        button_width = (width - 3 * pad) // 2
        y = self.rect.bottom - pad - button_height
        self.confirm_button = ui_button.Button(
            left, y, button_width, button_height, "OK", self._confirm, ui.OK_GREEN, ui.OK_GREEN_HI,
        )
        self.cancel_button = ui_button.Button(
            self.rect.right - pad - button_width, y, button_width, button_height, "Cancel",
            self._cancel, ui.MENU_BUTTON_COLOR, ui.MENU_BUTTON_COLOR_HI,
        )

    def _show(self, rule):
        self.pace_off = not rule.on
        self.pace_slider.value = rule.limit_seconds
        self.cost_slider.values = _cost_values(rule.cost_per_10_seconds)
        self.cost_slider.value = rule.cost_per_10_seconds
        for slider in (self.pace_slider, self.cost_slider):
            slider.handle_x = slider.value_to_position(slider.value)
            slider.enabled = self.override and rule.on

    def _rule(self):
        return slider_rule(self.pace_slider, self.cost_slider, self.pace_off)

    def _confirm(self):
        self.on_apply(self.ship, self._rule() if self.override else None)
        self.closed = True

    def _cancel(self):
        self.closed = True

    def handle_event(self, event, sounds=None):
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self._cancel()
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self._confirm()
            return
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.override_rect.collidepoint(event.pos):
                if self.override:
                    self.draft = self._rule()
                self.override = not self.override
                self._show(self.draft if self.override else self.default)
                return
            if self.override and self.pace_off_rect.collidepoint(event.pos):
                self.pace_off = not self.pace_off
                self.pace_slider.enabled = self.cost_slider.enabled = not self.pace_off
                return
            self.confirm_button.handle_event(event, sounds)
            self.cancel_button.handle_event(event, sounds)
        self.pace_slider.handle_event(event, sounds)
        self.cost_slider.handle_event(event, sounds)

    def draw(self, surface):
        mouse = pygame.mouse.get_pos()
        surface.blit(self.scrim, (0, 0))
        pygame.draw.rect(surface, PANEL_COLOR, self.rect, border_radius=8)
        pygame.draw.rect(surface, PANEL_BORDER_COLOR, self.rect, 3, border_radius=8)
        surface.blit(self.title, self.title_rect)
        draw_box(surface, self.override_box, self.override)
        label = self.font.render(OVERRIDE_LABEL, True, ui.WHITE)
        surface.blit(label, label.get_rect(midleft=(self.override_box.right + 10, self.override_box.centery)))
        warning = not self.pace_off and self.pace_slider.value >= self.fight_seconds
        self.pace_slider.label_color = ui.RED if warning else ui.WHITE
        self.pace_slider.draw(surface, self.font)
        self.cost_slider.draw(surface, self.font)
        draw_off(surface, self.font, self.pace_off_box, self.pace_off, self.override,
                 self.pace_off_rect.collidepoint(mouse))
        if warning:
            text = self.font.render(PACE_PAST_FIGHT_WARNING, True, ui.RED)
            surface.blit(text, (self.cost_slider.rect.left, self.cost_slider.rect.bottom + 3))
        self.confirm_button.draw(surface, self.font, mouse)
        self.cancel_button.draw(surface, self.font, mouse)
