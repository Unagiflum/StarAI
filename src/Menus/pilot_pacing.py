"""Damage and pacing controls shared by the training strip and ship dialog."""

import pygame

from src.training.contracts import SHIP_TYPE_CATALOG_ORDER
from src.training.harm import harm_profile_for_name
from src.training.ppo.damage_rewards import DamageRewards
from src.training.ppo.display import HARM_PER_DAMAGE, damage
from src.training.ppo.pace import COST_RANGE, DEFAULT_COST_PER_10_SECONDS, LIMIT_SECONDS_RANGE, PaceRule
from src.UI import menu_keys, ui, ui_button, ui_slider
from src.UI.window_focus import WindowFocus
from src.UI.confirm_dialog import PANEL_BORDER_COLOR, PANEL_COLOR, SCRIM_ALPHA


OFF_LABEL = "Off"
OVERRIDE_LABEL = "Override Default Pacing Settings"
DAMAGE_OVERRIDE_LABEL = "Override Default Damage Rewards"
PACE_PAST_FIGHT_WARNING = "The fight ends before any quiet cost applies."
DAMAGE_UNIT = "1.00 damage = destroying a full-health 30-point ship."
TAKEN_TOOLTIP = (
    "Training adds damage dealt to the reward and subtracts damage taken × this multiplier. "
    "Lower values reduce the penalty for damage and ship loss."
)
EXPONENT_TOOLTIP = (
    "Scales damage dealt and taken during training by the damaged ship's cost. "
    "At 0.00, cost has no effect. At 1.00, doubling the cost doubles the weight."
)
PACE_LIMIT_TOOLTIP = (
    "Quiet Cost starts after this many seconds without pressure. "
    "Hits, shots on target and imminent rams count as pressure. Off disables the penalty."
)
QUIET_COST_TOOLTIP = (
    "Past the pace limit, the training reward drops at a rate of {cost:.2f} damage per 10 s.\n"
    "At standard scoring, that's worth {low:.0%} ({low_ship}) to {high:.0%} ({high_ship}) of a full crew.\n"
    f"{DAMAGE_UNIT}"
)


def crew_shares(cost: float) -> tuple[tuple[float, str], tuple[float, str]]:
    """Quiet cost as a share of the damage from losing a full crew, lowest and highest."""

    shares = []
    for ship in SHIP_TYPE_CATALOG_ORDER:
        profile = harm_profile_for_name(ship)
        full = profile.crew_damage(profile.normal_crew) if profile is not None else 0.0
        if full > 0:
            shares.append((float(cost) / full, ship))
    return min(shares), max(shares)


def setting_tooltip(controls, slider):
    """Explain the same settings for the fleet and individual ships."""

    if slider is controls.taken_slider:
        return TAKEN_TOOLTIP
    if slider is controls.exponent_slider:
        return EXPONENT_TOOLTIP
    if slider is controls.pace_slider:
        return PACE_LIMIT_TOOLTIP
    cost = float(slider.value)
    (low, low_ship), (high, high_ship) = crew_shares(cost)
    text = QUIET_COST_TOOLTIP.format(
        cost=damage(cost), low=low, low_ship=low_ship, high=high, high_ship=high_ship
    )
    if controls.pace_off:
        text += "\nPace limit off. No penalty applies."
    return text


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


def damage_specs(rewards):
    """Discrete stops keep wheel and drag values identical at every hundredth."""

    return (
        ("taken_slider", (0, 2, rewards.taken, "Damage Taken"),
         dict(values=tuple(i / 100 for i in range(201)), decimal_places=2, value_suffix="×")),
        ("exponent_slider", (0, 1, rewards.exponent, "Cost Exponent"),
         dict(values=tuple(i / 100 for i in range(101)), decimal_places=2)),
    )


def slider_specs(pace):
    """Attribute, slider arguments and formatting."""

    return (
        ("pace_slider", (*LIMIT_SECONDS_RANGE, pace.limit_seconds, "Pace Limit"),
         dict(is_int=True, value_suffix=" s")),
        ("cost_slider", (*COST_RANGE, pace.cost_per_10_seconds, "Quiet Cost"),
         dict(values=_cost_values(pace.cost_per_10_seconds), decimal_places=2,
              value_suffix=" / 10 s", display_value=damage)),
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


class ShipSettingsDialog:
    """Keep edits local until OK, including when switching back to the default."""

    def __init__(self, screen_rect, font, ship, plan, on_apply):
        self.font = font
        self.ship = ship
        self.on_apply = on_apply
        self.closed = False
        self.focus = WindowFocus()
        self.default = plan.pace
        self.fight_seconds = plan.fight_seconds
        self.override = ship in plan.pace_overrides
        self.draft = plan.pace_for(ship)
        self.damage_default = plan.damage_rewards
        self.damage_override = ship in plan.damage_overrides
        self.damage_draft = plan.damage_for(ship)
        self.scrim = pygame.Surface(screen_rect.size, pygame.SRCALPHA)
        self.scrim.fill((0, 0, 0, SCRIM_ALPHA))
        line = font.get_linesize()
        pad = line + 4
        width = max(int(screen_rect.width * 0.30), font.size(PACE_PAST_FIGHT_WARNING)[0] + 2 * pad)
        height = max(48, int(screen_rect.height * 0.06))
        button_height = max(40, 2 * line)
        self.rect = pygame.Rect(0, 0, width, 7 * pad + 3 * line + 4 * height + button_height)
        self.rect.center = screen_rect.center
        left, top = self.rect.x + pad, self.rect.y + pad
        self.title = font.render(ship, True, ui.WHITE)
        self.title_rect = self.title.get_rect(midtop=(self.rect.centerx, top))

        def group(y, label, specs):
            box = pygame.Rect(left, y, line, line)
            hit = box.copy()
            hit.width += 10 + font.size(label)[0]
            y = box.bottom + pad // 2
            for name, args, options in specs:
                slider = ui_slider.Slider(left, y, width - 2 * pad, *args, height=height, **options)
                slider.label_color = ui.WHITE  # Keep inherited values readable when disabled.
                setattr(self, name, slider)
                y += height + pad // 2
            return box, hit

        self.damage_box, self.damage_rect = group(
            top + line + pad, DAMAGE_OVERRIDE_LABEL, damage_specs(self.damage_draft),
        )
        self.override_box, self.override_rect = group(
            self.exponent_slider.rect.bottom + pad, OVERRIDE_LABEL, slider_specs(self.draft),
        )
        self.pace_off_box, self.pace_off_rect = off_rects(self.pace_slider, font)
        self._show_damage(self.damage_draft)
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

    def _show_damage(self, rewards):
        for slider, value in ((self.taken_slider, rewards.taken), (self.exponent_slider, rewards.exponent)):
            slider.value = value
            slider.handle_x = slider.value_to_position(value)
            slider.enabled = self.damage_override

    def _damage(self):
        return DamageRewards(self.taken_slider.value, self.exponent_slider.value)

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
        self.on_apply(self.ship, self._rule() if self.override else None,
                      self._damage() if self.damage_override else None)
        self.closed = True

    def _cancel(self):
        self.closed = True

    def _controls(self):
        rects = {"damage": self.damage_rect}
        if self.damage_override:
            rects[self.taken_slider] = self.taken_slider.rect
            rects[self.exponent_slider] = self.exponent_slider.rect
        rects["override"] = self.override_rect
        if self.override:
            rects["off"] = self.pace_off_rect
            if not self.pace_off:
                rects[self.pace_slider] = self.pace_slider.rect
                rects[self.cost_slider] = self.cost_slider.rect
        rects[self.confirm_button] = self.confirm_button.rect
        rects[self.cancel_button] = self.cancel_button.rect
        return rects

    def handle_event(self, event, sounds=None):
        if menu_keys.back_click(event) or event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            self._cancel()
            return
        target = self.focus.handle(event, self._controls(), sounds)
        if target == "damage":
            if self.damage_override:
                self.damage_draft = self._damage()
            self.damage_override = not self.damage_override
            self._show_damage(self.damage_draft if self.damage_override else self.damage_default)
        elif target == "override":
            if self.override:
                self.draft = self._rule()
            self.override = not self.override
            self._show(self.draft if self.override else self.default)
        elif target == "off":
            self.pace_off = not self.pace_off
            self.pace_slider.enabled = self.cost_slider.enabled = not self.pace_off
        elif target in (self.confirm_button, self.cancel_button):
            if sounds:
                sounds.play_sound(ui.SUCCESS_SOUND)
            target.callback()
        elif event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and self.focus.target is None:
            self._confirm()
        else:
            for slider in (self.taken_slider, self.exponent_slider, self.pace_slider, self.cost_slider):
                slider.handle_event(event, sounds)

    def draw(self, surface):
        mouse = pygame.mouse.get_pos()
        surface.blit(self.scrim, (0, 0))
        pygame.draw.rect(surface, PANEL_COLOR, self.rect, border_radius=8)
        pygame.draw.rect(surface, PANEL_BORDER_COLOR, self.rect, 3, border_radius=8)
        surface.blit(self.title, self.title_rect)
        for box, state, text in ((self.damage_box, self.damage_override, DAMAGE_OVERRIDE_LABEL),
                                 (self.override_box, self.override, OVERRIDE_LABEL)):
            draw_box(surface, box, state)
            label = self.font.render(text, True, ui.WHITE)
            surface.blit(label, label.get_rect(midleft=(box.right + 10, box.centery)))
        self.taken_slider.draw(surface, self.font)
        self.exponent_slider.draw(surface, self.font)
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
        self.focus.draw(surface, self._controls(), mouse)
        for slider in (self.taken_slider, self.exponent_slider, self.pace_slider, self.cost_slider):
            if slider.rect.collidepoint(mouse):
                ui.draw_tooltip(surface, self.font, setting_tooltip(self, slider), mouse, slider.rect)
                break
