"""Who plays a fleet (spec D12): its pictograms, the selector button that
names the choice, and the overlay that changes it."""

import pygame

from src.UI import menu_keys, ui, ui_button
import src.const as const
from src.configuration import (
    CONTROLLER_CODED,
    CONTROLLER_DEFAULT,
    CONTROLLER_HUMAN,
    CONTROLLER_USER,
    PILOT_CONTROLLERS,
    controller_chain,
    normalize_controller,
)

# The overlay's rows, top to bottom: controller, label, description.
PLAYER_TYPES = (
    (CONTROLLER_DEFAULT, "AI, Default", "Trained pilots that come with the game"),
    (CONTROLLER_USER, "AI, User", "Pilots you trained; other ships fly Default"),
    (CONTROLLER_CODED, "AI, Coded", "Hand-written rules, no trained pilot"),
    (CONTROLLER_HUMAN, "Human", "You fly the ships yourself"),
)
PLAYER_TYPE_CONTROLLERS = tuple(controller for controller, _label, _text in PLAYER_TYPES)
PLAYER_TYPE_LABELS = {controller: label for controller, label, _text in PLAYER_TYPES}
PLAYER_TYPE_DESCRIPTIONS = {controller: text for controller, _label, text in PLAYER_TYPES}
# The letter on an AI's robot: whose pilot flies.
CONTROLLER_LETTERS = {CONTROLLER_DEFAULT: "D", CONTROLLER_USER: "U", CONTROLLER_CODED: "C"}


def player_type_label(controller) -> str:
    """``"Player: AI, Default"``, ``"Player: Human"`` and so on."""

    return f"Player: {PLAYER_TYPE_LABELS[normalize_controller(controller)]}"


# ---------------------------------------------------------------- pictograms

# Drawn this many times larger, then scaled down, for smooth edges.
ICON_SUPERSAMPLE = 4
# The robot's letter, as a share of the icon's height.
ICON_LETTER_HEIGHT = 0.36
_icons = {}


def controller_icon(controller, size, color=ui.WHITE) -> pygame.Surface:
    """A ``size``-pixel square pictogram of who plays: a person for a human,
    a robot with its pilot's letter cut into its body for an AI."""

    controller = normalize_controller(controller)
    size = max(1, int(size))
    color = tuple(color) if len(color) == 4 else (*color, 255)
    key = (controller, size, color)
    icon = _icons.get(key)
    if icon is None:
        big = pygame.Surface(
            (size * ICON_SUPERSAMPLE, size * ICON_SUPERSAMPLE), pygame.SRCALPHA
        )
        if controller == CONTROLLER_HUMAN:
            _paint_person(big, color)
        else:
            _paint_robot(big, color, CONTROLLER_LETTERS[controller])
        icon = pygame.transform.smoothscale(big, (size, size))
        _icons[key] = icon
    return icon


def draw_controller_icon(surface, rect, controller, color=ui.WHITE) -> None:
    """The pictogram, as large as fits ``rect`` and centred in it."""

    rect = pygame.Rect(rect)
    icon = controller_icon(controller, min(rect.width, rect.height), color)
    surface.blit(icon, icon.get_rect(center=rect.center))


def _box(side, left, top, right, bottom) -> pygame.Rect:
    """A rect given in shares of a ``side``-pixel square."""

    x, y = round(left * side), round(top * side)
    return pygame.Rect(x, y, round(right * side) - x, round(bottom * side) - y)


def _paint_person(surface, color) -> None:
    # A head on a neck, and a torso as wide as the robot's body: shoulders
    # rounded over the top, straight sides, and a flat bottom with slightly
    # rounded corners.
    side = surface.get_width()
    pygame.draw.circle(surface, color, (side / 2, 0.215 * side), 0.2 * side)
    pygame.draw.rect(surface, color, _box(side, 0.405, 0.38, 0.595, 0.56))
    pygame.draw.ellipse(surface, color, _box(side, 0.07, 0.51, 0.93, 0.87))
    pygame.draw.rect(
        surface,
        color,
        _box(side, 0.07, 0.69, 0.93, 1.0),
        border_bottom_left_radius=round(0.06 * side),
        border_bottom_right_radius=round(0.06 * side),
    )


def _paint_robot(surface, color, letter) -> None:
    side = surface.get_width()
    clear = (0, 0, 0, 0)
    # Antenna, a square head with ear bolts, a neck, and a body as wide as
    # the person's shoulders.
    pygame.draw.circle(surface, color, (side / 2, 0.04 * side), 0.04 * side)
    pygame.draw.rect(surface, color, _box(side, 0.475, 0.05, 0.525, 0.10))
    pygame.draw.rect(
        surface,
        color,
        _box(side, 0.29, 0.09, 0.71, 0.48),
        border_radius=round(0.035 * side),
    )
    for left in (0.23, 0.71):
        pygame.draw.rect(surface, color, _box(side, left, 0.22, left + 0.06, 0.35))
    pygame.draw.rect(surface, color, _box(side, 0.43, 0.47, 0.57, 0.52))
    pygame.draw.rect(
        surface,
        color,
        _box(side, 0.07, 0.51, 1 - 0.07, 1.0),
        border_radius=round(0.06 * side),
    )
    # Eyes, mouth and the letter are cut out, so the background shows
    # through.
    for left in (0.36, 0.55):
        pygame.draw.rect(surface, clear, _box(side, left, 0.19, left + 0.09, 0.29))
    pygame.draw.rect(surface, clear, _box(side, 0.39, 0.36, 0.61, 0.40))
    glyph = _letter_glyph(letter, ICON_LETTER_HEIGHT * side)
    cut = pygame.mask.from_surface(glyph).to_surface(
        setcolor=(255, 255, 255, 0), unsetcolor=(255, 255, 255, 255)
    )
    bounds = glyph.get_bounding_rect()
    centre = (side / 2, 0.755 * side)
    surface.blit(
        cut,
        (round(centre[0] - bounds.centerx), round(centre[1] - bounds.centery)),
        special_flags=pygame.BLEND_RGBA_MULT,
    )


def _letter_glyph(letter, height) -> pygame.Surface:
    """``letter`` in the bundled bold font, its glyph ``height`` pixels tall."""

    size = max(1, round(height / 0.73))
    glyph = ui.monospace_font(size, bold=True).render(letter, True, ui.WHITE)
    painted = glyph.get_bounding_rect().height
    if painted and painted != round(height):
        size = max(1, round(size * height / painted))
        glyph = ui.monospace_font(size, bold=True).render(letter, True, ui.WHITE)
    return glyph


# ------------------------------------------------------------ selector button

# Inside the selector button: the pictogram's margin, and the gap after it.
SELECTOR_PADDING = 6
SELECTOR_TEXT_GAP = 8


def _label_font(size):
    """UQM's StarCon font, standing in for pygame's default at ``size``."""
    return ui.uqm_font(size)


class PlayerTypeButton(ui_button.Button):
    """Names who plays a fleet, with its pictogram; a click calls
    ``callback`` to open the overlay that changes it.

    ``value`` is the player's choice, kept even when no ship can fly it
    (``available``): the button then shows what the choice falls back to,
    ``shown``, which is also what flies, and the choice returns once a
    pilot exists."""

    def __init__(
        self,
        x,
        y,
        width,
        height,
        callback=None,
        initial_state=CONTROLLER_HUMAN,
        bg_color=ui.MENU_BUTTON_COLOR,
        hover_color=ui.MENU_BUTTON_COLOR_HI,
        text_color=ui.WHITE,
        available=PILOT_CONTROLLERS,
    ):
        super().__init__(
            x, y, width, height, "", callback, bg_color, hover_color, text_color
        )
        self.choice = CONTROLLER_HUMAN
        self.available = frozenset()
        self.set_available(available)
        self.set_setting(initial_state)

    def set_setting(self, setting) -> None:
        self.choice = normalize_controller(setting)

    def set_available(self, pilot_controllers) -> None:
        """The pilots some ship can fly; Coded and Human always can."""

        self.available = frozenset(pilot_controllers) | {CONTROLLER_CODED, CONTROLLER_HUMAN}

    def is_available(self, controller) -> bool:
        return controller in self.available

    @property
    def shown(self) -> str:
        """The controller the button shows: the choice, or its fallback."""

        return next(
            (controller for controller in controller_chain(self.choice) if controller in self.available),
            CONTROLLER_CODED,
        )

    @property
    def value(self) -> str:
        """The player's choice (``configuration.CONTROLLERS``)."""

        return self.choice

    @property
    def text(self) -> str:
        return player_type_label(self.shown)

    @text.setter
    def text(self, _value) -> None:
        # The label always names the shown controller.
        pass

    def handle_event(self, event, sound_manager=None):
        if not self.enabled:
            return
        if event.type != pygame.MOUSEBUTTONDOWN or event.button != 1:
            return
        if not self.rect.collidepoint(event.pos):
            return
        if sound_manager:
            sound_manager.play_sound(ui.SUCCESS_SOUND)
        if self.callback:
            self.callback()

    def icon_rect(self) -> pygame.Rect:
        side = self.rect.height - 2 * SELECTOR_PADDING
        return pygame.Rect(
            self.rect.left + SELECTOR_PADDING + 2,
            self.rect.top + SELECTOR_PADDING,
            side,
            side,
        )

    def text_room(self) -> pygame.Rect:
        left = self.icon_rect().right + SELECTOR_TEXT_GAP
        return pygame.Rect(
            left, self.rect.top, self.rect.right - SELECTOR_PADDING - left, self.rect.height
        )

    def label_font(self, font):
        """``font`` (a ``ui.uqm_font``), or a smaller one if the label
        doesn't fit beside the pictogram."""

        room = self.text_room().width
        width = font.size(self.text)[0]
        if width <= room:
            return font
        size = max(1, int(font.point_size * room / width))
        while size > 1 and _label_font(size).size(self.text)[0] > room:
            size -= 1
        return _label_font(size)

    def draw(self, surface, font, mouse_pos=None):
        if not self.enabled:
            color = (*ui.DARK_GREY, 255)
        else:
            if mouse_pos is None:
                mouse_pos = pygame.mouse.get_pos()
            color = (
                self.hover_color if self.rect.collidepoint(mouse_pos) else self.bg_color
            )
        button_surface = pygame.Surface(self.rect.size, pygame.SRCALPHA)
        pygame.draw.rect(
            button_surface, color, button_surface.get_rect(), border_radius=5
        )
        surface.blit(button_surface, self.rect)

        ink = self.text_color if self.enabled else ui.LIGHT_GREY
        draw_controller_icon(surface, self.icon_rect(), self.shown, ink)
        text_surf = self.label_font(font).render(self.text, True, ink)
        room = self.text_room()
        text_rect = ui.centered_text_rect(text_surf, room)
        text_rect.left = room.left
        surface.blit(text_surf, text_rect)


# ------------------------------------------------------------------ overlay

PICKER_BORDER_WIDTH = 5
PICKER_GAP = 3
PICKER_BOX_COLOR = const.SHIP_BOX_BACKGROUND_COLOR
PICKER_ROW_COLOR = const.SHIP_PANEL_BACKGROUND_COLOR
PICKER_SELECTED_ALPHA = 110
PICKER_HOVER_ALPHA = 60


class PlayerTypePicker:
    """The four player types, over one player's fleet: a click on one picks
    it; one no ship can fly is greyed out."""

    def __init__(self, player, anchor_rect, shown, available):
        self.player = player
        self.shown = normalize_controller(shown)
        self.available = frozenset(available)
        self.color = const.P1_COLOR if player == 1 else const.P2_COLOR
        self.title_font = _label_font(int(const.SCREEN_HEIGHT * 0.042))
        self.label_font = _label_font(int(const.SCREEN_HEIGHT * 0.034))
        self.description_font = _label_font(int(const.SCREEN_HEIGHT * 0.024))

        anchor_rect = pygame.Rect(anchor_rect)
        content_width = int(anchor_rect.width * 0.8)
        title_height = int(const.SCREEN_HEIGHT * 0.055)
        row_height = int(const.SCREEN_HEIGHT * 0.075)
        rows = len(PLAYER_TYPES)
        content_height = title_height + rows * row_height + (rows + 2) * PICKER_GAP
        self.rect = pygame.Rect(
            0,
            0,
            content_width + 2 * PICKER_BORDER_WIDTH,
            content_height + 2 * PICKER_BORDER_WIDTH,
        )
        self.rect.center = anchor_rect.center
        self.content_rect = self.rect.inflate(
            -2 * PICKER_BORDER_WIDTH, -2 * PICKER_BORDER_WIDTH
        )
        inner_width = content_width - 2 * PICKER_GAP
        self.title_rect = pygame.Rect(
            self.content_rect.left + PICKER_GAP,
            self.content_rect.top + PICKER_GAP,
            inner_width,
            title_height,
        )
        button_width = int(inner_width * 0.22)
        button_height = int(const.SCREEN_HEIGHT * 0.045)
        self.cancel_rect = pygame.Rect(
            self.title_rect.right - button_width,
            self.title_rect.centery - button_height // 2,
            button_width,
            button_height,
        )
        self.row_rects = {}
        top = self.title_rect.bottom + PICKER_GAP
        for controller in PLAYER_TYPE_CONTROLLERS:
            self.row_rects[controller] = pygame.Rect(
                self.title_rect.left, top, inner_width, row_height
            )
            top += row_height + PICKER_GAP
        # The keyboard focus: a player type, or "cancel". It starts on the
        # one shown.
        self.focus = (
            self.shown
            if self.is_available(self.shown)
            else next(iter(self.focus_rects()))
        )

    def is_available(self, controller) -> bool:
        return controller in self.available

    def focus_rects(self):
        """What the keyboard focus can be on, and where: the player types
        some ship can fly, and Cancel."""

        rects = {
            controller: rect
            for controller, rect in self.row_rects.items()
            if self.is_available(controller)
        }
        rects["cancel"] = self.cancel_rect
        return rects

    def controller_at(self, pos):
        """The available player type at ``pos``, or None."""

        for controller, rect in self.row_rects.items():
            if rect.collidepoint(pos) and self.is_available(controller):
                return controller
        return None

    def closes_at(self, pos) -> bool:
        """Whether a click at ``pos`` dismisses the overlay unchanged."""

        return not self.rect.collidepoint(pos) or self.cancel_rect.collidepoint(pos)

    def draw(self, screen, mouse_pos=None):
        if mouse_pos is None:
            mouse_pos = pygame.mouse.get_pos()
        pygame.draw.rect(screen, self.color, self.rect)
        pygame.draw.rect(screen, PICKER_BOX_COLOR, self.content_rect)

        title = self.title_font.render(
            f"Player {self.player}: Who Plays?", True, ui.WHITE
        )
        title_room = self.title_rect.copy()
        title_room.width = self.cancel_rect.left - PICKER_GAP - title_room.left
        screen.blit(title, title.get_rect(center=title_room.center))

        cancel_color = (
            ui.CAN_RED_HI if self.cancel_rect.collidepoint(mouse_pos) else ui.CAN_RED
        )
        pygame.draw.rect(screen, cancel_color, self.cancel_rect, border_radius=5)
        cancel_text = self.title_font.render("Cancel", True, ui.WHITE)
        screen.blit(cancel_text, ui.centered_text_rect(cancel_text, self.cancel_rect))

        for controller, rect in self.row_rects.items():
            self._draw_row(screen, controller, rect, mouse_pos)

        focus_rect = self.focus_rects().get(self.focus)
        if focus_rect is not None:
            menu_keys.draw_focus(
                screen,
                focus_rect,
                5 if self.focus == "cancel" else 0,
                players=(self.player,),
            )

    def _draw_row(self, screen, controller, rect, mouse_pos):
        available = self.is_available(controller)
        pygame.draw.rect(screen, PICKER_ROW_COLOR, rect)
        if controller == self.shown:
            tint = pygame.Surface(rect.size, pygame.SRCALPHA)
            tint.fill((*self.color, PICKER_SELECTED_ALPHA))
            screen.blit(tint, rect)
            pygame.draw.rect(screen, ui.WHITE, rect, 2)
        elif available and rect.collidepoint(mouse_pos):
            tint = pygame.Surface(rect.size, pygame.SRCALPHA)
            tint.fill((*self.color, PICKER_HOVER_ALPHA))
            screen.blit(tint, rect)
            pygame.draw.rect(screen, ui.WHITE, rect, 1)

        ink = ui.WHITE if available else ui.GREY
        note_ink = ui.LIGHT_GREY if available else ui.GREY
        margin = rect.height // 8
        icon_rect = pygame.Rect(
            rect.left + 2 * margin, rect.top + margin, rect.height - 2 * margin, rect.height - 2 * margin
        )
        draw_controller_icon(screen, icon_rect, controller, ink)

        text_left = icon_rect.right + 3 * margin
        label = self.label_font.render(PLAYER_TYPE_LABELS[controller], True, ink)
        note = self.description_font.render(
            PLAYER_TYPE_DESCRIPTIONS[controller], True, note_ink
        )
        gap = margin // 2
        block = label.get_height() + gap + note.get_height()
        top = rect.centery - block // 2
        screen.blit(label, (text_left, top))
        screen.blit(note, (text_left, top + label.get_height() + gap))
