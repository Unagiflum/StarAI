"""Who plays a fleet (spec D12): its pictograms, the selector button that
names the choice, and the overlay that changes it."""

from io import BytesIO

import pygame

from src.UI import menu_keys, ui, ui_button
import src.const as const
from src.configuration import (
    CONTROLLER_CODED,
    CONTROLLER_DEFAULT,
    CONTROLLER_HUMAN,
    CONTROLLER_ORIGINAL,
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
    (CONTROLLER_ORIGINAL, "AI, Original", "UQM Awesome, no perception delay"),
    (CONTROLLER_HUMAN, "Human", "You fly the ships yourself"),
)
PLAYER_TYPE_CONTROLLERS = tuple(controller for controller, _label, _text in PLAYER_TYPES)
PLAYER_TYPE_LABELS = {controller: label for controller, label, _text in PLAYER_TYPES}
PLAYER_TYPE_DESCRIPTIONS = {controller: text for controller, _label, text in PLAYER_TYPES}
# The letter on an AI's robot: whose pilot flies.
CONTROLLER_LETTERS = {
    CONTROLLER_DEFAULT: "D", CONTROLLER_USER: "U", CONTROLLER_CODED: "C", CONTROLLER_ORIGINAL: "O",
}


def player_type_label(controller) -> str:
    """``"Player: AI, Default"``, ``"Player: Human"`` and so on."""

    return f"Player: {PLAYER_TYPE_LABELS[normalize_controller(controller)]}"


# ---------------------------------------------------------------- pictograms

# Drawn this many times larger, then scaled down, for smooth edges.
ICON_SUPERSAMPLE = 4
_icons = {}

# Flight crew pictograms on a 100 by 100 grid. The even-odd fill leaves
# the details transparent on both the HUD and the tinted menu buttons.
# Head, ears and neck, then the collar and the jacket with shoulder tabs.
_HUMAN_PATH = """
    M29 25 C28 11 35 1 50 1 S72 11 71 25
    C78 21 77 29 74 35 Q72 39 69 38 Q66 46 61 50 V54 Q61 57 65 59
    L50 71 35 59 Q39 57 39 54 V50 Q34 46 31 38 Q28 39 26 35 C23 29 22 21 29 25 Z

    M35 64 L50 77 65 64 68 68 50 86 32 68 Z
    M27 65 L50 93 73 65 87 72 Q96 76 96 88 V96 Q96 99 93 99 H7
    Q4 99 4 96 V88 Q4 76 13 72 Z
    M14 77 L26 71 29 75 16 81 Z M86 77 L74 71 71 75 84 81 Z
"""

# One robot for every AI. The visor surrounds two inward-sloping eyes.
# The last path is the chest, which takes the pilot's letter below.
_ROBOT_PATH = """
    M31 12 H47.5 V10.4 A5.5 5.5 0 1 1 52.5 10.4 V12 H69
    Q79 12 79 22 V42 Q79 52 69 52 H31 Q21 52 21 42 V22 Q21 12 31 12 Z
    M36 20 H64 A10 10 0 0 1 64 40 H36 A10 10 0 0 1 36 20 Z
    M35 24.5 L46 28 V30 Q46 35.5 41 35.5 Q35 35.5 35 28 Z
    M65 24.5 L54 28 V30 Q54 35.5 59 35.5 Q65 35.5 65 28 Z
    M43 44 H57 V48 H43 Z

    M17 23 V41 H14 Q10 41 10 37 V27 Q10 23 14 23 Z
    M83 23 V41 H86 Q90 41 90 37 V27 Q90 23 86 23 Z
    M21 59 L16 87 H4 V78 Q4 64 21 59 Z M79 59 L84 87 H96 V78 Q96 64 79 59 Z
    M27 57 H73 L80 94 Q81 99 75 99 H25 Q19 99 20 94 Z
"""
_LETTER_PATHS = {
    "D": (
        "M38 63 H49 Q62 63 62 76 V80 Q62 93 49 93 H38 Z "
        "M45 69 V87 H49 Q55 87 55 80 V76 Q55 69 49 69 Z"
    ),
    "U": (
        "M38 63 H45 V82 Q45 87.5 50 87.5 T55 82 V63 H62 V82 "
        "Q62 94 50 94 T38 82 Z"
    ),
    "C": (
        "M62.5 72.5 H55.5 Q55 68.4 50.4 68.4 Q44.6 68.4 44.6 77.8 "
        "Q44.6 87.5 50.4 87.5 Q55 87.5 55.6 82.6 H62.6 Q62 94 50.4 94 "
        "Q37.2 94 37.2 77.8 Q37.2 62 50.4 62 Q61.5 62 62.5 72.5 Z"
    ),
    "O": (
        "M50 62 Q63 62 63 78 Q63 94 50 94 Q37 94 37 78 Q37 62 50 62 Z "
        "M50 68.5 Q44 68.5 44 78 Q44 87.5 50 87.5 Q56 87.5 56 78 Q56 68.5 50 68.5 Z"
    ),
}


def controller_icon(controller, size, color=ui.WHITE) -> pygame.Surface:
    """A person for a human, or a robot with its pilot's letter cut out."""

    controller = normalize_controller(controller)
    size = max(1, int(size))
    color = tuple(color) if len(color) == 4 else (*color, 255)
    key = (controller, size, color)
    icon = _icons.get(key)
    if icon is None:
        if controller == CONTROLLER_HUMAN:
            path = _HUMAN_PATH
        else:
            path = _ROBOT_PATH + _LETTER_PATHS[CONTROLLER_LETTERS[controller]]
        # Give the SVG exact dimensions so the rasterizer doesn't round
        # the picker icon up from 216 to 217 pixels before downscaling.
        side = size * ICON_SUPERSAMPLE
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{side}" height="{side}" '
            'viewBox="0 0 100 100">'
            f'<path fill-rule="evenodd" d="{path}"/></svg>'
        )
        big = pygame.image.load(BytesIO(svg.encode("ascii")), "player.svg")
        icon = pygame.transform.smoothscale(big, (size, size))
        # The vector supplies coverage. Tint every pixel equally so the
        # edges stay bright against the player's colour.
        icon.fill(ui.WHITE, special_flags=pygame.BLEND_RGB_MAX)
        icon.fill(color, special_flags=pygame.BLEND_RGBA_MULT)
        _icons[key] = icon
    return icon


def draw_controller_icon(surface, rect, controller, color=ui.WHITE) -> None:
    """The pictogram, as large as fits ``rect`` and centred in it."""

    rect = pygame.Rect(rect)
    icon = controller_icon(controller, min(rect.width, rect.height), color)
    surface.blit(icon, icon.get_rect(center=rect.center))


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
        """Human and both scripted controllers are always available."""

        self.available = frozenset(pilot_controllers) | {
            CONTROLLER_CODED, CONTROLLER_ORIGINAL, CONTROLLER_HUMAN,
        }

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
    """The player types, over one player's fleet: a click on one picks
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

        for rect in self.focus_rects().values():
            if rect.collidepoint(mouse_pos):
                menu_keys.draw_hover(screen, rect)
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
