import pygame

from src.UI import menu_keys, menu_pointer, ui, ui_button, ui_box
from src.UI.player_type import PlayerTypeButton, PlayerTypePicker
from src.UI.match_dialog import exit_menu
from src.UI.training_cue import draw_training_cue
from src.UI.ship_sprites import (
    fit_ship_sprites,
    load_menu_ship_sprites,
    populate_fleet_panel,
    scale_ship_sprites,
)
import src.const as const
from src.Battle import battle
from src.frame_timing import PresentationClock
from src.configuration import (
    CONTROLLER_CODED,
    CONTROLLER_DEFAULT,
    CONTROLLER_HUMAN,
    CONTROLLER_ORIGINAL,
    CONTROLLER_USER,
    PILOT_CONTROLLERS,
    Fleets,
    FleetsRepository,
    PlayerFleet,
    normalize_controller,
)
from src.Menus import pick_ship
from src.persistence import PersistenceValidationError
from src.Objects.Ships.catalog import SHIP_DEFINITIONS
from src.training.model_registry import PilotRepository

# Display settings
SELECTION_ICON_SIZE = const.SELECTION_ICON_SIZE
FLEET_ICON_SIZE = const.FLEET_ICON_SIZE
cost_FONT_SIZE = int(const.SCREEN_HEIGHT * 0.03)
TITLE_FONT_SIZE = int(const.SCREEN_HEIGHT * 0.08)
PICKER_COLS = 5
PICKER_ROWS = 5
PICKER_CAPACITY = PICKER_COLS * PICKER_ROWS
MODAL_SHADE_ALPHA = 165
PICKER_CELL_COLOR = const.SHIP_PANEL_BACKGROUND_COLOR
PICKER_BOX_COLOR = const.SHIP_BOX_BACKGROUND_COLOR
PICKER_CELL_GAP = 3
PICKER_BORDER_WIDTH = 5
PICKER_AI_DOT_DIAMETER = 4
PICKER_AI_DOT_GAP = 2
# A ship's AI pilots, a dot each, in the picker: its Default pilot, the
# player's own, then Coded and Original. Each has its own place in
# the row, kept when a ship lacks one before it.
PICKER_PILOT_DOT_COLORS = {
    CONTROLLER_DEFAULT: (0, 255, 0),
    CONTROLLER_USER: (255, 190, 0),
    CONTROLLER_CODED: (60, 150, 255),
    CONTROLLER_ORIGINAL: (235, 124, 255),
}
# A row under the catalog says what the dots mean, for the pilots any ship
# has: "Has AI Pilot:", then each dot and its player type's name for it, as
# on the player selector.
PICKER_LEGEND_LABEL = "Has AI Pilot:"
PICKER_PILOT_NAMES = {
    CONTROLLER_DEFAULT: "Default",
    CONTROLLER_USER: "User",
    CONTROLLER_CODED: "Coded",
    CONTROLLER_ORIGINAL: "Original",
}
PICKER_LEGEND_HEIGHT = int(const.SCREEN_HEIGHT * 0.021)
PICKER_LEGEND_FONT_SIZE = int(const.SCREEN_HEIGHT * 0.027)
PICKER_LEGEND_DOT_DIAMETER = 10
# The catalog's cells, 142 pixels, the size they were when one picker sat in
# the middle of the screen; its title row, with Cancel, above them.
PICKER_CELL_SIZE = int(const.SCREEN_HEIGHT * 0.148)
PICKER_TITLE_HEIGHT = int(const.SCREEN_HEIGHT * 0.048)
# The player selector is wide enough for its widest label, "Player: AI,
# Default", in StarCon beside its pictogram; the ship screen puts its own
# there, at the same width.
FLEET_CONTROL_WEIGHTS = {
    "ai": 40,
    "one_of_each": 18,
    "2x": 10,
    "4x": 10,
    "fill": 10,
    "clear": 12,
}


# The control row fills the space between the title and the fleets, tall
# enough for the player selector's pictogram; the fleets stay put.
FLEET_TOP = int(0.15 * const.SCREEN_HEIGHT)
CONTROL_ROW_TOP = int(0.0875 * const.SCREEN_HEIGHT)
CONTROL_ROW_HEIGHT = FLEET_TOP - ui.button_spaceV - CONTROL_ROW_TOP


# Each player's fleet column, and their half of the screen: their keys and
# clicks there are theirs, and an overlay of theirs (a ship picker or the
# player types) sits over their controls and fleet, so both players can
# pick at once.
FLEET_COLUMNS = {
    1: int(0.033 * const.SCREEN_WIDTH),
    2: int(const.SCREEN_WIDTH // 2 + (0.016 * const.SCREEN_WIDTH)),
}


def player_half(player):
    """Player 1's left half of the screen, or player 2's right."""

    middle = const.SCREEN_WIDTH // 2
    if player == 1:
        return pygame.Rect(0, 0, middle, const.SCREEN_HEIGHT)
    return pygame.Rect(middle, 0, const.SCREEN_WIDTH - middle, const.SCREEN_HEIGHT)


def player_at(pos):
    """The player whose half ``pos`` is on."""

    return 1 if pos[0] < const.SCREEN_WIDTH // 2 else 2


# A ship picker's top, just under the screen's title.
PICKER_TOP = int(const.SCREEN_HEIGHT * 0.075)


def fleet_view(player):
    """The player's controls and fleet, from the control row's top to the
    fleet's bottom: what their overlays go over."""

    return pygame.Rect(
        FLEET_COLUMNS[player],
        CONTROL_ROW_TOP,
        ui.SELECTION_WIDTH,
        FLEET_TOP + ui.FLEET_HEIGHT - CONTROL_ROW_TOP,
    )


def picker_band():
    """Where a ship picker may reach: from under the screen's title to
    just above Confirm and Cancel."""

    return pygame.Rect(
        0,
        PICKER_TOP,
        const.SCREEN_WIDTH,
        ui.ok_button_top - ui.button_spaceV - PICKER_TOP,
    )


def player_control_rects(column_start):
    """The control row over the fleet whose column starts at ``column_start``."""

    return fleet_control_rects(
        column_start,
        CONTROL_ROW_TOP,
        ui.SELECTION_WIDTH,
        CONTROL_ROW_HEIGHT,
        ui.button_spaceH,
    )


def fleet_control_rects(column_start, top, width, height, gap):
    """Lay out the fleet controls in one row exactly as wide as the fleet."""
    available_width = width - gap * (len(FLEET_CONTROL_WEIGHTS) - 1)
    items = tuple(FLEET_CONTROL_WEIGHTS.items())
    rects = {}
    left = column_start
    remaining_width = available_width
    for index, (name, weight) in enumerate(items):
        if index == len(items) - 1:
            control_width = remaining_width
        else:
            control_width = available_width * weight // 100
        rects[name] = pygame.Rect(left, top, control_width, height)
        left += control_width + gap
        remaining_width -= control_width
    return rects


class ShipPickerModal:
    """A player's fixed 5x5 catalog, centred over their controls and fleet
    and reaching a little past them on every side."""

    def __init__(
        self,
        player,
        slot_index,
        ships_data,
        sprites,
        quantity=1,
        title_label=None,
        pilot_sources=None,
    ):
        self.player = player
        self.slot_index = slot_index
        self.quantity = quantity
        self.title_label = title_label
        self.pilot_sources = {
            str(name): frozenset(sources)
            for name, sources in dict(pilot_sources or {}).items()
        }
        self.color = const.P1_COLOR if player == 1 else const.P2_COLOR
        if len(ships_data) > PICKER_CAPACITY:
            raise ValueError(
                f"The ship picker supports {PICKER_CAPACITY} ships; "
                f"the catalog contains {len(ships_data)}"
            )

        # The ship names it shows stay on its player's half.
        self.bounds = player_half(player)
        title_height = PICKER_TITLE_HEIGHT
        self.legend = tuple(
            source
            for source in PICKER_PILOT_DOT_COLORS
            if any(source in sources for sources in self.pilot_sources.values())
        )
        legend_height = PICKER_LEGEND_HEIGHT + PICKER_CELL_GAP if self.legend else 0
        cell_size = PICKER_CELL_SIZE
        grid_side = (
            cell_size * PICKER_COLS
            + PICKER_CELL_GAP * (PICKER_COLS - 1)
        )
        modal_width = grid_side + 2 * PICKER_CELL_GAP
        modal_height = grid_side + title_height + 3 * PICKER_CELL_GAP + legend_height
        self.rect = pygame.Rect(
            0,
            0,
            modal_width + 2 * PICKER_BORDER_WIDTH,
            modal_height + 2 * PICKER_BORDER_WIDTH,
        )
        self.rect.center = fleet_view(player).center
        self.rect.clamp_ip(picker_band())
        self.content_rect = self.rect.inflate(
            -2 * PICKER_BORDER_WIDTH, -2 * PICKER_BORDER_WIDTH
        )

        self.title_rect = pygame.Rect(
            self.content_rect.left + PICKER_CELL_GAP,
            self.content_rect.top + PICKER_CELL_GAP,
            grid_side,
            title_height,
        )
        button_width = int(grid_side * 0.20)
        button_height = int(const.SCREEN_HEIGHT * 0.045)
        self.cancel_rect = pygame.Rect(
            self.title_rect.right - button_width,
            self.title_rect.centery - button_height // 2,
            button_width,
            button_height,
        )
        self.title_text_rect = self.title_rect.copy()
        self.title_text_rect.width = (
            self.cancel_rect.left - PICKER_CELL_GAP - self.title_text_rect.left
        )

        grid_rect = pygame.Rect(
            self.content_rect.left + PICKER_CELL_GAP,
            self.title_rect.bottom + PICKER_CELL_GAP,
            grid_side,
            grid_side,
        )
        self.legend_rect = pygame.Rect(
            grid_rect.left,
            grid_rect.bottom + PICKER_CELL_GAP,
            grid_side,
            PICKER_LEGEND_HEIGHT if self.legend else 0,
        )
        self.cell_rects = []
        for index in range(PICKER_CAPACITY):
            row, col = divmod(index, PICKER_COLS)
            self.cell_rects.append(
                pygame.Rect(
                    grid_rect.left + col * (cell_size + PICKER_CELL_GAP),
                    grid_rect.top + row * (cell_size + PICKER_CELL_GAP),
                    cell_size,
                    cell_size,
                )
            )

        picker_sprites = fit_ship_sprites(sprites, cell_size)
        self.ships = [
            (
                name,
                getattr(definition, "ship_type", ""),
                definition.cost,
                picker_sprites[name],
            )
            for name, definition in ships_data.items()
        ]
        self.cost_font = ui.uqm_font(const.SHIP_CATALOG_COST_FONT_SIZE)
        self.legend_font = ui.uqm_font(PICKER_LEGEND_FONT_SIZE)
        # The keyboard focus: a ship's index, or "cancel". It starts on the
        # first ship, or on the one a slot has, set by the screen.
        self.focus = 0 if self.ships else "cancel"

    def focus_rects(self):
        """What the keyboard focus can be on, and where."""
        rects = {index: self.cell_rects[index] for index in range(len(self.ships))}
        rects["cancel"] = self.cancel_rect
        return rects

    def index_of(self, name):
        """The index of the ship named, or None."""
        return next(
            (index for index, ship in enumerate(self.ships) if ship[0] == name), None
        )

    def focused_ship(self):
        """The ship with the keyboard focus, or None on Cancel."""
        if isinstance(self.focus, int) and 0 <= self.focus < len(self.ships):
            return self.ships[self.focus]
        return None

    def ship_at_pos(self, pos):
        for index, ship in enumerate(self.ships):
            if self.cell_rects[index].collidepoint(pos):
                return ship
        return None

    def _hovered_ship(self, pos):
        for index, ship in enumerate(self.ships):
            if self.cell_rects[index].collidepoint(pos):
                return ship, self.cell_rects[index]
        return None

    def _tooltip_rect(self, text_surface, mouse_pos, cell_rect, screen_rect):
        return ui.tooltip_rect(
            text_surface,
            mouse_pos,
            cell_rect,
            screen_rect,
        )

    def draw(self, screen, title_font, keyboard=False):
        """The picker, its focus ringed; the name shown is the focused
        ship's while the keyboard is in use (``keyboard``), else the one
        under the pointer."""
        pygame.draw.rect(screen, self.color, self.rect)
        pygame.draw.rect(screen, PICKER_BOX_COLOR, self.content_rect)

        if self.title_label is not None:
            title_label = self.title_label
        elif self.slot_index is not None:
            title_label = f"Player {self.player}: Select a Ship"
        elif self.quantity is None:
            title_label = f"Player {self.player}: Select a Ship to Fill"
        else:
            title_label = f"Player {self.player}: Select a Ship ({self.quantity}x)"
        title = title_font.render(title_label, True, ui.WHITE)
        screen.blit(title, title.get_rect(center=self.title_text_rect.center))

        mouse_pos = pygame.mouse.get_pos()
        cancel_color = (
            ui.CAN_RED_HI
            if self.cancel_rect.collidepoint(mouse_pos)
            else ui.CAN_RED
        )
        pygame.draw.rect(screen, cancel_color, self.cancel_rect, border_radius=5)
        cancel_text = title_font.render("Cancel", True, ui.WHITE)
        screen.blit(cancel_text, ui.centered_text_rect(cancel_text, self.cancel_rect))

        for index, cell_rect in enumerate(self.cell_rects):
            pygame.draw.rect(screen, PICKER_CELL_COLOR, cell_rect)

            if index >= len(self.ships):
                continue
            name, _, cost, sprite = self.ships[index]
            screen.blit(sprite, sprite.get_rect(center=cell_rect.center))
            cost_surface = self.cost_font.render(
                str(cost), True, const.SHIP_CATALOG_COST_COLOR
            )
            cost_pos = (cell_rect.left + 2, cell_rect.top + 2)
            screen.blit(cost_surface, cost_pos)
            self._draw_pilot_dots(
                screen,
                cell_rect,
                cost_surface.get_rect(topleft=cost_pos),
                self.pilot_sources.get(name, frozenset()),
            )

        self._draw_legend(screen)

        focus_rect = self.focus_rects().get(self.focus)
        if focus_rect is not None:
            menu_keys.draw_focus(
                screen,
                focus_rect,
                5 if self.focus == "cancel" else 0,
                players=(self.player,),
            )

        if self.cancel_rect.collidepoint(mouse_pos):
            menu_keys.draw_hover(screen, self.cancel_rect, 4)
        if keyboard:
            focused = self.focused_ship()
            if focused is not None:
                # Hung clear of the focused ship and its ring.
                name, ship_type, _, _ = focused
                menu_keys.draw_focused_ship_tooltip(
                    screen,
                    ui.format_ship_tooltip(name, ship_type, include_cost=False),
                    self.cell_rects[self.focus],
                    bounds=self.bounds,
                )
            return
        hovered = self._hovered_ship(mouse_pos)
        if hovered is not None:
            (name, ship_type, _, _), cell_rect = hovered
            pygame.draw.rect(screen, ui.WHITE, cell_rect, 1)
            label = ui.format_ship_tooltip(name, ship_type, include_cost=False)
            ui.draw_ship_tooltip(
                screen,
                label,
                mouse_pos,
                cell_rect,
                bounds=self.bounds,
            )

    def _draw_legend(self, screen):
        """What each colour of dot means, centred under the catalog: "Has
        AI Pilot:", then each dot and its pilot's name."""

        if not self.legend:
            return
        gap = PICKER_LEGEND_DOT_DIAMETER
        label = self.legend_font.render(PICKER_LEGEND_LABEL, True, ui.WHITE)
        items = [
            (PICKER_PILOT_DOT_COLORS[source], self.legend_font.render(
                PICKER_PILOT_NAMES[source], True, ui.WHITE
            ))
            for source in self.legend
        ]
        widths = [PICKER_LEGEND_DOT_DIAMETER + gap // 2 + text.get_width() for _, text in items]
        total = label.get_width() + sum(gap + width for width in widths)
        x = self.legend_rect.centerx - total // 2
        screen.blit(label, label.get_rect(midleft=(x, self.legend_rect.centery)))
        x += label.get_width() + gap
        for (color, text), width in zip(items, widths):
            dot = pygame.Rect(0, 0, PICKER_LEGEND_DOT_DIAMETER, PICKER_LEGEND_DOT_DIAMETER)
            dot.midleft = (x, self.legend_rect.centery)
            pygame.draw.ellipse(screen, color, dot)
            screen.blit(
                text,
                text.get_rect(midleft=(dot.right + gap // 2, self.legend_rect.centery)),
            )
            x += width + gap

    def _draw_pilot_dots(self, screen, cell_rect, cost_rect, sources):
        """A dot per pilot the ship has, in its source's colour and place."""

        y = cost_rect.bottom + 2
        if y + PICKER_AI_DOT_DIAMETER > cell_rect.bottom:
            return
        left = cell_rect.left + 2
        step = PICKER_AI_DOT_DIAMETER + PICKER_AI_DOT_GAP
        for index, (source, color) in enumerate(PICKER_PILOT_DOT_COLORS.items()):
            if source not in sources:
                continue
            dot_rect = pygame.Rect(
                left + index * step,
                y,
                PICKER_AI_DOT_DIAMETER,
                PICKER_AI_DOT_DIAMETER,
            )
            if dot_rect.right > cell_rect.right:
                break
            pygame.draw.ellipse(screen, color, dot_rect)


def load_ships():
    """Return the authoritative typed catalog (compatibility entry point)."""
    return SHIP_DEFINITIONS


def load_ship_sprites(ships_data, resources=None):
    def fallback(_ship_name):
        surface = pygame.Surface(SELECTION_ICON_SIZE, pygame.SRCALPHA)
        surface.fill(ui.GREY)
        return surface

    return load_menu_ship_sprites(ships_data, resources=resources, fallback=fallback)


def load_ship_pilot_sources(ships_data, repository=None, *, inference_available=None):
    """Each ship's pilots the game can fly: ``{"Arilou": {"default", "user"}}``.
    None without PyTorch, which flies no pilot."""

    if inference_available is None:
        from src.training.torch_backend import TORCH_AVAILABLE

        inference_available = TORCH_AVAILABLE
    if not inference_available:
        return {str(ship): frozenset() for ship in ships_data}
    from src.training.model_loader import is_playable

    repository = repository or PilotRepository(
        const.DEFAULT_PILOTS_PATH,
        const.MODELS_PATH,
    )
    return {
        str(ship): frozenset(
            source
            for source in PILOT_CONTROLLERS
            if is_playable(repository.pilot(str(ship), source))
        )
        for ship in ships_data
    }


def with_coded_pilots(pilot_sources):
    """Add both families of scripted pilots, including in the plain game."""

    from src.training.baseline.strategies import STRATEGIES
    from src.training.original import TACTICS

    return {
        ship: frozenset(sources)
        | ({CONTROLLER_CODED} if ship in STRATEGIES else set())
        | ({CONTROLLER_ORIGINAL} if ship in TACTICS else set())
        for ship, sources in pilot_sources.items()
    }


def available_pilot_controllers(pilot_sources) -> frozenset[str]:
    """The pilot stops to offer: those at least one ship can fly."""

    return frozenset(source for sources in pilot_sources.values() for source in sources)


def create_sprite_sets(ships_data):
    """Load picker source art and create fleet sprites at the fleet scale."""
    original_sprites = load_ship_sprites(ships_data)

    # Calculate fleet icon size first
    fleet = ui_box.Fleet(0, 0, ui.SELECTION_WIDTH, ui.FLEET_HEIGHT, "", (0, 0))
    fleet_size = fleet.icon_size[0]
    fleet_sprites = scale_ship_sprites(original_sprites, fleet_size, ships_data)

    return original_sprites, fleet_sprites


scale_sprites = scale_ship_sprites


def _player_fleet(fleet_panel: ui_box.Fleet, controller) -> PlayerFleet:
    return PlayerFleet(fleet_panel.model.ship_slots, normalize_controller(controller))


def save_fleets(
    left_fleet: ui_box.Fleet, right_fleet: ui_box.Fleet, left_ai, right_ai
):
    """Return the confirmed match and whether it was saved for next time."""
    fleets = Fleets(
        _player_fleet(left_fleet, left_ai),
        _player_fleet(right_fleet, right_ai),
    )
    try:
        FleetsRepository(const.FLEETS_JSON_PATH, SHIP_DEFINITIONS).save(fleets)
        print("Fleets and AI settings saved to fleets.json")
    except (OSError, PersistenceValidationError) as e:
        print(f"Error saving fleets.json: {e}")
        return fleets, False
    return fleets, True


def load_fleets(left_fleet, right_fleet, fleet_sprites, ships_data):
    """Load fleets and each player's controller from fleets.json if it exists."""
    if not const.FLEETS_JSON_PATH.exists():
        print("fleets.json does not exist. Starting with empty fleets.")
        return CONTROLLER_HUMAN, CONTROLLER_HUMAN

    fleets = FleetsRepository(const.FLEETS_JSON_PATH, ships_data).load()
    for fleet_panel, player_fleet in (
        (left_fleet, fleets.player1),
        (right_fleet, fleets.player2),
    ):
        populate_fleet_panel(fleet_panel, player_fleet.ships, fleet_sprites, ships_data)

    print("Fleets loaded from fleets.json")
    return fleets.player1.controller, fleets.player2.controller


def run(screen: pygame.Surface, menu_sound_manager=None, audio_service=None):
    """Run the Pick Fleet module."""
    menu_pointer.show_for_gameplay(screen)
    clock = PresentationClock(const.FPS, const.VIDEO_FPS_MULTIPLIER)
    # All the screen's text is in UQM's StarCon font but the training cue.
    font = ui.uqm_font(cost_FONT_SIZE)
    title_font = ui.uqm_font(TITLE_FONT_SIZE)
    picker_title_font = ui.uqm_font(int(const.SCREEN_HEIGHT * 0.042))
    background = ui.load_background(
        const.MENU_BG_PATH, const.SCREEN_WIDTH, const.SCREEN_HEIGHT
    )

    # Load ships data and sprites
    ships_data = load_ships()
    ship_pilot_sources = load_ship_pilot_sources(ships_data)
    pilot_controllers = available_pilot_controllers(ship_pilot_sources)
    # The pickers' dots show the scripted pilots too.
    picker_pilot_sources = with_coded_pilots(ship_pilot_sources)

    # Scale sprites for selection and fleet views, maintaining proportions
    selection_sprites, fleet_sprites = create_sprite_sets(ships_data)

    # Create UI components

    columns = FLEET_COLUMNS
    control_rects = {player: player_control_rects(columns[player]) for player in (1, 2)}
    fleets = ui_box.create_player_fleet_panels(
        columns,
        FLEET_TOP,
        ui.SELECTION_WIDTH,
        ui.FLEET_HEIGHT,
        FLEET_ICON_SIZE,
    )
    # Each player's open overlay, on their half: a ship picker or the player
    # types; or None. Both can be open at once.
    overlays = {1: None, 2: None}

    def open_player_picker(player):
        selector = ai_toggles[player]
        overlays[player] = PlayerTypePicker(
            player, fleets[player].rect, selector.shown, selector.available
        )

    ai_toggles = {
        player: PlayerTypeButton(
            *control_rects[player]["ai"],
            callback=lambda player=player: open_player_picker(player),
            bg_color=(*const.P1_COLOR, 75) if player == 1 else (*const.P2_COLOR, 75),
            hover_color=(
                (*const.P1_COLOR, 255) if player == 1 else (*const.P2_COLOR, 255)
            ),
            available=pilot_controllers,
        )
        for player in (1, 2)
    }

    def create_one_of_each(player):
        fleets[player].clear()
        populate_fleet_panel(fleets[player], ships_data, fleet_sprites, ships_data)

    one_of_each_buttons = {
        player: ui_button.Button(
            *control_rects[player]["one_of_each"],
            "1 of Each",
            lambda player=player: create_one_of_each(player),
            bg_color=(*const.P1_COLOR, 75) if player == 1 else (*const.P2_COLOR, 75),
            hover_color=(
                (*const.P1_COLOR, 255) if player == 1 else (*const.P2_COLOR, 255)
            ),
        )
        for player in (1, 2)
    }

    def open_bulk_picker(player, quantity):
        """The picker for adding ships after the fleet's last; none for a
        full fleet, which has no room for them."""
        model = fleets[player].model
        if len(model) >= model.capacity:
            return
        overlays[player] = ShipPickerModal(
            player,
            None,
            ships_data,
            selection_sprites,
            quantity=quantity,
            pilot_sources=picker_pilot_sources,
        )

    bulk_buttons = {
        quantity: {
            player: ui_button.Button(
                *control_rects[player][label.lower()],
                label,
                lambda player=player, quantity=quantity: open_bulk_picker(
                    player, quantity
                ),
                bg_color=(
                    (*const.P1_COLOR, 75)
                    if player == 1
                    else (*const.P2_COLOR, 75)
                ),
                hover_color=(
                    (*const.P1_COLOR, 255)
                    if player == 1
                    else (*const.P2_COLOR, 255)
                ),
            )
            for player in (1, 2)
        }
        for label, quantity in (("2x", 2), ("4x", 4), ("Fill", None))
    }
    clear_buttons = {
        player: ui_button.Button(
            *control_rects[player]["clear"],
            "Clear",
            fleets[player].clear,
            bg_color=(*const.P1_COLOR, 75) if player == 1 else (*const.P2_COLOR, 75),
            hover_color=(
                (*const.P1_COLOR, 255) if player == 1 else (*const.P2_COLOR, 255)
            ),
        )
        for player in (1, 2)
    }

    loaded_ai = load_fleets(fleets[1], fleets[2], fleet_sprites, ships_data)
    for player, ai in zip((1, 2), loaded_ai):
        ai_toggles[player].set_setting(ai)

    def fleets_ready():
        return all(not fleet.model.is_empty for fleet in fleets.values())

    # Create buttons
    def confirm_callback():
        if fleets_ready():
            confirmed, saved = save_fleets(
                fleets[1],
                fleets[2],
                ai_toggles[1].value,
                ai_toggles[2].value,
            )
            print("Fleets confirmed.")

            try:
                # Refresh once, before the opening pick. Every later round
                # ranks and flies the same pilots, even during training.
                controllers = {player: toggle.shown for player, toggle in ai_toggles.items()}
                pick_ship.run(
                    screen=screen,
                    ai_manager=battle.prepare_battle_ai(controllers),
                    confirmed_fleets=confirmed,
                    save_failed=not saved,
                    menu_sound_manager=menu_sound_manager,
                    audio_service=audio_service,
                    # What flies: a saved choice no ship can fly is kept
                    # in fleets.json, but the ship screen names its fallback.
                    player1_ai=controllers[1],
                    player2_ai=controllers[2],
                )
            finally:
                clock.reset()

    running = True

    control_groups = (
        ai_toggles,
        one_of_each_buttons,
        *bulk_buttons.values(),
        clear_buttons,
    )

    def cancel_callback():
        nonlocal running
        print("Cancel button clicked. Returning to main menu.")
        running = False

    confirm_button = ui_button.Button(
        ui.ok_button_left,
        ui.ok_button_top,
        ui.ok_button_width,
        ui.ok_button_height,
        "Confirm",
        confirm_callback,
        bg_color=ui.DISABLED_BUTTON,
        hover_color=ui.DISABLED_BUTTON,
        text_color=ui.WHITE,
    )

    cancel_button = ui_button.Button(
        ui.can_button_left,
        ui.ok_button_top,
        ui.ok_button_width,
        ui.ok_button_height,
        "Cancel",
        cancel_callback,
        bg_color=ui.CAN_RED,
        hover_color=ui.CAN_RED_HI,
        text_color=ui.WHITE,
    )

    def play_sound(name):
        if menu_sound_manager:
            menu_sound_manager.play_sound(name)

    def play_outcome(done):
        """A press that did something sounds a success, one refused a
        failure."""
        play_sound(ui.SUCCESS_SOUND if done else ui.FAILURE_SOUND)

    def open_slot_picker(player, slot_index):
        """The ship picker for one slot, its focus on the slot's ship."""
        ship_picker = overlays[player] = ShipPickerModal(
            player,
            slot_index,
            ships_data,
            selection_sprites,
            pilot_sources=picker_pilot_sources,
        )
        occupant = fleets[player].ships[slot_index]
        if occupant is not None:
            index = ship_picker.index_of(occupant[1])
            if index is not None:
                ship_picker.focus = index

    def place_ship(player, selected):
        """Put the ship picked in the player's picker's slot, or after the
        fleet's last ship as often as it asks, and close the picker."""
        ship_picker = overlays[player]
        name, _, cost, _ = selected
        fleet = fleets[player]
        if ship_picker.slot_index is not None:
            added_count = int(
                fleet.set_ship_at_slot(
                    ship_picker.slot_index,
                    fleet_sprites[name],
                    name,
                    cost,
                )
            )
        else:
            added_count = fleet.add_ships_after_last(
                fleet_sprites[name],
                name,
                cost,
                ship_picker.quantity,
            )
        if added_count:
            print(f"Added {added_count} {name} ship(s) in {fleet.title}")
            play_sound(ui.SUCCESS_SOUND)
        else:
            # Closed unchanged.
            play_sound(ui.MOVE_SOUND)
        overlays[player] = None

    def remove_ship(player, slot_index):
        fleet = fleets[player]
        if fleet.remove_ship_at_index(slot_index):
            print(f"Removed a ship from {fleet.title}")
            play_sound(ui.SUCCESS_SOUND)

    def pick_player_type(player, controller):
        ai_toggles[player].set_setting(controller)
        play_sound(ui.SUCCESS_SOUND)
        overlays[player] = None

    def close_overlay(player):
        """Close the player's overlay unchanged, which sounds a move."""
        play_sound(ui.MOVE_SOUND)
        overlays[player] = None

    # Keyboard control: each player's focus, on their player selector to
    # start with, moves over their control row, their fleet's slots and
    # the Confirm and Cancel buttons.
    key_map = menu_keys.menu_key_map()
    keyboard_players = set()
    shared = menu_keys.SharedButtons(confirm=confirm_button, cancel=cancel_button)
    focus = {1: "ai", 2: "ai"}
    row_controls = {
        player: {
            "ai": ai_toggles[player],
            "one_of_each": one_of_each_buttons[player],
            "2x": bulk_buttons[2][player],
            "4x": bulk_buttons[4][player],
            "fill": bulk_buttons[None][player],
            "clear": clear_buttons[player],
        }
        for player in (1, 2)
    }

    def focus_rects(player):
        """What the player's focus can be on, and where: a slot by its
        index, a control by its name."""
        rects = {name: control.rect for name, control in row_controls[player].items()}
        for index in range(fleets[player].max_fleet_size):
            rects[index] = fleets[player].slot_rect(index)
        rects["confirm"] = confirm_button.rect
        rects["cancel"] = cancel_button.rect
        return rects

    def screen_state():
        """What the fleet screen's controls can change: the fleets, the
        player types and which overlay is open."""
        return (
            tuple(fleets[player].model.ship_slots for player in (1, 2)),
            tuple(ai_toggles[player].value for player in (1, 2)),
            tuple(overlays[player] for player in (1, 2)),
        )

    def use_control(player, name):
        """Use a control of the player's row: a success when it changes
        the fleets, the player types or the overlays, a failure when it
        can't, as Clear on an empty fleet or 4x on a full one."""
        before = screen_state()
        row_controls[player][name].callback()
        play_outcome(screen_state() != before)

    def confirm_allowed():
        """Confirm waits for both fleets, and for both players to close
        their overlays: a pick under way isn't cut short."""
        return fleets_ready() and not any(overlays.values())

    def use_confirm():
        """Confirm, sounded before the ship screen it opens: a failure
        while a fleet is empty or an overlay open."""
        allowed = confirm_allowed()
        play_outcome(allowed)
        if allowed:
            confirm_callback()

    def use_focus(player, command):
        """Action 1 uses the focused control, opening a slot's picker;
        Action 2 takes the focused slot's ship out, sounding only when
        there is one."""
        target = focus[player]
        if isinstance(target, int):
            if command == menu_keys.BACK:
                remove_ship(player, target)
            else:
                play_sound(ui.SUCCESS_SOUND)
                open_slot_picker(player, target)
        elif command != menu_keys.SELECT:
            return
        elif target == "confirm":
            use_confirm()
        elif target == "cancel":
            play_sound(ui.SUCCESS_SOUND)
            cancel_callback()
        else:
            use_control(player, target)

    def player_command(player, command):
        """Move or use the player's focus, or their overlay's when one is
        open: a move sounds unless the edge keeps the focus, closing an
        overlay unchanged sounds a move, and using a control a success
        or, when it is refused, a failure. Each player's keys work their
        own side whatever the other's is doing."""
        overlay = overlays[player]
        if command in menu_keys.DIRECTIONS:
            if overlay is not None:
                was = overlay.focus
                overlay.focus = menu_keys.next_focus(overlay.focus_rects(), was, command)
                moved = overlay.focus != was
            else:
                was = focus[player]
                focus[player] = menu_keys.next_focus(focus_rects(player), was, command)
                moved = focus[player] != was
            if moved:
                play_sound(ui.MOVE_SOUND)
        elif isinstance(overlay, PlayerTypePicker):
            if command == menu_keys.BACK or overlay.focus == "cancel":
                close_overlay(player)
            else:
                pick_player_type(player, overlay.focus)
        elif overlay is not None:
            if command == menu_keys.BACK or overlay.focused_ship() is None:
                close_overlay(player)
            else:
                place_ship(player, overlay.focused_ship())
        else:
            use_focus(player, command)

    def click_player(player, event):
        overlay = overlays[player]
        if overlay is not None:
            if event.button == 3 or not overlay.rect.collidepoint(event.pos):
                close_overlay(player)
                return
            target = menu_keys.target_at(overlay.focus_rects(), event.pos)
            if target is None:
                return
            if target == overlay.focus:
                player_command(player, menu_keys.SELECT)
            else:
                overlay.focus = target
                play_sound(ui.MOVE_SOUND)
            return

        target = menu_keys.target_at(focus_rects(player), event.pos)
        if target is None:
            return
        if event.button == 3:
            if isinstance(target, int) and target == focus[player]:
                player_command(player, menu_keys.BACK)
        elif target == focus[player]:
            player_command(player, menu_keys.SELECT)
        else:
            focus[player] = target
            play_sound(ui.MOVE_SOUND)

    while running:
        clock.tick()

        for event in pygame.event.get():
            if exit_menu(event, screen, menu_sound_manager, direct_mouse=True):
                shared.focus = None
                break

            if event.type == pygame.MOUSEMOTION:
                keyboard_players.discard(player_at(event.pos))
            if event.type == pygame.WINDOWFOCUSLOST:
                shared.focus = None
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                shared.focus = None
                # Escape closes every overlay open.
                if any(overlays.values()):
                    play_sound(ui.MOVE_SOUND)
                    overlays.update({1: None, 2: None})
                else:
                    play_sound(ui.MOVE_SOUND)
                    cancel_callback()
                    break
                continue
            command = menu_keys.menu_command(event, key_map)
            if command is not None:
                keyboard_players.add(command[0])
                if command[1] not in menu_keys.DIRECTIONS:
                    shared.focus = None
                player_command(*command)
                continue

            if event.type != pygame.MOUSEBUTTONDOWN or event.button not in (1, 3):
                continue
            handled, action = shared.click(event, menu_sound_manager)
            if action == "confirm":
                use_confirm()
            elif action == "cancel":
                play_sound(ui.SUCCESS_SOUND)
                cancel_callback()
                break
            if handled:
                continue
            # A picker reaches a pixel or two past the middle: a click on an
            # open overlay is its player's, wherever it is.
            player = next(
                (
                    owner
                    for owner, overlay in overlays.items()
                    if overlay is not None and overlay.rect.collidepoint(event.pos)
                ),
                player_at(event.pos),
            )
            keyboard_players.discard(player)
            click_player(player, event)

        # Update confirm button state
        if confirm_allowed():
            confirm_button.bg_color = ui.OK_GREEN
            confirm_button.hover_color = ui.OK_GREEN_HI
        else:
            confirm_button.bg_color = ui.DISABLED_BUTTON
            confirm_button.hover_color = ui.DISABLED_BUTTON

        # A player's controls wait while their own overlay is open.
        open_players = [player for player in (1, 2) if overlays[player] is not None]
        for player in (1, 2):
            for control in row_controls[player].values():
                control.enabled = overlays[player] is None
        confirm_button.enabled = not open_players

        # Draw everything
        if background:
            screen.blit(background, (0, 0))
        else:
            screen.fill(ui.BG_COLOR)

        ui.draw_title(
            screen,
            "Players: Pick your Fleets",
            TITLE_FONT_SIZE,
            int(0.05 * const.SCREEN_HEIGHT),
            font=title_font,
        )

        for controls in control_groups:
            for control in controls.values():
                control.draw(screen, font)
        for fleet in fleets.values():
            fleet.draw(screen, font)
        confirm_button.draw(screen, font)
        cancel_button.draw(screen, font)
        free_players = [player for player in (1, 2) if overlays[player] is None]
        menu_keys.draw_player_focuses(
            screen,
            {
                player: (
                    focus_rects(player)[focus[player]],
                    0 if isinstance(focus[player], int) else 5,
                )
                for player in free_players
            },
        )

        shared.draw(screen)
        mouse_pos = pygame.mouse.get_pos()
        player = player_at(mouse_pos)
        if player in free_players:
            slot = fleets[player].slot_index_at_pos(mouse_pos)
            if slot is not None:
                menu_keys.draw_hover(screen, fleets[player].slot_rect(slot))
            for control in row_controls[player].values():
                if control.rect.collidepoint(mouse_pos):
                    menu_keys.draw_hover(screen, control.rect, 4)

        def slot_tooltip_label(fleet, slot_index):
            _, name, cost, _ = fleet.ships[slot_index]
            definition = ships_data[name]
            return ui.format_ship_tooltip(
                name,
                getattr(definition, "ship_type", ""),
                cost,
            )

        if keyboard_players:
            # The name of each focused ship, as the pointer shows one, but
            # hung clear of both players' focus, on its player's half.
            focused_rects = [focus_rects(player)[focus[player]] for player in free_players]
            for player in free_players:
                if player not in keyboard_players:
                    continue
                fleet = fleets[player]
                slot_index = focus[player]
                if isinstance(slot_index, int) and fleet.ships[slot_index] is not None:
                    menu_keys.draw_focused_ship_tooltip(
                        screen,
                        slot_tooltip_label(fleet, slot_index),
                        fleet.slot_rect(slot_index),
                        focused_rects,
                        bounds=player_half(player),
                    )
        player = player_at(mouse_pos)
        if player not in keyboard_players:
            hovered = fleets[player].occupied_slot_at_pos(mouse_pos)
            if overlays[player] is None and hovered is not None:
                ui.draw_ship_tooltip(
                    screen,
                    slot_tooltip_label(fleets[player], hovered[0]),
                    mouse_pos,
                    fleets[player].slot_rect(hovered[0]),
                    bounds=player_half(player),
                )

        # Each overlay over its player's controls and fleet, shaded behind
        # it, which a ship picker covers; the other side stays as it is, for
        # its player to go on with.
        for player in open_players:
            view = fleet_view(player)
            shade = pygame.Surface(view.size, pygame.SRCALPHA)
            shade.fill((0, 0, 0, MODAL_SHADE_ALPHA))
            screen.blit(shade, view)
            color = const.P1_COLOR if player == 1 else const.P2_COLOR
            dark_border = tuple(int(channel * 0.35) for channel in color)
            pygame.draw.rect(screen, dark_border, fleets[player].rect, 3)
            overlay = overlays[player]
            if isinstance(overlay, PlayerTypePicker):
                overlay.draw(screen)
            else:
                overlay.draw(screen, picker_title_font, keyboard=player in keyboard_players)

        draw_training_cue(screen)
        pygame.display.flip()
