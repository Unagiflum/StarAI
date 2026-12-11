import pygame

from src.UI import menu_keys, ui, ui_button, ui_box
from src.UI.player_type import PlayerTypeButton, PlayerTypePicker
from src.UI.training_cue import draw_training_cue, quit_game
from src.UI.ship_sprites import (
    fit_ship_sprites,
    load_menu_ship_sprites,
    populate_fleet_panel,
    scale_ship_sprites,
)
import src.const as const
from src.frame_timing import PresentationClock
from src.configuration import (
    CONTROLLER_DEFAULT,
    CONTROLLER_HUMAN,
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
# A ship's pilots, one dot each, in the picker: its Default pilot, then the
# player's own.
PICKER_PILOT_DOT_COLORS = {
    CONTROLLER_DEFAULT: (0, 255, 0),
    CONTROLLER_USER: (255, 190, 0),
}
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
    """Centered, fixed 5x5 catalog used by ship-selection screens."""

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

        max_modal_height = min(
            int(const.SCREEN_WIDTH * 0.70), int(const.SCREEN_HEIGHT * 0.82)
        )
        title_height = int(const.SCREEN_HEIGHT * 0.055)
        max_grid_side = min(
            int(const.SCREEN_WIDTH * 0.70) - 2 * PICKER_CELL_GAP,
            max_modal_height - title_height - 3 * PICKER_CELL_GAP,
        )
        cell_size = (
            max_grid_side - PICKER_CELL_GAP * (PICKER_COLS - 1)
        ) // PICKER_COLS
        grid_side = (
            cell_size * PICKER_COLS
            + PICKER_CELL_GAP * (PICKER_COLS - 1)
        )
        modal_width = grid_side + 2 * PICKER_CELL_GAP
        modal_height = grid_side + title_height + 3 * PICKER_CELL_GAP
        self.rect = pygame.Rect(
            0,
            0,
            modal_width + 2 * PICKER_BORDER_WIDTH,
            modal_height + 2 * PICKER_BORDER_WIDTH,
        )
        self.rect.center = (const.SCREEN_WIDTH // 2, const.SCREEN_HEIGHT // 2)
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

        focus_rect = self.focus_rects().get(self.focus)
        if focus_rect is not None:
            menu_keys.draw_focus(
                screen, focus_rect, 5 if self.focus == "cancel" else 0
            )

        if keyboard:
            focused = self.focused_ship()
            if focused is not None:
                # Hung clear of the focused ship and its ring.
                name, ship_type, _, _ = focused
                menu_keys.draw_focused_ship_tooltip(
                    screen,
                    ui.format_ship_tooltip(name, ship_type, include_cost=False),
                    self.cell_rects[self.focus],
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
            )

    def _draw_pilot_dots(self, screen, cell_rect, cost_rect, sources):
        """A dot per pilot the ship has, in its source's colour."""

        y = cost_rect.bottom + 2
        colors = [
            color for source, color in PICKER_PILOT_DOT_COLORS.items() if source in sources
        ]
        if not colors or y + PICKER_AI_DOT_DIAMETER > cell_rect.bottom:
            return
        left = cell_rect.left + 2
        step = PICKER_AI_DOT_DIAMETER + PICKER_AI_DOT_GAP
        for index, color in enumerate(colors):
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
    """Save the current fleets and each player's controller
    (``configuration.CONTROLLERS``) to fleets.json."""
    fleets = Fleets(
        _player_fleet(left_fleet, left_ai),
        _player_fleet(right_fleet, right_ai),
    )
    try:
        FleetsRepository(const.FLEETS_JSON_PATH, SHIP_DEFINITIONS).save(fleets)
        print("Fleets and AI settings saved to fleets.json")
    except (OSError, PersistenceValidationError) as e:
        print(f"Error saving fleets.json: {e}")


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

    # Scale sprites for selection and fleet views, maintaining proportions
    selection_sprites, fleet_sprites = create_sprite_sets(ships_data)

    # Create UI components

    left_column_start = int(0.033 * const.SCREEN_WIDTH)
    right_column_start = int(const.SCREEN_WIDTH // 2 + (0.016 * const.SCREEN_WIDTH))
    columns = {1: left_column_start, 2: right_column_start}
    control_rects = {player: player_control_rects(columns[player]) for player in (1, 2)}
    fleets = ui_box.create_player_fleet_panels(
        columns,
        FLEET_TOP,
        ui.SELECTION_WIDTH,
        ui.FLEET_HEIGHT,
        FLEET_ICON_SIZE,
    )
    ship_picker = None
    player_picker = None

    def open_player_picker(player):
        nonlocal player_picker
        selector = ai_toggles[player]
        player_picker = PlayerTypePicker(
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
        nonlocal ship_picker
        model = fleets[player].model
        if len(model) >= model.capacity:
            return
        ship_picker = ShipPickerModal(
            player,
            None,
            ships_data,
            selection_sprites,
            quantity=quantity,
            pilot_sources=ship_pilot_sources,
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
            save_fleets(
                fleets[1],
                fleets[2],
                ai_toggles[1].value,
                ai_toggles[2].value,
            )
            print("Fleets confirmed.")

            try:
                pick_ship.run(
                    screen=screen,
                    menu_sound_manager=menu_sound_manager,
                    audio_service=audio_service,
                    # What flies: a saved choice no ship can fly is kept
                    # in fleets.json, but the ship screen names its fallback.
                    player1_ai=ai_toggles[1].shown,
                    player2_ai=ai_toggles[2].shown,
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

    def play_menu_sound():
        if menu_sound_manager:
            menu_sound_manager.play_sound("menu")

    def open_slot_picker(player, slot_index):
        """The ship picker for one slot, its focus on the slot's ship."""
        nonlocal ship_picker
        ship_picker = ShipPickerModal(
            player,
            slot_index,
            ships_data,
            selection_sprites,
            pilot_sources=ship_pilot_sources,
        )
        occupant = fleets[player].ships[slot_index]
        if occupant is not None:
            index = ship_picker.index_of(occupant[1])
            if index is not None:
                ship_picker.focus = index

    def place_ship(selected):
        """Put the ship picked in the picker's slot, or after the fleet's
        last ship as often as it asks, and close the picker."""
        nonlocal ship_picker
        name, _, cost, _ = selected
        fleet = fleets[ship_picker.player]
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
            play_menu_sound()
        ship_picker = None

    def remove_ship(player, slot_index):
        fleet = fleets[player]
        if fleet.remove_ship_at_index(slot_index):
            print(f"Removed a ship from {fleet.title}")
            play_menu_sound()

    def pick_player_type(controller):
        nonlocal player_picker
        ai_toggles[player_picker.player].set_setting(controller)
        play_menu_sound()
        player_picker = None

    # Keyboard control: each player's focus, on their player selector to
    # start with, moves over their control row, their fleet's slots and
    # the Confirm and Cancel buttons.
    key_map = menu_keys.menu_key_map()
    input_mode = menu_keys.MOUSE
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
            ship_picker is not None,
            player_picker is not None,
        )

    def use_focus(player, command):
        """Action 1 uses the focused control, opening a slot's picker;
        Action 2 takes the focused slot's ship out. Either sounds only
        when it does something."""
        target = focus[player]
        if isinstance(target, int):
            if command == menu_keys.BACK:
                remove_ship(player, target)
            else:
                play_menu_sound()
                open_slot_picker(player, target)
        elif command != menu_keys.SELECT:
            return
        elif target == "confirm":
            # Sounded before the ship screen Confirm opens.
            if fleets_ready():
                play_menu_sound()
            confirm_callback()
        elif target == "cancel":
            play_menu_sound()
            cancel_callback()
        else:
            before = screen_state()
            row_controls[player][target].callback()
            if screen_state() != before:
                play_menu_sound()

    def keyboard_command(player, command):
        """Move or use the player's focus, sounding when that does
        something: not for a move against the edge, Clear on an empty
        fleet or 4x on a full one."""
        nonlocal ship_picker, player_picker
        overlay = player_picker if player_picker is not None else ship_picker
        # Only the player whose overlay it is uses it.
        if overlay is not None and player != overlay.player:
            return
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
                play_menu_sound()
        elif player_picker is not None:
            if command == menu_keys.BACK or player_picker.focus == "cancel":
                play_menu_sound()
                player_picker = None
            else:
                pick_player_type(player_picker.focus)
        elif ship_picker is not None:
            if command == menu_keys.BACK or ship_picker.focused_ship() is None:
                play_menu_sound()
                ship_picker = None
            else:
                place_ship(ship_picker.focused_ship())
        else:
            use_focus(player, command)

    while running:
        clock.tick()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                quit_game(screen, menu_sound_manager)
                continue

            input_mode = menu_keys.last_input(event, input_mode)
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                if player_picker is not None or ship_picker is not None:
                    play_menu_sound()
                    player_picker = None
                    ship_picker = None
                continue
            command = menu_keys.menu_command(event, key_map)
            if command is not None:
                keyboard_command(*command)
                continue

            if player_picker is not None:
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    picked = player_picker.controller_at(event.pos)
                    if picked is not None:
                        pick_player_type(picked)
                    elif player_picker.closes_at(event.pos):
                        player_picker = None
                continue

            if ship_picker is not None:
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if (
                        not ship_picker.rect.collidepoint(event.pos)
                        or ship_picker.cancel_rect.collidepoint(event.pos)
                    ):
                        ship_picker = None
                    else:
                        selected = ship_picker.ship_at_pos(event.pos)
                        if selected is not None:
                            place_ship(selected)
                continue

            for controls in control_groups:
                for control in controls.values():
                    control.handle_event(event, menu_sound_manager)

            confirm_button.handle_event(event, menu_sound_manager)
            cancel_button.handle_event(event, menu_sound_manager)

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for player, fleet in fleets.items():
                    slot_index = fleet.slot_index_at_pos(event.pos)
                    if slot_index is not None:
                        if fleet.ships[slot_index] is not None:
                            remove_ship(player, slot_index)
                        else:
                            open_slot_picker(player, slot_index)
                            play_menu_sound()
                        break

        # Update confirm button state
        if all(not fleet.model.is_empty for fleet in fleets.values()):
            confirm_button.bg_color = ui.OK_GREEN
            confirm_button.hover_color = ui.OK_GREEN_HI
        else:
            confirm_button.bg_color = ui.DISABLED_BUTTON
            confirm_button.hover_color = ui.DISABLED_BUTTON

        controls_enabled = ship_picker is None and player_picker is None
        for controls in control_groups:
            for control in controls.values():
                control.enabled = controls_enabled
        confirm_button.enabled = controls_enabled
        cancel_button.enabled = controls_enabled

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
        for player in (1, 2):
            menu_keys.draw_focus(
                screen,
                focus_rects(player)[focus[player]],
                0 if isinstance(focus[player], int) else 5,
            )

        def slot_tooltip_label(fleet, slot_index):
            _, name, cost, _ = fleet.ships[slot_index]
            definition = ships_data[name]
            return ui.format_ship_tooltip(
                name,
                getattr(definition, "ship_type", ""),
                cost,
            )

        if controls_enabled and input_mode == menu_keys.KEYBOARD:
            # The name of each focused ship, as the pointer shows one, but
            # hung clear of both players' focus.
            focused_rects = [focus_rects(player)[focus[player]] for player in (1, 2)]
            for player, fleet in fleets.items():
                slot_index = focus[player]
                if isinstance(slot_index, int) and fleet.ships[slot_index] is not None:
                    menu_keys.draw_focused_ship_tooltip(
                        screen,
                        slot_tooltip_label(fleet, slot_index),
                        fleet.slot_rect(slot_index),
                        focused_rects,
                    )
        elif controls_enabled:
            mouse_pos = pygame.mouse.get_pos()
            for fleet in fleets.values():
                hovered = fleet.occupied_slot_at_pos(mouse_pos)
                if hovered is None:
                    continue
                ui.draw_ship_tooltip(
                    screen,
                    slot_tooltip_label(fleet, hovered[0]),
                    mouse_pos,
                    fleet.slot_rect(hovered[0]),
                )
                break

        if not controls_enabled:
            shade = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
            shade.fill((0, 0, 0, MODAL_SHADE_ALPHA))
            screen.blit(shade, (0, 0))
            for player, fleet in fleets.items():
                color = const.P1_COLOR if player == 1 else const.P2_COLOR
                dark_border = tuple(int(channel * 0.35) for channel in color)
                pygame.draw.rect(screen, dark_border, fleet.rect, 3)
            if ship_picker is not None:
                ship_picker.draw(
                    screen,
                    picker_title_font,
                    keyboard=input_mode == menu_keys.KEYBOARD,
                )
            else:
                player_picker.draw(screen)

        draw_training_cue(screen)
        pygame.display.flip()
