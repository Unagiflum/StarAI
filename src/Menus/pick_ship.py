import pygame
import random

from src.UI import menu_keys, survivor_panel, ui, ui_button, ui_box
from src.UI.match_dialog import confirm_end_match
from src.UI.player_type import PlayerTypeButton
from src.UI.training_cue import draw_training_cue, quit_game
from src.UI.ship_sprites import (
    load_menu_ship_sprites,
    populate_fleet_panel,
    scale_ship_sprites,
)
import src.const as Const
from src.configuration import (
    FleetsRepository,
    controller_from_json,
    is_ai_controller,
    normalize_controller,
)
from src.menu_state import ShipSelectionState

from src.Battle import battle
from src.frame_timing import PresentationClock
from src.Objects.Ships.captain_names import assign_captain_names
from src.Objects.Ships.catalog import SHIP_DEFINITIONS
from src.Objects.Ships.registry import create_ship, preload_ship_ability_resources

TITLE_FONT_SIZE = int(Const.SCREEN_HEIGHT * 0.08)
LOCKED_COLOR = (120, 120, 120)
BANNER_ALPHA = 175
FLEET_ICON_SIZE = Const.FLEET_ICON_SIZE
# A defeated ship is greyed out under a red X; the X's alpha is halfway
# from the 100 it once had to opaque.
X_COLOR = (255, 100, 100, 178)
X_THICKNESS = int(0.2 * FLEET_ICON_SIZE[0])
DEFEATED_SHADE = (150, 150, 150)
# The match's outcome takes the place of Continue and Cancel once a fleet
# has no ship left. Keys answer it only after this long, so a fire key still
# held or hammered from the battle doesn't dismiss it unread.
OUTCOME_KEY_DELAY_SECONDS = 1.0
TIE_COLOR = (110, 110, 110)


def show_battle_countdown(
    screen,
    steps=None,
    step_time=None,
    *,
    background=None,
    overlay_alpha=128,
):
    """Show a responsive wall-clock countdown before battle resumes."""
    steps = Const.COUNT_DOWN_STEPS if steps is None else steps
    step_time = Const.COUNT_DOWN_TIME if step_time is None else step_time
    if steps < 0 or step_time < 0:
        raise ValueError("Countdown steps and time must be non-negative")

    font = ui.uqm_font(int(Const.SCREEN_HEIGHT * 0.35))
    clock = PresentationClock(Const.FPS, Const.VIDEO_FPS_MULTIPLIER)
    overlay = None
    if background is not None:
        overlay = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, overlay_alpha))

    for number in range(steps, 0, -1):
        if background is None:
            screen.fill(ui.BLACK)
        else:
            screen.blit(background, (0, 0))
            screen.blit(overlay, (0, 0))
        number_surface = font.render(str(number), True, ui.WHITE)
        number_rect = number_surface.get_rect(center=screen.get_rect().center)
        screen.blit(number_surface, number_rect)
        pygame.display.flip()
        clock.reset()

        elapsed_seconds = 0.0
        while elapsed_seconds < step_time:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    quit_game(screen)
            elapsed_seconds += clock.tick()

    pygame.mouse.set_pos((0, screen.get_height() - 1))


def draw_x(surface, rect):
    """Draw a red X in a square box sized to the largest ship dimension."""
    size = FLEET_ICON_SIZE[0]
    x_rect = pygame.Rect(rect.centerx - size // 2, rect.centery - size // 2, size, size)

    x_surface = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.draw.line(x_surface, X_COLOR, (0, 0), (size, size), X_THICKNESS)
    pygame.draw.line(x_surface, X_COLOR, (0, size), (size, 0), X_THICKNESS)

    surface.blit(x_surface, x_rect)


def greyed_out(sprite):
    """A defeated ship's sprite: grey, and darker than the living ships."""
    grey = pygame.transform.grayscale(sprite)
    grey.fill(DEFEATED_SHADE, special_flags=pygame.BLEND_RGB_MULT)
    return grey


def match_outcome(selection_state, player_ships):
    """``(winner, text)`` once a fleet has no ship left, the winner None in
    a tie; None while both fleets have ships. The winner's points are the
    cost of its ships still alive."""
    remaining = {
        player: [player_ships[player][index] for index in selection_state.alive_indices(player)]
        for player in (1, 2)
    }
    if all(remaining.values()):
        return None
    winners = [player for player in (1, 2) if remaining[player]]
    if not winners:
        return None, "The match ends in a tie!"
    winner = winners[0]
    points = sum(int(ship.cost) for ship in remaining[winner])
    unit = "Point" if points == 1 else "Points"
    return winner, f"Player {winner} Wins with {points} {unit} remaining!"


def load_fleet_data(audio_service=None):
    fleets = FleetsRepository(Const.FLEETS_JSON_PATH, SHIP_DEFINITIONS).load()
    ship_names = {
        name
        for name in fleets.player1.ships + fleets.player2.ships
        if name is not None
    }
    for ship_name in ship_names:
        preload_ship_ability_resources(ship_name)

    def create_player_ships(player, slots):
        ships = []
        for slot_index, ship_name in enumerate(slots):
            if ship_name is None:
                continue
            ship = create_ship(ship_name, player, audio_service=audio_service)
            ship.fleet_slot_index = slot_index
            ships.append(ship)
        return ships

    player1_ships = create_player_ships(1, fleets.player1.ships)
    player2_ships = create_player_ships(2, fleets.player2.ships)
    # No two captains in the match share a name.
    assign_captain_names(player1_ships + player2_ships)
    return fleets.to_json_dict(), player1_ships, player2_ships


def fleet_slot_indices_for_ships(ships):
    """Map compact runtime ship order back to unique fleet positions."""
    capacity = Const.SHIP_COLS * Const.SHIP_ROWS
    occupied = set()
    slot_indices = []
    next_open_slot = 0
    for ship in ships:
        slot_index = getattr(ship, "fleet_slot_index", None)
        if (
            not isinstance(slot_index, int)
            or not 0 <= slot_index < capacity
            or slot_index in occupied
        ):
            while next_open_slot < capacity and next_open_slot in occupied:
                next_open_slot += 1
            if next_open_slot >= capacity:
                break
            slot_index = next_open_slot
        occupied.add(slot_index)
        slot_indices.append(slot_index)
    return tuple(slot_indices)


def fleet_slots_for_ships(ships):
    """Rebuild sparse display slots from compact runtime ship sequences."""
    capacity = Const.SHIP_COLS * Const.SHIP_ROWS
    slots = [None] * capacity
    for ship, slot_index in zip(ships, fleet_slot_indices_for_ships(ships)):
        slots[slot_index] = ship.name
    return tuple(slots)


def load_ship_sprite(ship_name, resources=None):
    sprite = load_menu_ship_sprites([ship_name], resources=resources).get(ship_name)
    return (sprite, sprite.get_size()) if sprite is not None else (None, None)


scale_sprites = scale_ship_sprites


def selection_prompt(selection_state):
    """Return the title and active-panel badge for the current selection step."""
    if selection_state.both_selected:
        return "Both Players Ready", None

    survivor_locked_players = selection_state.survivor_locked_players
    if selection_state.choose_second_player is not None:
        if selection_state.first_player in survivor_locked_players:
            return (
                f"Player {selection_state.first_player} Survives - "
                f"Player {selection_state.active_player}: Select Ship",
                "SELECT SHIP",
            )
        if not selection_state.first_locked:
            return (
                f"Player {selection_state.active_player}: Select First",
                "SELECT FIRST",
            )
        return (
            f"Player {selection_state.first_player} Locked - "
            f"Player {selection_state.choose_second_player}: Select Second",
            "SELECT SECOND",
        )

    if survivor_locked_players:
        selecting_players = [
            player for player in (1, 2) if player not in survivor_locked_players
        ]
        if selecting_players:
            survivor = next(iter(survivor_locked_players))
            return (
                f"Player {survivor} Survives - "
                f"Player {selecting_players[0]}: Select Ship",
                "SELECT SHIP",
            )
        return "Both Players Ready", None

    return "Players: Select Your Ships", None




class ShipSelectionAutomation:
    """Non-blocking AI selection timers for the ship-pick menu."""

    def __init__(self, ai_enabled, *, rng=None, delay_seconds=None):
        self.ai_enabled = {
            player: is_ai_controller(ai_enabled.get(player)) for player in (1, 2)
        }
        self.rng = rng or random
        self.delay_seconds = (
            Const.AI_SHIP_SELECTION_DELAY_SECONDS
            if delay_seconds is None
            else delay_seconds
        )
        self._selection_elapsed = {1: 0.0, 2: 0.0}
        self._continue_elapsed = 0.0
        self._fingerprint = None

    def update(self, selection_state, elapsed_seconds):
        """Advance timers and return True when Continue should be activated."""
        elapsed_seconds = max(0.0, elapsed_seconds)
        fingerprint = self._state_fingerprint(selection_state)
        if fingerprint != self._fingerprint:
            self._selection_elapsed = {1: 0.0, 2: 0.0}
            self._continue_elapsed = 0.0
            self._fingerprint = fingerprint

        changed = False
        for player in (1, 2):
            if not self.ai_enabled[player] or not selection_state.selection_allowed(player):
                self._selection_elapsed[player] = 0.0
                continue

            alive_indices = selection_state.alive_indices(player)
            if not alive_indices:
                self._selection_elapsed[player] = 0.0
                continue

            self._selection_elapsed[player] += elapsed_seconds
            if self._selection_elapsed[player] >= self.delay_seconds:
                changed = bool(
                    selection_state.select_random_index(
                        player,
                        self.rng.choice(alive_indices),
                    )
                ) or changed
                self._selection_elapsed[player] = 0.0

        if changed:
            self._fingerprint = self._state_fingerprint(selection_state)
            self._continue_elapsed = 0.0
            return False

        if (
            selection_state.confirmation_ready
            and not self._human_can_change_selection(selection_state)
        ):
            self._continue_elapsed += elapsed_seconds
            return self._continue_elapsed >= self.delay_seconds

        self._continue_elapsed = 0.0
        return False

    def _human_can_change_selection(self, selection_state):
        return any(
            not self.ai_enabled[player] and selection_state.selection_allowed(player)
            for player in (1, 2)
        )

    @staticmethod
    def _state_fingerprint(selection_state):
        return (
            selection_state.active_player,
            selection_state.first_locked,
            tuple(
                None if selection_state.selection(player) is None
                else selection_state.selection(player).index
                for player in (1, 2)
            ),
            tuple(
                selection_state.selection_allowed(player)
                for player in (1, 2)
            ),
            selection_state.random_locked_players,
            selection_state.survivor_locked_players,
            selection_state.confirmation_ready,
        )


def load_ships_data(ships_data):
    return ships_data, load_menu_ship_sprites(ships_data)


def run(
    screen,
    player1_ships=None,
    player2_ships=None,
    start_battle=True,
    preselect_player1=None,
    preselect_player2=None,
    choose_second_player=None,
    audio_service=None,
    menu_sound_manager=None,
    player1_ai=None,
    player2_ai=None,
):
    clock = PresentationClock(Const.FPS, Const.VIDEO_FPS_MULTIPLIER)
    # All the screen's text is in UQM's StarCon font but the training cue.
    font = ui.uqm_font(int(Const.SCREEN_HEIGHT * 0.03))
    state_font = ui.uqm_font(int(Const.SCREEN_HEIGHT * 0.025))
    background = ui.load_background(
        Const.MENU_BG_PATH, Const.SCREEN_WIDTH, Const.SCREEN_HEIGHT
    )

    if player1_ships is None or player2_ships is None:
        fleet_data, player1_ships, player2_ships = load_fleet_data(audio_service)
        if player1_ai is None:
            player1_ai = controller_from_json(fleet_data.get("Player1", {}))
        if player2_ai is None:
            player2_ai = controller_from_json(fleet_data.get("Player2", {}))
    else:
        fleet_data = {
            "Player1": {"ships": list(fleet_slots_for_ships(player1_ships))},
            "Player2": {"ships": list(fleet_slots_for_ships(player2_ships))},
        }
        player1_ai = normalize_controller(player1_ai)
        player2_ai = normalize_controller(player2_ai)
    ships_data, original_sprites = load_ships_data(SHIP_DEFINITIONS)
    if not fleet_data or not ships_data or not original_sprites:
        return

    # Create temporary fleet to get icon size
    temp_fleet = ui_box.Fleet(0, 0, ui.SELECTION_WIDTH, ui.FLEET_HEIGHT, "", (0, 0))
    fleet_size = temp_fleet.icon_size[0]

    # Update globals that use fleet size
    global X_THICKNESS
    X_THICKNESS = int(0.2 * fleet_size)

    # The fleet screen's layout; imported here, as it imports this module.
    from src.Menus.pick_fleet import FLEET_TOP, player_control_rects

    LEFT_COLUMN_START = int(0.033 * Const.SCREEN_WIDTH)
    RIGHT_COLUMN_START = int(Const.SCREEN_WIDTH // 2 + (0.016 * Const.SCREEN_WIDTH))

    columns = {1: LEFT_COLUMN_START, 2: RIGHT_COLUMN_START}
    panels = ui_box.create_player_fleet_panels(
        columns,
        FLEET_TOP,
        ui.SELECTION_WIDTH,
        ui.FLEET_HEIGHT,
        FLEET_ICON_SIZE,
        fleet_factory=ui_box.ShipSelectionFleet,
    )
    fleet_sprites = scale_ship_sprites(original_sprites, fleet_size, SHIP_DEFINITIONS)
    player_ships = {1: player1_ships, 2: player2_ships}
    fleet_names = {
        player: tuple(ship.name for ship in player_ships[player])
        for player in (1, 2)
    }
    for player in (1, 2):
        populate_fleet_panel(
            panels[player],
            fleet_data[f"Player{player}"]["ships"],
            fleet_sprites,
            ships_data,
        )
        panels[player].set_current_fleet(player_ships[player])
    selectable_panel_slots = {
        player: tuple(
            (slot_index, panels[player].ships[slot_index])
            for slot_index in fleet_slot_indices_for_ships(player_ships[player])
        )
        for player in (1, 2)
    }

    selection_state = ShipSelectionState(
        player_ships,
        fleet_names,
        preselected={1: preselect_player1, 2: preselect_player2},
        choose_second_player=choose_second_player,
    )
    automation = ShipSelectionAutomation(
        {1: player1_ai, 2: player2_ai},
        rng=random,
    )
    # Once a fleet has no ship left the match is over: its outcome takes
    # Continue's and Cancel's place, and nothing else answers.
    outcome = match_outcome(selection_state, player_ships)

    def selection_allowed(player):
        return outcome is None and selection_state.selection_allowed(player)

    def draw_panel_badge(panel, text, color):
        text_surface = state_font.render(text, True, ui.WHITE)
        badge_rect = text_surface.get_rect(
            top=panel.rect.top + 8,
            right=panel.rect.right - 8,
        ).inflate(16, 8)
        badge_surface = pygame.Surface(badge_rect.size, pygame.SRCALPHA)
        pygame.draw.rect(
            badge_surface,
            (*color, BANNER_ALPHA),
            badge_surface.get_rect(),
            border_radius=4,
        )
        screen.blit(badge_surface, badge_rect)
        screen.blit(text_surface, text_surface.get_rect(center=badge_rect.center))

    def draw_locked_panel(panel):
        overlay = pygame.Surface(panel.rect.size, pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 145))
        screen.blit(overlay, panel.rect)
        pygame.draw.rect(screen, LOCKED_COLOR, panel.rect, 4)
        draw_panel_badge(panel, "LOCKED", LOCKED_COLOR)

    def draw_random_locked_panel(panel, color):
        overlay = pygame.Surface(panel.rect.size, pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 145))
        screen.blit(overlay, panel.rect)
        pygame.draw.rect(screen, color, panel.rect, 4)
        draw_panel_badge(panel, "RANDOM SELECTED", color)

    def pick_random(player):
        """Pick one of the player's live ships at random: True if it did."""
        if not selection_allowed(player):
            return False
        alive_indices = selection_state.alive_indices(player)
        return bool(alive_indices) and selection_state.select_random_index(
            player, random.choice(alive_indices)
        )

    # Who plays each fleet, where the fleet screen chose it; it can't be
    # changed here, so it is greyed out. Pick Random takes the rest of the row.
    player_controllers = {1: player1_ai, 2: player2_ai}
    player_rects = {}
    random_rects = {}
    for player in (1, 2):
        selector_rect = player_control_rects(columns[player])["ai"]
        player_rects[player] = selector_rect
        left = selector_rect.right + ui.button_spaceH
        random_rects[player] = pygame.Rect(
            left,
            selector_rect.top,
            columns[player] + ui.SELECTION_WIDTH - left,
            selector_rect.height,
        )
    player_types = {}
    for player in (1, 2):
        indicator = PlayerTypeButton(
            *player_rects[player],
            initial_state=player_controllers[player],
            available=(player_controllers[player],),
        )
        indicator.enabled = False
        player_types[player] = indicator

    # A survivor's state takes the place of its player's Pick Random, down
    # to the fleet's first row: the player choosing sees what they face.
    preselected = {1: preselect_player1, 2: preselect_player2}
    survivors = {
        player: preselected[player]
        for player in selection_state.survivor_locked_players
        if outcome is None
    }
    survivor_rects = {
        player: survivor_panel.panel_rect(
            random_rects[player], panels[player].slot_rect(0).top
        )
        for player in survivors
    }
    for player in survivors:
        # The panel covers the end of the fleet's header.
        panels[player].show_player_name = False

    random_buttons = {
        player: ui_button.Button(
            *random_rects[player],
            "Pick Random",
            lambda player=player: pick_random(player),
            bg_color=(*Const.P1_COLOR, 75) if player == 1 else (*Const.P2_COLOR, 75),
            hover_color=(
                (*Const.P1_COLOR, 255) if player == 1 else (*Const.P2_COLOR, 255)
            ),
        )
        for player in (1, 2)
    }

    def confirm_callback():
        selected = selection_state.selected_ships()
        if selected is not None:
            left_selection = selection_state.selection(1)
            right_selection = selection_state.selection(2)
            if selection_state.random_locked_players:
                print("Ships selected; random selection remains hidden.")
            else:
                print("Ships selected:", left_selection.name, "vs", right_selection.name)
            if start_battle:
                battle.run(
                    screen,
                    selected[0],
                    selected[1],
                    player1_ships,
                    player2_ships,
                    audio_service=audio_service,
                    menu_sound_manager=menu_sound_manager,
                    player1_ai=player1_ai,
                    player2_ai=player2_ai,
                )
                return None, None

            return selected

    confirm_button = ui_button.Button(
        ui.ok_button_left,
        ui.ok_button_top,
        ui.ok_button_width,
        ui.ok_button_height,
        "Continue",
        confirm_callback,
        bg_color=ui.DISABLED_BUTTON,
        hover_color=ui.DISABLED_BUTTON,
    )

    cancel_button = ui_button.Button(
        ui.can_button_left,
        ui.ok_button_top,
        ui.ok_button_width,
        ui.ok_button_height,
        "Cancel",
        lambda: None,
        bg_color=ui.CAN_RED,
        hover_color=ui.CAN_RED_HI,
    )

    outcome_button = None
    if outcome is not None:
        winner, outcome_text = outcome
        outcome_color = (
            TIE_COLOR
            if winner is None
            else (Const.P1_COLOR if winner == 1 else Const.P2_COLOR)
        )
        outcome_button = ui_button.Button(
            ui.ok_button_left,
            ui.ok_button_top,
            ui.can_button_left + ui.ok_button_width - ui.ok_button_left,
            ui.ok_button_height,
            outcome_text,
            None,
            bg_color=(*outcome_color, 190),
            hover_color=(*outcome_color, 255),
        )
    outcome_seconds = 0.0

    def outcome_dismissed(event):
        """Whether ``event`` answers the outcome: a click on it, Escape, or
        either player's Action 1 or Action 2 once it has been up a moment."""
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            return outcome_button.rect.collidepoint(event.pos)
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            return True
        command = menu_keys.menu_command(event, key_map)
        return (
            command is not None
            and command[1] in (menu_keys.SELECT, menu_keys.BACK)
            and outcome_seconds >= OUTCOME_KEY_DELAY_SECONDS
        )

    running = True

    def activate_continue():
        if start_battle:
            show_battle_countdown(screen)
        return confirm_callback()

    def request_end_match():
        """Ask whether to end the match; the prompt sounds as it opens."""
        nonlocal running
        if confirm_end_match(screen, menu_sound_manager):
            running = False

    def play_sound(name):
        if menu_sound_manager:
            menu_sound_manager.play_sound(name)

    def play_outcome(done):
        """A press that did something sounds a success, one refused a
        failure."""
        play_sound(ui.SUCCESS_SOUND if done else ui.FAILURE_SOUND)

    def choose_slot(player, slot_index):
        """Select the ship in the slot, or deselect it if it is selected
        or the slot holds no ship of this round's fleet."""
        selectable_index = next(
            (
                index
                for index, (candidate_slot, _) in enumerate(
                    selectable_panel_slots[player]
                )
                if candidate_slot == slot_index
            ),
            None,
        )
        if selectable_index is None:
            changed = selection_state.deselect(player)
        else:
            changed = selection_state.toggle_index(player, selectable_index)
        play_outcome(changed)

    # Keyboard control: each human player's focus, on Pick Random to start
    # with, moves over Pick Random, their fleet's ships, and Continue and
    # Cancel; a survivor's player has no Pick Random and starts on
    # Continue. An AI player picks for itself and has none. Presses made
    # before the screen opened are let go.
    pygame.event.clear(pygame.KEYDOWN)
    key_map = menu_keys.menu_key_map()
    defeated_sprites = {}
    input_mode = menu_keys.MOUSE
    focus = {
        player: "continue" if player in survivors else "random"
        for player in (1, 2)
        if outcome is None and not is_ai_controller(player_controllers[player])
    }

    def focus_rects(player):
        """What the player's focus can be on, and where: a ship by its
        slot's index, a button by its name."""
        rects = {}
        if player not in survivors:
            rects["random"] = random_buttons[player].rect
        for slot_index, _ in selectable_panel_slots[player]:
            rects[slot_index] = panels[player].slot_rect(slot_index)
        rects["continue"] = confirm_button.rect
        rects["cancel"] = cancel_button.rect
        return rects

    def keyboard_command(player, command):
        """Move or use the player's focus. Action 2 takes back the
        player's selection. True when Continue was used. A move sounds
        unless the edge keeps the focus, and Action 2 when it takes a
        selection back; Action 1 sounds a success, or a failure when it is
        refused, as for a dead ship or Continue before both have chosen."""
        if player not in focus:
            return False
        if command in menu_keys.DIRECTIONS:
            was = focus[player]
            focus[player] = menu_keys.next_focus(focus_rects(player), was, command)
            if focus[player] != was:
                play_sound(ui.MOVE_SOUND)
            return False
        if command == menu_keys.BACK:
            if selection_state.deselect(player):
                play_sound(ui.SUCCESS_SOUND)
            return False
        target = focus[player]
        if isinstance(target, int):
            if selection_allowed(player):
                choose_slot(player, target)
            else:
                play_sound(ui.FAILURE_SOUND)
        elif target == "random":
            play_outcome(random_buttons[player].enabled and pick_random(player))
        elif target == "continue":
            ready = selection_state.confirmation_ready
            play_outcome(ready)
            return ready
        elif target == "cancel":
            request_end_match()
        return False

    while running:
        elapsed_seconds = clock.tick()
        outcome_seconds += elapsed_seconds

        for player, button in random_buttons.items():
            button.enabled = selection_allowed(player)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                quit_game(screen, menu_sound_manager)
                continue

            input_mode = menu_keys.last_input(event, input_mode)
            if outcome_button is not None:
                # The match is over: back to the fleets.
                if outcome_dismissed(event):
                    play_sound(ui.SUCCESS_SOUND)
                    return None, None
                continue
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                request_end_match()
                continue

            command = menu_keys.menu_command(event, key_map)
            if command is not None:
                if keyboard_command(*command):
                    return activate_continue()
                if not running:
                    break
                for player, button in random_buttons.items():
                    button.enabled = selection_allowed(player)
                continue

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mouse_pos = event.pos

                for player in (1, 2):
                    panel = panels[player]
                    if panel.rect.collidepoint(
                        mouse_pos
                    ) and selection_allowed(player):
                        slot_index = panel.slot_index_at_pos(mouse_pos)
                        if slot_index is not None:
                            choose_slot(player, slot_index)
                        break

            for player, button in random_buttons.items():
                if player not in survivors:
                    button.handle_event(event, menu_sound_manager)

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if cancel_button.rect.collidepoint(event.pos):
                    request_end_match()
                elif confirm_button.rect.collidepoint(event.pos):
                    ready = selection_state.confirmation_ready
                    play_outcome(ready)
                    if ready:
                        return activate_continue()

        if not running:
            break

        if outcome is None and automation.update(selection_state, elapsed_seconds):
            return activate_continue()

        if selection_state.confirmation_ready:
            confirm_button.bg_color = ui.OK_GREEN
            confirm_button.hover_color = ui.OK_GREEN_HI
        else:
            confirm_button.bg_color = ui.DISABLED_BUTTON
            confirm_button.hover_color = ui.DISABLED_BUTTON

        # A first-player click can lock that side during this event loop.
        for player, button in random_buttons.items():
            button.enabled = selection_allowed(player)

        # Draw everything
        if background:
            screen.blit(background, (0, 0))
        else:
            screen.fill(ui.BG_COLOR)

        active_player = selection_state.active_player
        both_selected = selection_state.both_selected
        survivor_locked_players = selection_state.survivor_locked_players
        random_locked_players = selection_state.random_locked_players
        title, active_badge = selection_prompt(selection_state)
        if outcome is not None:
            title, active_badge = "Match Over", None
        title_size = (
            int(Const.SCREEN_HEIGHT * 0.055)
            if " - " in title
            else TITLE_FONT_SIZE
        )
        ui.draw_title(
            screen,
            title,
            title_size,
            int(0.05 * Const.SCREEN_HEIGHT),
            font=ui.uqm_font(title_size),
        )

        mouse_pos = pygame.mouse.get_pos()
        hovered_slots = {}
        for player, panel in panels.items():
            if not selection_allowed(player):
                continue
            hovered = panel.occupied_slot_at_pos(mouse_pos)
            if hovered is not None:
                hovered_slots[player] = hovered[0]

        selected_slots = {}
        for player in (1, 2):
            selection = selection_state.selection(player)
            if selection is not None and player not in random_locked_players:
                selected_slots[player] = selectable_panel_slots[player][
                    selection.index
                ][0]

        for panel in panels.values():
            panel.draw(screen, font)

        # Redraw ships so dead-ship overlays stay above the fleet grid: a
        # defeated ship greyed out under a red X.
        for player, panel in panels.items():
            for index, (_, (sprite, name, _, rect)) in enumerate(
                selectable_panel_slots[player]
            ):
                if player_ships[player][index].currently_alive:
                    screen.blit(sprite, rect)
                    continue
                if name not in defeated_sprites:
                    defeated_sprites[name] = greyed_out(sprite)
                screen.fill(ui.BLACK, rect)
                screen.blit(defeated_sprites[name], rect)
                draw_x(screen, rect)

        if outcome is not None:
            # No badges or locks: nothing more is chosen.
            survivor_locked_players = random_locked_players = frozenset()
        for player in survivor_locked_players:
            draw_locked_panel(panels[player])
        for player in random_locked_players:
            player_color = Const.P1_COLOR if player == 1 else Const.P2_COLOR
            draw_random_locked_panel(panels[player], player_color)
        if choose_second_player in (1, 2) and outcome is None:
            if (
                selection_state.first_locked
                and selection_state.first_player not in random_locked_players
            ):
                draw_locked_panel(panels[selection_state.first_player])
            elif not selection_state.first_locked:
                draw_locked_panel(panels[choose_second_player])
            if not both_selected:
                active_panel = panels[active_player]
                active_color = Const.P1_COLOR if active_player == 1 else Const.P2_COLOR
                pygame.draw.rect(screen, active_color, active_panel.rect, 4)
                draw_panel_badge(active_panel, active_badge, active_color)
        elif survivor_locked_players and not both_selected:
            for player in (1, 2):
                if player in survivor_locked_players:
                    continue
                player_color = Const.P1_COLOR if player == 1 else Const.P2_COLOR
                pygame.draw.rect(screen, player_color, panels[player].rect, 4)
                draw_panel_badge(panels[player], active_badge, player_color)

        # A selected ship is indicated directly in its fleet square.
        for player, slot_index in selected_slots.items():
            pygame.draw.rect(screen, ui.WHITE, panels[player].slot_rect(slot_index), 3)

        hover_alpha = ui_box.ship_selection_hover_alpha(pygame.time.get_ticks())
        if input_mode == menu_keys.KEYBOARD:
            hovered_slots = {}
        for player, slot_index in hovered_slots.items():
            if selected_slots.get(player) == slot_index:
                continue
            ui_box.draw_alpha_rect_outline(
                screen,
                panels[player].slot_rect(slot_index),
                ui.WHITE,
                hover_alpha,
                3,
            )

        for player, button in random_buttons.items():
            if player in survivors:
                survivor_panel.draw_survivor_panel(
                    screen,
                    survivor_rects[player],
                    survivors[player],
                    original_sprites[survivors[player].name],
                    state_font,
                    LOCKED_COLOR,
                )
            else:
                button.draw(screen, font)
        for indicator in player_types.values():
            indicator.draw(screen, font)
        if outcome_button is None:
            confirm_button.draw(screen, font)
            cancel_button.draw(screen, font)
        else:
            # Both players' focus is on it from the start, and it is all
            # either has: one focus, either player's keys answering it, so
            # yellow.
            outcome_button.draw(screen, font)
            menu_keys.draw_focus(screen, outcome_button.rect, 5)
        menu_keys.draw_player_focuses(
            screen,
            {
                player: (focus_rects(player)[target], 0 if isinstance(target, int) else 5)
                for player, target in focus.items()
            },
        )

        def slot_tooltip_label(panel, slot_index):
            _, name, cost, _ = panel.ships[slot_index]
            definition = ships_data[name]
            return ui.format_ship_tooltip(
                name,
                getattr(definition, "ship_type", ""),
                cost,
            )

        if input_mode == menu_keys.KEYBOARD:
            # The name of each focused ship, as the pointer shows one, but
            # hung clear of both players' focus.
            focused_rects = [
                focus_rects(player)[target] for player, target in focus.items()
            ]
            for player, target in focus.items():
                if (
                    isinstance(target, int)
                    and selection_allowed(player)
                    and panels[player].ships[target] is not None
                ):
                    menu_keys.draw_focused_ship_tooltip(
                        screen,
                        slot_tooltip_label(panels[player], target),
                        panels[player].slot_rect(target),
                        focused_rects,
                    )
        else:
            for player, panel in panels.items():
                if not selection_allowed(player):
                    continue
                hovered = panel.occupied_slot_at_pos(mouse_pos)
                if hovered is None:
                    continue
                ui.draw_ship_tooltip(
                    screen,
                    slot_tooltip_label(panel, hovered[0]),
                    mouse_pos,
                    panel.slot_rect(hovered[0]),
                )
                break

        draw_training_cue(screen)
        pygame.display.flip()

    return None, None
