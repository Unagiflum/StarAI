import pygame

import src.const as const
from src.UI import menu_keys, ui, ui_button, ui_slider
from src.UI.key_display import draw_pressed_keys
from src.UI.training_cue import draw_training_cue, quit_game
from src.configuration import GameSettings, GameSettingsRepository
from src.frame_timing import PresentationClock
from src.persistence import PersistenceValidationError


TITLE_FONT_SIZE = int(const.SCREEN_HEIGHT * 0.08)
SETTINGS_FILE = const.GAME_JSON_PATH


def _settings_repository():
    return GameSettingsRepository(
        SETTINGS_FILE, const.DEFAULT_KEYS, const.DEFAULT_GAMEPLAY
    )


def load_key_codes():
    """Each control's saved key code, by its name in the key settings."""
    return _settings_repository().load().key_codes()


def save_key_codes(codes):
    """Save the controls' keys, keeping the game-play settings: None, or
    why they could not be saved."""
    try:
        repository = _settings_repository()
        current = repository.load()
        repository.save(
            GameSettings(
                codes,
                asteroid_count=current.asteroid_count,
                repeat_key_delay=current.repeat_key_delay,
                perception_delay_frames=current.perception_delay_frames,
            )
        )
    except (OSError, PersistenceValidationError) as error:
        print(f"Error saving settings: {error}")
        return str(error)
    return None


# Keys battle keeps for itself, before any ship's: Escape asks to end the
# match and F1 pauses, so a control bound to either would never work.
RESERVED_KEYS = {pygame.K_ESCAPE: "Esc", pygame.K_F1: "F1"}

# A player's controls in the order the page lists them, and the name each
# is shown by where it differs from the key settings': Forward and the
# Action keys also move up, select and cancel in the menus.
PLAYER_CONTROLS = ("Left", "Right", "Forward", "Down", "Action 1", "Action 2")
CONTROL_NAMES = {
    "Forward": "Forward (Up)",
    "Action 1": "Action 1 (Select)",
    "Action 2": "Action 2 (Cancel)",
}

# What a key press does to the binding waiting for one.
CANCELLED = "cancelled"
REFUSED = "refused"
BOUND = "bound"


class KeyEditor:
    """The keys being edited on the Input Keys page, by control: one
    control at a time waits for a key, and a key does one thing. A key
    another control has is swapped, that control taking the waiting
    control's key; Escape gives up waiting, and F1 and a key with no name
    are refused."""

    def __init__(self, codes):
        self.codes = dict(codes)
        self.waiting = None
        # The control that gave up its key in the last swap.
        self.swapped = None

    def wait_for(self, label):
        self.waiting = label

    def cancel(self):
        self.waiting = None

    def press(self, code):
        """What pressing ``code`` does to the waiting control, if any:
        CANCELLED, REFUSED or BOUND."""
        if self.waiting is None:
            return None
        if code == pygame.K_ESCAPE:
            self.waiting = None
            return CANCELLED
        if code in RESERVED_KEYS or not pygame.key.name(code):
            return REFUSED
        label, self.waiting = self.waiting, None
        old_code = self.codes[label]
        self.swapped = next(
            (
                other
                for other, other_code in self.codes.items()
                if other != label and other_code == code
            ),
            None,
        )
        if self.swapped is not None:
            self.codes[self.swapped] = old_code
        self.codes[label] = code
        return BOUND

    def conflicts(self):
        """The controls whose keys can't be saved as they are: a key the
        game keeps, or one another control has too. A saved file can hold
        them; the page shows them and saves once they are changed."""
        counts = {}
        for code in self.codes.values():
            counts[code] = counts.get(code, 0) + 1
        return frozenset(
            label
            for label, code in self.codes.items()
            if code in RESERVED_KEYS or counts[code] > 1
        )


def _background():
    return ui.load_background(
        const.MENU_BG_PATH, const.SCREEN_WIDTH, const.SCREEN_HEIGHT
    )


def _draw_title(screen, text):
    ui.draw_title(
        screen,
        text,
        y_pos=int(0.1 * const.SCREEN_HEIGHT),
        font=ui.uqm_font(TITLE_FONT_SIZE),
    )


def _draw_background(screen, background):
    if background:
        screen.blit(background, (0, 0))
    else:
        screen.fill(ui.BG_COLOR)


def _exit_on_quit(event, screen, menu_sound_manager=None):
    if event.type == pygame.QUIT:
        quit_game(screen, menu_sound_manager)


FLASH_SECONDS = 1.0
CONFLICT_MESSAGE = "Change the keys in red: each key does one thing, and Esc and F1 are kept for battle."
REFUSED_MESSAGE = "Esc and F1 are kept for battle's End Match and Pause."


def run_input_keys(screen, menu_sound_manager=None, audio_service=None):
    """Edit input keys, returning Save and Cancel to Game Settings."""
    _ = audio_service
    clock = PresentationClock(const.FPS, const.VIDEO_FPS_MULTIPLIER)
    font = ui.uqm_font(int(0.03 * const.SCREEN_HEIGHT))
    key_font = ui.key_name_font(int(0.03 * const.SCREEN_HEIGHT))
    heading_font = ui.uqm_font(int(0.045 * const.SCREEN_HEIGHT))
    message_font = ui.uqm_font(int(0.028 * const.SCREEN_HEIGHT))
    editor = KeyEditor(load_key_codes())
    background = _background()
    pressed_keys = {}
    binding_width = int(0.2 * const.SCREEN_WIDTH)
    binding_height = int(0.05 * const.SCREEN_HEIGHT)
    player1_binding_left = int(0.25 * const.SCREEN_WIDTH)
    player2_binding_left = int(0.65 * const.SCREEN_WIDTH)
    pressed_key_panel = pygame.Rect(
        player1_binding_left,
        int(0.68 * const.SCREEN_HEIGHT),
        player2_binding_left + binding_width - player1_binding_left,
        int(0.12 * const.SCREEN_HEIGHT),
    )
    pressed_key_font = ui.key_name_font(int(0.028 * const.SCREEN_HEIGHT))
    # Why a key or Save was refused, between the keys and the panel.
    message = [None]

    # Six keys a player, under a heading in the player's colour, above
    # the keys-pressed panel.
    start_y = int(0.22 * const.SCREEN_HEIGHT)
    y_spacing = int(0.075 * const.SCREEN_HEIGHT)
    headings = []
    key_bindings = []
    for player, x, player_color in (
        (1, player1_binding_left, const.P1_COLOR),
        (2, player2_binding_left, const.P2_COLOR),
    ):
        headings.append(
            (
                heading_font.render(f"Player {player}", True, player_color),
                (x + binding_width // 2, start_y - int(0.06 * const.SCREEN_HEIGHT)),
            )
        )
        for index, control in enumerate(PLAYER_CONTROLS):
            label = f"Player {player}: {control}"
            key_bindings.append(
                ui_button.KeyBinding(
                    x,
                    start_y + index * y_spacing,
                    binding_width,
                    binding_height,
                    label,
                    editor.codes[label],
                    name=CONTROL_NAMES.get(control, control),
                    bg_color=(*player_color, 75),
                    hover_color=(*player_color, 255),
                    border_color=player_color,
                )
            )
    bindings_by_label = {binding.label: binding for binding in key_bindings}
    lowest_binding = max(binding.rect.bottom for binding in key_bindings)
    message_center = (
        const.SCREEN_WIDTH // 2,
        (lowest_binding + pressed_key_panel.top) // 2,
    )

    finished = [False]

    def play_sound(name):
        if menu_sound_manager:
            menu_sound_manager.play_sound(name)

    def go_back():
        finished[0] = True

    def save_and_exit():
        if editor.conflicts():
            play_sound(ui.FAILURE_SOUND)
            message[0] = CONFLICT_MESSAGE
            return
        error = save_key_codes(editor.codes)
        if error is not None:
            play_sound(ui.FAILURE_SOUND)
            message[0] = f"The keys could not be saved: {error}"
            return
        play_sound(ui.SUCCESS_SOUND)
        finished[0] = True

    def cancel():
        play_sound(ui.SUCCESS_SOUND)
        go_back()

    save_button = ui_button.Button(
        ui.ok_button_left,
        ui.ok_button_top,
        ui.ok_button_width,
        ui.ok_button_height,
        "Save",
        save_and_exit,
        ui.OK_GREEN,
        ui.OK_GREEN_HI,
    )
    cancel_button = ui_button.Button(
        ui.can_button_left,
        ui.ok_button_top,
        ui.ok_button_width,
        ui.ok_button_height,
        "Cancel",
        cancel,
        ui.CAN_RED,
        ui.CAN_RED_HI,
    )

    def press_key(code):
        """A key pressed while a binding waits for one."""
        result = editor.press(code)
        if result == CANCELLED:
            play_sound(ui.MOVE_SOUND)
        elif result == REFUSED:
            play_sound(ui.FAILURE_SOUND)
            message[0] = REFUSED_MESSAGE
        elif result == BOUND:
            play_sound(ui.SUCCESS_SOUND)
            message[0] = None
            if editor.swapped is not None:
                bindings_by_label[editor.swapped].flash_seconds = FLASH_SECONDS

    # Either player's keys move one focus over the keys, Save and Cancel,
    # going by the keys as they stand on the page; Action 1 on a key waits
    # for a new one, and while one waits every key press goes to it.
    focus = menu_keys.MenuFocus(
        {
            **{binding.label: binding.rect for binding in key_bindings},
            "save": save_button.rect,
            "cancel": cancel_button.rect,
        },
        key_bindings[0].label,
        key_map=menu_keys.menu_key_map(editor.codes),
    )

    def keyboard_command(command, target):
        if command == menu_keys.BACK:
            play_sound(ui.MOVE_SOUND)
            go_back()
        elif target == "save":
            save_and_exit()
        elif target == "cancel":
            cancel()
        else:
            play_sound(ui.SUCCESS_SOUND)
            editor.wait_for(target)
            message[0] = None

    def click(event):
        """A click: on a binding, it waits for a key; anywhere else, no
        binding waits."""
        for binding in key_bindings:
            if binding.clicked(event):
                play_sound(ui.SUCCESS_SOUND)
                editor.wait_for(binding.label)
                message[0] = None
                return
        if editor.waiting is not None:
            editor.cancel()
            if not (
                save_button.rect.collidepoint(event.pos)
                or cancel_button.rect.collidepoint(event.pos)
            ):
                play_sound(ui.MOVE_SOUND)
        if save_button.rect.collidepoint(event.pos):
            save_and_exit()
        elif cancel_button.rect.collidepoint(event.pos):
            cancel()

    while not finished[0]:
        elapsed_seconds = clock.tick()
        for event in pygame.event.get():
            _exit_on_quit(event, screen, menu_sound_manager)
            if event.type == pygame.KEYDOWN:
                pressed_keys.setdefault(event.key, None)
                if editor.waiting is not None:
                    focus.input_mode = menu_keys.KEYBOARD
                    press_key(event.key)
                    focus.reload_keys(editor.codes)
                    continue
            command = focus.handle(event, menu_sound_manager)
            if command is not None:
                keyboard_command(*command)
                continue
            if event.type == pygame.KEYUP:
                pressed_keys.pop(event.key, None)
            elif event.type == pygame.WINDOWFOCUSLOST:
                pressed_keys.clear()
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                click(event)

        conflicts = editor.conflicts()
        for binding in key_bindings:
            binding.key = editor.codes[binding.label]
            binding.waiting_for_key = editor.waiting == binding.label
            binding.conflict = binding.label in conflicts
            binding.flash_seconds = max(0.0, binding.flash_seconds - elapsed_seconds)
        if message[0] == CONFLICT_MESSAGE and not conflicts:
            message[0] = None

        _draw_background(screen, background)
        _draw_title(screen, "Input Keys")
        for heading, center in headings:
            screen.blit(heading, heading.get_rect(center=center))
        for binding in key_bindings:
            binding.draw(screen, key_font, label_font=font)
        shown = message[0] or (CONFLICT_MESSAGE if conflicts else None)
        if shown:
            text = message_font.render(shown, True, ui.RED)
            screen.blit(text, text.get_rect(center=message_center))
        draw_pressed_keys(
            screen,
            pressed_keys,
            pressed_key_panel,
            pressed_key_font,
            label="Keys Pressed",
        )
        save_button.draw(screen, font)
        cancel_button.draw(screen, font)
        focus.draw(screen)
        draw_training_cue(screen)
        pygame.display.flip()


def run_game_play(screen, menu_sound_manager=None, audio_service=None):
    """Edit settings that control battle gameplay."""
    _ = audio_service
    clock = PresentationClock(const.FPS, const.VIDEO_FPS_MULTIPLIER)
    font = ui.uqm_font(int(0.03 * const.SCREEN_HEIGHT))
    settings = _settings_repository().load()
    background = _background()
    finished = [False]

    panel_left = int(const.SCREEN_WIDTH * 0.24)
    panel_width = int(const.SCREEN_WIDTH * 0.52)
    panel_gap = int(const.SCREEN_HEIGHT * 0.012)
    panel_height = int(const.SCREEN_HEIGHT * 0.12)
    panel_rects = tuple(
        pygame.Rect(
            panel_left,
            int(const.SCREEN_HEIGHT * 0.25)
            + index * (panel_height + panel_gap),
            panel_width,
            panel_height,
        )
        for index in range(3)
    )
    panel_surfaces = []
    for panel_rect in panel_rects:
        panel_surface = pygame.Surface(panel_rect.size, pygame.SRCALPHA)
        pygame.draw.rect(
            panel_surface,
            ui.SETTINGS_PANEL,
            panel_surface.get_rect(),
            border_radius=5,
        )
        panel_surfaces.append(panel_surface)

    control_left = int(const.SCREEN_WIDTH * 0.25)
    control_width = int(const.SCREEN_WIDTH * 0.5)
    asteroid_count = ui_slider.Slider(
        control_left,
        panel_rects[0].y + int(const.SCREEN_HEIGHT * 0.02),
        control_width,
        1,
        20,
        settings.asteroid_count,
        "Asteroid Count",
        is_int=True,
        bg_color=ui.MENU_BUTTON_COLOR,
        hover_color=ui.MENU_BUTTON_COLOR_HI,
    )
    repeat_key_delay = ui_slider.Slider(
        control_left,
        panel_rects[1].y + int(const.SCREEN_HEIGHT * 0.02),
        control_width,
        0,
        10,
        settings.repeat_key_delay,
        "Repeat Key Delay",
        is_int=True,
        bg_color=ui.MENU_BUTTON_COLOR,
        hover_color=ui.MENU_BUTTON_COLOR_HI,
    )
    perception_delay = ui_slider.Slider(
        control_left,
        panel_rects[2].y + int(const.SCREEN_HEIGHT * 0.02),
        control_width,
        0,
        const.PERCEPTION_DELAY_MAX_FRAMES,
        settings.perception_delay_frames,
        "AI Weapon Perception Delay (frames)",
        is_int=True,
        bg_color=ui.MENU_BUTTON_COLOR,
        hover_color=ui.MENU_BUTTON_COLOR_HI,
    )

    def save_and_exit():
        new_settings = GameSettings(
            settings.bindings,
            asteroid_count=int(asteroid_count.value),
            repeat_key_delay=int(repeat_key_delay.value),
            perception_delay_frames=int(perception_delay.value),
        )
        try:
            _settings_repository().save(new_settings)
        except (OSError, PersistenceValidationError) as error:
            print(f"Error saving game-play settings: {error}")
            return
        const.apply_game_settings(new_settings)
        finished[0] = True

    def cancel():
        finished[0] = True

    save_button = ui_button.Button(
        ui.ok_button_left,
        ui.ok_button_top,
        ui.ok_button_width,
        ui.ok_button_height,
        "Save",
        save_and_exit,
        ui.OK_GREEN,
        ui.OK_GREEN_HI,
    )
    cancel_button = ui_button.Button(
        ui.can_button_left,
        ui.ok_button_top,
        ui.ok_button_width,
        ui.ok_button_height,
        "Cancel",
        cancel,
        ui.CAN_RED,
        ui.CAN_RED_HI,
    )

    # Either player's keys move one focus over the sliders, Save and
    # Cancel; on a slider Left and Right step it.
    sliders = {
        "asteroid_count": asteroid_count,
        "repeat_key_delay": repeat_key_delay,
        "perception_delay": perception_delay,
    }
    focus = menu_keys.MenuFocus(
        {
            **{name: slider.rect for name, slider in sliders.items()},
            "save": save_button.rect,
            "cancel": cancel_button.rect,
        },
        "asteroid_count",
        steppers=sliders,
    )
    buttons = {"save": save_button, "cancel": cancel_button}

    while not finished[0]:
        elapsed_seconds = clock.tick()
        for command in focus.update(elapsed_seconds):
            menu_keys.step_slider(sliders[command[1]], command[2], menu_sound_manager)
        for event in pygame.event.get():
            _exit_on_quit(event, screen, menu_sound_manager)
            command = focus.handle(event, menu_sound_manager)
            if command is not None:
                menu_keys.use_menu_command(command, sliders, buttons, cancel, menu_sound_manager)
                continue
            asteroid_count.handle_event(event, menu_sound_manager)
            repeat_key_delay.handle_event(event, menu_sound_manager)
            perception_delay.handle_event(event, menu_sound_manager)
            save_button.handle_event(event, menu_sound_manager)
            cancel_button.handle_event(event, menu_sound_manager)

        _draw_background(screen, background)
        _draw_title(screen, "Game Play")
        for panel_rect, panel_surface in zip(panel_rects, panel_surfaces):
            screen.blit(panel_surface, panel_rect)
        asteroid_count.draw(screen, font)
        repeat_key_delay.draw(screen, font)
        perception_delay.draw(screen, font)
        save_button.draw(screen, font)
        cancel_button.draw(screen, font)
        focus.draw(screen)
        draw_training_cue(screen)
        pygame.display.flip()


def run(screen, menu_sound_manager=None, audio_service=None):
    """Run the Game Settings parent menu."""
    clock = PresentationClock(const.FPS, const.VIDEO_FPS_MULTIPLIER)
    font = ui.uqm_font(int(0.04 * const.SCREEN_HEIGHT))
    background = _background()
    finished = [False]

    button_width = int(0.3 * const.SCREEN_WIDTH)
    button_height = int(0.0625 * const.SCREEN_HEIGHT)
    button_left = const.SCREEN_WIDTH // 2 - button_width // 2

    menu_buttons = (
        ui_button.Button(
            button_left,
            int(0.35 * const.SCREEN_HEIGHT),
            button_width,
            button_height,
            "Input Keys",
            lambda: run_input_keys(screen, menu_sound_manager, audio_service),
            ui.MENU_BUTTON_COLOR,
            ui.MENU_BUTTON_COLOR_HI,
        ),
        ui_button.Button(
            button_left,
            int(0.45 * const.SCREEN_HEIGHT),
            button_width,
            button_height,
            "Game Play",
            lambda: run_game_play(screen, menu_sound_manager, audio_service),
            ui.MENU_BUTTON_COLOR,
            ui.MENU_BUTTON_COLOR_HI,
        ),
    )
    back_button = ui_button.Button(
        ui.can_button_left,
        ui.ok_button_top,
        ui.ok_button_width,
        ui.ok_button_height,
        "Back",
        lambda: finished.__setitem__(0, True),
        ui.CAN_RED,
        ui.CAN_RED_HI,
    )

    # Either player's keys move one focus over the buttons.
    buttons = {button.text: button for button in (*menu_buttons, back_button)}
    focus = menu_keys.MenuFocus(
        {text: button.rect for text, button in buttons.items()}, "Input Keys"
    )

    def go_back():
        finished[0] = True

    while not finished[0]:
        clock.tick()
        for event in pygame.event.get():
            _exit_on_quit(event, screen, menu_sound_manager)
            command = focus.handle(event, menu_sound_manager)
            if command is not None:
                menu_keys.use_menu_command(command, {}, buttons, go_back, menu_sound_manager)
                # Input Keys may have changed them.
                focus.reload_keys()
                continue
            for button in menu_buttons:
                button.handle_event(event, menu_sound_manager)
            back_button.handle_event(event, menu_sound_manager)

        _draw_background(screen, background)
        _draw_title(screen, "Game Settings")
        for button in menu_buttons:
            button.draw(screen, font)
        back_button.draw(screen, font)
        focus.draw(screen)
        draw_training_cue(screen)
        pygame.display.flip()
