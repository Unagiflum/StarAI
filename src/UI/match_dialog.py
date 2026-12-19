import pygame

import src.const as const
from src.UI import menu_keys, menu_pointer, ui, ui_button
from src.UI.training_cue import quit_game
from src.frame_timing import PresentationClock


SCRIM_ALPHA = 180
PANEL_COLOR = (35, 35, 35)
PANEL_BORDER_COLOR = (190, 190, 190)


class EndMatchDialog:
    """A Yes/No prompt over a darkened snapshot, initially focused on No.
    Either player's Action 1 selects the answer and Action 2 cancels.
    """

    def __init__(self, screen, key_map=None, *, question="End Match?", wrap=False, fixed_pointer=False):
        self.question = question
        self.wrap = wrap
        screen_rect = screen.get_rect()
        panel_width = min(int(screen_rect.width * 0.56), 800)
        panel_height = min(int(screen_rect.height * 0.30), 290)
        self.panel_rect = pygame.Rect(0, 0, panel_width, panel_height)
        self.panel_rect.center = screen_rect.center
        self.scrim = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        self.scrim.fill((0, 0, 0, SCRIM_ALPHA))

        # This surface intentionally has no per-pixel alpha: the popup itself
        # must remain fully opaque above the translucent background scrim.
        self.panel = pygame.Surface(self.panel_rect.size)
        self.panel.fill(PANEL_COLOR)
        pygame.draw.rect(
            self.panel,
            PANEL_BORDER_COLOR,
            self.panel.get_rect(),
            3,
            border_radius=8,
        )

        button_width = int(panel_width * 0.40)
        button_height = max(48, int(panel_height * 0.20))
        button_gap = int(panel_width * 0.05)
        button_y = self.panel_rect.bottom - button_height - int(panel_height * 0.12)
        group_left = self.panel_rect.centerx - button_gap // 2 - button_width

        self.confirm_button = ui_button.Button(
            group_left,
            button_y,
            button_width,
            button_height,
            "Yes",
            None,
            bg_color=ui.CAN_RED_HI,
            hover_color=(220, 45, 45, 255),
        )
        self.cancel_button = ui_button.Button(
            group_left + button_width + button_gap,
            button_y,
            button_width,
            button_height,
            "No",
            None,
            bg_color=(70, 110, 70, 255),
            hover_color=(90, 155, 90, 255),
        )
        # The popup's text is in UQM's StarCon font, as the menus' is.
        self.title_font = ui.uqm_font(max(42, int(panel_height * 0.22)))
        self.button_font = ui.uqm_font(max(28, int(button_height * 0.55)))
        self.key_map = dict(key_map or {})
        self.key_map[pygame.K_ESCAPE] = (1, menu_keys.BACK)
        self.focus = "cancel"
        self.pointer = menu_pointer.MenuPointer(screen)
        self.fixed_pointer = fixed_pointer

    def focus_rects(self):
        return {"confirm": self.confirm_button.rect, "cancel": self.cancel_button.rect}

    def handle_event(self, event, sound_manager=None):
        """True for Yes, False for No, and None while undecided."""
        if menu_keys.back_click(event):
            _sound_decision(sound_manager, False)
            return False
        command = menu_keys.menu_command(event, self.key_map)
        self.pointer.anchor = self.focus_rects()[self.focus].center
        if not self.fixed_pointer and self.pointer.consume(event, keyboard=command is not None):
            return None
        if command is not None:
            _player, command = command
            if command in menu_keys.DIRECTIONS:
                was = self.focus
                if self.wrap and command in (menu_keys.LEFT, menu_keys.RIGHT):
                    self.focus = "confirm" if was == "cancel" else "cancel"
                else:
                    self.focus = menu_keys.next_focus(self.focus_rects(), was, command)
                if self.focus != was and sound_manager:
                    sound_manager.play_sound(ui.MOVE_SOUND)
                return None
            decision = command != menu_keys.BACK and self.focus == "confirm"
            _sound_decision(sound_manager, decision)
            return decision
        if event.type != pygame.MOUSEBUTTONDOWN or event.button != 1:
            return None
        for button, decision in ((self.confirm_button, True), (self.cancel_button, False)):
            if button.rect.collidepoint(event.pos):
                target = "confirm" if decision else "cancel"
                if self.focus != target:
                    self.focus = target
                    if sound_manager:
                        sound_manager.play_sound(ui.MOVE_SOUND)
                    return None
                _sound_decision(sound_manager, decision)
                return decision
        return None

    def draw(self, screen, background):
        screen.blit(background, (0, 0))
        screen.blit(self.scrim, (0, 0))
        screen.blit(self.panel, self.panel_rect)

        title = self.title_font.render(self.question, True, ui.WHITE)
        if title.width > self.panel_rect.w - 24:
            title = pygame.transform.smoothscale_by(title, (self.panel_rect.w - 24) / title.width)
        title_rect = title.get_rect(
            centerx=self.panel_rect.centerx,
            top=self.panel_rect.top + int(self.panel_rect.height * 0.12),
        )
        screen.blit(title, title_rect)

        self.confirm_button.draw(screen, self.button_font)
        self.cancel_button.draw(screen, self.button_font)
        menu_keys.draw_menu_focus(screen, self.focus_rects(), self.focus)


def _sound_decision(sound_manager, decision):
    if sound_manager:
        sound_manager.play_sound(ui.SUCCESS_SOUND if decision else ui.MOVE_SOUND)


def confirm_end_match(screen, menu_sound_manager=None):
    return confirm_exit(screen, menu_sound_manager, "End Match?", fixed_pointer=True)


def exit_menu(event, screen, sounds=None, *, direct_mouse=False):
    """Route F10 through confirmation and the usual training-aware shutdown."""
    if event.type == pygame.QUIT:
        quit_game(screen, sounds, fixed_pointer=direct_mouse)
    elif event.type == pygame.KEYDOWN and event.key == pygame.K_F10:
        quit_game(
            screen, sounds, fixed_pointer=direct_mouse,
            confirm=lambda: confirm_exit(screen, sounds, "Exit StarAI?", fixed_pointer=direct_mouse),
        )
    else:
        return False
    if direct_mouse:
        menu_pointer.show_for_gameplay(screen)
    return True


def confirm_exit(screen, menu_sound_manager, question, *, keys=None, wrap=False, fixed_pointer=False):
    background = screen.copy()
    dialog = EndMatchDialog(screen, menu_keys.menu_key_map() if keys is None else keys,
                            question=question, wrap=wrap, fixed_pointer=fixed_pointer)
    if menu_sound_manager:
        menu_sound_manager.play_sound(ui.SUCCESS_SOUND)
    clock = PresentationClock(const.FPS, const.VIDEO_FPS_MULTIPLIER)

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                quit_game(screen, menu_sound_manager, fixed_pointer=fixed_pointer)
                continue
            decision = dialog.handle_event(event, menu_sound_manager)
            if decision is not None:
                screen.blit(background, (0, 0))
                return decision

        dialog.draw(screen, background)
        pygame.display.flip()
        clock.tick()
