"""UQM menu.key defaults alongside StarAI's configured campaign controls."""

import pygame

from src.UI import menu_keys, menu_pointer, ui
from src.UI.battle_buttons import BattleButtons
from src.UI.match_dialog import confirm_exit
from src.UI.training_cue import draw_training_cue, quit_game
from src.training.ppo import session as training_session


def campaign_keys():
    keys = menu_keys.menu_key_map()
    for command, codes in (
        (menu_keys.UP, (pygame.K_UP, pygame.K_KP8)),
        (menu_keys.DOWN, (pygame.K_DOWN, pygame.K_KP2)),
        (menu_keys.LEFT, (pygame.K_LEFT, pygame.K_KP4)),
        (menu_keys.RIGHT, (pygame.K_RIGHT, pygame.K_KP6)),
        (menu_keys.SELECT, (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_RCTRL)),
        (menu_keys.BACK, (pygame.K_SPACE, pygame.K_ESCAPE, pygame.K_KP0, pygame.K_RSHIFT)),
    ):
        for code in codes:
            keys.setdefault(code, (1, command))
    return keys


class CampaignExit(Exception):
    """Unwind the active session, including any nested HD or battle scene."""


def request_exit(screen, sounds):
    if confirm_exit(screen, sounds, "Exit campaign?", keys=campaign_keys(), wrap=True):
        raise CampaignExit


class CampaignControls:
    """System keys and margin buttons shared by the HD scenes."""

    def __init__(self, screen, *, cinematic=False):
        self.screen = screen
        self.buttons = None if cinematic else BattleButtons(screen.get_width(), split_shortcuts=True)
        self.paused_ms = 0
        self.pointer = menu_pointer.MenuPointer(screen)
        self.keys = campaign_keys()
        self.menu_keys = set(self.keys) | {pygame.K_TAB, pygame.K_PAGEUP, pygame.K_PAGEDOWN,
                                           pygame.K_KP9, pygame.K_KP3}
        self.hide_keys = set() if cinematic else self.menu_keys

    def ticks(self):
        return pygame.time.get_ticks() - self.paused_ms

    def shortcut(self, event):
        if event.type == pygame.KEYDOWN:
            if not getattr(event, "repeat", False):
                return event.key
        elif self.buttons:
            return self.buttons.handle_event(event)

    def events(self, sounds, *, wheel_select=False):
        if not wheel_select:
            self.pointer.wheel_focus = False
        for event in pygame.event.get():
            wheel = event.type == pygame.MOUSEWHEEL and event.y != 0
            if wheel and not wheel_select:
                menu_pointer.show_for_gameplay(self.screen)
            keyboard = event.type == pygame.KEYDOWN and (
                event.key in self.hide_keys or event.key in (pygame.K_F1, pygame.K_F10))
            if self.pointer.consume(event, keyboard=keyboard, wheel=wheel and wheel_select):
                continue
            key = self.shortcut(event)
            if key in (pygame.K_F1, pygame.K_F10):
                self.suspend(sounds, exiting=key == pygame.K_F10)
                # Releases during the modal loop must not leave a turn,
                # drag, text repeat or speech seek held on resume.
                yield pygame.event.Event(pygame.WINDOWFOCUSLOST)
                return
            if event.type == pygame.MOUSEBUTTONDOWN and self.buttons and self.buttons.pressed:
                continue
            yield event

    def suspend(self, sounds, *, exiting):
        start = pygame.time.get_ticks()
        anchor, self.pointer.anchor = self.pointer.anchor, None
        audio = pygame.mixer.get_init()
        music = audio and pygame.mixer.music.get_busy()
        if audio:
            pygame.mixer.pause()
            if music:
                pygame.mixer.music.pause()
        try:
            if exiting:
                request_exit(self.screen, sounds)
            else:
                self.pause(sounds)
        finally:
            self.pointer.anchor = anchor
            if self.buttons:
                self.buttons.pressed = None
            if audio and pygame.mixer.get_init():
                if music:
                    pygame.mixer.music.unpause()
                pygame.mixer.unpause()
            self.paused_ms += pygame.time.get_ticks() - start

    def pause(self, sounds):
        screen = self.screen
        frozen = screen.copy()
        if self.buttons:
            # The training turn can change or end while the scene is paused.
            frozen.fill(ui.BLACK, ui.top_corner_rect(screen.get_width(), right=True))
        frozen.fill((145, 145, 145), special_flags=pygame.BLEND_RGB_MULT)
        ui.draw_pause_plate(frozen)
        clock = pygame.time.Clock()
        keys = campaign_keys()
        while True:
            screen.blit(frozen, (0, 0))
            if self.buttons:
                self.buttons.draw(screen, True)
                draw_training_cue(screen)
            else:
                training_session.current().poll()
            pygame.display.flip()
            clock.tick(30)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    quit_game(screen, sounds)
                if self.pointer.consume(event, keyboard=event.type == pygame.KEYDOWN and event.key in keys):
                    continue
                key = self.shortcut(event)
                if (key == pygame.K_F1 or keys.get(key, (None, None))[1] == menu_keys.BACK
                        or menu_keys.back_click(event)):
                    return
                if key == pygame.K_F10:
                    request_exit(screen, sounds)
                    break
