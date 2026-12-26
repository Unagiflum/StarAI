"""Campaign menus and isolated HD adventure."""

import pygame

from src import const
from src.campaign.adventure import Adventure
from src.campaign.content import ContentError, open_content
from src.campaign.controls import CampaignExit, campaign_keys, request_exit
from src.campaign.frame import BACK, BACK_HOVER, BURGUNDY, label as campaign_label, menu_size
from src.campaign.intro import play_intro
from src.campaign.naming import name_crew
from src.campaign.panel import LoadCampaign, browse_saves
from src.campaign.state import OPTIONS, SAVE_SLOTS, SaveError, new_game
from src.UI import menu_keys, menu_pointer, ui, ui_button
from src.UI.match_dialog import exit_menu
from src.UI.training_cue import draw_training_cue


class CampaignMenu:
    def __init__(self, screen, sounds, audio):
        self.screen = screen
        self.sounds = sounds
        self.audio = audio
        self.playing = False
        width, height = screen.get_size()
        self.background = ui.load_background(const.MAIN_BG_PATH, width, height)
        self.title = ui.uqm_font(int(height * 0.105))
        self.label = ui.uqm_font(int(height * 0.042))
        self.detail = ui.uqm_font(int(height * 0.029))
        self.clock = pygame.time.Clock()

    def choose(self, title, labels, details=(), *, first=0, steppers=(), scroll=False):
        width, height = self.screen.get_size()
        margin = width // 8 if scroll else width // 4
        footer = {"More saves": len(SAVE_SLOTS), "Back": len(SAVE_SLOTS) + 1} if scroll else {}
        buttons = [
            ui_button.Button(
                margin, int(height * (0.34 + footer.get(label, i) * 0.078)),
                width - 2 * margin, int(height * 0.061), "" if scroll else label, None,
                BACK if label == "Back" else BURGUNDY if label == "Delete" else ui.MAIN_BUTTON_COLOR,
                BACK_HOVER if label == "Back" else (138, 35, 61) if label == "Delete" else ui.MAIN_BUTTON_COLOR_HI,
            )
            for i, label in enumerate(labels)
        ]
        focus = menu_keys.MenuFocus(
            {i: b.rect for i, b in enumerate(buttons)}, first, steppers=steppers, key_map=campaign_keys(), screen=self.screen
        )
        if scroll:
            rows = [label.replace("\n", "    ") for label in labels]
            size = menu_size(rows, buttons[0].rect.w - 4, int(height * .042))
        while True:
            if self.background:
                self.screen.blit(self.background, (0, 0))
            else:
                self.screen.fill(ui.BG_COLOR)
            ui.draw_title(self.screen, title, y_pos=int(height * 0.18), font=self.title)
            for i, button in enumerate(buttons):
                button.draw(self.screen, self.label)
                if scroll:
                    campaign_label(self.screen, rows[i], button.rect.center, size,
                                   ui.WHITE, button.rect.w - 20)
                pygame.draw.rect(self.screen, (116, 182, 255), button.rect, 2, border_radius=5)
            focus.draw(self.screen)
            for i, line in enumerate(details):
                text = self.detail.render(line, True, ui.WHITE)
                if text.get_width() > width * 0.94:
                    text = pygame.transform.smoothscale_by(text, width * 0.94 / text.get_width())
                center = width // 2, int(height * ((.93 if scroll else .77) + i * .04))
                self.screen.blit(text, text.get_rect(center=center))
            draw_training_cue(self.screen)
            pygame.display.flip()
            self.clock.tick(60)

            for event in pygame.event.get():
                if self.playing and event.type == pygame.KEYDOWN and event.key == pygame.K_F10:
                    request_exit(self.screen, self.sounds)
                    break
                if exit_menu(event, self.screen, self.sounds):
                    break
                command = focus.handle(event, self.sounds)
                if event.type == pygame.MOUSEWHEEL and event.y:
                    menu_pointer.show_for_gameplay(self.screen)
                    if scroll and "More saves" in labels:
                        return -1, -event.y
                    focus.focus = (focus.focus - event.y) % len(labels)
                if scroll and event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_PAGEUP, pygame.K_KP9):
                        return -1, -1
                    if event.key in (pygame.K_PAGEDOWN, pygame.K_KP3):
                        return -1, 1
                if command:
                    if command[0] == menu_keys.BACK:
                        return len(labels) - 1, 0
                    if self.sounds:
                        self.sounds.play_sound(ui.SUCCESS_SOUND)
                    return command[1], command[2] if command[0] == menu_keys.STEP else 1

    def settings(self, settings):
        first = 0
        while True:
            labels = [f"{name}   {settings[name]}" for name in OPTIONS]
            first, direction = self.choose(
                "Campaign Settings", [*labels, "Back"],
                ("Missing pilots fall back from User-Trained to Default to Coded.",),
                first=first, steppers=range(len(labels)),
            )
            if first == len(labels):
                return
            key = list(OPTIONS)[first]
            choices = OPTIONS[key]
            settings[key] = choices[(choices.index(settings[key]) + direction) % len(choices)]

    def load(self):
        return browse_saves(self.choose)

    def sol(self, state):
        with open_content() as content:
            Adventure(content, self.screen, self.sounds, self.audio, state).run()

    def run(self):
        settings = {key: values[0] for key, values in OPTIONS.items()}
        first = 0
        details = ()
        while True:
            first, _ = self.choose(
                "Campaign", ["New Game", "Load Game", "Settings", "Back"], details, first=first
            )
            if first == 3:
                return
            details = ()
            if first == 2:
                self.settings(settings)
                continue
            try:
                if first == 0:
                    with open_content() as content:
                        play_intro(content, self.screen, self.sounds, self.audio)
                        state = new_game(settings)
                        if not name_crew(content, self.screen, self.sounds, state):
                            continue
                else:
                    state = self.load()
                    if state is None:
                        continue
                self.playing = True
                while True:
                    try:
                        self.sol(state)
                        break
                    except LoadCampaign as loaded:
                        state = loaded.state
                settings = state.settings.copy()
            except CampaignExit:
                first = 0
            except (ContentError, SaveError) as exc:
                details = (str(exc),)
            finally:
                self.playing = False


def run(screen, menu_sound_manager=None, audio_service=None):
    CampaignMenu(screen, menu_sound_manager, audio_service).run()
