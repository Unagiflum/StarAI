"""Campaign menus and isolated HD adventure."""

import pygame

from src import const
from src.campaign.adventure import Adventure
from src.campaign.content import ContentError, open_content
from src.campaign.controls import CampaignExit, campaign_keys, request_exit
from src.campaign.intro import play_intro
from src.campaign.naming import name_crew
from src.campaign.state import OPTIONS, SaveError, checkpoints, load_game, new_game, save_game
from src.UI import menu_keys, ui, ui_button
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
        buttons = [
            ui_button.Button(
                width // 4, int(height * (0.34 + i * 0.078)),
                width // 2, int(height * 0.061), label, None,
                ui.MAIN_BUTTON_COLOR, ui.MAIN_BUTTON_COLOR_HI,
            )
            for i, label in enumerate(labels)
        ]
        focus = menu_keys.MenuFocus(
            {i: b.rect for i, b in enumerate(buttons)}, first, steppers=steppers, key_map=campaign_keys()
        )
        while True:
            if self.background:
                self.screen.blit(self.background, (0, 0))
            else:
                self.screen.fill(ui.BG_COLOR)
            ui.draw_title(self.screen, title, y_pos=int(height * 0.18), font=self.title)
            for button in buttons:
                button.draw(self.screen, self.label)
                pygame.draw.rect(self.screen, (116, 182, 255), button.rect, 2, border_radius=5)
            focus.draw(self.screen)
            for i, line in enumerate(details):
                text = self.detail.render(line, True, ui.WHITE)
                if text.get_width() > width * 0.94:
                    text = pygame.transform.smoothscale_by(text, width * 0.94 / text.get_width())
                center = width // 2, int(height * (0.77 + i * 0.04))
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
                if scroll and event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_PAGEUP, pygame.K_KP9):
                        return -1, -1
                    if event.key in (pygame.K_PAGEDOWN, pygame.K_KP3):
                        return -1, 1
                if scroll and event.type == pygame.MOUSEWHEEL and event.y:
                    return -1, -1 if event.y > 0 else 1
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    for i, button in enumerate(buttons):
                        if button.rect.collidepoint(event.pos):
                            command = (menu_keys.SELECT, i)
                            break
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
        paths = checkpoints()
        if not paths:
            raise SaveError("No saved campaigns yet.")
        start = 0
        while True:
            visible = paths[start:start + 3]
            labels = [
                f"{len(paths) - start - i}    {path.stem.rsplit('-', 1)[0]}"
                for i, path in enumerate(visible)
            ]
            if len(paths) > 3:
                labels.append("More saves")
            labels.append("Back")
            selected, direction = self.choose(
                "Load Game", labels, (f"Saves {start + 1} to {start + len(visible)} of {len(paths)}",),
                scroll=True,
            )
            if selected == len(labels) - 1:
                return None
            if selected == -1 or selected == len(visible):
                start = ((start // 3 + direction) % ((len(paths) + 2) // 3)) * 3
                continue
            return load_game(visible[selected])

    def sol(self, state):
        with open_content() as content:
            Adventure(content, self.screen, self.sounds, self.audio, state, self.pause).run()

    def pause(self, state):
        first = 0
        message = ""
        while True:
            first, direction = self.choose(
                (state.flight.orbit or state.flight.system) if state.location == "Sol" else state.location,
                ["Resume", "Save Game", "Settings", "Campaign menu"],
                (f"{state.day}    Crew {state.crew}    Fuel {state.fuel / 100:.2f}"
                 f"    Landers {state.landers}    Escorts {len(state.escorts)}", message),
                first=first,
            )
            if first == 0 or not direction:
                return False
            if first == 3:
                return True
            if first == 2:
                self.settings(state.settings)
                message = ""
            else:
                try:
                    save_game(state)
                    message = "Campaign saved."
                except SaveError as exc:
                    message = str(exc)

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
                self.sol(state)
                settings = state.settings.copy()
            except CampaignExit:
                first = 0
            except (ContentError, SaveError) as exc:
                details = (str(exc),)
            finally:
                self.playing = False


def run(screen, menu_sound_manager=None, audio_service=None):
    CampaignMenu(screen, menu_sound_manager, audio_service).run()
