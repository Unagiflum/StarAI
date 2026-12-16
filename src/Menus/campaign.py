"""Campaign menus and isolated HD adventure."""

import pygame

from src import const
from src.campaign.adventure import Adventure
from src.campaign.content import ContentError, open_content
from src.campaign.controls import CampaignExit, campaign_keys, request_exit
from src.campaign.frame import label as campaign_label
from src.campaign.intro import play_intro
from src.campaign.naming import name_crew
from src.campaign.state import (OPTIONS, SAVE_SLOTS, SaveError, checkpoints, load_game, new_game,
                                save_summary, slot_path)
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
        margin = width // 8 if scroll else width // 4
        buttons = [
            ui_button.Button(
                margin, int(height * (0.34 + i * 0.078)),
                width - 2 * margin, int(height * 0.061), "" if scroll else label, None,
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
            for button, text in zip(buttons, labels):
                button.draw(self.screen, self.label)
                if scroll:
                    campaign_label(self.screen, text, button.rect.center, int(height * .042),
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
        numbers = {slot_path(i): i for i in SAVE_SLOTS}
        slots = sorted((path for path in paths if path in numbers), key=numbers.get)
        older = [path for path in paths if path not in numbers]
        pages = [slots] if slots else []
        pages.extend(older[i:i + 3] for i in range(0, len(older), 3))
        page = 0
        while True:
            visible = pages[page]
            labels = []
            for path in visible:
                day, name = save_summary(path)
                identifier = str(numbers[path]) if path in numbers else path.stem.rsplit("-", 1)[0]
                labels.append(f"{identifier}    {name}    {day}")
            if len(pages) > 1:
                labels.append("More saves")
            labels.append("Back")
            selected, direction = self.choose(
                "Load Game", labels, (f"Page {page + 1} of {len(pages)}",),
                scroll=True,
            )
            if selected == len(labels) - 1:
                return None
            if selected == -1 or selected == len(visible):
                page = (page + direction) % len(pages)
                continue
            return load_game(visible[selected])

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
