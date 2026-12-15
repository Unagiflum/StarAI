"""Hayes before the delivery of radioactives (uqm/comm/comandr/comandr.c)."""

from bisect import bisect_right
from io import BytesIO
from itertools import accumulate
from pathlib import PurePosixPath
import re

import pygame

from src.UI import menu_keys, ui
from src.UI.training_cue import draw_training_cue, quit_game
from .content import ContentError
from .media import campaign_music, load_png, text_mask, tinted


# Intro, NoRadioactives, AskAfterRadios and ByeBye for the starting fleet.
FIRST = ("ARE_YOU_SUPPLY_SHIP", ("no_but_well_help", "yes_this_is_supply_ship", "what_slave_planet"))
REQUEST = ("ok_i_will_get_radios", "where_can_i_get_radios")
RETURN = ("well_go_get_them_now", "where_get_radios")
REVISIT = ("DO_YOU_HAVE_RADIO_THIS_TIME", RETURN)
REPLIES = {
    "no_but_well_help": ("THE_WHAT_FROM_WHERE", REQUEST),
    "yes_this_is_supply_ship": ("ABOUT_TIME", ("i_lied", "plumb_out")),
    "what_slave_planet": ("DONT_KNOW_WHO_YOU_ARE", REQUEST),
    "i_lied": ("DONT_KNOW_WHO_YOU_ARE", REQUEST),
    "plumb_out": ("WHAT_KIND_OF_IDIOT", REQUEST),
    "where_can_i_get_radios": ("RADIOS_ON_MERCURY", REQUEST[:1]),
    "where_get_radios": ("RADIOS_ON_MERCURY", RETURN[:1]),
    "ok_i_will_get_radios": ("THANKS_FOR_HELPING", ()),
    "well_go_get_them_now": ("GLAD_WHEN_YOU_COME_BACK", ()),
}


class Dialogue:
    def __init__(self, content):
        self.content = content
        paths = content.lookup("comm.commander.dialogue", "CONVERSATION").split(":")
        if len(paths) != 3:
            raise ContentError("Commander speech requires the UQM HD 3dovoice.zip pack.")
        script, self.folder, timing = paths
        self.phrases = {}
        for entry in re.split(r"(?m)^#\(", content.text(script))[1:]:
            header, _, body = entry.partition("\n")
            key, _, voice = header.partition(")")
            self.phrases[key] = (voice.strip(), body.strip())
        self.timing = dict(re.findall(r"(?m)^#\((\w+)\)[ \t]*(.*)$", content.text(timing)))

    def response(self, key):
        try:
            if key == "no_but_well_help":
                return (self.phrases[key + "0"][1] + " Vindicator" + self.phrases[key + "1"][1])
            return self.phrases[key][1]
        except KeyError as exc:
            raise ContentError(f"Missing commander response {key}") from exc

    def speech(self, key):
        try:
            filename, body = self.phrases[key]
            lines = body.splitlines()
            intervals = self.timing[key].strip()
            durations = [int(n) for n in intervals.split(",")] if intervals else []
            if not filename or len(lines) != len(durations) + 1 or any(t <= 0 for t in durations):
                raise ValueError
            return lines, list(accumulate(durations)), self.content.read(self.folder + filename)
        except (KeyError, ValueError) as exc:
            raise ContentError(f"Invalid commander speech or timing for {key}") from exc


class Portrait:
    def __init__(self, content, screen):
        path = content.lookup("comm.commander.graphics", "GFXRES")
        rows = content.text(path).splitlines()
        self.frames = {}
        try:
            # Index by ANI order, since the HD animation skips some PNG numbers.
            for i in (*range(37), *range(78, 84)):
                filename, _, _, x, y = rows[i].split()
                image = load_png(content, str(PurePosixPath(path).parent / filename))
                self.frames[i] = image, (-int(x), -int(y))
        except (ValueError, IndexError) as exc:
            raise ContentError("Invalid HD commander portrait frames.") from exc
        bounds = screen.get_rect()
        bounds.height = int(bounds.height * 0.58)
        self.rect = self.frames[0][0].get_rect().fit(bounds)

    def draw(self, screen, elapsed, speaking):
        image = self.frames[0][0].copy()
        # Low-power HD interference frames replace palette cycling on true-colour art.
        if elapsed % 2675 < 675:
            image.blit(*self.frames[10 + (elapsed % 2675) // 25])
        blink = (elapsed % 4700) // 67
        if blink < 5:
            image.blit(*self.frames[(1, 2, 3, 2, 1)[blink]])
        if speaking:
            image.blit(*self.frames[4 + (elapsed // 140) % 6])
        interference = self.frames[78 + (elapsed // 95) % 6][0]
        interference.set_alpha(115)
        image.blit(interference, (0, 0))
        screen.blit(pygame.transform.smoothscale(image, self.rect.size), self.rect)


class Transmission:
    def __init__(self, content, screen, sounds):
        self.dialogue = Dialogue(content)
        self.portrait = Portrait(content, screen)
        self.font = content.lookup("comm.commander.font", "FONTRES")
        self.glyphs = {}
        self.screen = screen
        self.sounds = sounds
        self.width, self.height = screen.get_size()
        self.hint = ui.uqm_font(int(self.height * 0.028))
        self.clock = pygame.time.Clock()
        self.start = pygame.time.get_ticks()

    def label(self, text, color):
        mask = text_mask(self.dialogue.content, self.font, text, self.glyphs)
        scale = min(self.height * 0.036 / mask.get_height(), self.width * 0.94 / mask.get_width())
        return pygame.transform.smoothscale_by(tinted(mask, color), scale)

    def exchange(self, phrase, choices, sound_enabled):
        lines, boundaries, audio = self.dialogue.speech(phrase)
        subtitles = [self.label(line, ui.WHITE) for line in lines]
        answers = [self.label(self.dialogue.response(key), (142, 224, 255)) for key in choices]
        rects = {
            key: pygame.Rect(self.width * 0.02, self.height * (0.69 + i * 0.078),
                             self.width * 0.96, self.height * 0.064)
            for i, key in enumerate(choices)
        }
        focus = menu_keys.MenuFocus(rects, choices[0] if choices else None)
        channel = None
        if sound_enabled:
            voice = pygame.mixer.Sound(file=BytesIO(audio))
            channel = voice.play()
            if channel is None:
                raise ContentError("No audio channel available for commander speech.")
        start = pygame.time.get_ticks()
        silent_end = (boundaries[-1] if boundaries else 0) + 4000
        skipped = False
        try:
            while True:
                now = pygame.time.get_ticks()
                elapsed = now - start
                speaking = not skipped and (channel.get_busy() if channel else elapsed < silent_end)
                if not speaking and not choices:
                    return None
                self.screen.fill(ui.BG_COLOR)
                self.portrait.draw(self.screen, now - self.start, speaking)
                subtitle = subtitles[bisect_right(boundaries, elapsed) if speaking else -1]
                self.screen.blit(subtitle, subtitle.get_rect(center=(self.width // 2, self.height * 0.63)))
                if not speaking:
                    for answer, rect in zip(answers, rects.values()):
                        hover = rect.collidepoint(pygame.mouse.get_pos())
                        pygame.draw.rect(self.screen, (18, 61, 86) if hover else (11, 28, 54), rect)
                        self.screen.blit(answer, answer.get_rect(center=rect.center))
                    focus.draw(self.screen, border_radius=0)
                hint = "Click or press Space to skip speech" if speaking else "Choose a response"
                ui.draw_title(self.screen, hint, font=self.hint, y_pos=int(self.height * 0.95))
                draw_training_cue(self.screen)
                pygame.display.flip()
                self.clock.tick(30)
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        quit_game(self.screen, self.sounds)
                    command = focus.handle(event, self.sounds)
                    click = event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
                    select = event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_SPACE)
                    if command and command[0] == menu_keys.BACK:
                        return None
                    if speaking:
                        if click or select or command:
                            if channel:
                                channel.stop()
                            skipped = True
                            break
                    elif select or command:
                        return focus.focus
                    elif click:
                        for key, rect in rects.items():
                            if rect.collidepoint(event.pos):
                                return key
        finally:
            if channel and pygame.mixer.get_init() and channel.get_sound() is voice:
                channel.stop()


def speak_to_commander(content, screen, sounds, audio, state):
    transmission = Transmission(content, screen, sounds)
    track = content.lookup("comm.commander.music", "MUSICRES")
    with campaign_music(audio, content.read(track), 0.12) as music:
        if music:
            music.play(loops=-1)
        exchange = REVISIT if state.starbase_visited else FIRST
        while True:
            answer = transmission.exchange(*exchange, bool(music))
            state.starbase_visited = True
            if answer is None:
                return
            exchange = REPLIES[answer]
