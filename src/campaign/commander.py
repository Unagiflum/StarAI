"""Earth's drone warning and Hayes through the Ilwrath alert (comandr.c)."""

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


FIRST = ("ARE_YOU_SUPPLY_SHIP", ("no_but_well_help", "yes_this_is_supply_ship", "what_slave_planet"))
REQUEST = ("ok_i_will_get_radios", "where_can_i_get_radios")
RETURN = ("well_go_get_them_now", "where_get_radios")
TRANSFER = ("we_will_transfer_now", "what_will_you_give_us", "before_radios_we_need_info")
IDENTITY = ("we_are_vindicator", "our_mission_was_secret", "we_are_here_to_help")
INFO = ("first_give_info", "whats_this_starbase", "what_about_earth", "where_are_urquan",
        "what_was_red_thing")
REPORT = ("base_was_abandoned", "we_fought_them")
REACTIONS = {
    "base_was_abandoned": "IT_WAS_ABANDONED",
    "i_lied_it_was_abandoned": "IT_WAS_ABANDONED",
    "oh_yes_big_fight": "IM_GLAD_YOU_WON",
    "i_cant_talk_about_it": "IM_SURE_IT_WAS_DIFFICULT",
}
FAREWELLS = {
    "ok_i_will_get_radios": "THANKS_FOR_HELPING",
    "well_go_get_them_now": "GLAD_WHEN_YOU_COME_BACK",
    "we_will_take_care_of_base": "GOOD_LUCK_WITH_BASE",
    "take_care_of_base_again": "GOOD_LUCK_AGAIN",
}
LINES = {
    "no_but_well_help": "THE_WHAT_FROM_WHERE",
    "yes_this_is_supply_ship": "ABOUT_TIME",
    "what_slave_planet": "DONT_KNOW_WHO_YOU_ARE",
    "i_lied": "DONT_KNOW_WHO_YOU_ARE",
    "plumb_out": "WHAT_KIND_OF_IDIOT",
    "where_can_i_get_radios": "RADIOS_ON_MERCURY",
    "where_get_radios": "RADIOS_ON_MERCURY",
    "i_lost_my_lander": "HERE_IS_A_NEW_LANDER",
    "i_lost_another_lander": "HERE_IS_ANOTHER_LANDER",
    "need_fuel_mercury": "GIVE_FUEL",
    "need_fuel_luna": "GIVE_FUEL",
    "need_fuel_again": "GIVE_FUEL_AGAIN",
    "what_will_you_give_us": "MESSAGE_GARBLED_1",
    "before_radios_we_need_info": "MESSAGE_GARBLED_2",
    "we_are_vindicator": "THATS_IMPOSSIBLE",
    "our_mission_was_secret": "ACKNOWLEDGE_SECRET",
    "first_give_info": "ASK_AWAY",
    "whats_this_starbase": "STARBASE_IS",
    "what_about_earth": "HAPPENED_TO_EARTH",
    "where_are_urquan": "URQUAN_LEFT",
    "what_was_red_thing": "THAT_WAS_PROBE",
    "it_went_away": "DEEP_TROUBLE",
    "we_destroyed_it": "GOOD_NEWS",
    "what_probe": "SURE_HOPE",
    "we_are_here_to_help": "BASE_ON_MOON",
    "tell_me_about_base": "ABOUT_BASE",
    "tell_me_again": "ABOUT_BASE_AGAIN",
    "we_fought_them": "YOU_REALLY_FOUGHT_BASE",
}


class Dialogue:
    def __init__(self, content, speaker="commander"):
        self.content = content
        paths = content.lookup(f"comm.{speaker}.dialogue", "CONVERSATION").split(":")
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
            if key == "we_are_vindicator":
                return (self.phrases[key + "0"][1] + " Zelnick " + self.phrases[key + "1"][1]
                        + " Vindicator" + self.phrases[key + "2"][1])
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
    def __init__(self, content, screen, speaker):
        path = content.lookup(f"comm.{speaker}.graphics", "GFXRES")
        rows = [r for r in content.text(path).splitlines() if r.strip()]
        self.drone = speaker == "urquan"
        self.powered = False
        self.frames = {}
        try:
            # Index by ANI order, since the HD animation skips some PNG numbers.
            for i in (range(13) if self.drone else (*range(37), *range(78, 84))):
                filename, _, _, x, y = rows[i].split()
                image = load_png(content, str(PurePosixPath(path).parent / filename))
                self.frames[i] = image, (-int(x), -int(y))
        except (ValueError, IndexError) as exc:
            raise ContentError(f"Invalid HD {speaker} portrait frames.") from exc
        bounds = screen.get_rect()
        bounds.height = int(bounds.height * 0.58)
        self.rect = self.frames[0][0].get_rect().fit(bounds)

    def draw(self, screen, elapsed, speaking):
        image = self.frames[0][0].copy()
        if self.drone:
            image.blit(*self.frames[7 + (elapsed // 100) % 6])
            if speaking:
                image.blit(*self.frames[2 + (elapsed // 145) % 5])
            screen.blit(pygame.transform.smoothscale(image, self.rect.size), self.rect)
            return
        # Low-power HD interference frames replace palette cycling on true-colour art.
        if elapsed % 2675 < 675:
            image.blit(*self.frames[10 + (elapsed % 2675) // 25])
        blink = (elapsed % 4700) // 67
        if blink < 5:
            image.blit(*self.frames[(1, 2, 3, 2, 1)[blink]])
        if speaking:
            image.blit(*self.frames[4 + (elapsed // 140) % 6])
        if not self.powered:
            interference = self.frames[78 + (elapsed // 95) % 6][0]
            interference.set_alpha(115)
            image.blit(interference, (0, 0))
        screen.blit(pygame.transform.smoothscale(image, self.rect.size), self.rect)


class Transmission:
    def __init__(self, content, screen, sounds, speaker="commander"):
        self.dialogue = Dialogue(content, speaker)
        self.portrait = Portrait(content, screen, speaker)
        self.font = content.lookup(f"comm.{speaker}.font", "FONTRES")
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
            key: pygame.Rect(self.width * 0.02, self.height * (0.68 + i * 0.063),
                             self.width * 0.96, self.height * 0.055)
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


def drone_warning(content, screen, sounds, audio, state):
    transmission = Transmission(content, screen, sounds, "urquan")
    track = content.lookup("comm.urquan.music", "MUSICRES")
    with campaign_music(audio, content.read(track), 0.12) as music:
        if music:
            music.play(loops=-1)
        transmission.exchange("SEND_MESSAGE", (), bool(music))
        state.probe_delivered = True


def requests(state, revisit, used):
    if state.radioactives_provided and state.moonbase_destroyed:
        return REPORT
    if not state.radioactives_provided and state.cargo[6]:
        return TRANSFER
    choices = []
    if not state.landers:
        choices.append("i_lost_another_lander" if state.lander_replaced else "i_lost_my_lander")
    if state.fuel < 200:
        need = "need_fuel_luna" if state.radioactives_provided else "need_fuel_mercury"
        choices.append("need_fuel_again" if state.given_fuel else need)
    if state.radioactives_provided:
        choices.append("take_care_of_base_again" if state.will_destroy_base else "we_will_take_care_of_base")
        choices.append("tell_me_again" if state.asked_about_base else "tell_me_about_base")
    else:
        choices.extend(key for key in (RETURN if revisit else REQUEST) if key not in used)
    return tuple(choices)


def converse(state, transmission, sound):
    revisit = state.starbase_visited
    transmission.portrait.powered = state.radioactives_provided
    used = set()
    if revisit:
        phrase = "DEALT_WITH_BASE_YET" if state.radioactives_provided else "DO_YOU_HAVE_RADIO_THIS_TIME"
        choices = requests(state, revisit, used)
    else:
        phrase, choices = FIRST
    revealing = False
    while True:
        answer = transmission.exchange(phrase, choices, sound)
        state.starbase_visited = True
        if answer is None:
            return
        used.add(answer)
        if answer in FAREWELLS:
            transmission.exchange(FAREWELLS[answer], (), sound)
            if answer == "we_will_take_care_of_base":
                state.will_destroy_base = True
            return
        if answer in REACTIONS:
            transmission.exchange(REACTIONS[answer], (), sound)
            transmission.exchange("HERE_COMES_ILWRATH", (), sound)
            state.ilwrath_pending = True
            return
        if answer == "we_will_transfer_now":
            transmission.exchange("FUEL_UP0", (), sound)
            # GiveRadios records the transfer without removing cargo.
            state.radioactives_provided = True
            transmission.portrait.powered = True
            revealing = True
            phrase = "FUEL_UP1"
        else:
            phrase = LINES[answer]
        if answer == "we_are_here_to_help":
            revealing = False
        if answer in ("i_lost_my_lander", "i_lost_another_lander"):
            state.landers += 1
            state.crew = min(50, state.crew + 4)
            state.lander_replaced = True
        elif answer.startswith("need_fuel_"):
            state.fuel += 500
            state.given_fuel = True
        elif answer == "tell_me_about_base":
            state.asked_about_base = True

        if answer == "yes_this_is_supply_ship" and not state.cargo[6]:
            choices = ("i_lied", "plumb_out")
        elif answer == "we_fought_them":
            choices = ("oh_yes_big_fight", "i_lied_it_was_abandoned", "i_cant_talk_about_it")
        elif answer == "what_was_red_thing":
            choices = ("it_went_away", "we_destroyed_it", "what_probe")
        elif revealing:
            # RevealSelf offers the next unused line from each stack,
            # prioritising whichever topic was just selected.
            stacks = (INFO, IDENTITY) if answer in INFO else (IDENTITY, INFO)
            choices = tuple(key for stack in stacks
                            if (key := next((k for k in stack if k not in used), None)))
        else:
            choices = requests(state, revisit, used)


def speak_to_commander(content, screen, sounds, audio, state):
    if state.ilwrath_pending:
        return
    transmission = Transmission(content, screen, sounds)
    track = content.lookup("comm.commander.music", "MUSICRES")
    with campaign_music(audio, content.read(track), 0.12) as music:
        if music:
            music.play(loops=-1)
        converse(state, transmission, bool(music))
