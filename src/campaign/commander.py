"""HD transmissions, Earth's drone warning and the opening Hayes conversation."""

from bisect import bisect_right
from contextlib import contextmanager
from io import BytesIO
from itertools import accumulate
from pathlib import PurePosixPath
import re

import pygame

from src.UI import menu_keys, ui
from src.UI.training_cue import draw_training_cue, quit_game
from .content import ContentError
from .controls import campaign_keys
from .media import campaign_music, load_png, text_mask, tinted
from .planet_art import Art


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
            raise ContentError("Speech requires the UQM HD 3dovoice.zip pack.")
        script, self.folder, timing = paths
        self.phrases = {}
        for entry in re.split(r"(?m)^#\(", content.text(script))[1:]:
            header, _, body = entry.partition("\n")
            key, _, voice = header.partition(")")
            self.phrases[key] = (voice.strip(), body.strip())
        self.timing = dict(re.findall(r"(?m)^#\((\w+)\)[ \t]*(.*)$", content.text(timing)))

    def response(self, key):
        try:
            if key in ("name_4", "tell_me_about_fuel", "tell_me_about_modules"):
                name = "Zelnick" if key == "name_4" else "Vindicator"
                return self.phrases[key + "0"][1] + " " + name + self.phrases[key + "1"][1]
            if key == "no_but_well_help":
                return (self.phrases[key + "0"][1] + " Vindicator" + self.phrases[key + "1"][1])
            if key == "we_are_vindicator":
                return (self.phrases[key + "0"][1] + " Zelnick " + self.phrases[key + "1"][1]
                        + " Vindicator" + self.phrases[key + "2"][1])
            return self.phrases[key][1]
        except KeyError as exc:
            raise ContentError(f"Missing response {key}") from exc

    def speech(self, key):
        try:
            filename, body = self.phrases[key]
            # BETA splits captions around the player names. Timing spans
            # the entire recording, including the unvoiced text fragments.
            if key == "STARBASE_IS_READY_A":
                body += " Vindicator" + self.phrases["STARBASE_IS_READY_B"][1]
                body += " Vindicator " + self.phrases["STARBASE_IS_READY_C"][1]
            elif key == "ABOUT_CREW0":
                body += " Vindicator" + self.phrases["ABOUT_CREW1"][1]
            elif key.endswith("0") and key.startswith(
                    ("OK_THE_NAME_IS_EMPIRE", "NORMAL_HELLO_", "NORMAL_GOODBYE_",
                     "LIGHT_LOAD_", "MEDIUM_LOAD_", "HEAVY_LOAD_")):
                tail_voice, tail = self.phrases[key[:-1] + "1"]
                body += " Zelnick" + ("" if tail_voice else tail)
            lines = body.splitlines()
            intervals = self.timing[key].strip()
            durations = [int(n) for n in intervals.split(",")] if intervals else []
            if not filename or len(lines) != len(durations) + 1 or any(t <= 0 for t in durations):
                raise ValueError
            return lines, list(accumulate(durations)), self.content.read(self.folder + filename)
        except (KeyError, ValueError) as exc:
            raise ContentError(f"Invalid speech or timing for {key}") from exc


class Portrait:
    def __init__(self, content, screen, speaker):
        path = content.lookup(f"comm.{speaker}.graphics", "GFXRES")
        rows = [r for r in content.text(path).splitlines() if r.strip()]
        self.speaker = speaker
        self.powered = False
        self.frames = {}
        try:
            # Index by ANI order, since the HD animation skips some PNG numbers.
            indices = {"urquan": range(13), "spathi": (*range(7), *range(16, 20), *range(29, 34)),
                       "ilwrath": range(27),
                       "commander": (*range(37), *range(78, 84))}
            for i in indices[speaker]:
                filename, _, _, x, y = rows[i].split()
                image = load_png(content, str(PurePosixPath(path).parent / filename))
                self.frames[i] = image, (-int(x), -int(y))
        except (ValueError, IndexError) as exc:
            raise ContentError(f"Invalid HD {speaker} portrait frames.") from exc
        bounds = screen.get_rect()
        bounds.height = int(bounds.height * 0.55)
        self.rect = self.frames[0][0].get_rect().fit(bounds)
        art = Art(content)
        size = max(1, round(screen.height * .033))
        self.rail = pygame.transform.smoothscale(art.image("graphics.activity", 5), (screen.width, size))
        self.markers = {i: pygame.transform.smoothscale(art.image("graphics.activity", i), (size, size))
                        for i in (2, 8)}

    def slider(self, screen, progress, playing):
        top = int(screen.height * .55)
        screen.blit(self.rail, (0, top))
        marker = self.markers[2 if playing else 8]
        screen.blit(marker, (round((screen.width - marker.width) * progress), top))

    def draw(self, screen, elapsed, speaking):
        image = self.frames[0][0].copy()
        if self.speaker in ("ilwrath", "spathi"):
            if self.speaker == "ilwrath":
                for start, count in ((6, 5), (11, 5), (16, 5), (21, 6)):
                    image.blit(*self.frames[start + (elapsed // 125 + start) % count])
                mouth = 1
            else:
                image.blit(*self.frames[1 + (elapsed // 115) % 6])
                if elapsed % 3800 < 360:
                    image.blit(*self.frames[16 + (elapsed % 3800) // 90])
                mouth = 29
            if speaking:
                image.blit(*self.frames[mouth + (elapsed // 125) % 5])
            screen.blit(pygame.transform.smoothscale(image, self.rect.size), self.rect)
            return
        if self.speaker == "urquan":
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
        self.reading = False
        self.skip_to_choices = False
        self.group = []
        actor = "commander" if speaker == "starbase" else speaker
        self.portrait = Portrait(content, screen, actor)
        self.font = content.lookup(f"comm.{actor}.font", "FONTRES")
        self.player_font = content.lookup("font.player", "FONTRES")
        self.glyphs = {}
        self.screen = screen
        self.sounds = sounds
        self.width, self.height = screen.get_size()
        self.hint = ui.uqm_font(int(self.height * 0.028))
        self.clock = pygame.time.Clock()
        self.start = pygame.time.get_ticks()

    def label(self, text, color, font=None):
        mask = text_mask(self.dialogue.content, font or self.font, text, self.glyphs)
        scale = min(self.height * 0.035 / mask.get_height(), self.width * 0.92 / mask.get_width())
        return pygame.transform.smoothscale_by(tinted(mask, color), scale)

    def exchange(self, phrase, choices, sound_enabled):
        # Several recordings can form one answer. Keep their keys for
        # history and replay without invoking the story callbacks again.
        self.group.append(phrase)
        if self.skip_to_choices and not choices:
            return None
        self.selection = 0
        answer = self.play(phrase, choices, sound_enabled)
        while answer == "replay":
            for key in self.group[:-1]:
                if not self.skip_to_choices:
                    self.play(key, (), sound_enabled)
            answer = self.play(phrase, choices, sound_enabled)
        if choices:
            self.group.clear()
        return answer

    def summary(self, keys):
        rows = [self.label(line, (102, 255, 130)) for key in self.group
                for line in self.dialogue.speech(key)[0]]
        page = 0
        pages = (len(rows) + 16) // 17
        while True:
            self.screen.fill((0, 34, 8))
            for i, row in enumerate(rows[page * 17:page * 17 + 17]):
                self.screen.blit(row, (self.width * .03, self.height * (.035 + i * .05)))
            ui.draw_title(self.screen, f"{page + 1} / {pages}     Arrows or click to page     Esc returns",
                          font=self.hint, y_pos=int(self.height * .95))
            draw_training_cue(self.screen)
            pygame.display.flip()
            self.clock.tick(30)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    quit_game(self.screen, self.sounds)
                key = event.key if event.type == pygame.KEYDOWN else None
                command = keys.get(key, (None, None))[1]
                if command == menu_keys.BACK:
                    return
                if command in (menu_keys.LEFT, menu_keys.UP) or key in (pygame.K_PAGEUP, pygame.K_KP9):
                    page = max(0, page - 1)
                elif (command in (menu_keys.SELECT, menu_keys.DOWN, menu_keys.RIGHT)
                      or key in (pygame.K_PAGEDOWN, pygame.K_KP3)
                      or event.type == pygame.MOUSEBUTTONDOWN and event.button == 1):
                    page += 1
                    if page == pages:
                        return

    def play(self, phrase, choices, sound_enabled):
        skipped = self.skip_to_choices
        self.skip_to_choices = False
        lines, boundaries, audio = self.dialogue.speech(phrase)
        subtitles = [self.label(line, ui.WHITE) for line in lines]
        answers = [self.label(self.dialogue.response(key), ui.WHITE, self.player_font) for key in choices]
        step = min(.063, .25 / max(1, len(choices)))
        rects = {
            key: pygame.Rect(self.width * 0.02, self.height * (0.68 + i * step),
                             self.width * 0.96, self.height * (step - .006))
            for i, key in enumerate(choices)
        }
        keys = campaign_keys()
        controls = [pygame.Rect(self.width * x, self.height * .935, self.width * .22, self.height * .06)
                    for x in (.02, .76)]
        channel = None
        caption = 0
        if sound_enabled and not self.reading and not skipped:
            voice = pygame.mixer.Sound(file=BytesIO(audio))
            channel = voice.play()
            if channel is None:
                raise ContentError("No audio channel available for speech.")
        start = pygame.time.get_ticks()
        try:
            while True:
                now = pygame.time.get_ticks()
                speaking = channel is not None and channel.get_busy()
                if speaking:
                    caption = bisect_right(boundaries, now - start)
                showing = not skipped and (speaking or channel is None)
                if not showing and not choices:
                    return None
                self.screen.fill(ui.BG_COLOR)
                self.portrait.draw(self.screen, now - self.start, speaking)
                if speaking:
                    progress = min(1, (now - start) / max(1, voice.get_length() * 1000))
                else:
                    progress = caption / len(lines) if showing else 1
                self.portrait.slider(self.screen, progress, showing)
                subtitle = subtitles[caption if showing else -1]
                self.screen.blit(subtitle, subtitle.get_rect(center=(self.width // 2, self.height * 0.63)))
                if not showing:
                    for i, (answer, rect) in enumerate(zip(answers, rects.values())):
                        active = i == self.selection
                        pygame.draw.rect(self.screen, (14, 49, 131) if active else (0, 0, 91), rect)
                        if active:
                            pygame.draw.rect(self.screen, (240, 221, 124), rect, 2)
                        color = ui.WHITE if active else (68, 208, 208)
                        x, y = rect.left + self.width * .014, rect.centery
                        pygame.draw.circle(self.screen, color, (x, y), max(2, self.height // 175))
                        self.screen.blit(tinted(answer, color), answer.get_rect(midleft=(x + self.width * .015, y)))
                    for rect, text in zip(controls, ("Left   Replay", "Space   History")):
                        pygame.draw.rect(self.screen, (20, 50, 104), rect)
                        label = self.hint.render(text, True, ui.WHITE)
                        self.screen.blit(label, label.get_rect(center=rect.center))
                hint = ("Arrows or click for next caption     Space skips to responses" if showing
                        else "Up / Down select     Enter replies")
                ui.draw_title(self.screen, hint, font=self.hint, y_pos=int(self.height * 0.965))
                draw_training_cue(self.screen)
                pygame.display.flip()
                self.clock.tick(30)
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        quit_game(self.screen, self.sounds)
                    click = event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
                    key = event.key if event.type == pygame.KEYDOWN else None
                    command = keys.get(key, (None, None))[1]
                    if key == pygame.K_ESCAPE:
                        return None
                    if showing:
                        if click or command in menu_keys.DIRECTIONS:
                            self.reading = True
                            caption += 1
                            skipped = caption == len(subtitles)
                        elif command in (menu_keys.SELECT, menu_keys.BACK):
                            skipped = True
                            self.skip_to_choices = not choices
                        else:
                            continue
                        if channel:
                            channel.stop()
                            channel = None
                        break
                    if command == menu_keys.LEFT or click and controls[0].collidepoint(event.pos):
                        return "replay"
                    if command == menu_keys.BACK or click and controls[1].collidepoint(event.pos):
                        self.summary(keys)
                        break
                    if command == menu_keys.SELECT:
                        return choices[self.selection]
                    if command in (menu_keys.UP, menu_keys.DOWN) or event.type == pygame.MOUSEWHEEL:
                        step = -event.y if event.type == pygame.MOUSEWHEEL else 1 if command == menu_keys.DOWN else -1
                        self.selection = (self.selection + step) % len(choices)
                    elif click or event.type == pygame.MOUSEMOTION:
                        for i, rect in enumerate(rects.values()):
                            if rect.collidepoint(event.pos):
                                self.selection = i
                                if click:
                                    return choices[i]
        finally:
            if channel and pygame.mixer.get_init() and channel.get_sound() is voice:
                channel.stop()


@contextmanager
def contact(game, speaker):
    transmission = Transmission(game.content, game.screen, game.sounds, speaker)
    transmission.portrait.powered = True
    actor = "commander" if speaker == "starbase" else speaker
    track = game.content.lookup(f"comm.{actor}.music", "MUSICRES")
    with campaign_music(game.audio, game.content.read(track), .12) as music:
        if music:
            music.play(loops=-1)
        yield lambda phrase, choices=(): transmission.exchange(phrase, tuple(choices), bool(music))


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
            state.stage = "ilwrath"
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
