"""HD transmissions, Earth's drone warning and the opening Hayes conversation."""

from contextlib import contextmanager
from itertools import accumulate
from pathlib import PurePosixPath
import re

import pygame

from src.UI import menu_keys, ui
from src.UI.training_cue import draw_training_cue, quit_game
from .content import ContentError
from .controls import campaign_keys
from .frame import BLUE, CYAN, GOLD, GREY, MENU_TOP, PANEL, WHITE, CampaignFrame, inset
from .media import campaign_music, load_png, outline_mask, text_mask, tinted
from .speech import Recording
from .starmap import FIELD
from .state import CAPTAIN, FLAGSHIP


PORTRAIT = pygame.Rect(FIELD.x, FIELD.y, FIELD.w, 442)
SLIDER = pygame.Rect(FIELD.x, PORTRAIT.bottom, FIELD.w, 56)
RESPONSES = pygame.Rect(FIELD.x, SLIDER.bottom, FIELD.w, FIELD.bottom - SLIDER.bottom)
SCOPE = pygame.Rect(PANEL.x + 4, MENU_TOP + 3 * 39 + 4, PANEL.w - 8, 209)
REPLY_WIDTH = FIELD.w - 88
REPLY_HEIGHT = 31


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
    def __init__(self, content, speaker="commander", state=None):
        self.captain = state.captain_name if state else CAPTAIN
        self.ship = state.flagship_name if state else FLAGSHIP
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
            if key in ("name_4", "no_but_well_help", "tell_me_about_fuel", "tell_me_about_modules"):
                name = self.captain if key == "name_4" else self.ship
                return self.phrases[key + "0"][1] + " " + name + self.phrases[key + "1"][1]
            if key == "we_are_vindicator":
                return (self.phrases[key + "0"][1] + f" {self.captain} " + self.phrases[key + "1"][1]
                        + f" {self.ship}" + self.phrases[key + "2"][1])
            return self.phrases[key][1]
        except KeyError as exc:
            raise ContentError(f"Missing response {key}") from exc

    def speech(self, key):
        try:
            filename, body = self.phrases[key]
            # BETA splits captions around the player names. Timing spans
            # the entire recording, including the unvoiced text fragments.
            if key == "STARBASE_IS_READY_A":
                body += f" {self.ship}" + self.phrases["STARBASE_IS_READY_B"][1]
                body += f" {self.ship} " + self.phrases["STARBASE_IS_READY_C"][1]
            elif key == "ABOUT_CREW0":
                body += f" {self.ship}" + self.phrases["ABOUT_CREW1"][1]
            elif key.endswith("0") and key.startswith(
                    ("OK_THE_NAME_IS_EMPIRE", "NORMAL_HELLO_", "NORMAL_GOODBYE_",
                     "LIGHT_LOAD_", "MEDIUM_LOAD_", "HEAVY_LOAD_")):
                tail_voice, tail = self.phrases[key[:-1] + "1"]
                body += f" {self.captain}" + ("" if tail_voice else tail)
            lines = body.splitlines()
            intervals = self.timing[key].strip()
            durations = [int(n) for n in intervals.split(",")] if intervals else []
            if not filename or len(lines) != len(durations) + 1 or any(t <= 0 for t in durations):
                raise ValueError
            return lines, list(accumulate(durations)), self.content.read(self.folder + filename)
        except (KeyError, ValueError) as exc:
            raise ContentError(f"Invalid speech or timing for {key}") from exc


class Portrait:
    def __init__(self, content, art, speaker):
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
        self.rect = self.frames[0][0].get_rect().fit(PORTRAIT)
        self.rail = pygame.transform.smoothscale(art.image("graphics.activity", 5), SLIDER.size)
        self.markers = {i: pygame.transform.smoothscale(art.image("graphics.activity", i), (52, 52))
                        for i in (2, 8)}
        self.grid = pygame.transform.smoothscale(art.image("graphics.activity", 9), SCOPE.size)

    def slider(self, screen, progress, playing, samples):
        screen.blit(self.rail, SLIDER)
        marker = self.markers[2 if playing else 8]
        screen.blit(marker, (SLIDER.x + round((SLIDER.w - marker.width) * progress), SLIDER.y + 2))
        inset(screen, SCOPE, BLUE)
        screen.blit(self.grid, SCOPE)
        points = [(SCOPE.x + i, SCOPE.centery - int(value * 97)) for i, value in enumerate(samples)]
        if len(points) > 1:
            pygame.draw.lines(screen, (220, 131, 255), False, points, 3)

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
    def __init__(self, content, screen, sounds, speaker="commander", state=None):
        self.dialogue = Dialogue(content, speaker, state)
        self.state = state
        self.view = CampaignFrame(content, screen)
        self.skip_to_choices = False
        self.playback = None
        self.group = []
        self.held = None
        actor = "commander" if speaker == "starbase" else speaker
        self.portrait = Portrait(content, self.view.art, actor)
        self.font = content.lookup(f"comm.{actor}.font", "FONTRES")
        self.player_font = content.lookup("font.player", "FONTRES")
        self.glyphs = {}
        self.screen = screen
        self.sounds = sounds
        self.clock = pygame.time.Clock()
        self.start = self.view.controls.ticks()
        self.keys = campaign_keys()

    def label(self, text, font, width, height, *, left=False):
        # HD glyphs are bottom aligned. Some Ilwrath punctuation has 16
        # extra rows above the letters. Measure against the same capital
        # for every caption so a comma cannot resize a whole line.
        reference = text_mask(self.dialogue.content, font, "H", self.glyphs).height
        scale = height / reference

        def mask(line):
            try:
                # Some HD descenders use the very last source pixel. Split
                # the two spare rows around the ink before interpolation.
                return text_mask(self.dialogue.content, font, line, self.glyphs, bottom_padding=1)
            except ContentError:
                # BETA's 4x player font also omits the vertical bar.
                if line.isascii() and "|" not in line:
                    raise
                return ui.monospace_font(round(reference * .8)).render(line, True, WHITE)

        rows = []
        current = ""
        for word in text.split():
            if current:
                trial = current + " " + word
                if mask(trial).width * scale <= width:
                    current = trial
                    continue
                rows.append(mask(current))
            current = word
            # A single unbroken name can still exceed the available width.
            while len(current) > 1 and mask(current).width * scale > width:
                end = len(current) - 1
                while end > 1 and mask(current[:end]).width * scale > width:
                    end -= 1
                rows.append(mask(current[:end]))
                current = current[end:]
        rows.append(mask(current))
        leading = height + 4
        rendered = [pygame.transform.smoothscale_by(row, scale) for row in rows]
        block = pygame.Surface((max(row.width for row in rendered), len(rows) * leading), pygame.SRCALPHA)
        for i, row in enumerate(rendered):
            x = 0 if left else (block.width - row.width) // 2
            block.blit(row, (x, i * leading + height - row.height))
        return block

    def subtitle(self, line):
        hayes = self.portrait.speaker == "commander"
        height = round(35 * 1.25) if self.portrait.speaker == "spathi" else 35
        caption = self.label(line, self.font, 600 if hayes else 940, height)
        rect = caption.get_rect(centerx=708 if hayes else FIELD.centerx, top=PORTRAIT.y + 39)
        if self.portrait.speaker == "ilwrath":
            rect.bottom = PORTRAIT.bottom - 20
        outline = tinted(outline_mask(caption, 4), (0, 0, 0))
        outline.blit(caption, (4, 4))
        return outline, rect.move(-4, -4)

    def answers(self, choices):
        images = [self.label(self.dialogue.response(key), self.player_font, REPLY_WIDTH, REPLY_HEIGHT, left=True)
                  for key in choices]
        height = sum(image.height + 24 for image in images)
        scale = min(1, (RESPONSES.h - 16) / max(1, height))
        y = RESPONSES.top + 8
        answers = []
        for key, image in zip(choices, images):
            rect = pygame.Rect(FIELD.x + 10, y, FIELD.w - 20, int((image.height + 24) * scale))
            first_line_y = y + round((12 + REPLY_HEIGHT / 2) * scale)
            answers.append((key, rect, pygame.transform.smoothscale_by(image, scale), first_line_y))
            y += rect.h
        return answers

    def present(self):
        self.view.present()
        draw_training_cue(self.screen)
        pygame.display.flip()
        self.clock.tick(30)

    def time_passage(self, *, arriving):
        # starbase.c fades for two seconds on each side of the time jump.
        # Draw an idle portrait so the new greeting only starts at full light.
        v = self.view
        if arriving:
            v.begin(self.state)
        else:
            # Preserve the date on the last conversation frame until black.
            v.canvas.fill(GREY, PANEL)
        self.portrait.draw(v.canvas, v.controls.ticks() - self.start, False)
        self.portrait.slider(v.canvas, 0 if arriving else 1, False, ())
        v.canvas.fill(BLUE, RESPONSES)
        portrait = v.canvas.copy()
        start = v.controls.ticks()
        hold = 1600 if arriving else 0
        while True:
            elapsed = v.controls.ticks() - start
            v.canvas.fill("black")
            if elapsed < hold:
                v.text("Two weeks later", v.canvas.get_rect().center, 52, GOLD)
                level = min(1, elapsed / 250, (hold - elapsed) / 250)
                v.canvas.fill((round(255 * level),) * 3, special_flags=pygame.BLEND_RGB_MULT)
            else:
                level = min(1, (elapsed - hold) / 2000)
                portrait.set_alpha(round(255 * (level if arriving else 1 - level)))
                v.canvas.blit(portrait, (0, 0))
            self.present()
            for event in v.controls.events(self.sounds):
                if event.type == pygame.QUIT:
                    quit_game(self.screen, self.sounds)
            if elapsed >= hold + 2000:
                return

    def draw(self, now, recording, subtitle, answers):
        v = self.view
        v.begin(self.state)
        playing = recording is not None
        self.portrait.draw(v.canvas, now - self.start, playing and recording.voiced)
        self.portrait.slider(v.canvas, recording.progress if playing else 1, playing,
                             recording.samples(SCOPE.w) if playing else ())
        v.canvas.blit(*subtitle)
        v.canvas.fill(BLUE, RESPONSES)
        if playing:
            controls = (("prev", "Previous", "←"), ("next", "Next", "→"), ("skip", "Skip", "[spc]"))
        else:
            controls = (("replay", "Replay", None), ("history", "History", None))
            for i, (key, rect, answer, first_line_y) in enumerate(answers):
                active = i == self.selection and self.playback not in ("history", "replay")
                v.outline(rect, active)
                v.buttons[key] = rect
                color = WHITE if active else CYAN
                pygame.draw.circle(v.canvas, color, (rect.x + 22, first_line_y), 5)
                v.canvas.blit(tinted(answer, color), answer.get_rect(midleft=(rect.x + 43, rect.centery)))
        v.menu_title("Playback")
        for i, (key, text, shortcut) in enumerate(controls):
            selected = self.playback == key or (playing and not self.playback and key == "skip")
            v.command_button(key, text, MENU_TOP + 39 * i, selected, height=39, shortcut=shortcut)
        self.present()

    def hit(self, event):
        point = self.view.local(event.pos)
        return next((k for k, r in self.view.buttons.items() if r.collidepoint(point)), None)

    def summary(self):
        pages = [[]]
        y = FIELD.top + 20
        height = round(29 * 1.25) if self.portrait.speaker == "spathi" else 29
        for key in self.group:
            for line in self.dialogue.speech(key)[0]:
                row = self.label(line, self.font, FIELD.w - 48, height, left=True)
                if y + row.height >= FIELD.bottom:
                    pages.append([])
                    y = FIELD.top + 20
                pages[-1].append((row, (FIELD.x + 24, y)))
                y += row.height + 12
        page = 0
        focus = None
        while True:
            v = self.view
            v.begin(self.state)
            v.menu_title("History")
            v.canvas.fill((0, 34, 8), FIELD)
            for row, pos in pages[page]:
                v.canvas.blit(tinted(row, (122, 255, 160)), pos)
            top = MENU_TOP
            if focus is None:
                focus = "next" if page + 1 < len(pages) else "back"
            if page:
                v.command_button("prev", "Previous", top, focus == "prev")
            if page + 1 < len(pages):
                v.command_button("next", "Next", top + 44, focus == "next")
            v.command_button("back", "Back", top + 88, focus == "back")
            v.text(f"{page + 1} / {len(pages)}", (PANEL.centerx, top + 162), 39, GOLD)
            self.present()
            displayed = page
            for event in self.view.controls.events(self.sounds):
                if event.type == pygame.QUIT:
                    quit_game(self.screen, self.sounds)
                if event.type == pygame.MOUSEWHEEL and event.y:
                    page = max(0, min(len(pages) - 1, page - event.y))
                    focus = None
                    continue
                key = event.key if event.type == pygame.KEYDOWN else None
                command = self.keys.get(key, (None, None))[1]
                click = event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
                if click and page != displayed:
                    continue
                action = self.hit(event) if click else None
                if action and action != focus:
                    focus = action
                    continue
                if command == menu_keys.SELECT:
                    action = focus
                if command == menu_keys.BACK or action == "back" or menu_keys.back_click(event):
                    return
                if (command in (menu_keys.LEFT, menu_keys.UP) or key in (pygame.K_PAGEUP, pygame.K_KP9)
                        or action == "prev"):
                    page = max(0, page - 1)
                    focus = "prev" if page else None
                elif (command in (menu_keys.DOWN, menu_keys.RIGHT)
                      or key in (pygame.K_PAGEDOWN, pygame.K_KP3) or action == "next"
                      or click and FIELD.collidepoint(v.local(event.pos))):
                    page += 1
                    focus = None
                    if page == len(pages):
                        return

    def exchange(self, phrase, choices, sound_enabled):
        # Only the story calls exchange. Rewind and replay traverse the
        # recordings already reached since the last reply, never the story.
        self.group.append(phrase)
        if self.skip_to_choices and not choices:
            return None
        self.selection = 0
        self.playback = None
        answers = self.answers(choices)
        index = len(self.group) - 1
        try:
            while True:
                result = self.play(index, choices, answers, sound_enabled)
                if result != "replay":
                    return result
                index = 0
        finally:
            if choices:
                self.group.clear()
                self.held = None

    def input(self, now, showing, choices):
        delta = 0
        for event in self.view.controls.events(self.sounds, wheel_select=not showing):
            if event.type == pygame.QUIT:
                quit_game(self.screen, self.sounds)
            if event.type == pygame.WINDOWFOCUSLOST or (
                    event.type == pygame.KEYUP and self.held and event.key == self.held[0]):
                self.held = None
                continue
            key = event.key if event.type == pygame.KEYDOWN else None
            if key == pygame.K_ESCAPE or getattr(event, "repeat", False):
                continue
            command = self.keys.get(key, (None, None))[1]
            click = event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
            action = self.hit(event) if click else None
            if showing:
                selected = self.playback or "skip"
                if action and action != selected:
                    self.playback = action
                    continue
                if command == menu_keys.SELECT:
                    action = selected
                if command == menu_keys.BACK or menu_keys.back_click(event) or action == "skip":
                    self.playback = None
                    return "skip"
                if command in menu_keys.DIRECTIONS:
                    self.playback = None
                    delta = -1 if command == menu_keys.LEFT else 1
                    if command in (menu_keys.LEFT, menu_keys.RIGHT):
                        self.held = key, delta, now + 350
                elif action in ("prev", "next") or click and self.view.frame.collidepoint(event.pos):
                    delta = -1 if action == "prev" else 1
                continue
            if command == menu_keys.LEFT:
                self.playback = None
                return "replay"
            wheel = event.y if event.type == pygame.MOUSEWHEEL else 0
            if wheel or command in (menu_keys.UP, menu_keys.DOWN):
                self.playback = None
                step = -wheel if wheel else 1 if command == menu_keys.DOWN else -1
                self.selection = (self.selection + step) % len(choices)
            elif command == menu_keys.SELECT or action is not None:
                selected = self.playback or choices[self.selection]
                if action is None or action == selected:
                    self.playback = None
                    if selected == "history":
                        self.summary()
                        return 0
                    return selected
                if action in choices:
                    self.playback = None
                    self.selection = choices.index(action)
                elif action in ("history", "replay"):
                    self.playback = action
        if self.held and now >= self.held[2]:
            key, delta, _ = self.held
            self.held = key, delta, now + 155
        return delta

    def play(self, index, choices, answers, sound_enabled):
        skipped, self.skip_to_choices = self.skip_to_choices, False
        last = len(self.group) - 1
        caption = 0
        previous = None
        while True:
            speech = self.dialogue.speech(self.group[index])
            recording = Recording(speech, sound_enabled and not skipped, ticks=self.view.controls.ticks)
            try:
                if not skipped:
                    recording.seek(caption % len(recording.lines))
                while True:
                    now = self.view.controls.ticks()
                    showing = not skipped and recording.update(now)
                    if not showing:
                        if index < last:
                            index += 1
                            caption = 0
                            break
                        if not choices:
                            return None
                        self.held = None
                        if self.playback in ("prev", "next", "skip"):
                            self.playback = None
                    line = recording.lines[recording.caption if showing else -1]
                    if line != previous:
                        subtitle = self.subtitle(line)
                        previous = line
                    self.draw(now, recording if showing else None, subtitle, answers)
                    action = self.input(now, showing, choices)
                    if not action:
                        continue
                    if action == "skip":
                        self.held = None
                        if not choices:
                            self.skip_to_choices = True
                            return None
                        skipped = True
                        recording.stop()
                        if index < last:
                            index = last
                            break
                        continue
                    if not showing:
                        return action
                    caption = recording.caption + action
                    if caption < 0 and index == 0:
                        caption = 0
                    if 0 <= caption < len(recording.lines):
                        recording.seek(caption)
                    elif action == 1 and index == last:
                        if not choices:
                            # The story supplies the next recording. Keep the
                            # repeat timer until key-up or the response menu.
                            return None
                        recording.stop()
                        skipped = True
                    else:
                        index += action
                        caption = -1 if action < 0 else 0
                        break
            finally:
                recording.stop()


@contextmanager
def contact(game, speaker):
    transmission = Transmission(game.content, game.screen, game.sounds, speaker, game.state)
    transmission.portrait.powered = True
    actor = "commander" if speaker == "starbase" else speaker
    track = game.content.lookup(f"comm.{actor}.music", "MUSICRES")
    with campaign_music(game.audio, game.content.read(track), .12) as music:
        if music:
            music.play(loops=-1)
        if speaker == "starbase" and game.state.stage == "ready":
            transmission.time_passage(arriving=True)
        yield lambda phrase, choices=(): transmission.exchange(phrase, tuple(choices), bool(music))
        if speaker == "commander" and game.state.stage == "ready":
            transmission.time_passage(arriving=False)


def drone_warning(content, screen, sounds, audio, state):
    transmission = Transmission(content, screen, sounds, "urquan", state)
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
    transmission = Transmission(content, screen, sounds, state=state)
    track = content.lookup("comm.commander.music", "MUSICRES")
    with campaign_music(audio, content.read(track), 0.12) as music:
        if music:
            music.play(loops=-1)
        converse(state, transmission, bool(music))
