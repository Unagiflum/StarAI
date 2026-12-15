"""The HD PC introduction, following uqm/intro.c's presentation commands."""

from dataclasses import dataclass
from pathlib import PurePosixPath
import re

import pygame

from src import const
from src.UI import menu_keys
from src.UI.training_cue import draw_training_cue, quit_game
from .content import ContentError
from .media import campaign_music, load_png, outline_mask, text_mask, tinted


# ScreenTransition is synchronous in libs/graphics/gfx_common.c.
TEXT_MS = 1000 * 31 / 60


@dataclass(frozen=True)
class Caption:
    text: str
    font: str
    placement: str
    foreground: pygame.Color
    outline: pygame.Color
    fade: pygame.Color


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    image: str | None
    caption: Caption | None
    effect: str = ""


def timeline(content):
    """Compile relative waits and absolute music cues before starting the clock."""
    script = content.text(content.lookup("slides.intro", "STRTAB"))
    cues = []
    fonts = {}
    frames = []
    font = image = caption = music = None
    now = anchor = 0
    black = False
    placement = "B"
    colors = {}
    scale = content.scale

    def hold(duration, effect=""):
        nonlocal now
        if duration > 0:
            # A fade to black persists across WAIT and SYNC until the next fade-in.
            if black and not effect:
                effect = "black"
            cues.append(Cue(now, now + duration, image, caption, effect))
            now += duration

    # Each string-table entry can span several lines of subtitle text.
    for record in re.split(r"(?m)^#\(.*$", script):
        if not record.strip():
            continue
        op, _, arg = record.strip().partition(" ")
        arg = arg.strip()
        try:
            if op in ("DIMS", "CLS") or (op == "TE" and arg == "TRACED"):
                # Fit each HD image using its native dimensions.
                continue
            if op == f"FONT{scale}X":
                index, path = arg.split()
                fonts[index] = path
            elif op == "FONT":
                font = fonts[arg]
            elif op == f"ANI{scale}X":
                parent = PurePosixPath(arg).parent
                frames = [
                    str(parent / row.split()[0])
                    for row in content.text(arg).splitlines() if row.strip()
                ]
            elif op == "ANI" or re.fullmatch(r"(FONT|ANI)[124]X", op):
                continue  # Other resolutions, including the bare base ANI.
            elif op == "DRAW":
                image = frames[int(arg)]
                caption = None
            elif op == "MUSIC":
                # In both HD BETA packs the pre-music card is the League logo.
                # Keep the script's font and colour setup, but start at the UQM title.
                if image and PurePosixPath(image).name == "title-001.png":
                    cues.clear()
                    now = anchor = 0
                    image = None
                music = (now, content.read(arg))
            elif op == "RESYNC":
                anchor = now
            elif op == "SYNC":
                hold(anchor + int(arg) - now)
            elif op == "WAIT":
                hold(int(arg))
            elif op in ("FTC", "FTB"):
                hold(int(arg), op)
                black = op == "FTB"
                hold(100)
            elif op in ("TC", "TBC", "TFC"):
                colors[op] = pygame.Color("#" + arg)
            elif op == "TVA":
                placement = arg
            elif op == "TFI" and font:
                caption = Caption(arg, font, placement, colors["TC"], colors["TBC"], colors["TFC"])
                hold(TEXT_MS, op)
            elif op == "TFO" and caption:
                hold(TEXT_MS, op)
                caption = None
            else:
                raise ContentError(f"Unsupported HD introduction command {op}")
        except (ValueError, KeyError, IndexError) as exc:
            raise ContentError(f"Invalid HD introduction command {op}") from exc
    if not music or not image or not any(c.caption for c in cues):
        raise ContentError("Incomplete HD introduction script.")
    return cues, music


class Slides:
    def __init__(self, content, screen):
        self.content = content
        self.screen = screen
        self.image = self.caption = None
        self.glyphs = {}

    def draw(self, cue, now):
        self.screen.fill("black")
        if not cue.image or cue.effect == "black":
            return
        if self.image != cue.image:
            image = load_png(self.content, cue.image)
            self.rect = image.get_rect().fit(self.screen.get_rect())
            self.slide = pygame.transform.smoothscale(image.convert(), self.rect.size)
            self.factor = self.rect.width / image.get_width()
            self.image = cue.image
        fraction = (now - cue.start) / (cue.end - cue.start)
        opacity = {"FTC": fraction, "FTB": 1 - fraction}.get(cue.effect, 1)
        self.slide.set_alpha(round(255 * opacity))
        self.screen.blit(self.slide, self.rect)
        if cue.caption:
            if self.caption != cue.caption:
                # Leave room for both rows' outlines and a clear gap between them.
                mask = text_mask(
                    self.content, cue.caption.font, cue.caption.text, self.glyphs,
                    line_spacing=6 * self.content.scale,
                )
                self.mask = pygame.transform.smoothscale_by(mask, self.factor)
                self.outline = outline_mask(self.mask, max(1, round(self.factor * self.content.scale)))
                self.caption = cue.caption
            strength = {"TFI": fraction, "TFO": 1 - fraction}.get(cue.effect, 1)
            self.draw_text(strength, opacity)

    def draw_text(self, strength, opacity):
        caption = self.caption
        rect = self.mask.get_rect()
        rect.centerx = self.rect.centerx
        if caption.placement == "T":
            rect.top = self.rect.top
        else:
            rect.bottom = self.rect.bottom - rect.height // len(caption.text.splitlines())
        outline = tinted(self.outline, caption.fade.lerp(caption.outline, strength))
        text = tinted(self.mask, caption.fade.lerp(caption.foreground, strength))
        outline.set_alpha(round(255 * opacity))
        text.set_alpha(round(255 * opacity))
        self.screen.blit(outline, outline.get_rect(center=rect.center))
        self.screen.blit(text, rect)


def next_cue(cues, index):
    """Skip transition frames and waits, stopping on each new slide or text."""
    current = cues[index].image
    for i in range(index + 1, len(cues)):
        cue = cues[i]
        if cue.effect == "TFI" or (cue.image and cue.image != current and cue.effect != "black"):
            # Arrive with the image or caption fully visible.
            return cue.end if cue.effect in ("FTC", "TFI") else cue.start
    return cues[-1].end


def play_intro(content, screen, sounds, audio):
    cues, (music_at, module) = timeline(content)
    slides = Slides(content, screen)
    keys = menu_keys.menu_key_map()
    clock = pygame.time.Clock()
    with campaign_music(audio, module, const.BATTLE_MUSIC_VOLUME) as music:
        start = pygame.time.get_ticks()
        playing = False
        index = 0
        offset = 0
        while True:
            steps = 0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    quit_game(screen, sounds)
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    return
                if event.type == pygame.KEYDOWN and event.key in (pygame.K_RIGHT, pygame.K_KP6):
                    steps += 1
                    continue
                if event.type == pygame.KEYDOWN and (
                    event.key in (pygame.K_ESCAPE, pygame.K_RETURN, pygame.K_SPACE)
                    or keys.get(event.key, (None, None))[1] in (menu_keys.SELECT, menu_keys.BACK)
                ):
                    return

            ticks = pygame.time.get_ticks()
            now = ticks - start
            if not playing and now >= music_at:
                if music:
                    # introx.mod jumps back to order 7 after ~138 seconds.
                    # Let the tracker follow that loop until the last slide.
                    music.play(loops=-1)
                # RESYNC starts at the actual playback frame, even after a stall.
                start = ticks - music_at
                now = music_at
                playing = True
            elif playing and music and music.get_busy():
                position = music.get_pos()
                if position >= 0:
                    # Follow the mixer across slow frames. Keep a wall-clock
                    # anchor for the final fade if the module ends first.
                    now = music_at + position
                    start = ticks - now
            # Keep following the live mixer clock after a jump. The MOD
            # position is a pattern order, not a millisecond seek target.
            now += offset
            while index < len(cues):
                if steps:
                    target = next_cue(cues, index)
                    offset += target - now
                    now = target
                    steps -= 1
                while index < len(cues) and now >= cues[index].end:
                    index += 1
                if not steps:
                    break
            if index == len(cues):
                if music and music.get_busy():
                    music.fadeout(1000)
                    while music.get_busy() and pygame.time.get_ticks() - ticks < 1000:
                        pygame.event.pump()
                        clock.tick(60)
                return
            slides.draw(cues[index], now)
            draw_training_cue(screen)
            pygame.display.flip()
            clock.tick(60)
