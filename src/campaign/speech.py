"""One timed HD recording, decoded in the mixer's native sample format."""

from bisect import bisect_right
from io import BytesIO

import pygame

from .content import ContentError


class Recording:
    def __init__(self, speech, voiced, *, ticks=None):
        self.ticks = ticks or pygame.time.get_ticks
        self.lines, self.boundaries, audio = speech
        self.caption = self.elapsed = 0
        self.channel = None
        self.voiced = voiced
        if voiced:
            self.rate, self.format, self.channels = pygame.mixer.get_init()
            self.stride = abs(self.format) // 8 * self.channels
            self.voice = pygame.mixer.Sound(file=BytesIO(audio))
            self.pcm = memoryview(self.voice.get_raw())
            self.duration = len(self.pcm) * 1000 / (self.rate * self.stride)

    def stop(self):
        if self.channel is not None:
            if pygame.mixer.get_init() and self.channel.get_sound() is self.playing:
                self.channel.stop()
            self.channel = None

    def seek(self, caption):
        self.stop()
        self.caption = caption
        self.elapsed = self.boundaries[caption - 1] if caption else 0
        if self.voiced:
            # The timing file gives relative milliseconds. Slice only at
            # whole sample frames so stereo channels stay interleaved.
            offset = self.elapsed * self.rate // 1000 * self.stride
            if offset >= len(self.pcm):
                raise ContentError("Caption starts past the end of its voice recording.")
            self.playing = pygame.mixer.Sound(buffer=self.pcm[offset:]) if offset else self.voice
            self.channel = self.playing.play()
            if self.channel is None:
                raise ContentError("No audio channel available for speech.")
            self.start = self.ticks() - self.elapsed

    def update(self, now):
        if not self.voiced:
            return True
        if self.channel.get_sound() is not self.playing:
            return False
        self.elapsed = now - self.start
        self.caption = bisect_right(self.boundaries, self.elapsed)
        return True

    @property
    def progress(self):
        if self.voiced:
            return min(1, self.elapsed / self.duration)
        return self.caption / len(self.lines)

    def samples(self, width):
        if not self.voiced or self.format != -16:
            return ()
        samples = self.pcm.cast("h")
        start = self.elapsed * self.rate // 1000
        # A short window from the first channel drives the HD oscilloscope.
        window = samples[start * self.channels:(start + width) * self.channels:self.channels]
        peak = max(12000, max(map(abs, window), default=0))
        return [value / peak for value in window]
