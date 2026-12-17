"""Presentation and fixed-step timing for battle, exploration and menus."""

import pygame


class PresentationClock:
    """Pace a render loop and report elapsed wall time in seconds."""

    def __init__(self, base_fps, multiplier, *, clock=None):
        self.base_fps = base_fps
        self.multiplier = max(1, multiplier)
        self._clock = clock or pygame.time.Clock()

    @property
    def target_fps(self):
        return self.base_fps * self.multiplier

    def tick(self):
        elapsed_ms = self._clock.tick(self.target_fps)
        return elapsed_ms / 1000.0

    def reset(self):
        """Discard stale elapsed time after a nested loop or pause."""
        self._clock.tick()

    def set_multiplier(self, multiplier):
        """Apply a new presentation rate and discard stale elapsed time."""
        self.multiplier = max(1, multiplier)
        self.reset()


class FixedStepScheduler:
    """Accumulate wall time for a fixed-rate simulation."""

    def __init__(self, fps, max_catch_up_steps=5, start_ready=True):
        self.step_seconds = 1.0 / fps
        self.max_catch_up_steps = max_catch_up_steps
        self.accumulator = self.step_seconds if start_ready else 0.0

    def advance(self, elapsed_seconds):
        max_accumulator = self.step_seconds * self.max_catch_up_steps
        self.accumulator = min(
            self.accumulator + max(0.0, elapsed_seconds),
            max_accumulator,
        )
        steps = min(
            int((self.accumulator + 1e-12) / self.step_seconds),
            self.max_catch_up_steps,
        )
        self.accumulator -= steps * self.step_seconds
        interpolation = min(1.0, max(0.0, self.accumulator / self.step_seconds))
        return steps, interpolation

    def reset(self, *, start_ready=False):
        self.accumulator = self.step_seconds if start_ready else 0.0
