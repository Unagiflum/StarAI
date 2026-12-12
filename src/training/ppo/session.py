"""The training run behind the game's screens (spec D7).

The training screen starts training, which then runs on while the player
goes back to the menus and plays, to try the pilots it saves (a battle
loads them as it begins). One ``TrainingSession`` holds the run for the
whole game: the training process and what its messages say it is doing.
The training screen shows it in full; every other screen shows a cue
(``src.UI.training_cue``), which polls the session every frame, so its
messages never pile up whatever screen is showing.

Quitting the game pauses training first. ``start`` also registers an exit
hook that pauses it on any other way out (a crash, say), so the game never
ends with training left running unseen: Python would otherwise wait for
the process at exit, for as long as the run had left.
"""

from __future__ import annotations

import atexit
import time
from pathlib import Path
from typing import Any

from src.training.ppo.schedule import EXPLOITER

# How long the notice shown on leaving the training screen stays.
NOTICE_SECONDS = 5.0
LOG_LINES_KEPT = 200
# How long stop_and_wait waits for the process between reading its messages.
JOIN_SECONDS = 0.1


def _step(counts) -> tuple[int, int] | None:
    """A step's ``(done, total)``, or None without a total to count to."""

    try:
        done, total = (int(count or 0) for count in counts)
    except (TypeError, ValueError):
        return None
    return (max(0, min(done, total)), total) if total > 0 else None


class TrainingSession:
    def __init__(self):
        self.process = None
        self.log_lines: list[str] = []
        # The run's last training reached every ship's target.
        self.run_finished = False
        # Training stopped by an error the training screen hasn't shown yet.
        self.failed = False
        self.notice: str | None = None
        self.notice_until = 0.0
        self._exit_hook = False
        self._clear_turn()

    def _clear_turn(self) -> None:
        # The turn under way: its row (ship and role), that row's run time
        # before it, and when it began; the training's latest status (ship,
        # text, done, total), and when the exploiter's iteration last moved on;
        # the step under way's progress, (done, total): the status's own
        # count, or an exploiter iteration's fights.
        self.current: tuple[str, str] | None = None
        self.trained_iteration: int | None = None
        self.turn_seconds = 0.0
        self.turn_began: float | None = None
        self.status: tuple | None = None
        self.step: tuple[int, int] | None = None
        self.exploiter_step_at: float | None = None

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.running

    @property
    def pausing(self) -> bool:
        return self.running and self.process.pausing

    def start(self, schedule_file: Path, default_dir: Path, user_dir: Path) -> None:
        from src.training.ppo.service import TrainingProcess

        self.run_finished = False
        self.failed = False
        self.process = TrainingProcess(schedule_file, default_dir, user_dir)
        if not self._exit_hook:
            # Exit hooks run last registered first: this one, registered
            # after multiprocessing's (which waits for the process), stops
            # training before that waits.
            atexit.register(self.stop_and_wait)
            self._exit_hook = True

    def pause(self) -> bool:
        """Ask training to pause; False if it isn't running or is already
        pausing."""

        if not self.running or self.process.pausing:
            return False
        self.process.pause()
        return True

    def log(self, text: str) -> None:
        self.log_lines.extend(str(text).splitlines())
        del self.log_lines[:-LOG_LINES_KEPT]

    def notify(self, text: str) -> None:
        """Show ``text`` with the cue for a few seconds."""

        self.notice = text
        self.notice_until = time.time() + NOTICE_SECONDS

    def notice_text(self) -> str | None:
        return self.notice if self.notice and time.time() < self.notice_until else None

    def cue(self) -> str | None:
        """The line every screen but the training screen shows while
        training runs, or after it stopped by an error."""

        if self.running:
            if self.process.pausing:
                return "Pausing Training..."
            if self.current is None:
                return "Training Starting..."
            ship, role = self.current
            return "Currently Training: " + ("Exploiters" if role == EXPLOITER else str(ship))
        if self.failed:
            return "Training Stopped"
        return None

    def poll(self) -> list[dict[str, Any]]:
        """Read the training's messages, and see whether it has ended;
        returns the messages read."""

        if self.process is None:
            return []
        messages = self.process.poll()
        if not self.process.running:
            # Its last messages may have come in since: read them too.
            messages += self.process.poll()
        for message in messages:
            self._read(message)
        if not self.process.running:
            self.process.join(0)
            self.process = None
            self._clear_turn()
        return messages

    def _read(self, message: dict[str, Any]) -> None:
        kind = message.get("kind")
        if kind == "log":
            self.log(message.get("text", ""))
        elif kind == "turn":
            self.current = (message.get("ship"), message.get("role"))
            self.trained_iteration = None
            self.turn_seconds = float(message.get("seconds") or 0.0)
            self.turn_began = time.time()
            self.status = None
            self.step = None
            self.exploiter_step_at = self.turn_began
        elif kind == "trained":
            self.trained_iteration = message["iteration"]
        elif kind == "status":
            status = (message.get("ship"), message.get("text"), message.get("done"), message.get("total"))
            if self.status is None or status[1:3] != self.status[1:3]:
                if status[1] == "Exploiter":
                    self.exploiter_step_at = time.time()
            self.status = status
            self.step = _step(message.get("fights") or status[2:4])
        elif kind == "finished":
            self.run_finished = True
        elif kind == "stopped":
            if message.get("error"):
                self.failed = True
                self.log("Training stopped.")
            else:
                self.log("Run finished." if self.run_finished else "Training paused.")

    def stop_and_wait(self) -> None:
        """Pause training and wait until it has stopped, reading its
        messages meanwhile: a process whose messages aren't read can't end."""

        self.pause()
        while self.process is not None:
            self.poll()
            if self.process is not None:
                self.process.join(JOIN_SECONDS)


_session: TrainingSession | None = None


def current() -> TrainingSession:
    """The game's training session."""

    global _session
    if _session is None:
        _session = TrainingSession()
    return _session
