"""The training screen (spec D7): schedule ships' pilot training, one at a time.

Ships train in turns, in the order shown. Training runs in its own process
and uses the whole CPU; Pause finishes the step in progress, saves and frees
the CPU. The schedule and every ship's progress survive closing the game.
"""

from __future__ import annotations

from dataclasses import replace
import sys
import time

import pygame

import src.const as const
from src.frame_timing import PresentationClock
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER
from src.training.ppo.schedule import (
    TARGET_ITERATIONS_RANGE,
    TURN_MINUTES_RANGE,
    load_schedule,
    read_progress,
    save_schedule,
    schedule_path,
)
from src.UI import ui, ui_button, ui_slider


TITLE = "Train AI Pilots"
LOG_LINES = 7
PROGRESS_REFRESH_SECONDS = 5.0
HEADERS = (
    ("ship", "Ship (turn order)"), ("state", "State"), ("iterations", "Iterations"),
    ("harm", "vs baseline"), ("pace", "Pace P90"), ("panel", "vs pool"), ("move", "Order"),
)
HEADER_TOOLTIPS = {
    "ship": (
        "Ticked ships train in turns, top to bottom. Click to sort by name, ticked ships "
        "first; click again to reverse. Use the arrows to move a ship."
    ),
    "harm": (
        "Net harm (harm dealt minus harm taken) of the pilot minus the baseline's, flying "
        "this ship in the same 200 held-out fights, with a 95% margin. Green: clearly "
        "better than the baseline; red: clearly worse. Checked after the copy and every "
        "10 iterations."
    ),
    "pace": (
        "From the same check: the 90th percentile of the pilot's longest spell without "
        "pressuring the opponent, in seconds, with the baseline's in brackets. Red: over "
        "the ship's pace limit (15 s; Mycon 30 s) and quieter than the baseline, a sign "
        "of fleeing. The log names the opponents it runs from."
    ),
    "panel": (
        "Net harm per fight against the newer half of the opponent pool (every ship's "
        "recent pilots), from the panel flown at the end of the ship's last turn. "
        "Positive: it does more harm than it takes against current pilots."
    ),
}


def _background():
    return ui.load_background(const.MENU_BG_PATH, const.SCREEN_WIDTH, const.SCREEN_HEIGHT)


def sorted_by_name(order, included, *, reverse=False):
    """``order`` with ticked ships first, then the rest, each by name."""

    def by_name(ships):
        return sorted(ships, key=str.lower, reverse=reverse)

    return by_name([ship for ship in order if included[ship]]) + by_name(
        [ship for ship in order if not included[ship]]
    )


def wrap_line(line, width, measure):
    """``line`` in pieces no wider than ``width`` (``measure`` gives a
    text's width), broken at spaces. A word too wide on its own, such as a
    path, is split after its last fitting slash, or else where it fills
    the width."""

    pieces = []
    current = ""
    for word in line.split(" "):
        trial = f"{current} {word}".strip()
        if not current or measure(trial) <= width:
            current = trial
            if measure(current) <= width:
                continue
            word, current = current, ""
        else:
            pieces.append(current)
            current = word
            if measure(word) <= width:
                continue
            current = ""
        while measure(word) > width:
            fit = 1
            while fit < len(word) and measure(word[: fit + 1]) <= width:
                fit += 1
            cut = max(word.rfind("\\", 0, fit), word.rfind("/", 0, fit)) + 1
            # A slash near the start would leave a scrap of a line.
            cut = cut if cut > fit // 2 else fit
            pieces.append(word[:cut])
            word = word[cut:]
        current = word
    pieces.append(current)
    return pieces


class TrainingScreen:
    def __init__(self, screen, menu_sound_manager=None):
        self.screen = screen
        self.sounds = menu_sound_manager
        self.background = _background()
        height = const.SCREEN_HEIGHT
        self.font = pygame.font.SysFont(None, int(0.026 * height))
        self.small = pygame.font.SysFont(None, int(0.022 * height))
        self.title_font_size = int(0.06 * height)
        self.schedule = load_schedule()
        chosen = list(self.schedule.ships)
        # Scheduled ships first, in their order, then the rest.
        self.order = chosen + [ship for ship in SHIP_TYPE_CATALOG_ORDER if ship not in chosen]
        self.included = {ship: ship in chosen for ship in SHIP_TYPE_CATALOG_ORDER}
        self.progress = {}
        self.progress_read_at = 0.0
        self.process = None
        self.current = None
        self.log_lines: list[str] = []
        self.finished = False
        self.leave_when_stopped = False
        self._build_controls()
        self._refresh_progress(force=True)

    # ----- layout ---------------------------------------------------------

    def _build_controls(self):
        width, height = const.SCREEN_WIDTH, const.SCREEN_HEIGHT
        self.table_left = int(0.06 * width)
        self.table_top = int(0.12 * height)
        self.row_height = int(0.03 * height)
        self.columns = {
            "check": self.table_left,
            "ship": self.table_left + int(0.035 * width),
            "state": self.table_left + int(0.15 * width),
            "iterations": self.table_left + int(0.25 * width),
            "harm": self.table_left + int(0.32 * width),
            "pace": self.table_left + int(0.42 * width),
            "panel": self.table_left + int(0.50 * width),
            "move": self.table_left + int(0.57 * width),
        }
        right = int(0.68 * width)
        control_width = int(0.27 * width)
        self.turn_slider = ui_slider.Slider(
            right, int(0.14 * height), control_width,
            TURN_MINUTES_RANGE[0], TURN_MINUTES_RANGE[1], self.schedule.turn_minutes,
            "Turn length (minutes)", is_int=True,
        )
        self.target_slider = ui_slider.Slider(
            right, int(0.24 * height), control_width,
            TARGET_ITERATIONS_RANGE[0], 400, min(400, self.schedule.target_iterations),
            "Iterations per ship", is_int=True, step=10,
        )
        self.exploiter_box = ui_button.Checkbox(
            right, int(0.34 * height), control_width, int(0.05 * height),
            "Train exploiters", self.schedule.exploiters, text_offset=(15, 0),
        )
        button_height = int(0.055 * height)
        self.start_button = ui_button.Button(
            right, int(0.42 * height), control_width, button_height, "Start",
            self._start_or_pause, ui.OK_GREEN, ui.OK_GREEN_HI,
        )
        self.back_button = ui_button.Button(
            right, int(0.49 * height), control_width, button_height, "Back",
            self._back, ui.CAN_RED, ui.CAN_RED_HI,
        )
        self.log_rect = pygame.Rect(
            right, int(0.57 * height), control_width, int(0.36 * height)
        )

    def _row_rect(self, index):
        return pygame.Rect(
            self.table_left,
            self.table_top + (index + 1) * self.row_height,
            self.columns["move"] + int(0.045 * const.SCREEN_WIDTH) - self.table_left,
            self.row_height - 2,
        )

    def _check_rect(self, index):
        row = self._row_rect(index)
        return pygame.Rect(self.columns["check"] + 4, row.y + 4, row.height - 8, row.height - 8)

    def _move_rects(self, index):
        row = self._row_rect(index)
        size = row.height - 4
        up = pygame.Rect(self.columns["move"], row.y + 2, size, size)
        down = pygame.Rect(self.columns["move"] + size + 6, row.y + 2, size, size)
        return up, down

    # ----- state ----------------------------------------------------------

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.running

    def _scheduled_ships(self):
        return [ship for ship in self.order if self.included[ship]]

    def _save_schedule(self):
        schedule = self.schedule.with_ships(self._scheduled_ships())
        self.schedule = replace(
            schedule,
            turn_minutes=float(int(self.turn_slider.value)),
            target_iterations=int(self.target_slider.value),
            exploiters=bool(self.exploiter_box.value),
        )
        save_schedule(self.schedule)

    def _refresh_progress(self, force=False):
        now = time.time()
        if not force and now - self.progress_read_at < PROGRESS_REFRESH_SECONDS:
            return
        self.progress_read_at = now
        self.progress = {ship: read_progress(ship, const.MODELS_PATH) for ship in SHIP_TYPE_CATALOG_ORDER}

    def _log(self, text):
        for line in str(text).splitlines():
            self.log_lines.append(line)
        self.log_lines = self.log_lines[-200:]

    def _start_or_pause(self):
        if self.running:
            if not self.process.pausing:
                self.process.pause()
                self._log("Pausing: finishing the step in progress...")
            return
        if not self._scheduled_ships():
            self._log("Tick the ships to train first.")
            return
        self._save_schedule()
        from src.training.ppo.service import TrainingProcess

        self.process = TrainingProcess(schedule_path(), const.DEFAULT_MODELS_PATH, const.MODELS_PATH)
        self._log("Training started.")

    def _back(self):
        if self.running:
            if not self.process.pausing:
                self.process.pause()
                self._log("Pausing before leaving: finishing the step in progress...")
            self.leave_when_stopped = True
            return
        self._save_schedule()
        self.finished = True

    def _poll(self):
        if self.process is None:
            return
        for message in self.process.poll():
            kind = message.get("kind")
            if kind == "log":
                self._log(message.get("text", ""))
            elif kind == "turn":
                role = message.get("role")
                self.current = (message.get("ship"), role)
            elif kind == "progress":
                self._refresh_progress(force=True)
            elif kind == "stopped":
                self.current = None
                self._log("Training paused." if not message.get("error") else "Training stopped.")
                self.schedule = load_schedule()
        if not self.process.running:
            self.process.join(0)
            self.process = None
            self.current = None
            self._refresh_progress(force=True)
            if self.leave_when_stopped:
                self.finished = True

    # ----- events and drawing ---------------------------------------------

    def handle_event(self, event):
        if event.type == pygame.QUIT:
            if self.running:
                self.process.pause()
                self.process.join()
            pygame.quit()
            sys.exit()
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            self._back()
            return
        editable = not self.running
        self.turn_slider.enabled = editable
        self.target_slider.enabled = editable
        self.exploiter_box.enabled = editable
        self.turn_slider.handle_event(event, self.sounds)
        self.target_slider.handle_event(event, self.sounds)
        self.exploiter_box.handle_event(event, self.sounds)
        self.start_button.handle_event(event, self.sounds)
        self.back_button.handle_event(event, self.sounds)
        if editable and event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self._header_rect("ship").collidepoint(event.pos):
                self._sort_by_name()
                return
            for index, ship in enumerate(self.order):
                if self._check_rect(index).inflate(8, 4).collidepoint(event.pos):
                    self.included[ship] = not self.included[ship]
                    return
                up, down = self._move_rects(index)
                if up.collidepoint(event.pos) and index > 0:
                    self.order[index - 1], self.order[index] = ship, self.order[index - 1]
                    return
                if down.collidepoint(event.pos) and index < len(self.order) - 1:
                    self.order[index + 1], self.order[index] = ship, self.order[index + 1]
                    return

    def _sort_by_name(self):
        """Sort the turn order by name; sorting a sorted order reverses it."""

        order = sorted_by_name(self.order, self.included)
        if order == self.order:
            order = sorted_by_name(self.order, self.included, reverse=True)
        self.order = order

    def _header_rect(self, column):
        text = dict(HEADERS)[column]
        width, height = self.small.size(text)
        return pygame.Rect(self.columns[column], self.table_top + 4, width, height)

    def _pace_label(self, progress):
        """The pilot's pace P90 and the baseline's, red when the pilot is
        over the ship's limit and quieter than the baseline."""

        if progress.pace_p90 is None or progress.baseline_pace_p90 is None:
            return None
        pilot, baseline = float(progress.pace_p90), float(progress.baseline_pace_p90)
        limit = float(progress.pace_limit) if progress.pace_limit is not None else None
        fleeing = limit is not None and pilot > limit and pilot > baseline
        return f"{pilot:.1f}s ({baseline:.1f})", (ui.RED if fleeing else ui.WHITE)

    def _state_label(self, ship):
        progress = self.progress[ship]
        if self.current and self.current[0] == ship:
            if self.current[1] == "exploiter":
                label = "Exploiter"
            elif progress.stage == "ppo":
                label = "Training"
            else:
                label = "Copying"
            return label + ("..." if self.process and self.process.pausing else ""), ui.BRIGHT_GREEN
        if progress.iteration >= int(self.target_slider.value) and progress.stage == "ppo":
            return "Done", ui.LIGHT_GREY
        if not self.included[ship]:
            return "-", ui.GREY
        if progress.stage == "waiting":
            return "Waiting", ui.WHITE
        return ("Paused" if not self.running else "Waiting"), ui.WHITE

    def draw(self):
        if self.background:
            self.screen.blit(self.background, (0, 0))
        else:
            self.screen.fill(ui.BG_COLOR)
        ui.draw_title(self.screen, TITLE, self.title_font_size, int(0.06 * const.SCREEN_HEIGHT))
        for column, text in HEADERS:
            self.screen.blit(self.small.render(text, True, ui.LIGHT_GREY), self._header_rect(column).topleft)
        mouse = pygame.mouse.get_pos()
        turn = 0
        for index, ship in enumerate(self.order):
            row = self._row_rect(index)
            shade = pygame.Surface(row.size, pygame.SRCALPHA)
            shade.fill((40, 40, 60, 150) if index % 2 == 0 else (25, 25, 40, 150))
            self.screen.blit(shade, row.topleft)
            box = self._check_rect(index)
            pygame.draw.rect(self.screen, ui.WHITE if not self.running else ui.GREY, box, 2)
            if self.included[ship]:
                turn += 1
                pygame.draw.rect(self.screen, ui.BRIGHT_GREEN, box.inflate(-8, -8))
            name = f"{turn}. {ship}" if self.included[ship] else ship
            self.screen.blit(self.font.render(name, True, ui.WHITE), (self.columns["ship"], row.y + 3))
            label, color = self._state_label(ship)
            self.screen.blit(self.font.render(label, True, color), (self.columns["state"], row.y + 3))
            progress = self.progress[ship]
            if progress.stage != "waiting":
                self.screen.blit(
                    self.font.render(str(progress.iteration), True, ui.WHITE),
                    (self.columns["iterations"], row.y + 3),
                )
            if progress.net_difference is not None:
                difference = float(progress.net_difference)
                half = float(progress.net_half_width or 0.0)
                color = ui.BRIGHT_GREEN if difference - half > 0 else (ui.RED if difference + half < 0 else ui.WHITE)
                self.screen.blit(
                    self.font.render(f"{difference:+.2f} ±{half:.2f}", True, color),
                    (self.columns["harm"], row.y + 3),
                )
            pace = self._pace_label(progress)
            if pace is not None:
                self.screen.blit(self.font.render(pace[0], True, pace[1]), (self.columns["pace"], row.y + 3))
            pool_net = progress.panel.get("pool_newer") if progress.panel else None
            if pool_net is not None:
                self.screen.blit(
                    self.font.render(f"{float(pool_net):+.2f}", True, ui.WHITE),
                    (self.columns["panel"], row.y + 3),
                )
            if not self.running:
                up, down = self._move_rects(index)
                for rect, symbol in ((up, "^"), (down, "v")):
                    color = ui.MENU_BUTTON_COLOR_HI if rect.collidepoint(mouse) else ui.MENU_BUTTON_COLOR
                    surface = pygame.Surface(rect.size, pygame.SRCALPHA)
                    pygame.draw.rect(surface, color, surface.get_rect(), border_radius=3)
                    self.screen.blit(surface, rect.topleft)
                    text = self.small.render(symbol, True, ui.WHITE)
                    self.screen.blit(text, text.get_rect(center=rect.center))
        self.turn_slider.draw(self.screen, self.font)
        self.target_slider.draw(self.screen, self.font)
        self.exploiter_box.draw(self.screen, self.font)
        if self.running:
            self.start_button.text = "Pausing..." if self.process.pausing else "Pause"
        else:
            self.start_button.text = "Start"
        self.start_button.draw(self.screen, self.font)
        self.back_button.draw(self.screen, self.font)
        shade = pygame.Surface(self.log_rect.size, pygame.SRCALPHA)
        shade.fill((0, 0, 0, 170))
        self.screen.blit(shade, self.log_rect.topleft)
        lines = self._wrapped_log()
        y = self.log_rect.y + 6
        for line in lines:
            self.screen.blit(self.small.render(line, True, ui.LIGHT_GREY), (self.log_rect.x + 6, y))
            y += self.small.get_linesize()
        for column, tooltip in HEADER_TOOLTIPS.items():
            anchor = self._header_rect(column)
            if anchor.collidepoint(mouse):
                ui.draw_tooltip(self.screen, self.small, tooltip, mouse, anchor)
        pygame.display.flip()

    def _wrapped_log(self):
        width = self.log_rect.width - 12
        capacity = max(1, (self.log_rect.height - 12) // self.small.get_linesize())
        wrapped = []
        for line in self.log_lines[-60:]:
            wrapped.extend(wrap_line(line, width, lambda text: self.small.size(text)[0]))
        return wrapped[-capacity:]

    def run(self):
        clock = PresentationClock(const.FPS, const.VIDEO_FPS_MULTIPLIER)
        while not self.finished:
            clock.tick()
            for event in pygame.event.get():
                self.handle_event(event)
            self._poll()
            self._refresh_progress()
            self.draw()


def run(screen, menu_sound_manager=None, audio_service=None):
    """Run the training screen."""

    del audio_service
    TrainingScreen(screen, menu_sound_manager).run()
