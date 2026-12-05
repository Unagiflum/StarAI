"""The training screen (spec D7): schedule ships' pilot training, one at a time.

Ships train in turns of a few iterations, in the order shown; a ship that
falls behind takes the next turns until it is level again. Training runs in its own process
and uses the whole CPU; Pause finishes the step in progress, saves and frees
the CPU. The schedule and every ship's progress survive closing the game.
The training log is a file (``pilot_training.log``); the screen shows its
latest line.
"""

from __future__ import annotations

from dataclasses import replace
import os
import sys
import time

import pygame

import src.const as const
from src.frame_timing import PresentationClock
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER
from src.training.ppo.schedule import (
    TARGET_ITERATIONS_RANGE,
    TURN_ITERATIONS_RANGE,
    estimates,
    load_schedule,
    log_path,
    read_progress,
    run_remaining,
    save_schedule,
    schedule_path,
)
from src.UI import ui, ui_button, ui_slider


TITLE = "Train AI Pilots"
PROGRESS_REFRESH_SECONDS = 5.0
HEADING_COLOR = (255, 255, 0)
HEADERS = (
    ("ship", "Ship"), ("state", "State"), ("iterations", "Iterations"),
    ("harm", "vs Baseline"), ("panel", "vs Pool"), ("pace", "Pace"),
    ("time", "Time"), ("remaining", "Remaining"),
)
HEADER_TOOLTIPS = {
    "ship": (
        "Ticked ships train in turns, top to bottom; a ship with fewer iterations than the "
        "others goes first, until it is level. Drag a ship by its handle to move it. "
        "Click to sort by name, ticked ships first; click again to reverse. The box above "
        "the ticks ticks every ship, or none."
    ),
    "state": (
        "What the ship is doing: copying its baseline (round of 4), training (fights of the "
        "iteration's 300), checking against its baseline (fights), flying the panel against "
        "the opponent pool (fights), or training an exploiter (iteration of 30)."
    ),
    "iterations": (
        "PPO iterations done of the target. An iteration flies 300 fights, then updates "
        "the pilot once. The total counts the ticked ships."
    ),
    "harm": (
        "Net harm (harm dealt minus harm taken) of the pilot minus the baseline's, flying "
        "this ship in the same 200 held-out fights, with a 95% margin. Green: clearly "
        "better than the baseline; red: clearly worse. Checked after the copy and every "
        "10 iterations."
    ),
    "panel": (
        "Net harm per fight against the newer half of the opponent pool (every ship's "
        "recent pilots), from the panel flown at the end of the ship's last turn. "
        "Positive: it does more harm than it takes against current pilots."
    ),
    "pace": (
        "From the check against the baseline: the 90th percentile of the pilot's longest "
        "spell without pressuring the opponent, in seconds, with the baseline's in "
        "brackets. Red: over the 15 s pace limit and quieter than the baseline, a sign of "
        "fleeing. Hover over a ship's pace to see the opponents it is quiet against."
    ),
    "time": (
        "Time spent training the ship: its copy, iterations, checks and panels. The total "
        "is the whole run's training time, exploiters included."
    ),
    "remaining": (
        "Estimated time until the ship reaches the target, from its own time per iteration "
        "(or the other ships' average until it has one). The total adds the exploiter "
        "turns' share. Rough until ships have flown a few turns."
    ),
}
STATUS_TOOLTIP = "The training log's latest line. Click to open the whole log:\n{path}"


def _background():
    return ui.load_background(const.MENU_BG_PATH, const.SCREEN_WIDTH, const.SCREEN_HEIGHT)


def sorted_by_name(order, included, *, reverse=False):
    """``order`` with ticked ships first, then the rest, each by name."""

    def by_name(ships):
        return sorted(ships, key=str.lower, reverse=reverse)

    return by_name([ship for ship in order if included[ship]]) + by_name(
        [ship for ship in order if not included[ship]]
    )


def moved(order, ship, index):
    """``order`` with ``ship`` moved to ``index``."""

    rest = [item for item in order if item != ship]
    index = max(0, min(len(rest), int(index)))
    return rest[:index] + [ship] + rest[index:]


def format_duration(seconds) -> str:
    """A duration in the largest units that read well: 45s, 12m, 3h 05m, 2d 4h."""

    seconds = max(0, int(round(float(seconds))))
    if seconds < 60:
        return f"{seconds}s"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes}m"
    hours, minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h {minutes:02d}m"
    days, hours = divmod(hours, 24)
    return f"{days}d {hours}h"


def fit_text(text, width, measure, ellipsis="..."):
    """``text`` cut to fit ``width`` (``measure`` gives a text's width),
    ending in ``ellipsis`` when cut."""

    if measure(text) <= width:
        return text
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if measure(text[:middle] + ellipsis) <= width:
            low = middle
        else:
            high = middle - 1
    return text[:low] + ellipsis


def pace_details(progress) -> str:
    """The pace cell's tooltip: the opponents the pilot is quiet against."""

    lines = []
    if progress.pace_longest:
        lines.append("Longest quiet spells, mean per fight, pilot (baseline):")
        for row in progress.pace_longest:
            name, mine = row[0], float(row[1])
            theirs = row[2] if len(row) > 2 else None
            shown = "-" if theirs is None else f"{float(theirs):.1f}"
            lines.append(f"  {name} {mine:.1f}s ({shown})")
    limit = progress.pace_limit
    limit_text = f"{float(limit):.0f} s" if limit is not None else "pace"
    if progress.pace_quieter:
        lines.append(f"Over the {limit_text} limit in more fights than the baseline, pilot (baseline):")
        for row in progress.pace_quieter:
            name, mine, theirs, count = row[0], row[1], row[2], row[3]
            lines.append(f"  {name} {mine}/{count} ({theirs})")
    elif lines:
        lines.append(f"No opponent where it is over the {limit_text} limit in more fights than the baseline.")
    return "\n".join(lines)


class TrainingScreen:
    def __init__(self, screen, menu_sound_manager=None):
        self.screen = screen
        self.sounds = menu_sound_manager
        self.background = _background()
        height = const.SCREEN_HEIGHT
        self.font = pygame.font.SysFont(None, int(0.024 * height))
        self.small = pygame.font.SysFont(None, int(0.022 * height))
        self.title_font_size = int(0.055 * height)
        self.schedule = load_schedule()
        chosen = list(self.schedule.ships)
        # Scheduled ships first, in their order, then the rest.
        self.order = chosen + [ship for ship in SHIP_TYPE_CATALOG_ORDER if ship not in chosen]
        self.included = {ship: ship in chosen for ship in SHIP_TYPE_CATALOG_ORDER}
        self.progress = {}
        self.estimates = {}
        self.progress_read_at = 0.0
        self.process = None
        self.current = None
        # The training's latest status: (ship, text, done, total).
        self.status = None
        self.log_lines: list[str] = []
        self.finished = False
        self.leave_when_stopped = False
        self.dragging = None
        # The run's training time when Start was pressed, and when.
        self.elapsed_base = self.schedule.elapsed_seconds
        self.started_at = None
        self._build_controls()
        self._refresh_progress(force=True)

    # ----- layout ---------------------------------------------------------

    def _build_controls(self):
        width, height = const.SCREEN_WIDTH, const.SCREEN_HEIGHT
        self.table_left = int(0.035 * width)
        self.table_right = int(0.965 * width)
        self.table_top = int(0.095 * height)
        self.row_height = int(0.0275 * height)
        self.columns = {
            "handle": self.table_left,
            "check": self.table_left + int(0.017 * width),
            "ship": self.table_left + int(0.043 * width),
            "state": self.table_left + int(0.16 * width),
            "iterations": self.table_left + int(0.31 * width),
            "harm": self.table_left + int(0.395 * width),
            "panel": self.table_left + int(0.495 * width),
            "pace": self.table_left + int(0.575 * width),
            "time": self.table_left + int(0.695 * width),
            "remaining": self.table_left + int(0.795 * width),
        }
        totals = self._totals_rect()
        self.status_rect = pygame.Rect(
            self.table_left, totals.bottom + int(0.012 * height),
            self.table_right - self.table_left, self.small.get_linesize() + 4,
        )
        strip_y = int(0.885 * height)
        strip_height = int(0.07 * height)
        gap = int(0.012 * width)
        slider_width = int(0.22 * width)
        x = self.table_left
        self.turn_slider = ui_slider.Slider(
            x, strip_y, slider_width,
            TURN_ITERATIONS_RANGE[0], TURN_ITERATIONS_RANGE[1], self.schedule.turn_iterations,
            "Iterations per turn", is_int=True, height=strip_height,
        )
        x += slider_width + gap
        self.target_slider = ui_slider.Slider(
            x, strip_y, slider_width,
            TARGET_ITERATIONS_RANGE[0], 400, min(400, self.schedule.target_iterations),
            "Iterations per ship", is_int=True, step=10, height=strip_height,
        )
        x += slider_width + gap
        self.exploiter_box = ui_button.Checkbox(
            x, strip_y, int(0.17 * width), strip_height,
            "Train exploiters", self.schedule.exploiters, text_offset=(15, 0),
        )
        button_width = int(0.12 * width)
        self.back_button = ui_button.Button(
            self.table_right - button_width, strip_y, button_width, strip_height, "Back",
            self._back, ui.CAN_RED, ui.CAN_RED_HI,
        )
        self.start_button = ui_button.Button(
            self.back_button.rect.x - gap - button_width, strip_y, button_width, strip_height, "Start",
            self._start_or_pause, ui.OK_GREEN, ui.OK_GREEN_HI,
        )

    def _row_rect(self, index):
        return pygame.Rect(
            self.table_left,
            self.table_top + (index + 1) * self.row_height,
            self.table_right - self.table_left,
            self.row_height - 2,
        )

    def _totals_rect(self):
        return self._row_rect(len(SHIP_TYPE_CATALOG_ORDER))

    def _box(self, row):
        size = row.height - 8
        return pygame.Rect(self.columns["check"] + 4, row.y + 4, size, size)

    def _check_rect(self, index):
        return self._box(self._row_rect(index))

    def _check_all_rect(self):
        return self._box(self._row_rect(-1))

    def _handle_rect(self, index):
        row = self._row_rect(index)
        return pygame.Rect(self.columns["handle"], row.y, self.columns["check"] - self.columns["handle"], row.height)

    def _cell_rect(self, index, column):
        row = self._row_rect(index)
        names = [name for name, _text in HEADERS]
        following = names.index(column) + 1
        right = self.columns[names[following]] if following < len(names) else self.table_right
        return pygame.Rect(self.columns[column], row.y, right - self.columns[column], row.height)

    def _index_at(self, y):
        """The row index at height ``y``, kept within the table."""

        index = (y - self.table_top) // self.row_height - 1
        return max(0, min(len(self.order) - 1, int(index)))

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
            turn_iterations=int(self.turn_slider.value),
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

        self.elapsed_base = self.schedule.elapsed_seconds
        self.started_at = time.time()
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

    def _stopped(self):
        self.current = None
        self.status = None
        self.started_at = None
        self.schedule = load_schedule()
        self.elapsed_base = self.schedule.elapsed_seconds

    def _poll(self):
        if self.process is None:
            return
        for message in self.process.poll():
            kind = message.get("kind")
            if kind == "log":
                self._log(message.get("text", ""))
            elif kind == "turn":
                self.current = (message.get("ship"), message.get("role"))
                self.status = None
            elif kind == "status":
                self.status = (message.get("ship"), message.get("text"), message.get("done"), message.get("total"))
            elif kind == "progress":
                self._refresh_progress(force=True)
            elif kind == "stopped":
                self._log("Training paused." if not message.get("error") else "Training stopped.")
                self._stopped()
        if not self.process.running:
            self.process.join(0)
            self.process = None
            self._stopped()
            self._refresh_progress(force=True)
            if self.leave_when_stopped:
                self.finished = True

    def run_elapsed(self) -> float:
        """The whole run's training time, counting the current session."""

        if self.started_at is None:
            return self.elapsed_base
        return self.elapsed_base + time.time() - self.started_at

    # ----- events ---------------------------------------------------------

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
        if not editable:
            self.dragging = None
        self.turn_slider.enabled = editable
        self.target_slider.enabled = editable
        self.exploiter_box.enabled = editable
        self.turn_slider.handle_event(event, self.sounds)
        self.target_slider.handle_event(event, self.sounds)
        self.exploiter_box.handle_event(event, self.sounds)
        self.start_button.handle_event(event, self.sounds)
        self.back_button.handle_event(event, self.sounds)
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = None
            return
        if event.type == pygame.MOUSEMOTION and self.dragging is not None:
            self.order = moved(self.order, self.dragging, self._index_at(event.pos[1]))
            return
        if event.type != pygame.MOUSEBUTTONDOWN or event.button != 1:
            return
        if self.status_rect.collidepoint(event.pos):
            self._open_log()
            return
        if not editable:
            return
        if self._header_rect("ship").collidepoint(event.pos):
            self._sort_by_name()
            return
        if self._check_all_rect().inflate(8, 4).collidepoint(event.pos):
            everything = all(self.included.values())
            self.included = {ship: not everything for ship in self.included}
            return
        for index, ship in enumerate(self.order):
            if self._check_rect(index).inflate(8, 4).collidepoint(event.pos):
                self.included[ship] = not self.included[ship]
                return
            if self._handle_rect(index).collidepoint(event.pos):
                self.dragging = ship
                return

    def _sort_by_name(self):
        """Sort the turn order by name; sorting a sorted order reverses it."""

        order = sorted_by_name(self.order, self.included)
        if order == self.order:
            order = sorted_by_name(self.order, self.included, reverse=True)
        self.order = order

    def _open_log(self):
        path = log_path(schedule_path())
        if path.exists() and hasattr(os, "startfile"):
            try:
                os.startfile(str(path))
            except OSError:
                pass

    # ----- labels ---------------------------------------------------------

    def _header_rect(self, column):
        text = dict(HEADERS)[column]
        width, height = self.font.size(text)
        row = self._row_rect(-1)
        return pygame.Rect(self.columns[column], row.y + (row.height - height) // 2, width, height)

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
            if self.status and self.status[0] == ship and self.status[1]:
                _ship, label, done, total = self.status
                if total:
                    label = f"{label} {int(done or 0):,}/{int(total):,}"
            elif self.current[1] == "exploiter":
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

    def _iterations_label(self, ship):
        progress = self.progress[ship]
        if progress.stage == "waiting":
            return None
        done = progress.iteration if progress.stage == "ppo" else 0
        return f"{done}/{int(self.target_slider.value)}"

    def _totals(self):
        """The totals row: iterations done and wanted for the ticked ships,
        the run's training time, and its time left."""

        ships = self._scheduled_ships()
        target = int(self.target_slider.value)
        done = sum(
            min(target, self.progress[ship].iteration)
            for ship in ships
            if self.progress[ship].stage == "ppo"
        )
        remaining = run_remaining(self.estimates, ships, bool(self.exploiter_box.value)) if ships else 0.0
        return {
            "iterations": f"{done:,}/{target * len(ships):,}",
            "time": format_duration(self.run_elapsed()),
            "remaining": format_duration(remaining) if ships else "-",
        }

    # ----- drawing --------------------------------------------------------

    def _text(self, text, column, row, color=ui.WHITE, font=None):
        font = font or self.font
        surface = font.render(text, True, color)
        self.screen.blit(surface, (self.columns[column], row.y + (row.height - surface.get_height()) // 2))

    def _draw_box(self, box, state):
        """A tick box: ``state`` True, False or None (some ticked)."""

        pygame.draw.rect(self.screen, ui.WHITE if not self.running else ui.GREY, box, 2)
        if state is True:
            pygame.draw.rect(self.screen, ui.BRIGHT_GREEN, box.inflate(-8, -8))
        elif state is None:
            inner = box.inflate(-8, -8)
            pygame.draw.rect(self.screen, ui.BRIGHT_GREEN, inner.inflate(0, -inner.height + 3))

    def _draw_handle(self, rect, hovered):
        color = ui.WHITE if hovered else ui.GREY
        width = max(6, rect.width - 10)
        left = rect.centerx - width // 2
        for offset in (-4, 0, 4):
            y = rect.centery + offset
            pygame.draw.line(self.screen, color, (left, y), (left + width, y), 2)

    def _shade(self, row, color):
        shade = pygame.Surface(row.size, pygame.SRCALPHA)
        shade.fill(color)
        self.screen.blit(shade, row.topleft)

    def draw(self):
        if self.background:
            self.screen.blit(self.background, (0, 0))
        else:
            self.screen.fill(ui.BG_COLOR)
        ui.draw_title(self.screen, TITLE, self.title_font_size, int(0.045 * const.SCREEN_HEIGHT))
        mouse = pygame.mouse.get_pos()
        editable = not self.running
        self.estimates = estimates(self.progress, int(self.target_slider.value))
        self._shade(self._row_rect(-1), (0, 0, 0, 170))
        for column, text in HEADERS:
            self.screen.blit(self.font.render(text, True, HEADING_COLOR), self._header_rect(column).topleft)
        ticked = sum(self.included.values())
        self._draw_box(self._check_all_rect(), True if ticked == len(self.included) else (False if not ticked else None))
        tooltip = None
        turn = 0
        for index, ship in enumerate(self.order):
            row = self._row_rect(index)
            if ship == self.dragging:
                self._shade(row, (90, 90, 140, 200))
            else:
                self._shade(row, (40, 40, 60, 150) if index % 2 == 0 else (25, 25, 40, 150))
            if editable:
                handle = self._handle_rect(index)
                self._draw_handle(handle, handle.collidepoint(mouse) or ship == self.dragging)
            self._draw_box(self._check_rect(index), bool(self.included[ship]))
            if self.included[ship]:
                turn += 1
            self._text(f"{turn}. {ship}" if self.included[ship] else ship, "ship", row)
            label, color = self._state_label(ship)
            self._text(label, "state", row, color)
            progress = self.progress[ship]
            iterations = self._iterations_label(ship)
            if iterations is not None:
                self._text(iterations, "iterations", row)
            if progress.net_difference is not None:
                difference = float(progress.net_difference)
                half = float(progress.net_half_width or 0.0)
                color = ui.BRIGHT_GREEN if difference - half > 0 else (ui.RED if difference + half < 0 else ui.WHITE)
                self._text(f"{difference:+.2f} ±{half:.2f}", "harm", row, color)
            pool_net = progress.panel.get("pool_newer") if progress.panel else None
            if pool_net is not None:
                self._text(f"{float(pool_net):+.2f}", "panel", row)
            pace = self._pace_label(progress)
            if pace is not None:
                self._text(pace[0], "pace", row, pace[1])
                if self._cell_rect(index, "pace").collidepoint(mouse):
                    details = pace_details(progress)
                    if details:
                        tooltip = (details, self._cell_rect(index, "pace"))
            estimate = self.estimates.get(ship)
            if progress.stage != "waiting" and estimate is not None:
                self._text(format_duration(estimate.spent), "time", row)
            if self.included[ship] and estimate is not None:
                left = estimate.remaining
                self._text(format_duration(left) if left > 0 else "-", "remaining", row, ui.LIGHT_GREY)
        totals_row = self._totals_rect()
        self._shade(totals_row, (0, 0, 0, 170))
        self._text("Total", "ship", totals_row, HEADING_COLOR)
        for column, text in self._totals().items():
            self._text(text, column, totals_row, HEADING_COLOR)
        self._draw_status(mouse)
        self.turn_slider.draw(self.screen, self.font)
        self.target_slider.draw(self.screen, self.font)
        self.exploiter_box.draw(self.screen, self.font)
        if self.running:
            self.start_button.text = "Pausing..." if self.process.pausing else "Pause"
        else:
            self.start_button.text = "Start"
        self.start_button.draw(self.screen, self.font)
        self.back_button.draw(self.screen, self.font)
        if tooltip is not None:
            ui.draw_tooltip(self.screen, self.small, tooltip[0], mouse, tooltip[1], max_width=560)
        for column, text in HEADER_TOOLTIPS.items():
            anchor = self._header_rect(column)
            if anchor.collidepoint(mouse):
                ui.draw_tooltip(self.screen, self.small, text, mouse, anchor)
        if self.status_rect.collidepoint(mouse):
            ui.draw_tooltip(
                self.screen, self.small, STATUS_TOOLTIP.format(path=log_path(schedule_path())),
                mouse, self.status_rect, max_width=640,
            )
        pygame.display.flip()

    def _draw_status(self, mouse):
        """The log's latest line, which opens the log when clicked."""

        line = self.log_lines[-1] if self.log_lines else "The training log's latest line shows here."
        color = ui.WHITE if self.status_rect.collidepoint(mouse) else ui.LIGHT_GREY
        text = fit_text(line, self.status_rect.width - 8, lambda value: self.small.size(value)[0])
        self.screen.blit(self.small.render(text, True, color), (self.status_rect.x + 4, self.status_rect.y + 2))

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
