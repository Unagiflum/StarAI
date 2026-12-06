"""The training screen (spec D7): schedule runs of pilot training.

Start begins a run: each ticked ship gets the run's iterations more, in
turns of a few iterations, top to bottom; exploiters train in phases
between rounds (spec D8). Training runs in its own process and uses the
whole CPU; Pause finishes the step in progress, saves and frees the CPU.
While a run is under way (running or paused) its ships and settings are
fixed: Clear Schedule ends it. The schedule and every ship's progress
survive closing the game. The training log is a file
(``pilot_training.log``); the screen shows its latest line.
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
from src.training.ppo import pilot_files
from src.training.ppo.schedule import (
    EXPLOITER,
    EXPLOITER_ITERATIONS,
    EXPLOITERS_EVERY,
    EXPLOITERS_FIRST_AT,
    MAIN,
    RUN_ITERATIONS_RANGE,
    TURN_ITERATIONS_RANGE,
    Estimate,
    estimates,
    exploiter_estimate,
    format_clock,
    load_schedule,
    log_path,
    read_progress,
    save_schedule,
    schedule_path,
)
from src.UI import ui, ui_button, ui_slider
from src.UI.confirm_dialog import ConfirmDialog


TITLE = "Train AI Pilots"
PROGRESS_REFRESH_SECONDS = 5.0
HEADING_COLOR = (255, 255, 0)
HEADER_BAND = (0, 0, 0, 170)
ROW_BANDS = ((40, 40, 60, 150), (25, 25, 40, 150))
DRAGGED_BAND = (90, 90, 140, 200)
EXPLOITER_BAND = (70, 35, 80, 185)
EXPLOITER_COLOR = (225, 175, 255)
DELETE_ALL_COLORS = ((150, 60, 0, 75), (150, 60, 0, 255))
# The widest time the clock columns make room for, right-aligned.
WIDEST_TIME = "9999:59:59"
RUN_ITERATIONS_SHOWN = 400
HEADERS = (
    ("ship", "Ship"), ("state", "State"), ("iterations", "Iterations"),
    ("harm", "vs Baseline"), ("panel", "vs Pool"), ("pace", "Pace"),
    ("time", "Time"), ("remaining", "Remaining"),
)
RIGHT_ALIGNED = ("time", "remaining")
# The table is in a monospaced font, so numbers keep their places as they
# change. These are the widest entries each column makes room for (the
# headings and ship names besides); the font is the largest that fits them
# and the rows, and an entry wider than its cell is drawn smaller.
WIDEST_ENTRIES = {
    "state": ("Checking 9999/9999...",),
    "iterations": ("9999/9999",),
    "harm": ("-9.99 ±9.99",),
    "panel": ("-9.99",),
    "pace": ("99.9s (99.9)", "Weakest {ship} -9.99"),
    "time": (WIDEST_TIME,),
    "remaining": (WIDEST_TIME,),
}
# The exploiters' Found runs on over the vs Pool column, which they leave empty.
WIDEST_FOUND = "Found -9.99 ±9.99 ({ship})"
# Iteration counts line up on their slash, with room for 4 digits before it.
ITERATION_DIGITS = 4
# The least room between columns, in characters.
COLUMN_GAP = 1.5
SMALLEST_TABLE_FONT = 6
HEADER_TOOLTIPS = {
    "ship": (
        "Ticked ships train in turns, top to bottom. Drag a ship by its handle to move it. "
        "Click to sort by name, ticked ships first; click again to reverse. The box above "
        "the ticks ticks every ship, or none. The red x deletes a ship's trained pilot."
    ),
    "state": (
        "What the ship is doing: copying its baseline (round of 4), training (fights of the "
        "iteration's 300), checking against its baseline (fights), or flying the panel "
        "against the opponent pool (fights)."
    ),
    "iterations": (
        "PPO iterations done, of the iteration the run trains the ship to: where it started, "
        "brought to a whole number of turns, plus the run's iterations. Before a run, what "
        "Start would do. The total counts the ships shown."
    ),
    "harm": (
        "Net harm (harm dealt minus harm taken) of the pilot minus the baseline's, flying "
        "this ship in the same 200 held-out fights, with a 95% margin. Green: clearly "
        "better than the baseline; red: clearly worse. Checked after the copy and at the "
        "end of every turn."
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
        "Time spent training the ship in this run: its copy, iterations, checks and panels. "
        "The exploiters' row is all their time in the run. The total adds them up. The "
        "times of a finished run stay until the next Start."
    ),
    "remaining": (
        "Estimated time until the ship reaches its iteration, from its own time per "
        "iteration (or the other ships' average until it has one), counting down between "
        "saves. The exploiters' row estimates the run's exploiter phases left. Rough until "
        "ships have flown a few turns."
    ),
}
EXPLOITER_TOOLTIP = (
    "Exploiters: after the round in which the run reaches {first} iterations, then every "
    "{every} more (never after the run's last round), every ticked ship's exploiter trains "
    "{length} iterations to hunt the other ships' current pilots, then joins the opponent "
    "pool. Tick to train them. Waiting (n): the ships' training iterations, all told, "
    "before the next phase. Found: the newest finished exploiter's net harm minus its "
    "baseline's against every ship's newest pilot, with a 95% margin (green: it found a "
    "weakness). Weakest: the pilot it gained most against."
).format(first=EXPLOITERS_FIRST_AT, every=EXPLOITERS_EVERY, length=EXPLOITER_ITERATIONS)
LOCKED_TOOLTIP = (
    "A run is in progress, so its ships and settings are fixed. To change them, pause "
    "the run, then Clear Schedule."
)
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


def _advance(font, text) -> int:
    """How far ``text`` moves the pen: its glyphs' advances, without the
    last glyph's overhang, so right-aligned text never shifts as it changes."""

    return sum(metric[4] for metric in font.metrics(text) if metric)


def counted_down(estimate: Estimate, since: float) -> float:
    """``estimate`` less the ``since`` seconds the step under way has run,
    but never below what is left after that step: an estimate that runs
    over waits for the next save."""

    return max(0.0, estimate.remaining - estimate.step, estimate.remaining - max(0.0, since))


def exploiter_found(check) -> tuple[str, tuple, str | None]:  # (Found, its colour, Weakest)
    """The exploiter row's Found and Weakest texts from an exploiter check,
    with Found's colour."""

    difference = check.get("net_difference")
    if difference is None:
        return "Found -", ui.WHITE, None
    difference, half = float(difference), float(check.get("net_half_width") or 0.0)
    color = ui.BRIGHT_GREEN if difference - half > 0 else (ui.RED if difference + half < 0 else ui.WHITE)
    found = f"Found {difference:+.2f} ±{half:.2f}"
    gains = check.get("by_opponent") if isinstance(check.get("by_opponent"), dict) else {}
    weakest = None
    best = None
    for ship, values in gains.items():
        try:
            gain = float(values[0])
        except (TypeError, ValueError, IndexError):
            continue
        if best is None or gain > best:
            best, weakest = gain, f"Weakest {ship} {gain:+.2f}"
    return found, color, weakest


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
        self.exploiters = self.schedule.exploiters
        self.progress = {}
        self.trained = {}
        self.exploiter_check = None
        self.progress_read_at = 0.0
        self.process = None
        # The turn under way: its row (role and ship), that row's run time
        # before it, and when it began.
        self.current = None
        self.turn_seconds = 0.0
        self.turn_began = None
        # The training's latest status: (ship, text, done, total), and when
        # the exploiter's iteration last moved on.
        self.status = None
        self.exploiter_step_at = None
        self.log_lines: list[str] = []
        self.finished = False
        self.run_finished = False
        self.leave_when_stopped = False
        self.dragging = None
        self.dialog = None
        self._baselines = {}
        self._build_controls()
        self._refresh_progress(force=True)

    # ----- layout ---------------------------------------------------------

    def _build_controls(self):
        width, height = const.SCREEN_WIDTH, const.SCREEN_HEIGHT
        self.table_left = int(0.035 * width)
        self.table_right = int(0.965 * width)
        self.table_top = int(0.088 * height)
        self.row_height = int(0.0275 * height)
        size = self.row_height - 6
        self.delete_left = self.table_right - size - 6
        pad = int(0.006 * width)
        self._lay_out_columns(self.table_left + int(0.043 * width), self.delete_left - pad)
        self.columns["handle"] = self.table_left
        self.columns["check"] = self.table_left + int(0.017 * width)
        totals = self._totals_rect()
        self.status_rect = pygame.Rect(
            self.table_left, totals.bottom + int(0.006 * height),
            self.table_right - self.table_left, self.small.get_linesize() + 4,
        )
        strip_y = int(0.905 * height)
        strip_height = int(0.05 * height)
        gap = int(0.01 * width)
        slider_width = int(0.2 * width)
        button_width = int(0.11 * width)
        x = self.table_left
        self.turn_slider = ui_slider.Slider(
            x, strip_y, slider_width,
            TURN_ITERATIONS_RANGE[0], TURN_ITERATIONS_RANGE[1], self.schedule.turn_iterations,
            "Iterations per Turn", is_int=True, height=strip_height,
        )
        x += slider_width + gap
        self.run_slider = ui_slider.Slider(
            x, strip_y, slider_width,
            RUN_ITERATIONS_RANGE[0], RUN_ITERATIONS_SHOWN, min(RUN_ITERATIONS_SHOWN, self.schedule.run_iterations),
            "Run Iterations", is_int=True, step=10, height=strip_height,
        )
        self.back_button = ui_button.Button(
            self.table_right - button_width, strip_y, button_width, strip_height, "Back",
            self._back, ui.CAN_RED, ui.CAN_RED_HI,
        )
        self.start_button = ui_button.Button(
            self.back_button.rect.x - gap - button_width, strip_y, button_width, strip_height, "Start",
            self._start_or_pause, ui.OK_GREEN, ui.OK_GREEN_HI,
        )
        self.delete_all_button = ui_button.Button(
            self.start_button.rect.x - 3 * gap - button_width, strip_y, button_width, strip_height,
            "Delete All", self._ask_delete_all, *DELETE_ALL_COLORS,
        )
        self.clear_button = ui_button.Button(
            self.delete_all_button.rect.x - gap - button_width, strip_y, button_width, strip_height,
            "Clear Schedule", self._ask_clear, ui.MENU_BUTTON_COLOR, ui.MENU_BUTTON_COLOR_HI,
        )

    def _column_characters(self):
        """Each column's width in characters: its heading and its widest
        entries, with room in vs Pool for the exploiters' Found."""

        longest = max(SHIP_TYPE_CATALOG_ORDER, key=len)
        entries = {column: [text] for column, text in HEADERS}
        entries["ship"] += [f"{len(SHIP_TYPE_CATALOG_ORDER)}. {longest}", "Exploiter", "Total"]
        entries["state"].append(f"{longest}...")
        for column, texts in WIDEST_ENTRIES.items():
            entries[column] += [text.format(ship=longest) for text in texts]
        chars = {column: max(len(text) for text in texts) for column, texts in entries.items()}
        found = len(WIDEST_FOUND.format(ship=longest))
        chars["panel"] = max(chars["panel"], int(found - chars["harm"] - COLUMN_GAP + 0.999))
        return chars

    def _lay_out_columns(self, left, right):
        """The table's font and its columns between ``left`` and ``right``:
        the largest size whose capitals are no taller than the screen's
        other text and whose columns fit, the room to spare shared out
        between the columns."""

        chars = self._column_characters()
        names = [column for column, _text in HEADERS]
        needed = sum(chars.values()) + COLUMN_GAP * (len(names) - 1)
        cap = self.font.metrics("H")[0][3]
        size = max(SMALLEST_TABLE_FONT, self.font.get_height())
        while size > SMALLEST_TABLE_FONT:
            font = ui.monospace_font(size, bold=True)
            if font.metrics("H")[0][3] <= cap and needed * _advance(font, "0") <= right - left:
                break
            size -= 1
        self.table_size = size
        self.table_font = ui.monospace_font(size, bold=True)
        advance = _advance(self.table_font, "0")
        gap = (right - left - sum(chars.values()) * advance) / (len(names) - 1)
        self.columns, self.right_edges = {}, {}
        x = float(left)
        for column in names:
            self.columns[column] = int(round(x))
            self.right_edges[column] = int(round(x + chars[column] * advance))
            x += chars[column] * advance + gap
        # The slash of an iteration count, with room for its digits before it.
        self.slash_x = self.columns["iterations"] + ITERATION_DIGITS * advance

    def _row_rect(self, index):
        """Row ``index``: -1 the headings, then the ships, the exploiters'
        row and the totals. Rows touch: their bands leave no gaps."""

        return pygame.Rect(
            self.table_left,
            self.table_top + (index + 1) * self.row_height,
            self.table_right - self.table_left,
            self.row_height,
        )

    def _exploiter_rect(self):
        return self._row_rect(len(SHIP_TYPE_CATALOG_ORDER))

    def _totals_rect(self):
        return self._row_rect(len(SHIP_TYPE_CATALOG_ORDER) + 1)

    def _box(self, row):
        size = row.height - 8
        return pygame.Rect(self.columns["check"] + 4, row.y + 4, size, size)

    def _check_rect(self, index):
        return self._box(self._row_rect(index))

    def _check_all_rect(self):
        return self._box(self._row_rect(-1))

    def _exploiter_check_rect(self):
        return self._box(self._exploiter_rect())

    def _delete_rect(self, index):
        row = self._row_rect(index)
        size = row.height - 6
        return pygame.Rect(self.delete_left, row.y + 3, size, size)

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
        """The ship row at height ``y``, kept within the ships."""

        index = (y - self.table_top) // self.row_height - 1
        return max(0, min(len(self.order) - 1, int(index)))

    # ----- state ----------------------------------------------------------

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.running

    @property
    def locked(self) -> bool:
        """A run is under way, running or paused: its ships and settings
        stay as they are until it is cleared."""

        return self.running or self.schedule.in_run

    def _scheduled_ships(self):
        return [ship for ship in self.order if self.included[ship]]

    def _plan(self):
        """The schedule as it stands: the run under way, or the screen's
        ticks and settings for the next run."""

        if self.locked:
            return self.schedule
        return replace(
            self.schedule.with_ships(self._scheduled_ships()),
            turn_iterations=int(self.turn_slider.value),
            run_iterations=int(self.run_slider.value),
            exploiters=bool(self.exploiters),
        )

    def _save_schedule(self):
        self.schedule = self._plan()
        save_schedule(self.schedule)

    def _refresh_progress(self, force=False):
        now = time.time()
        if not force and now - self.progress_read_at < PROGRESS_REFRESH_SECONDS:
            return
        self.progress_read_at = now
        self.progress = {ship: read_progress(ship, const.MODELS_PATH) for ship in SHIP_TYPE_CATALOG_ORDER}
        self.trained = {ship: pilot_files.is_trained(const.MODELS_PATH, ship) for ship in SHIP_TYPE_CATALOG_ORDER}
        self.exploiter_check = pilot_files.latest_exploiter_check(const.MODELS_PATH)
        if self.running:
            self.schedule = load_schedule()

    def _iterations(self):
        return {ship: self.progress[ship].iteration for ship in SHIP_TYPE_CATALOG_ORDER}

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
        if not self.schedule.in_run:
            if not self._scheduled_ships():
                self._log("Tick the ships to train first.")
                return
            self._refresh_progress(force=True)
            self.schedule = self._plan().start_run(self._iterations())
        save_schedule(self.schedule)
        from src.training.ppo.service import TrainingProcess

        self.run_finished = False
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
        self.turn_began = None
        self.status = None
        self.exploiter_step_at = None
        self.schedule = load_schedule()

    def _poll(self):
        if self.process is None:
            return
        for message in self.process.poll():
            kind = message.get("kind")
            if kind == "log":
                self._log(message.get("text", ""))
            elif kind == "turn":
                self.schedule = load_schedule()
                self.current = (message.get("ship"), message.get("role"))
                self.turn_seconds = float(message.get("seconds") or 0.0)
                self.turn_began = time.time()
                self.status = None
                self.exploiter_step_at = self.turn_began
            elif kind == "status":
                status = (message.get("ship"), message.get("text"), message.get("done"), message.get("total"))
                if self.status is None or status[1:3] != self.status[1:3]:
                    if status[1] == "Exploiter":
                        self.exploiter_step_at = time.time()
                self.status = status
            elif kind == "progress":
                self._refresh_progress(force=True)
            elif kind == "finished":
                self.run_finished = True
            elif kind == "stopped":
                if message.get("error"):
                    self._log("Training stopped.")
                else:
                    self._log("Run finished." if self.run_finished else "Training paused.")
                self._stopped()
        if not self.process.running:
            self.process.join(0)
            self.process = None
            self._stopped()
            self._refresh_progress(force=True)
            if self.leave_when_stopped:
                self.finished = True

    # ----- deleting and clearing -----------------------------------------

    def _ask_clear(self):
        self.dialog = ConfirmDialog(
            self.screen.get_rect(),
            "Clear the schedule? Every ship is unticked and the run's times go back to zero. "
            "Trained pilots and their iterations stay.",
            "Clear", self._clear, self.font,
        )

    def _clear(self):
        self.schedule = self._plan_settings().cleared()
        self.included = {ship: False for ship in self.included}
        save_schedule(self.schedule)
        self._log("Schedule cleared.")

    def _plan_settings(self):
        return replace(
            self.schedule,
            turn_iterations=int(self.turn_slider.value),
            run_iterations=int(self.run_slider.value),
            exploiters=bool(self.exploiters),
        )

    def _ask_delete(self, ship):
        iterations = self.progress[ship].iteration
        self.dialog = ConfirmDialog(
            self.screen.get_rect(),
            f"Delete the {ship}'s trained pilot? {iterations} iterations of training, its snapshots "
            "in the opponent pool and its exploiter go. The game flies the built-in pilot again. "
            "This can't be undone.",
            "Delete", lambda: self._delete(ship), self.font,
        )

    def _delete(self, ship):
        pilot_files.delete_pilot(const.MODELS_PATH, ship)
        self.schedule = self.schedule.without(ship)
        save_schedule(self.schedule)
        self._refresh_progress(force=True)
        self._log(f"Deleted the {ship}'s trained pilot.")

    def _ask_delete_all(self):
        self.dialog = ConfirmDialog(
            self.screen.get_rect(),
            "Delete EVERY trained pilot, the whole opponent pool and every exploiter, and clear "
            "the schedule? Every ship goes back to its built-in pilot. This can't be undone.\n"
            "Type Yes to confirm.",
            "Delete All", self._delete_all, self.font, typed="Yes",
        )

    def _delete_all(self):
        pilot_files.delete_all_pilots(const.MODELS_PATH)
        self._clear()
        self._refresh_progress(force=True)
        self._log("Deleted every trained pilot.")

    # ----- events ---------------------------------------------------------

    def _update_enabled(self):
        editable = not self.locked
        self.turn_slider.enabled = editable
        self.run_slider.enabled = editable
        self.clear_button.enabled = not self.running and bool(
            self._scheduled_ships() or self.schedule.starts
        )
        self.delete_all_button.enabled = not self.running and any(self.trained.values())
        self.start_button.enabled = not (self.running and self.process.pausing)

    def handle_event(self, event):
        if event.type == pygame.QUIT:
            if self.running:
                self.process.pause()
                self.process.join()
            pygame.quit()
            sys.exit()
        if self.dialog is not None:
            self.dialog.handle_event(event, self.sounds)
            if self.dialog is not None and self.dialog.closed:
                self.dialog = None
            return
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            self._back()
            return
        editable = not self.locked
        if not editable:
            self.dragging = None
        self._update_enabled()
        self.turn_slider.handle_event(event, self.sounds)
        self.run_slider.handle_event(event, self.sounds)
        for button in (self.clear_button, self.delete_all_button, self.start_button, self.back_button):
            button.handle_event(event, self.sounds)
            if self.dialog is not None:
                return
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
        if self._exploiter_check_rect().inflate(8, 4).collidepoint(event.pos):
            self.exploiters = not self.exploiters
            return
        for index, ship in enumerate(self.order):
            if self._check_rect(index).inflate(8, 4).collidepoint(event.pos):
                self.included[ship] = not self.included[ship]
                return
            if self._handle_rect(index).collidepoint(event.pos):
                self.dragging = ship
                return
            if self.trained.get(ship) and self._delete_rect(index).collidepoint(event.pos):
                self._ask_delete(ship)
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

    # ----- times ----------------------------------------------------------

    def _live(self, role, ship=None) -> float | None:
        """The seconds the turn under way has run, if it is ``role``'s (and
        ``ship``'s, for a ship)."""

        if not self.running or self.current is None or self.turn_began is None:
            return None
        current_ship, current_role = self.current
        if current_role != role or (role == MAIN and current_ship != ship):
            return None
        return time.time() - self.turn_began

    def ship_time(self, ship) -> float | None:
        """``ship``'s time in the run (the one under way or the last), or
        ``None`` if it had no part in it."""

        if ship not in self.schedule.starts:
            return None
        live = self._live(MAIN, ship)
        if live is not None:
            return self.turn_seconds + live
        return float(self.schedule.seconds.get(ship, 0.0))

    def exploiter_time(self) -> float | None:
        if not self.schedule.starts:
            return None
        live = self._live(EXPLOITER)
        if live is not None:
            return self.turn_seconds + live
        return float(self.schedule.exploiter_seconds)

    def _exploiter_done(self) -> int | None:
        """The exploiter's iterations: from the training while it runs, or
        from the schedule in a phase that is paused."""

        if self._live(EXPLOITER) is not None:
            if self.status and self.status[1] == "Exploiter" and self.status[2]:
                return max(0, int(self.status[2]) - 1)
            return self.schedule.exploiter_iteration
        if self.schedule.in_run and self.schedule.phase:
            return self.schedule.exploiter_iteration
        return None

    def ship_remaining(self, ship, estimate) -> float:
        since = self._live(MAIN, ship)
        if since is None:
            return estimate.remaining
        saved_at = self.progress[ship].saved_at or 0.0
        return counted_down(estimate, time.time() - max(self.turn_began, saved_at))

    def exploiter_remaining(self, plan) -> float:
        done = self._exploiter_done()
        if done is not None and plan.in_run:
            plan = plan.exploiter_paused(done)
        estimate = exploiter_estimate(plan, self.progress)
        if self._live(EXPLOITER) is None:
            return estimate.remaining
        return counted_down(estimate, time.time() - (self.exploiter_step_at or self.turn_began))

    # ----- labels ---------------------------------------------------------

    def _header_rect(self, column):
        text = dict(HEADERS)[column]
        font = self.table_font
        width = _advance(font, text)
        row = self._row_rect(-1)
        left = self.right_edges[column] - width if column in RIGHT_ALIGNED else self.columns[column]
        return pygame.Rect(left, self._text_top(font, row), width, font.get_height())

    def _pace_label(self, progress):
        """The pilot's pace P90 and the baseline's, red when the pilot is
        over the ship's limit and quieter than the baseline."""

        if progress.pace_p90 is None or progress.baseline_pace_p90 is None:
            return None
        pilot, baseline = float(progress.pace_p90), float(progress.baseline_pace_p90)
        limit = float(progress.pace_limit) if progress.pace_limit is not None else None
        fleeing = limit is not None and pilot > limit and pilot > baseline
        return f"{pilot:4.1f}s ({baseline:.1f})", (ui.RED if fleeing else ui.WHITE)

    def _in_plan(self, ship) -> bool:
        return ship in self._plan().ships

    def _state_label(self, ship):
        progress = self.progress[ship]
        if self.current and self.current == (ship, MAIN):
            if self.status and self.status[0] == ship and self.status[1]:
                _ship, label, done, total = self.status
                if total:
                    label = f"{label} {int(done or 0)}/{int(total)}"
            elif progress.stage == "ppo":
                label = "Training"
            else:
                label = "Copying"
            return label + ("..." if self.process and self.process.pausing else ""), ui.BRIGHT_GREEN
        if not self._in_plan(ship):
            return "-", ui.GREY
        if self.schedule.in_run and progress.copied and progress.iteration >= self.schedule.target(ship):
            return "Done", ui.LIGHT_GREY
        if progress.stage == "waiting" or self.running or not self.schedule.in_run:
            return "Waiting", ui.WHITE
        return "Paused", ui.WHITE

    def _iterations_label(self, ship):
        progress = self.progress[ship]
        plan = self._plan()
        if ship in plan.ships:
            done = progress.iteration if progress.copied else 0
            return f"{done}/{plan.target(ship, progress.iteration)}"
        if progress.stage == "waiting":
            return None
        return f"{progress.iteration}"

    def _exploiter_labels(self):
        """The exploiters' row: its name and colour, state, and iterations.
        Training, the state names the ship whose exploiter it is; waiting,
        it counts the ships' iterations before the next phase."""

        plan = self._plan()
        running = self._live(EXPLOITER) is not None
        color = EXPLOITER_COLOR if plan.exploiters else ui.GREY
        if running:
            state = self.current[0]
            if self.status and self.status[1] and self.status[1] != "Exploiter":
                state = self.status[1]
                if self.status[3]:
                    state = f"{state} {int(self.status[2] or 0)}/{int(self.status[3])}"
            state, state_color = state + ("..." if self.process.pausing else ""), ui.BRIGHT_GREEN
        elif not plan.exploiters:
            state, state_color = "-", ui.GREY
        elif self.schedule.in_run and self.schedule.phase:
            state, state_color = "Paused", ui.WHITE
        else:
            left = plan.iterations_before_exploiters(self._done())
            if left is None and self.schedule.in_run:
                state, state_color = "Done", ui.LIGHT_GREY
            else:
                state, state_color = "Waiting" if left is None else f"Waiting ({left})", ui.WHITE
        done = self._exploiter_done()
        iterations = None if done is None else f"{done}/{EXPLOITER_ITERATIONS}"
        return ("Exploiter", color), (state, state_color), iterations

    def _done(self):
        """Each ship's iterations, counting none until its copy is made."""

        return {ship: progress.iteration if progress.copied else 0 for ship, progress in self.progress.items()}

    def _totals(self):
        """The totals row: iterations done and wanted for the ships shown,
        the run's time (ships and exploiters) and the time left."""

        plan = self._plan()
        ships = list(plan.ships)
        done = sum(self._done()[ship] for ship in ships)
        wanted = sum(plan.target(ship, self.progress[ship].iteration) for ship in ships)
        found = self._estimates(plan)
        remaining = sum(self.ship_remaining(ship, found[ship]) for ship in ships)
        if plan.exploiters and ships:
            remaining += self.exploiter_remaining(plan)
        times = [self.ship_time(ship) for ship in SHIP_TYPE_CATALOG_ORDER]
        shown = [value for value in times if value is not None]
        exploiter = self.exploiter_time()
        return {
            "iterations": f"{done}/{wanted}",
            "time": format_clock(sum(shown) + (exploiter or 0.0)) if self.schedule.starts else "",
            "remaining": format_clock(remaining) if ships else "-",
        }

    def _estimates(self, plan):
        return estimates(
            self.progress, {ship: plan.target(ship, self.progress[ship].iteration) for ship in plan.ships}
        )

    # ----- drawing --------------------------------------------------------

    def _text_top(self, font, rect):
        """Where text in ``font`` goes so its capitals sit in the middle of
        ``rect``: the line's box has room below for descenders, so
        centring the box puts the letters high."""

        cached = self._baselines.get(id(font))
        if cached is None:
            cap = font.metrics("H")[0][3]
            cached = self._baselines[id(font)] = font.get_ascent() - cap / 2
        return int(round(rect.centery - cached))

    def _text(self, text, column, row, color=ui.WHITE, *, through=None):
        """``text`` in ``column`` of ``row``, in the table's font: left-
        aligned, or right-aligned in the clock columns; iteration counts
        line up on their slash. Text wider than its cell is drawn smaller.
        ``through`` is the last column the text may run over."""

        if column == "iterations":
            self._count(text, row, color)
            return
        room = self.right_edges[through or column] - self.columns[column]
        font = self._fitting(lambda font: _advance(font, text) <= room)
        left = self.right_edges[column] - _advance(font, text) if column in RIGHT_ALIGNED else self.columns[column]
        self._blit(font, text, left, row, color)

    def _count(self, text, row, color):
        """An iteration count, ``done/wanted`` or ``done``, with its slash
        in the column's place: smaller if its digits overflow their room."""

        before, slash, after = text.partition("/")
        after = slash + after
        room_before = self.slash_x - self.columns["iterations"]
        room_after = self.right_edges["iterations"] - self.slash_x
        font = self._fitting(lambda font: _advance(font, before) <= room_before and _advance(font, after) <= room_after)
        self._blit(font, before, self.slash_x - _advance(font, before), row, color)
        if after:
            self._blit(font, after, self.slash_x, row, color)

    def _fitting(self, fits):
        """The table's font, or the largest smaller size that ``fits``."""

        size = self.table_size
        while size > SMALLEST_TABLE_FONT and not fits(ui.monospace_font(size, bold=True)):
            size -= 1
        return ui.monospace_font(size, bold=True)

    def _blit(self, font, text, left, row, color):
        self.screen.blit(font.render(text, True, color), (left, self._text_top(font, row)))

    def _draw_box(self, box, state, enabled=True):
        """A tick box: ``state`` True, False or None (some ticked)."""

        pygame.draw.rect(self.screen, ui.WHITE if enabled else ui.GREY, box, 2)
        if state is True:
            pygame.draw.rect(self.screen, ui.BRIGHT_GREEN if enabled else ui.GREY, box.inflate(-8, -8))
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

    def _draw_delete(self, rect, hovered):
        if hovered:
            pygame.draw.rect(self.screen, (90, 0, 0), rect, border_radius=3)
        inset = rect.inflate(-8, -8)
        color = (255, 90, 90) if hovered else ui.RED
        pygame.draw.line(self.screen, color, inset.topleft, inset.bottomright, 3)
        pygame.draw.line(self.screen, color, inset.bottomleft, inset.topright, 3)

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
        mouse = pygame.mouse.get_pos() if self.dialog is None else (-1, -1)
        editable = not self.locked
        self._update_enabled()
        plan = self._plan()
        found = self._estimates(plan)
        self._shade(self._row_rect(-1), HEADER_BAND)
        for column, text in HEADERS:
            self._blit(self.table_font, text, self._header_rect(column).x, self._row_rect(-1), HEADING_COLOR)
        ticked = sum(self.included.values())
        self._draw_box(
            self._check_all_rect(), True if ticked == len(self.included) else (False if not ticked else None), editable
        )
        tooltip = None
        turn = 0
        for index, ship in enumerate(self.order):
            row = self._row_rect(index)
            self._shade(row, DRAGGED_BAND if ship == self.dragging else ROW_BANDS[index % 2])
            if editable:
                handle = self._handle_rect(index)
                self._draw_handle(handle, handle.collidepoint(mouse) or ship == self.dragging)
                if self.trained.get(ship):
                    delete = self._delete_rect(index)
                    self._draw_delete(delete, delete.collidepoint(mouse))
            self._draw_box(self._check_rect(index), bool(self.included[ship]), editable)
            if self.included[ship]:
                turn += 1
            self._text(f"{turn}. {ship}" if self.included[ship] else ship, "ship", row)
            label, color = self._state_label(ship)
            self._text(label, "state", row, color)
            progress = self.progress[ship]
            iterations = self._iterations_label(ship)
            if iterations is not None:
                self._text(iterations, "iterations", row, ui.WHITE if ship in plan.ships else ui.LIGHT_GREY)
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
                        tooltip = (details, self._cell_rect(index, "pace"), 560)
            spent = self.ship_time(ship)
            if spent is not None:
                self._text(format_clock(spent), "time", row)
            if ship in plan.ships:
                left = self.ship_remaining(ship, found[ship])
                self._text(format_clock(left) if left > 0 else "-", "remaining", row, ui.LIGHT_GREY)
            if self.locked and self._check_rect(index).inflate(8, 4).collidepoint(mouse):
                tooltip = (LOCKED_TOOLTIP, self._check_rect(index), 420)
        tooltip = self._draw_exploiter_row(plan, mouse, editable) or tooltip
        totals_row = self._totals_rect()
        self._shade(totals_row, HEADER_BAND)
        self._text("Total", "ship", totals_row, HEADING_COLOR)
        for column, text in self._totals().items():
            self._text(text, column, totals_row, HEADING_COLOR)
        self._draw_status(mouse)
        self.turn_slider.draw(self.screen, self.font)
        self.run_slider.draw(self.screen, self.font)
        if self.running:
            self.start_button.text = "Pausing..." if self.process.pausing else "Pause"
        else:
            self.start_button.text = "Start"
        for button in (self.clear_button, self.delete_all_button, self.start_button, self.back_button):
            button.draw(self.screen, self.font, mouse)
        if self.locked:
            for slider in (self.turn_slider, self.run_slider):
                if slider.rect.collidepoint(mouse):
                    tooltip = (LOCKED_TOOLTIP, slider.rect, 420)
        if tooltip is not None:
            ui.draw_tooltip(self.screen, self.small, tooltip[0], mouse, tooltip[1], max_width=tooltip[2])
        for column, text in HEADER_TOOLTIPS.items():
            anchor = self._header_rect(column)
            if anchor.collidepoint(mouse):
                ui.draw_tooltip(self.screen, self.small, text, mouse, anchor)
        if self.status_rect.collidepoint(mouse):
            ui.draw_tooltip(
                self.screen, self.small, STATUS_TOOLTIP.format(path=log_path(schedule_path())),
                mouse, self.status_rect, max_width=640,
            )
        if self.dialog is not None:
            self.dialog.draw(self.screen)
        pygame.display.flip()

    def _draw_exploiter_row(self, plan, mouse, editable):
        """The exploiters' row, in its own colours, with its own statistics
        where the ships' checks go; returns a tooltip to show, if any."""

        row = self._exploiter_rect()
        self._shade(row, EXPLOITER_BAND)
        self._draw_box(self._exploiter_check_rect(), bool(self.exploiters), editable)
        (name, color), (state, state_color), iterations = self._exploiter_labels()
        self._text(name, "ship", row, color)
        self._text(state, "state", row, state_color)
        if iterations is not None:
            self._text(iterations, "iterations", row, color)
        if self.exploiter_check is not None:
            ship, check = self.exploiter_check
            found, found_color, weakest = exploiter_found(check)
            self._text(f"{found} ({ship})", "harm", row, found_color, through="panel")
            if weakest:
                self._text(weakest, "pace", row, color)
        spent = self.exploiter_time()
        if spent is not None:
            self._text(format_clock(spent), "time", row, color)
        if plan.exploiters and plan.ships:
            left = self.exploiter_remaining(plan)
            self._text(format_clock(left) if left > 0 else "-", "remaining", row, ui.LIGHT_GREY)
        if self.locked and self._exploiter_check_rect().inflate(8, 4).collidepoint(mouse):
            return LOCKED_TOOLTIP, self._exploiter_check_rect(), 420
        described = pygame.Rect(self.columns["ship"], row.y, self.columns["time"] - self.columns["ship"], row.height)
        if described.collidepoint(mouse):
            return EXPLOITER_TOOLTIP, described, 560
        return None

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
