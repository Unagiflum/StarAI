"""The training screen (spec D7): schedule runs of pilot training.

Start begins a run: each checked ship gets the run's iterations more, in
turns of a few iterations, in numbered order; exploiters train in phases
between rounds (spec D8). Training runs in its own process and uses the
whole CPU; Pause stops it in about a second and frees the CPU, dropping the
step under way (its time isn't counted), which is flown again on resuming.
Back leaves training running, to play its pilots meanwhile: the game's
training session (``session``) holds it, and all screens show a cue
while it runs. Quitting the game pauses it.
While a run is under way (running or paused) its ships and settings are
fixed: Clear Schedule ends it. Only its length can change, down to the
round after the one under way (``Schedule.shortest_run``), and the top
of the Run Iterations slider makes it endless. The slider always moves in
whole turns. The schedule and every ship's
progress survive closing the game. The training log is a file
(``pilot_training.log``); the screen shows its latest line, in a box
that opens the log when clicked.

The row training now has a yellow border; checked rows are white and
unchecked rows grey. Each ship's two result buttons open history charts.
Text and dots shade from white towards green or red by the central value.
Only the exploiter's check requires a clear margin for colour.
Red marks a fleeing pace. A fight
control's label is red when its setting may not train usefully: fights
shorter than the checks', or a pace limit that never ends before the fight.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import math
import os
import time

import pygame

import src.const as const
from src.frame_timing import PresentationClock
from src.Menus import pilot_exploiters, pilot_pacing
from src.Menus.pilot_pacing import DAMAGE_UNIT, PACE_PAST_FIGHT_WARNING, draw_box
from src.training.contracts import SHIP_TYPE_CATALOG_ORDER
from src.training.ppo import pilot_files
from src.training.ppo.display import damage
from src.training.ppo.damage_rewards import DamageRewards
from src.training.ppo.pace import PaceRule
from src.training.ppo import service as training_service
from src.training.ppo import session as training_session
from src.training.ppo.schedule import (
    EXPLOITER,
    ExploiterSettings,
    FIGHT_SECONDS_RANGE,
    FIGHT_SECONDS_STEP,
    fight_seconds,
    MAIN,
    RUN_ITERATIONS_RANGE,
    panel_interval,
    TURN_ITERATIONS_RANGE,
    Estimate,
    estimates,
    endless_exploiter_share,
    exploiter_estimate,
    format_clock,
    load_schedule,
    log_path,
    read_progress,
    save_schedule,
    schedule_lock,
    schedule_path,
    update_schedule,
    whole_turns,
)
from src.UI import loading_screen, menu_keys, menu_pointer, ui, ui_button, ui_slider
from src.UI.window_focus import WindowFocus
from src.UI.confirm_dialog import ConfirmDialog
from src.UI.history_chart import HistoryChart
from src.UI.match_dialog import exit_menu
from src.UI.training_cue import draw_training_cue


TITLE = "Train AI Pilots"
PROGRESS_REFRESH_SECONDS = 5.0
HEADING_COLOR = (255, 255, 0)
HEADER_BAND = (0, 0, 0, 170)
COLUMN_SEPARATOR = (57, 69, 91)
SORT_BUTTON_COLORS = ((35, 43, 65), (61, 76, 110))
SORT_BORDER = (96, 112, 145)
SCHEDULE_BORDER = (166, 158, 86)
SCHEDULE_ICON_DIM = (171, 175, 155)
PAUSE_COLORS = ((255, 210, 30), (255, 235, 92))
ROW_BANDS = ((40, 40, 60, 150), (25, 25, 40, 150))
DRAGGED_BAND = (90, 90, 140, 200)
EXPLOITER_BAND = (70, 35, 80, 185)
# The exploiters' row's check, under headings it doesn't share.
EXPLOITER_STATS_BAND = (30, 12, 40, 215)
# Beside the State heading, while training runs, a bar of the step under
# way, like the loading bar the game starts with: rounded, edged in white,
# black inside and filled in its green. It is this many digits wide, so it
# reads as the heading's, not the column's.
STEP_BAR_BORDER = loading_screen.WHITE
STEP_BAR_BACK = loading_screen.BLACK
STEP_BAR_FILL = loading_screen.GREEN
STEP_BAR_INSET = 1
STEP_BAR_DIGITS = 10
# The row training now is outlined in the headings' yellow; unchecked rows are grey.
ACTIVE_BORDER = HEADING_COLOR
ACTIVE_BORDER_WIDTH = 2
INACTIVE_COLOR = ui.GREY
# The training log's latest line, a box that opens the log.
STATUS_BAND = (0, 0, 0, 170)
STATUS_BAND_HI = (0, 0, 0, 240)
DELETE_ALL_COLORS = ((150, 60, 0, 75), (150, 60, 0, 255))
BACK_COLORS = ((40, 85, 200, 75), (40, 85, 200, 255))
DAMAGE_MARKER = (70, 155, 255)
# The widest time the clock columns make room for, right-aligned.
WIDEST_TIME = "9999:59:59"
# The run slider's longest run, but for a run under way already longer;
# one turn past it, its top stop is a run without an end.
RUN_ITERATIONS_MOST = RUN_ITERATIONS_RANGE[1]
ENDLESS_LABEL = "Endless"
# Wheeling the run slider during a run changes the run once the wheel has
# been still this long, not at every notch.
RUN_WHEEL_SECONDS = 0.5
HARM_SEPARATOR = " | "
HARM_HEADING = "Damage | vs. Coded"
HEADERS = (
    ("ship", "Ship"), ("state", "State"), ("run", "Run Iterations"), ("iterations", "Ship Iterations"),
    ("dealt", HARM_HEADING), ("panel", "Net vs. Pool"), ("pace", "Pace"),
    ("time", "Time"), ("remaining", "Remaining"),
)
RIGHT_ALIGNED = ("time", "remaining")
SORTABLE = ("ship", "dealt", "difference", "panel", "pace", "time", "remaining")
# The table is in a monospaced font, so numbers keep their places as they
# change. These are the widest entries each column makes room for (the
# headings and ship names besides); the font is the largest that fits them
# and the rows. Numeric columns shrink as a unit on overflow.
EXPLOITER_SUFFIX = " 30/30 Simulating"
WIDEST_ENTRIES = {
    "state": ("Checking 9999/9999", "Simulating 300/300", "And." + EXPLOITER_SUFFIX),
    "run": ("99999/99999",),
    "iterations": ("99999/99999",),
    "dealt": ("99.99 | -99.99",),
    "panel": ("-9.99",),
    "pace": ("99.9s (99.9)",),
    "time": (WIDEST_TIME,),
    "remaining": (WIDEST_TIME,),
}
# The exploiter check spans both results and Pace.
WIDEST_FOUND = "{ship}: -9.99 ±9.99, best vs {ship} -9.99"
# Turn numbers are right-aligned, so the ships' names line up; unchecked ships,
# without one, keep its room.
TURN_DIGITS = len(str(len(SHIP_TYPE_CATALOG_ORDER)))
TURN_PREFIX_WIDTH = TURN_DIGITS + 2  # Number, period and space.
SHIP_BUTTON_RADIUS = 5
# The columns of iteration counts: the run's, and the ships' all told.
COUNT_COLUMNS = ("run", "iterations")
# The least room between columns, in characters.
COLUMN_GAP = 1.5
SMALLEST_TABLE_FONT = 6
# Headings that need explaining; the rest speak for themselves.
HEADER_TOOLTIPS = {
    "ship": "Numbers show training order.",
    "run": "Progress toward this run's target. The total includes exploiter training.",
    "iterations": (
        "The count carries over between runs. The target includes this run's iterations. "
        "Clear History resets the count and keeps the pilot."
    ),
    "dealt": (
        "The version with the highest mean damage dealt per deployment becomes the User-Trained pilot. "
        "All versions face the same opponents with the same random seeds.\n"
        f"{DAMAGE_UNIT}"
    ),
    "difference": (
        "The latest version's mean damage per deployment minus the coded pilot's mean on the same tests.\n"
        f"{DAMAGE_UNIT}"
    ),
    # {every}: the iterations between panels at the turn length set.
    "panel": (
        "Mean damage dealt minus damage taken per fight against the newer half of the pool of saved pilots. "
        "Measured on the first turn, every {every} iterations and on the last turn of a run.\n"
        f"{DAMAGE_UNIT}"
    ),
    "pace": (
        "In 90% of test fights, the pilot went no longer than this without pressuring the opponent. "
        "The time in parentheses is the coded pilot's 90th percentile."
    ),
}
FIGHT_LENGTH_TOOLTIP = "Time limit per training or evaluation fight. Final tests allow twice as long."
TURN_TOOLTIP = "Iterations per ship before evaluating its pilot and moving to the next ship."
RUN_TOOLTIP = "Training iterations per ship, in whole turns. Endless runs have no iteration target."

SHIP_LOCKED_TOOLTIP = "Numbers show training order. Sorting only changes the view."
EXPLOITER_TOOLTIP_FORMAT = (
    "Each ship's exploiter trains for {iterations} iterations to find weaknesses in current pilots, "
    "then joins the opponent pool. Phases start after {first} main iterations per ship, then every {interval}, "
    "rounded up to whole turns. Waiting counts iterations left across all ships until the next phase."
)
EXPLOITER_TOOLTIP = EXPLOITER_TOOLTIP_FORMAT.format(**vars(ExploiterSettings()))
FOUND_TOOLTIP = (
    "The latest exploiter's gain over the coded pilot in mean net damage per fight "
    "(± 95% margin of error). Best shows the opponent with the largest gain.\n"
    f"{DAMAGE_UNIT}"
)
LOCKED_TOOLTIP = "Locked until the run finishes or you clear the schedule."
# The run's length can change while it is under way.
RUN_LENGTH_TOOLTIP = "This run must include at least {shortest} iterations per ship, in whole turns."
# A clear exploiter result starts halfway to its full colour.
RESULT_CLEAR_SHARE = 0.5
STATUS_PLACEHOLDER = "The training log's latest line shows here."
# A ship's results chart their history (``HistoryChart``): the columns, the
# chart's title and its notes.
CHARTED = ("dealt", "panel")
CHART_VALUE_LABEL = {"dealt": "Damage per deployment", "panel": "Net damage per fight"}
CHART_NOTES = {
    "dealt": "Mean damage dealt per deployment. Bars show 95% margins.",
    "panel": "Mean net damage per fight against the newer half of the pool. Opponents change as training progresses.",
}
CHART_OLDER = {
    "dealt": "{count} earlier check{s} omitted due to different scoring rules or fight lengths.",
    "panel": "{count} earlier panel{s} omitted due to different scoring rules or fight lengths.",
}
# A result with a history is a black button, so its coloured result reads
# clearly, with a light grey border that turns white under the mouse.
CHART_CELL_COLORS = (ui.BLACK, ui.BLACK)
CHART_CELL_BORDERS = (ui.LIGHT_GREY, ui.WHITE)
# Read from the end of the log for its latest line.
LOG_TAIL_BYTES = 4096


def _background():
    return ui.load_background(const.MENU_BG_PATH, const.SCREEN_WIDTH, const.SCREEN_HEIGHT)


def sorted_ships(order, values, *, reverse=False):
    """Sort one group stably, with blanks last in either direction."""

    def key(ship):
        value = values[ship]
        # Rounded scores retain the displayed sign, but -0.0 compares equal to +0.0.
        return value, math.copysign(1, value) if value == 0 else 0

    known = [ship for ship in order if ship in values]
    known.sort(key=key, reverse=reverse)
    known.extend(ship for ship in order if ship not in values)
    return known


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
        lines.append("Average of each fight's longest gap in pressure, trainee (coded)")
        for row in progress.pace_longest:
            name, mine = row[0], float(row[1])
            theirs = row[2] if len(row) > 2 else None
            shown = "-" if theirs is None else f"{float(theirs):.1f}"
            lines.append(f"  {name} {mine:.1f}s ({shown})")
    limit = progress.pace_limit
    if limit is None:
        if lines:
            lines.append("Pace limit off")
        return "\n".join(lines)
    if progress.pace_quieter:
        lines.append(f"Fights with over {float(limit):.0f} s without pressure, trainee (coded)")
        for row in progress.pace_quieter:
            name, mine, theirs, count = row[0], row[1], row[2], row[3]
            lines.append(f"  {name} {mine}/{count} ({theirs})")
    return "\n".join(lines)


def latest_log_line(path) -> str | None:
    """The last line of the log at ``path``, or None if there is none."""

    try:
        with open(path, "rb") as file:
            file.seek(0, os.SEEK_END)
            file.seek(max(0, file.tell() - LOG_TAIL_BYTES))
            tail = file.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    lines = [line for line in tail.splitlines() if line.strip()]
    return lines[-1] if lines else None


def _ship_label(name, turn=None) -> str:
    number = f"{turn:>{TURN_DIGITS}}." if turn is not None else ""
    return f"{number:<{TURN_PREFIX_WIDTH}}{name}"


def _count_text(done, wanted) -> str:
    """An iteration count, ``done/wanted``, or ``done`` with no end."""

    return f"{done}" if wanted is None else f"{done}/{wanted}"


@lru_cache(maxsize=1)
def _damage_history(history: tuple) -> tuple:
    """Convert the open chart's means and optional margins once per history update."""
    return tuple((iteration, *map(damage, values)) for iteration, *values in history)


def _scores(progress):
    """The latest check and panel, with the paired gain beside the mean."""

    if progress.dealt_mean is not None:
        mean = damage(progress.dealt_mean)
        text = f"{mean:.2f}"
        difference = None
        if progress.dealt_difference is not None:
            difference = round(damage(progress.dealt_difference), 2)
            text += f"{HARM_SEPARATOR}{difference:+.2f}"
        yield "dealt", mean, text, difference
    if progress.panel.get("pool_newer") is not None:
        value = damage(progress.panel["pool_newer"])
        yield "panel", value, f"{value:+.2f}", None


def _advance(font, text) -> int:
    """How far ``text`` moves the pen: its glyphs' advances, without the
    last glyph's overhang, so right-aligned text never shifts as it changes."""

    return sum(metric[4] for metric in font.metrics(text) if metric)


def counted_down(estimate: Estimate, since: float) -> float:
    """``estimate`` less the ``since`` seconds the step under way has run,
    but never below what is left after that step: an estimate that runs
    over waits for the next phase."""

    return max(0.0, estimate.remaining - estimate.step, estimate.remaining - max(0.0, since))


def result_color(value, half=None, *, full) -> tuple | None:
    """Shade by magnitude up to ``full``. Only the exploiter passes a
    margin to suppress inconclusive results and emphasise clear ones."""

    value = float(value)
    if full <= 0 or value == 0 or (half is not None and abs(value) <= abs(float(half))):
        return None
    target = ui.BRIGHT_GREEN if value > 0 else ui.RED
    share = math.sqrt(min(1.0, abs(value) / full))
    if half is not None:
        share = RESULT_CLEAR_SHARE + (1.0 - RESULT_CLEAR_SHARE) * share
    return tuple(round(white + (end - white) * share) for white, end in zip(ui.WHITE, target))


def score_color(value, full) -> tuple:
    """Shade a ship's number or chart dot at the displayed precision."""

    return result_color(round(value, 2), full=full) or ui.WHITE


def dealt_details(progress) -> str:
    def at(iteration):
        return f" (iteration {iteration})" if iteration is not None else ""

    selected = progress.checked_iteration is not None and progress.checked_iteration == progress.playable_iteration
    lines = []
    if progress.dealt_mean is not None:
        label = "Latest and selected" if selected else "Latest"
        latest = f"{label} {damage(progress.dealt_mean):.2f}{at(progress.checked_iteration)}"
        if progress.dealt_difference is not None:
            latest += f"  |  {damage(progress.dealt_difference):+.2f} vs. coded"
        lines.append(latest)
    if progress.coded_mean is not None:
        lines.append(f"Coded {damage(progress.coded_mean):.2f}")
    if not selected and progress.playable_mean is not None:
        lines.append(f"Selected {damage(progress.playable_mean):.2f}{at(progress.playable_iteration)}")
    lines.append("A deployment ends when the ship is lost for good or time runs out.")
    lines.append(DAMAGE_UNIT)
    return "\n".join(lines)


def exploiter_found(ship, check, largest) -> tuple[str, str, tuple | None, str]:
    """The exploiter row's line for ``ship``'s exploiter check, in three
    pieces, such as "ZoqFotPik: ", "+0.06 ±0.14" and ", best vs Earthling
    +1.42", with the result's colour when it is clear (``result_color``),
    else None."""

    difference = check.get("net_difference")
    if difference is None:
        return f"{ship}: ", "-", None, ""
    difference, half = damage(difference), damage(check.get("net_half_width") or 0.0)
    clear = result_color(difference, half, full=damage(largest)) if round(difference, 2) else None
    gains = check.get("by_opponent") if isinstance(check.get("by_opponent"), dict) else {}
    best = None
    for opponent, values in gains.items():
        try:
            gain = damage(values[0])
        except (TypeError, ValueError, IndexError):
            continue
        if best is None or gain > best[1]:
            best = opponent, gain
    after = "" if best is None else f", best vs {best[0]} {best[1]:+.2f}"
    return f"{ship}: ", f"{difference:+.2f} ±{half:.2f}", clear, after


@lru_cache(maxsize=2)
def _schedule_icon(ink):
    """Draw at 8× so the clock and arrow keep smooth edges at 26 × 14."""
    icon = pygame.Surface((26 * 8, 14 * 8), pygame.SRCALPHA)
    icon.fill((*ink, 0))
    # The rim and both hands share the same pivot at 10:10.
    center = (56, 56)
    pygame.draw.circle(icon, ink, center, 56, 12)
    for tip in ((33, 43), (83, 40)):
        pygame.draw.line(icon, ink, center, tip, 11)
        pygame.draw.circle(icon, ink, tip, 6)
    pygame.draw.circle(icon, ink, center, 7)

    # The last nine pixels hold the arrow. Straddle its axis with the tip.
    pygame.draw.rect(icon, ink, (165, 12, 14, 48))
    pygame.draw.polygon(icon, ink, ((136, 56), (207, 56), (172, 99), (171, 99)))
    return pygame.transform.smoothscale(icon, (26, 14))


@lru_cache(maxsize=2)
def _sort_triangles(width, height, ink):
    """Centre each scanline at 8× resolution, then mirror the finished icon."""
    large = pygame.Surface((width * 8, height * 8), pygame.SRCALPHA)
    large.fill((*ink, 0))
    middle = large.width // 2
    for y in range(large.height):
        half = round(middle * (y + 0.5) / large.height)
        large.fill(ink, (middle - half, y, 2 * half, 1))
    up = pygame.transform.smoothscale(large, (width, height))
    return up, pygame.transform.flip(up, False, True)


class TrainingScreen:
    def __init__(self, screen, menu_sound_manager=None, session=None):
        self.screen = screen
        self.session = session or training_session.current()
        # The screen shows how training stopped, so the cue needn't.
        self.session.failed = False
        self.sounds = menu_sound_manager
        self.background = _background()
        height = const.SCREEN_HEIGHT
        self.font = pygame.font.SysFont(None, int(0.024 * height))
        self.small = pygame.font.SysFont(None, int(0.022 * height))
        self.title_font_size = int(0.055 * height)
        self.schedule = load_schedule()
        self.included = {ship: ship in self.schedule.ships for ship in SHIP_TYPE_CATALOG_ORDER}
        self.order = self._schedule_order() if self.locked else sorted(self.included, key=str.lower)
        self.exploiters = self.schedule.exploiters
        self.endless = self.schedule.endless
        self.pace_off = not self.schedule.pace.on
        # The run length asked for, shown in whole turns of the length set:
        # kept as asked, so changing the turn length doesn't wear it down.
        self.run_wanted = int(self.schedule.run_iterations)
        # When the run slider was last wheeled during a run, until the run
        # takes its new length.
        self.run_wheeled_at = None
        self.progress = {}
        self.trained = {}
        self.history_buttons = {}
        self.focus = WindowFocus()
        self.exploiter_check = None
        self.progress_read_at = 0.0
        if not self.session.log_lines:
            latest = latest_log_line(log_path(schedule_path()))
            if latest:
                self.session.log(latest)
        self.finished = False
        self.dragging = None
        self.dialog = None
        # The history chart open, and its ship and column.
        self.chart = None
        self.charted = None
        self._baselines = {}
        self._build_controls()
        self._refresh_progress(force=True)

    # ----- layout ---------------------------------------------------------

    def _build_controls(self):
        width, height = const.SCREEN_WIDTH, const.SCREEN_HEIGHT
        self.table_left = int(0.035 * width)
        self.table_right = int(0.965 * width)
        scale = height / 960
        self.table_top = round(78 * scale)
        self.row_height = int(0.0275 * height)
        size = self.row_height - 6
        self.delete_left = self.table_right - size - 6
        pad = int(0.006 * width)
        self._lay_out_columns(self.table_left + int(0.043 * width), self.delete_left - pad)
        self.pace_marker = self._override_marker(ui.BRIGHT_GREEN)
        self.damage_marker = pygame.transform.flip(self._override_marker(DAMAGE_MARKER), False, True)
        self.columns["handle"] = self.table_left
        self.columns["check"] = self.table_left + int(0.017 * width)
        # The log is a one-row footer attached to Total.
        self.status_rect = self._totals_rect().move(0, self.row_height)
        self.status_font = ui.monospace_font(max(SMALLEST_TABLE_FONT, self.table_size - 2), bold=True)
        # The two rows share their outside edges and centre division.
        gap = int(0.0065 * width)
        half = (self.table_right - self.table_left - int(0.02 * width)) // 2
        right = self.table_right - half
        top = self.status_rect.bottom + round(12 * scale)
        row_gap = round(8 * scale)
        bottom_margin = round(24 * scale)
        strip_height = (height - bottom_margin - top - row_gap) // 2
        bottom = top + strip_height + row_gap

        def sliders(left, y, specs):
            # Distribute rounding across the row so the last edge always lines up.
            for i, (name, args, options) in enumerate(specs):
                x = i * (half + gap) // len(specs)
                end = (i + 1) * (half + gap) // len(specs) - gap
                slider = ui_slider.Slider(left + x, y, end - x, *args, height=strip_height, **options)
                setattr(self, name, slider)

        sliders(self.table_left, top, pilot_pacing.damage_specs(self.schedule.damage_rewards))
        sliders(right, top, pilot_pacing.slider_specs(self.schedule.pace))
        sliders(self.table_left, bottom, (
            ("fight_slider", (*FIGHT_SECONDS_RANGE, int(self.schedule.fight_seconds), "Fight Length"),
             dict(is_int=True, step=FIGHT_SECONDS_STEP, value_suffix=" s")),
            ("turn_slider", (*TURN_ITERATIONS_RANGE, self.schedule.turn_iterations, "Iterations per Turn"),
             dict(is_int=True)),
            # _fit_run_slider sets the top stop to Endless.
            ("run_slider", (RUN_ITERATIONS_RANGE[0], RUN_ITERATIONS_MOST + 10,
                            min(RUN_ITERATIONS_MOST, self.schedule.run_iterations), "Run Iterations"),
             dict(is_int=True, step=10, max_label=ENDLESS_LABEL)),
        ))
        # Leave extra space between Delete All and Start. The four buttons
        # share the remaining width in the ratio 5:4:4:4.
        short = (half - 4 * gap) * 4 // 17
        self.back_button = ui_button.Button(
            self.table_right - short, bottom, short, strip_height, "Back", self._back, *BACK_COLORS,
        )
        self.start_button = ui_button.Button(
            self.back_button.rect.x - gap - short, bottom, short, strip_height, "Start",
            self._start_or_pause, ui.OK_GREEN, ui.OK_GREEN_HI,
        )
        self.delete_all_button = ui_button.Button(
            self.start_button.rect.x - 2 * gap - short, bottom, short, strip_height,
            "Delete All", self._ask_delete_all, *DELETE_ALL_COLORS,
        )
        self.clear_button = ui_button.Button(
            right, bottom, self.delete_all_button.rect.x - gap - right, strip_height,
            "Clear Schedule", self._ask_clear, ui.MENU_BUTTON_COLOR, ui.MENU_BUTTON_COLOR_HI,
        )
        self.pace_off_box, self.pace_off_rect = pilot_pacing.off_rects(self.pace_slider, self.font)
        self._fit_run_slider()

    def _column_characters(self):
        """Each column fits its heading and widest expected entries. The
        exploiter check shares both result columns and Pace."""

        longest = max(SHIP_TYPE_CATALOG_ORDER, key=len)
        entries = {column: [text] for column, text in HEADERS}
        entries["ship"] += [_ship_label(longest), _ship_label("Exploiter"), "Total"]
        for column, texts in WIDEST_ENTRIES.items():
            entries[column] += [text.format(ship=longest) for text in texts]
        chars = {column: max(len(text) for text in texts) for column, texts in entries.items()}
        # Keep both override triangles clear of the longest ship name.
        chars["ship"] += 1
        # Leave room for the clear-history X beside the heading and counts.
        chars["iterations"] += 2
        # Leave a triangle on either side of the paired heading, keeping
        # the separator centred over the data. Remaining needs one too.
        chars["dealt"] = max(chars["dealt"], len(HARM_HEADING) + 3)
        chars["remaining"] = max(chars["remaining"], len("Remaining") + 2)
        needed = len(WIDEST_FOUND.format(ship=longest)) - chars["pace"] - 2 * COLUMN_GAP
        chars["dealt"] = chars["panel"] = max(chars["dealt"], chars["panel"], math.ceil(needed / 2))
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
        # Spend spare space on the full exploiter name before widening gaps.
        # Preserve the table font and minimum gaps on narrower screens.
        full = max(map(len, SHIP_TYPE_CATALOG_ORDER)) + len(EXPLOITER_SUFFIX)
        spare = max(0, math.floor((right - left) / advance - needed))
        chars["state"] = min(full, chars["state"] + spare)
        self.state_characters = chars["state"]
        self.history_width = 2 * advance
        gap = (right - left - sum(chars.values()) * advance) / (len(names) - 1)
        self.columns, self.right_edges = {}, {}
        x = float(left)
        for column in names:
            self.columns[column] = int(round(x))
            self.right_edges[column] = int(round(x + chars[column] * advance))
            x += chars[column] * advance + gap
        self.column_boundaries = {
            column: (self.right_edges[column] + self.columns[following]) // 2
            for column, following in zip(names, names[1:])
        }
        self.number_layout = {}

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

    def _clock_rect(self):
        ship = self._sort_button_rect("ship")
        left = self._check_all_rect().left
        return pygame.Rect(left, ship.top, ship.left - 4 - left, ship.height)

    def _exploiter_check_rect(self):
        return self._box(self._exploiter_rect())

    def _exploiter_button_rect(self):
        return self._ship_button_rect(len(SHIP_TYPE_CATALOG_ORDER))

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
        return self.session.running

    @property
    def pausing(self) -> bool:
        return self.session.pausing

    # The turn under way and the training's status, as the session read
    # them from its messages.

    @property
    def current(self):
        return self.session.current

    @property
    def turn_seconds(self) -> float:
        return self.session.turn_seconds

    @property
    def turn_began(self):
        return self.session.turn_began

    @property
    def status(self):
        return self.session.status

    @property
    def log_lines(self) -> list[str]:
        return self.session.log_lines

    @property
    def locked(self) -> bool:
        """A run is under way, running or paused: its ships and settings
        stay as they are until it is cleared."""

        return self.running or self.schedule.in_run

    def _schedule_order(self):
        scheduled = self.schedule.ships
        return [*scheduled, *sorted(self.included.keys() - set(scheduled), key=str.lower)]

    def _scheduled_ships(self):
        if self.locked:
            return list(self.schedule.ships)
        return [ship for ship in self.order if self.included[ship]]

    def _plan(self):
        """The schedule as it stands: the run under way, or the screen's
        checks and settings for the next run."""

        if self.locked:
            if self.schedule.in_run and self._run_held():
                # The length being moved to, until it is let go.
                return self._run_moved(self.schedule)
            return self.schedule
        return self._plan_settings().with_ships(self._scheduled_ships())

    def _run_iterations(self) -> int:
        """The run length asked for in whole turns of the turn length set,
        from one turn to the most that fit in ``RUN_ITERATIONS_MOST``."""

        turn = max(1, int(self.turn_slider.value))
        return max(turn, min(RUN_ITERATIONS_MOST // turn * turn, whole_turns(self.run_wanted, turn)))

    def _run_moved(self, schedule):
        """``schedule``'s run at the run slider's stop: endless at the top."""

        slider = self.run_slider
        if slider.value >= slider.max_val:
            return schedule.with_endless(True)
        return schedule.with_endless(False).with_run_length(int(slider.value))

    def _run_held(self) -> bool:
        """The run slider is being moved: dragged, or wheeled less than
        ``RUN_WHEEL_SECONDS`` ago."""

        if self.run_slider.dragging:
            return True
        return self.run_wheeled_at is not None and time.monotonic() - self.run_wheeled_at < RUN_WHEEL_SECONDS

    def _pace_rule(self) -> PaceRule:
        """The pace rule the pacing controls set."""

        return pilot_pacing.slider_rule(self.pace_slider, self.cost_slider, self.pace_off)

    def _apply_ship_settings(self, ship, pace, rewards):
        def updated(current, rule):
            overrides = dict(current)
            if rule is None:
                overrides.pop(ship, None)
            else:
                overrides[ship] = rule
            return overrides

        self.schedule = replace(
            self.schedule,
            pace_overrides=updated(self.schedule.pace_overrides, pace),
            damage_overrides=updated(self.schedule.damage_overrides, rewards),
        )
        self._save_schedule()

    def _apply_exploiter_settings(self, settings):
        self.schedule = replace(self.schedule, exploiter_settings=settings)
        self._save_schedule()

    def _save_schedule(self):
        self.schedule = self._plan()
        save_schedule(self.schedule)

    def _refresh_progress(self, force=False):
        now = time.time()
        if not force and now - self.progress_read_at < PROGRESS_REFRESH_SECONDS:
            return
        self.progress_read_at = now
        # A ship without a pilot of its own has done nothing yet: its
        # training starts with a copy of the baseline (spec D12).
        self.progress = {ship: read_progress(ship, const.MODELS_PATH) for ship in SHIP_TYPE_CATALOG_ORDER}
        self.trained = {ship: pilot_files.is_trained(const.MODELS_PATH, ship) for ship in SHIP_TYPE_CATALOG_ORDER}
        self.exploiter_check = pilot_files.latest_exploiter_check(const.MODELS_PATH)
        if self.running:
            self.schedule = load_schedule()

    def _iterations(self):
        return {ship: self.progress[ship].iteration for ship in SHIP_TYPE_CATALOG_ORDER}

    def _log(self, text):
        self.session.log(text)

    def _start_or_pause(self):
        if self.running:
            if self.session.pause():
                self._log("Pausing: giving up the fights under way and dropping the unsaved step...")
            return
        plan = self._plan()
        if not plan.in_run and not plan.ships:
            self._log("Check the ships to train first.")
            return
        try:
            pilot_files.check_training_files(plan, const.MODELS_PATH)
        except (RuntimeError, OSError, ValueError) as error:
            self._log(f"Cannot train. {error}")
            return
        if not plan.in_run:
            self._refresh_progress(force=True)
            self.schedule = plan.start_run(self._iterations())
            self.order = self._schedule_order()
            save_schedule(self.schedule)
        self.session.start(schedule_path(), const.DEFAULT_PILOTS_PATH, const.MODELS_PATH)
        self._log("Training started.")

    def _back(self):
        """Leave the screen. Training running carries on in the background,
        and saves the schedule itself; otherwise the screen saves its checks
        and settings."""

        if not self.running:
            self._save_schedule()
        self.finished = True

    def _poll(self):
        if self.session.process is None:
            return
        for message in self.session.poll():
            kind = message.get("kind")
            if kind == "turn":
                self.schedule = load_schedule()
            elif kind == "progress":
                self._refresh_progress(force=True)
        if self.session.process is None:
            # It has stopped: the schedule holds where it got to.
            self.session.failed = False
            self.schedule = load_schedule()
            if self.schedule.finished:
                # A temporary results sort mustn't set the next run's order.
                self.order = self._schedule_order()
            self._refresh_progress(force=True)

    # ----- deleting and clearing -----------------------------------------

    def _ask_clear(self):
        self.dialog = ConfirmDialog(
            self.screen.get_rect(),
            "Clear the schedule? Every ship is unchecked and the run's times go back to zero. "
            "Trained pilots and their iterations stay.",
            "Clear", self._clear, self.font,
        )

    def _clear(self):
        self.schedule = self._plan_settings().cleared()
        self.included = {ship: False for ship in self.included}
        self.order = self._schedule_order()
        save_schedule(self.schedule)
        self._log("Schedule cleared.")

    def _plan_settings(self):
        return replace(
            self.schedule,
            turn_iterations=int(self.turn_slider.value),
            run_iterations=self._run_iterations(),
            endless=bool(self.endless),
            exploiters=bool(self.exploiters),
            pace=self._pace_rule(),
            damage_rewards=DamageRewards(self.taken_slider.value, self.exponent_slider.value),
            fight_seconds=fight_seconds(self.fight_slider.value),
        )

    def _can_clear_history(self, ship):
        progress = self.progress[ship]
        return self.trained.get(ship) and progress.copied and (
            progress.iteration > 0 or progress.checked_iteration is not None
            or bool(progress.panel) or progress.seconds > 0
        )

    def _ask_clear_history(self, ship):
        progress = self.progress[ship]
        count = progress.iteration
        message = f"Clear {ship}'s training history? Reset the iteration count ({count}), statistics and graphs. "
        message += "The trained pilot stays."
        if progress.playable_mean is not None:
            message += " Its selected score starts the new graph at iteration 0."
        self.dialog = ConfirmDialog(
            self.screen.get_rect(), message,
            "Clear History", lambda: self._clear_histories((ship,)), self.font,
        )

    def _ask_clear_all_histories(self):
        ships = tuple(ship for ship in self.order if self._can_clear_history(ship))
        if not ships:
            return
        self.dialog = ConfirmDialog(
            self.screen.get_rect(),
            "Clear all training histories, including unchecked ships? "
            "Iteration counts, statistics and graphs will reset. All trained pilots stay. "
            "Each Damage graph keeps the selected score at iteration 0.",
            "Clear All Histories", lambda: self._clear_histories(ships), self.font,
        )

    def _clear_histories(self, ships):
        if self.locked:
            return
        cleared, failed = [], []
        try:
            with schedule_lock():
                schedule = load_schedule()
                if schedule.in_run:
                    self._log("Cannot clear history during a running or paused schedule.")
                    return
                original = schedule
                for ship in ships:
                    if not self._can_clear_history(ship):
                        continue
                    try:
                        pilot_files.clear_history(const.MODELS_PATH, ship)
                    except (OSError, ValueError) as error:
                        failed.append(ship)
                        self._log(f"Cannot clear {ship}'s history. {error}")
                        continue
                    cleared.append(ship)
                    schedule = schedule.without(ship)
                if schedule != original:
                    save_schedule(schedule)
                    self.schedule = schedule
        except (OSError, ValueError) as error:
            if cleared:
                self._log(f"Cleared history but couldn't reset last run times. {error}")
            else:
                self._log(f"Cannot clear history. {error}")
        else:
            if failed and len(ships) > 1:
                self._log(f"Cleared {len(cleared)} histories. Could not clear {', '.join(failed)}.")
            elif len(cleared) == 1:
                self._log(f"Cleared {cleared[0]}'s training history.")
            elif cleared:
                self._log(f"Cleared all {len(cleared)} training histories.")
        self._refresh_progress(force=True)

    def _ask_delete(self, ship):
        progress = self.progress[ship]
        iterations = progress.history_start + progress.iteration
        self.dialog = ConfirmDialog(
            self.screen.get_rect(),
            f"Delete the {ship}'s trained pilot? {iterations} lifetime iterations of training, its snapshots "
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
        self.run_slider.enabled = editable or self.schedule.in_run
        self._fit_run_slider()
        self.fight_slider.enabled = editable
        self.taken_slider.enabled = self.exponent_slider.enabled = editable
        self.pace_slider.enabled = editable and not self.pace_off
        self.cost_slider.enabled = editable and not self.pace_off
        self.pace_slider.label_color = ui.RED if self._pace_past_fight() else None
        self.clear_button.enabled = not self.running and bool(
            self._scheduled_ships() or self.schedule.starts
        )
        self.delete_all_button.enabled = not self.running and any(self.trained.values())
        button = self.start_button
        button.enabled = not self.pausing and (self.locked or any(self.included.values()))
        if self.running:
            button.text = "Pausing..." if self.pausing else "Pause"
            button.bg_color, button.hover_color = PAUSE_COLORS
            button.text_color = ui.BLACK
        else:
            button.text = "Resume" if self.schedule.in_run else "Start"
            button.bg_color, button.hover_color = ui.OK_GREEN, ui.OK_GREEN_HI
            button.text_color = ui.WHITE

    def _pace_past_fight(self) -> bool:
        """Whether the enabled pace limit leaves no time for a quiet cost."""

        plan = self._plan()
        return plan.pace.on and plan.pace.limit_seconds >= plan.fight_seconds

    def _fit_run_slider(self):
        """The run slider moves in whole turns, from one turn up, and one
        turn past its longest run is endless. While a run is under way it
        moves from the shortest the run can be, and shows the run's length,
        following the run but for a move under way; otherwise it shows the
        length asked for (``_run_iterations``)."""

        slider = self.run_slider
        if self.schedule.in_run:
            schedule = self.schedule
            turn = max(1, int(schedule.turn_iterations))
            longest = max(RUN_ITERATIONS_MOST // turn * turn, schedule.run_length, schedule.shortest_run)
            slider.max_val = longest + turn
            slider.floor = schedule.shortest_run
            if not self._run_held():
                slider.value = slider.max_val if schedule.endless else schedule.run_length
                # The next run starts from this one's length.
                self.run_wanted = schedule.run_length
                self.endless = schedule.endless
        else:
            turn = max(1, int(self.turn_slider.value))
            slider.max_val = RUN_ITERATIONS_MOST // turn * turn + turn
            slider.floor = None
            slider.value = slider.max_val if self.endless else self._run_iterations()
        slider.min_val = slider.step = turn
        slider.handle_x = slider.value_to_position(slider.value)

    def _change_run(self):
        """Once the run slider is let go at a new length (or the wheel is
        still), change the run under way to it, holding the schedule while
        the training process may be saving it too (``update_schedule``), and
        log the change."""

        if not self.schedule.in_run or self._run_held():
            return
        self.run_wheeled_at = None
        before = self.schedule
        moved = self._run_moved(before)
        if (moved.endless, moved.run_length) == (before.endless, before.run_length):
            return
        self.schedule = update_schedule(lambda schedule: self._run_moved(schedule) if schedule.in_run else schedule)
        self._fit_run_slider()
        after = self.schedule
        if after.in_run and (after.endless, after.run_length) != (before.endless, before.run_length):
            now = "endless" if after.endless else f"{after.run_length} iterations a ship"
            was = "endless" if before.endless else f"{before.run_length}"
            text = f"Run changed to {now} (was {was})."
            self._log(text)
            training_service.write_log(schedule_path(), text)

    def _control_rects(self):
        """Tab order and click targets. A ship keeps its identity across sorts."""
        rects = {}
        editable = not self.locked
        if editable:
            rects["check all"] = self._check_all_rect().inflate(8, 4)
        elif self.order != self._schedule_order():
            rects["schedule"] = self._clock_rect()
        for column in SORTABLE:
            rects["sort", column] = self._sort_button_rect(column)
        if self.history_buttons and editable:
            rects["clear histories"] = self._clear_all_histories_rect()
        for index, ship in enumerate(self.order):
            if editable:
                rects["check", ship] = self._check_rect(index).inflate(8, 4)
                rects["settings", ship] = self._ship_button_rect(index)
                if ship in self.history_buttons and self._can_clear_history(ship):
                    rects["clear", ship] = self.history_buttons[ship].move(
                        0, self._row_rect(index).y - self.history_buttons[ship].y)
            for column in CHARTED:
                if self._history(ship, column):
                    rects[column, ship] = self._result_rect(index, column)
            if editable and self.trained.get(ship):
                rects["delete", ship] = self._delete_rect(index)
        if editable:
            rects["exploiters"] = self._exploiter_check_rect().inflate(8, 4)
        rects["exploiter settings"] = self._exploiter_button_rect()
        rects["log"] = self.status_rect
        for slider in self._sliders():
            if slider is self.pace_slider and editable:
                rects["pace off"] = self.pace_off_rect
            if slider.enabled:
                rects[slider] = slider.rect
        for button in (self.clear_button, self.delete_all_button, self.start_button, self.back_button):
            if button.enabled:
                rects[button] = button.rect
        return rects

    def handle_event(self, event):
        if exit_menu(event, self.screen, self.sounds, direct_mouse=True):
            return
        if self.dialog is not None:
            self.dialog.handle_event(event, self.sounds)
            if self.dialog is not None and self.dialog.closed:
                self.dialog = None
            return
        if self.chart is not None:
            self.chart.handle_event(event, self.sounds)
            if self.chart.closed:
                self.chart = self.charted = None
            return
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            self._back()
            return
        editable = not self.locked
        if not editable or event.type == pygame.WINDOWFOCUSLOST:
            self.dragging = None
        self._update_enabled()
        asked = self.run_slider.value
        target = None
        if event.type == pygame.KEYDOWN or event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            target = self.focus.handle(event, self._control_rects(), self.sounds)
        for slider in self._sliders():
            slider.handle_event(event, self.sounds)
        if self.run_slider.value != asked:
            if not self.schedule.in_run:
                self.endless = self.run_slider.value >= self.run_slider.max_val
                if not self.endless:
                    self.run_wanted = int(self.run_slider.value)
            elif event.type == pygame.MOUSEWHEEL or event.type == pygame.MOUSEBUTTONDOWN and event.button in (4, 5):
                self.run_wheeled_at = time.monotonic()
        self._change_run()
        if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = None
        elif event.type == pygame.MOUSEMOTION and self.dragging is not None:
            self.order = moved(self.order, self.dragging, self._index_at(event.pos[1]))
        elif target is not None and not isinstance(target, ui_slider.Slider):
            self._activate(target)
        elif editable and event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for index, ship in enumerate(self.order):
                if self._handle_rect(index).collidepoint(event.pos):
                    self.dragging = ship
                    break

    def _activate(self, target):
        if isinstance(target, ui_button.Button):
            if self.sounds:
                self.sounds.play_sound(ui.SUCCESS_SOUND)
            target.callback()
        elif target == "log":
            self._open_log()
        elif target == "exploiter settings":
            if self.sounds:
                self.sounds.play_sound(ui.SUCCESS_SOUND)
            self.dialog = pilot_exploiters.ExploiterDialog(
                self.screen.get_rect(), self.font, self._plan, self._run_count, self._exploiter_time_share,
                None if self.locked else self._apply_exploiter_settings,
            )
        elif target == "schedule":
            if self.sounds:
                self.sounds.play_sound(ui.SUCCESS_SOUND)
            self.order = self._schedule_order()
        elif target == "clear histories":
            self._ask_clear_all_histories()
        elif target == "pace off":
            if self.sounds:
                self.sounds.play_sound(ui.SUCCESS_SOUND)
            self.pace_off = not self.pace_off
        elif target == "check all":
            everything = all(self.included.values())
            self.included = {ship: not everything for ship in self.included}
        elif target == "exploiters":
            if self.sounds:
                self.sounds.play_sound(ui.SUCCESS_SOUND)
            self.exploiters = not self.exploiters
        else:
            action, name = target
            if self.sounds and (action == "sort" or action == "settings" or action in CHARTED):
                self.sounds.play_sound(ui.SUCCESS_SOUND)
            if action == "sort":
                self._sort_by(name)
            elif action in CHARTED:
                self._open_chart(name, action)
            elif action == "settings":
                self.dialog = pilot_pacing.ShipSettingsDialog(
                    self.screen.get_rect(), self.font, name, self._plan(), self._apply_ship_settings,
                )
            elif action == "check":
                self.included[name] = not self.included[name]
            elif action == "clear":
                self._ask_clear_history(name)
            elif action == "delete":
                self._ask_delete(name)

    def _history(self, ship, column) -> tuple:
        """``ship``'s results in ``column`` (``CHARTED``) under the current harm."""

        progress = self.progress.get(ship)
        if progress is None:
            return ()
        return progress.dealt_history if column == "dealt" else progress.panel_history

    def _result_rect(self, index, column):
        """The clickable area covers the whole result, including wide scores."""

        row = self._row_rect(index)
        advance = _advance(self.table_font, "0")
        pad = max(2, advance // 2)
        width = self.right_edges[column] - self.columns[column]
        return pygame.Rect(self.columns[column] - pad, row.y + 2, width + 2 * pad, row.height - 4)

    def _open_chart(self, ship, column):
        self.chart = HistoryChart(
            self.screen.get_rect(), f"{ship} — {dict(HEADERS)[column]}", self.font, self.small,
            value_label=CHART_VALUE_LABEL[column],
            signed=column != "dealt", unit_note=DAMAGE_UNIT,
        )
        self.charted = ship, column
        self._chart_data()

    def _chart_data(self):
        """The open chart's results, as they stand now."""

        if self.chart is None:
            return
        ship, column = self.charted
        progress = self.progress[ship]
        older = progress.older_panels if column == "panel" else progress.older_checks
        reference = progress.coded_mean if column == "dealt" else None
        note = CHART_NOTES[column]
        if older:
            note += "\n" + CHART_OLDER[column].format(count=older, s="" if older == 1 else "s")
        playable = None if column == "panel" else progress.playable_iteration
        points = _damage_history(self._history(ship, column))
        full = round(max((abs(point[1]) for point in points), default=0.0), 2)
        self.chart.color = lambda point: score_color(point[1], full)
        self.chart.set_data(
            points, note=note, playable=playable, iteration=progress.iteration,
            reference=damage(reference) if reference is not None else None,
        )

    def _draw_result_button(self, index, ship, column, mouse):
        """A result with a history is a button, whether training runs or
        not and its ship is checked or not: lit while the mouse is over it."""

        if not self._history(ship, column):
            return
        rect = self._result_rect(index, column)
        lit = int(rect.collidepoint(mouse))
        fill = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(fill, CHART_CELL_COLORS[lit], fill.get_rect(), border_radius=5)
        pygame.draw.rect(fill, CHART_CELL_BORDERS[lit], fill.get_rect(), 1, border_radius=5)
        self.screen.blit(fill, rect.topleft)

    def _sort_by(self, column):
        """Only clicks move rows. A score or clock tick can change the arrows."""

        _, keys = self._table_data(self._plan())
        values = keys[column]
        reverse = self._sorting(values) > 0
        ordered = sorted_ships(self.order, values, reverse=reverse)
        self.order = sorted(ordered, key=self.included.__getitem__, reverse=True)

    def _sorting(self, values):
        """Show both triangles for mixed order or indistinguishable directions."""

        # With ticks interleaved, the screen still shows one continuous
        # list. Once grouped, each section has its own ordering.
        count = sum(self.included.values())
        checked, unchecked = self.order[:count], self.order[count:]
        groups = (checked, unchecked) if all(self.included[s] for s in checked) else (self.order,)
        ascending = all(group == sorted_ships(group, values) for group in groups)
        descending = all(group == sorted_ships(group, values, reverse=True) for group in groups)
        return int(ascending) - int(descending)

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
        if current_role != role or (ship is not None and current_ship != ship):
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
            if self.status and self.status[1] == "Checking":
                # The final check follows the last saved iteration.
                return self.schedule.exploiter_settings.iterations
            if self.session.trained_iteration is not None:
                return self.session.trained_iteration
            if self.session.phase:
                return self.session.phase.iteration
            return self.schedule.exploiter_iteration
        if self.schedule.in_run and self.schedule.phase:
            return self.schedule.exploiter_iteration
        return None

    def _timed_plan(self, plan):
        # A turn's samples are committed to the schedule only when it ends.
        if self.running and self.session.timings is not None:
            return replace(plan, timings=self.session.timings)
        return plan

    def ship_remaining(self, ship, estimate) -> float:
        if self._live(MAIN, ship) is None or self.session.phase is None:
            return estimate.remaining
        return counted_down(estimate, time.time() - self.session.phase.started)

    def exploiter_remaining(self, plan) -> float:
        """The exploiters' time left; none to show in an endless run."""

        active = self.session.phase if self._live(EXPLOITER) is not None else None
        estimate = exploiter_estimate(self._timed_plan(plan), self.progress, active)
        if estimate is None:
            return 0.0
        if active is None:
            return estimate.remaining
        return counted_down(estimate, time.time() - active.started)

    def _exploiter_time_share(self, plan) -> float:
        """Share of the whole run, including time already spent in an active run."""

        if plan.endless:
            return endless_exploiter_share(self._timed_plan(plan), self.progress)
        found = self._estimates(plan)
        main = sum(self.ship_remaining(ship, estimate) for ship, estimate in found.items())
        extra = self.exploiter_remaining(plan)
        if plan.in_run:
            main += sum(self.ship_time(ship) or 0.0 for ship in plan.ships)
            extra += self.exploiter_time() or 0.0
        return extra / (main + extra) if main + extra else 0.0

    # ----- labels ---------------------------------------------------------

    def _header_rect(self, column):
        text = dict(HEADERS)[column]
        font = self.table_font
        width = _advance(font, text)
        row = self._row_rect(-1)
        if column in ("ship", "pace", "time", "remaining"):
            arrow, gap = self._sort_arrow_size()
            left = self._sort_button_rect(column).centerx - (width + arrow + gap) // 2
        elif column in CHARTED:
            left = (self.columns[column] + self.right_edges[column] - width) // 2
        else:
            left = self.columns[column]
        return pygame.Rect(left, self._text_top(font, row), width, font.get_height())

    def _sort_button_rect(self, column):
        """Two buttons share the Damage heading, divided at the printed bar."""

        if column == "ship":
            row = self._row_rect(-1)
            left = self.columns[column]
            return pygame.Rect(left, row.y + 2, self.right_edges[column] - left, row.height - 4)
        if column not in ("dealt", "difference"):
            return self._result_rect(-1, column)
        rect = self._result_rect(-1, "dealt")
        bar = self._header_rect("dealt").left + _advance(self.table_font, HARM_HEADING.split("|")[0])
        if column == "dealt":
            rect.width = bar - rect.left
        else:
            left = bar + _advance(self.table_font, "|")
            rect = pygame.Rect(left, rect.top, rect.right - left, rect.height)
        return rect

    def _sort_arrow_size(self) -> tuple[int, int]:
        cap = self.table_font.metrics("H")[0][3]
        return max(4, round(cap * 0.7)), max(2, round(cap * 0.3))

    def _pace_label(self, progress):
        """The pilot's pace P90 and the baseline's, padded so every row's
        decimal points line up, and the pilot's colour: red when it is over
        the ship's limit and quieter than the baseline, else None."""

        if progress.pace_p90 is None or progress.baseline_pace_p90 is None:
            return None
        pilot, baseline = float(progress.pace_p90), float(progress.baseline_pace_p90)
        limit = float(progress.pace_limit) if progress.pace_limit is not None else None
        fleeing = limit is not None and pilot > limit and pilot > baseline
        return f"{pilot:4.1f}s", f" {f'({baseline:.1f})':>6}", (ui.RED if fleeing else None)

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
                label = "Simulating"
            else:
                label = "Copying"
            return label, ui.WHITE
        if not self._in_plan(ship):
            return "-", INACTIVE_COLOR
        target = self.schedule.target(ship)
        if self.schedule.in_run and progress.copied and target is not None and progress.iteration >= target:
            return "Done", ui.WHITE
        if progress.stage == "waiting" or self.running or not self.schedule.in_run:
            return "Waiting", ui.WHITE
        return "Paused", ui.WHITE

    def _run_label(self, ship):
        """A scheduled ship's progress, including its opening partial turn."""

        plan = self._plan()
        if ship not in plan.ships:
            return None
        return _count_text(*self._run_count(plan, ship))

    def _run_count(self, plan, ship) -> tuple[int, int | None]:
        iteration = self.progress[ship].iteration
        start = plan.start_of(ship, iteration)
        done = max(0, self._trained_iterations(ship) - start)
        target = plan.target(ship, iteration)
        if target is None:
            return done, None
        length = target - start
        return min(length, done), length

    def _iterations_label(self, ship):
        progress = self.progress[ship]
        plan = self._plan()
        if ship in plan.ships:
            return _count_text(self._trained_iterations(ship), plan.target(ship, progress.iteration))
        if progress.stage == "waiting":
            return None
        return f"{progress.iteration}"

    def _exploiter_labels(self):
        """The exploiters' row: its name and colour, state, and iterations.
        Training, the state names the ship whose exploiter it is, with the
        iteration under way; waiting, it counts the ships' iterations
        before the next phase. Its Run Iterations count the run's exploiter
        iterations, every phase's; it has no Ship Iterations, as each
        exploiter starts afresh from its ship's pilot."""

        plan = self._plan()
        running = self._live(EXPLOITER) is not None
        color = ui.WHITE if running or plan.exploiters else INACTIVE_COLOR
        if running:
            state = self.current[0]
            phase = self.session.phase
            if phase and phase.name in ("Simulating", "Learning"):
                suffix = f" {phase.iteration + 1}/{plan.exploiter_settings.iterations} {phase.name}"
                # Keep at least three identifying letters and a period before
                # falling back to the usual text fitting for oversized counts.
                room = max(4, self.state_characters - len(suffix))
                state = fit_text(state, room, len, ellipsis=".") + suffix
            elif phase:
                state = phase.name
                if self.session.step:
                    done, total = self.session.step
                    state += f" {done}/{total}"
        elif not plan.exploiters:
            state = "-"
        elif self.schedule.in_run and self.schedule.phase:
            state = "Paused"
        else:
            left = plan.iterations_before_exploiters(self._done())
            if left is None and self.schedule.in_run:
                state = "Done"
            else:
                state = "Waiting" if left is None else f"Waiting ({left})"
        counts = self._exploiter_counts(plan)
        iterations = None if counts is None else _count_text(*counts)
        return ("Exploiter", color), (state, color), iterations

    def _exploiter_counts(self, plan) -> tuple[int, int | None] | None:
        """The exploiter iterations done and to train in the run (or the
        next run; None to train in an endless one), or None without
        exploiters. An exploiter skipped for want of a copy counts as done."""

        if not plan.exploiters or not plan.ships:
            return None
        done = self._exploiter_done()
        counting = plan.exploiter_paused(done) if done is not None and plan.in_run else plan
        if plan.endless:
            return counting.exploiter_iterations_trained(), None
        total = plan.exploiter_phases() * len(plan.ships) * plan.exploiter_settings.iterations
        return max(0, total - counting.exploiter_iterations_left()), total

    def _trained_iterations(self, ship):
        """``ship``'s iterations, counting none until its copy is made. The
        ship training now counts each update as it is made, not when it is
        saved: a turn's last is saved only after its check, and a pause
        during the check drops it again."""

        progress = self.progress[ship]
        saved = progress.iteration if progress.copied else 0
        if self.current == (ship, MAIN) and self.session.trained_iteration is not None:
            return max(saved, self.session.trained_iteration)
        return saved

    def _done(self):
        """Each ship's iterations, as ``_trained_iterations`` counts them."""

        return {ship: self._trained_iterations(ship) for ship in self.progress}

    def _totals(self):
        """The totals row: the run's iterations done and wanted, its ships'
        and exploiters'; its ships' iterations done and wanted, all told;
        the run's time (ships and exploiters) and the time left."""

        plan = self._plan()
        ships = list(plan.ships)
        counts = [self._run_count(plan, ship) for ship in ships]
        exploiters = self._exploiter_counts(plan)
        if exploiters is not None:
            counts.append(exploiters)
        endless = plan.endless
        run = _count_text(
            sum(done for done, _length in counts), None if endless else sum(length for _done, length in counts)
        )
        done = sum(self._trained_iterations(ship) for ship in ships)
        wanted = None if endless else sum(plan.target(ship, self.progress[ship].iteration) for ship in ships)
        found = self._estimates(plan)
        remaining = sum(self.ship_remaining(ship, found[ship]) for ship in ships if ship in found)
        if plan.exploiters and ships:
            remaining += self.exploiter_remaining(plan)
        times = [self.ship_time(ship) for ship in SHIP_TYPE_CATALOG_ORDER]
        shown = [value for value in times if value is not None]
        exploiter = self.exploiter_time()
        return {
            "run": run,
            "iterations": _count_text(done, wanted),
            "time": format_clock(sum(shown) + (exploiter or 0.0)) if self.schedule.starts else "",
            "remaining": format_clock(remaining) if ships and not endless else "-",
        }

    def _estimates(self, plan):
        """Each ship's time left; none in an endless run."""

        if plan.endless:
            return {}
        return estimates(
            self.progress, {ship: plan.target(ship, self.progress[ship].iteration) for ship in plan.ships},
            self._timed_plan(plan), self.session.phase if self._live(MAIN) is not None else None,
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

    def _fit_harm(self, first, second, room):
        """Keep the bar under the heading's bar and centre the signed
        values as a group under the comparison label."""

        mean, comparison = HARM_HEADING.split(HARM_SEPARATOR)
        heading = self._header_rect("dealt").left - self.columns["dealt"]
        bar = heading + _advance(self.table_font, mean + " ")
        second += max(0, (len(comparison) - second) // 2)

        def fits(font):
            digit = _advance(font, "0")
            return (first + 1) * digit <= bar and (second + 2) * digit <= room - bar

        font = self._fitting(fits)
        return font, bar - (first + 1) * _advance(font, "0"), second

    def _fit_numbers(self, column, entries):
        """Fit all rows including totals. Right-align each fixed-precision
        number separately so decimal places and separators line up."""

        separator = "/" if column in COUNT_COLUMNS else ""
        if column == "dealt":
            separator = HARM_SEPARATOR
        parts = {text: text.partition(separator) if separator else (text, "", "") for text in entries if text}
        first = max((len(before) for before, _, _ in parts.values()), default=0)
        second = max((len(after) for _, _, after in parts.values()), default=0)
        room = self.right_edges[column] - self.columns[column]
        if column == "iterations":
            room -= self.history_width
        join = separator if second else ""
        if join == "/" and (first + second + 3) * _advance(self.table_font, "0") <= room:
            join = " / "
        if column == "dealt":
            font, offset, second = self._fit_harm(first, second, room)
        else:
            characters = first + len(join) + second
            font = self._fitting(lambda font: characters * _advance(font, "0") <= room)
            width = characters * _advance(font, "0")
            offset = (room - width) // 2 if column in CHARTED else 0
        aligned = {
            text: before.rjust(first) + (join + after.rjust(second) if after else "")
            for text, (before, _, after) in parts.items()
        }
        self.number_layout[column] = font, offset, aligned

    def _text(self, text, column, row, color=ui.WHITE, *, through=None):
        left = self.columns[column]
        if column in self.number_layout:
            font, offset, aligned = self.number_layout[column]
            left += offset
            text = aligned.get(text, text)
        else:
            room = self.right_edges[through or column] - left
            font = self._fitting(lambda font: _advance(font, text) <= room)
        if column in RIGHT_ALIGNED:
            left = self.right_edges[column] - _advance(font, text)
        self._blit(font, text, left, row, color)

    def _pieces(self, pieces, column, through, row):
        """One line of ``(text, colour)`` pieces from ``column`` to the right
        edge of ``through``, drawn smaller if it is wider."""

        left = self.columns[column]
        if column == through and column in self.number_layout:
            font, offset, _aligned = self.number_layout[column]
            left += offset
        else:
            line = "".join(text for text, _color in pieces)
            room = self.right_edges[through] - left
            font = self._fitting(lambda font: _advance(font, line) <= room)
        for text, color in pieces:
            if text:
                self._blit(font, text, left, row, color)
                left += _advance(font, text)

    def _fitting(self, fits):
        """The table's font, or the largest smaller size that ``fits``."""

        size = self.table_size
        while size > SMALLEST_TABLE_FONT and not fits(ui.monospace_font(size, bold=True)):
            size -= 1
        return ui.monospace_font(size, bold=True)

    def _blit(self, font, text, left, row, color):
        self.screen.blit(font.render(text, True, color), (left, self._text_top(font, row)))

    def _draw_name_button(self, button, hovered, active):
        if not active:
            border = ui.LIGHT_GREY if hovered else INACTIVE_COLOR
            pygame.draw.rect(self.screen, border, button, 1, border_radius=SHIP_BUTTON_RADIUS)
            return
        fill = ui.MENU_BUTTON_COLOR_HI if hovered else ui.MENU_BUTTON_COLOR
        layer = pygame.Surface(button.size, pygame.SRCALPHA)
        pygame.draw.rect(layer, fill, layer.get_rect(), border_radius=SHIP_BUTTON_RADIUS)
        self.screen.blit(layer, button)

    def _ship_button_rect(self, index):
        rect = self._result_rect(index, "ship")
        prefix = TURN_PREFIX_WIDTH * _advance(self.table_font, "0")
        rect.x += prefix
        rect.width -= prefix
        return rect

    def _override_marker(self, color):
        """Keep the button's rounded top right corner and cut away the lower left half."""

        side = min(_advance(self.table_font, "0") + 3, self._ship_button_rect(0).height // 2)
        marker = pygame.Surface((side, side), pygame.SRCALPHA)
        pygame.draw.rect(marker, color, marker.get_rect(), border_top_right_radius=SHIP_BUTTON_RADIUS)
        pygame.draw.polygon(marker, (0, 0, 0, 0), [(0, 1), (0, side - 1), (side - 2, side - 1)])
        return marker

    def _heading_button(self, rect, mouse, *, disabled=False):
        hovered = not disabled and rect.collidepoint(mouse)
        pygame.draw.rect(self.screen, SORT_BUTTON_COLORS[hovered], rect, border_radius=2)
        border = SCHEDULE_BORDER if disabled else (ui.WHITE if hovered else SORT_BORDER)
        pygame.draw.rect(self.screen, border, rect, 1, border_radius=2)

    def _draw_clock(self, mouse):
        rect = self._clock_rect()
        disabled = self.order == self._schedule_order()
        self._heading_button(rect, mouse, disabled=disabled)
        icon = _schedule_icon(SCHEDULE_ICON_DIM if disabled else HEADING_COLOR)
        self.screen.blit(icon, icon.get_rect(center=rect.center))

    def _draw_sort_button(self, column, values, mouse):
        rect = self._sort_button_rect(column)
        self._heading_button(rect, mouse)
        width, gap = self._sort_arrow_size()
        label = self._header_rect("dealt" if column == "difference" else column)
        left = label.left - gap - width if column == "dealt" else label.right + gap
        middle = rect.centery
        cap = min(rect.height - 5, self.table_font.metrics("H")[0][3])
        sorting = self._sorting(values)
        if sorting:
            half = max(2, round(cap * 0.35))
            up, down = _sort_triangles(width, 2 * half + 1, HEADING_COLOR)
            self.screen.blit(up if sorting > 0 else down, (left, middle - half))
        else:
            height = 2 * max(1, round(cap * 0.2)) + 1
            up, down = _sort_triangles(width, height, (199, 204, 170))
            self.screen.blit(up, (left, middle - height))
            self.screen.blit(down, (left, middle + 1))

    def _draw_handle(self, rect, hovered):
        color = ui.WHITE if hovered else ui.GREY
        width = max(6, rect.width - 10)
        left = rect.centerx - width // 2
        for offset in (-4, 0, 4):
            y = rect.centery + offset
            pygame.draw.line(self.screen, color, (left, y), (left + width, y), 2)

    def _draw_delete(self, rect, hovered):
        pygame.draw.rect(self.screen, (144, 20, 24) if hovered else (77, 12, 17), rect, border_radius=4)
        pygame.draw.rect(self.screen, (255, 95, 95) if hovered else (202, 52, 58), rect, 1, border_radius=4)
        inset = rect.inflate(-2 * (rect.width // 5), -2 * (rect.height // 5))
        color = (255, 220, 220) if hovered else (255, 98, 98)
        weight = max(2, rect.width // 5)
        pygame.draw.line(self.screen, color, inset.topleft, inset.bottomright, weight)
        pygame.draw.line(self.screen, color, inset.bottomleft, inset.topright, weight)

    def _clear_all_histories_rect(self):
        row = self._row_rect(-1)
        return pygame.Rect(self._header_rect("iterations").right, row.y, self.history_width, row.height)

    def _draw_history_x(self, rect, mouse):
        color = (255, 103, 103) if rect.collidepoint(mouse) else (202, 92, 92)
        x, y = rect.center
        radius = max(2, rect.width // 4)
        pygame.draw.line(self.screen, color, (x - radius, y - radius), (x + radius, y + radius), 2)
        pygame.draw.line(self.screen, color, (x - radius, y + radius), (x + radius, y - radius), 2)

    def _draw_clear_history(self, ship, row, text, mouse):
        font, offset, aligned = self.number_layout["iterations"]
        left = self.columns["iterations"] + offset + _advance(font, aligned[text])
        rect = pygame.Rect(left, row.y, self.history_width, row.height)
        self.history_buttons[ship] = rect
        self._draw_history_x(rect, mouse)

    def _shade(self, row, color):
        shade = pygame.Surface(row.size, pygame.SRCALPHA)
        shade.fill(color)
        self.screen.blit(shade, row.topleft)

    def _draw_column_separators(self):
        """Leave the shared exploiter result uninterrupted."""

        stats = self._exploiter_stats_rect()
        bottom = self._totals_rect().bottom - 1
        for x in self.column_boundaries.values():
            if stats.left < x < stats.right:
                pygame.draw.line(self.screen, COLUMN_SEPARATOR, (x, self.table_top), (x, stats.top - 1))
                pygame.draw.line(self.screen, COLUMN_SEPARATOR, (x, stats.bottom), (x, bottom))
            else:
                pygame.draw.line(self.screen, COLUMN_SEPARATOR, (x, self.table_top), (x, bottom))

    def _table_data(self, plan):
        """Use the same readings and precision for sorting and drawing."""

        found = self._estimates(plan)
        rows = {}
        keys = {column: {} for column in SORTABLE}
        for ship in self.order:
            keys["ship"][ship] = ship.lower()
            values = {"run": self._run_label(ship), "iterations": self._iterations_label(ship)}
            spent = self.ship_time(ship)
            if spent is not None:
                values["time"] = format_clock(spent)
                keys["time"][ship] = max(0, int(spent))
            if ship in plan.ships:
                left = self.ship_remaining(ship, found[ship]) if ship in found else 0.0
                values["remaining"] = format_clock(left) if left > 0 else "-"
                if left > 0:
                    keys["remaining"][ship] = int(left)
            progress = self.progress[ship]
            scores = list(_scores(progress))
            for column, value, _, difference in scores:
                keys[column][ship] = round(value, 2)
                if difference is not None:
                    keys["difference"][ship] = difference
            pace = self._pace_label(progress)
            if pace is not None:
                keys["pace"][ship] = round(float(progress.pace_p90), 1)
            rows[ship] = values, scores, pace
        return rows, keys

    def _table_numbers(self, rows, totals):
        """Measure the same values we draw, including any unsaved iteration."""

        columns = {key: [] for key in (*COUNT_COLUMNS, *CHARTED, *RIGHT_ALIGNED)}
        for values, scores, _pace in rows.values():
            for key, text in values.items():
                columns[key].append(text)
            for key, _value, text, _difference in scores:
                columns[key].append(text)
        columns["run"].append(self._exploiter_labels()[2])
        for key, text in totals.items():
            columns[key].append(text)
        for key, entries in columns.items():
            self._fit_numbers(key, entries)

    def _simulation_label(self):
        native, scripted, python = self.session.coverage
        total = native + scripted + python
        if self.session.fallback:
            return "Python (fallback)", ui.RED
        if not total:
            return "C++ ready", ui.WHITE
        if native == total:
            return "C++ (100% native)", ui.BRIGHT_GREEN
        if python == total:
            return "Python (0% native)", HEADING_COLOR
        return f"Hybrid ({100 * native // total}% native)", HEADING_COLOR

    def _draw_backends(self, mouse):
        if not self.running or not self.session.device:
            return None
        label, color = self._simulation_label()
        line = self.font.get_linesize()
        top = self.table_top // 2 - line
        colon_right = self.table_left + self.font.size("Simulation:")[0]
        value_left = colon_right + self.font.size(" ")[0]

        def draw_line(title, value, value_color, y):
            heading = self.font.render(title, True, ui.WHITE)
            text = self.font.render(value, True, value_color)
            left = self.screen.blit(heading, (colon_right - heading.get_width(), y))
            right = self.screen.blit(text, (value_left, y))
            return left.union(right)

        rect = draw_line("Simulation:", label, color, top)
        device = self.session.device
        draw_line("Learning:", device, ui.BRIGHT_GREEN if device == "CUDA" else ui.WHITE, top + line)
        if rect.collidepoint(mouse):
            native, scripted, python = self.session.coverage
            detail = self.session.fallback or (
                f"{native} C++ fights, {scripted} C++ with Python decisions, {python} Python"
            )
            return detail, rect, 480
        return None

    def draw(self):
        if self.background:
            self.screen.blit(self.background, (0, 0))
        else:
            self.screen.fill(ui.BG_COLOR)
        ui.draw_title(self.screen, TITLE, self.title_font_size, int(0.045 * const.SCREEN_HEIGHT))
        mouse = pygame.mouse.get_pos() if self.dialog is None and self.chart is None else (-1, -1)
        editable = not self.locked
        self._update_enabled()
        plan = self._plan()
        numbers, keys = self._table_data(plan)
        totals = self._totals()
        self._table_numbers(numbers, totals)
        scales = {column: max(map(abs, keys[column].values()), default=0.0)
                  for column in (*CHARTED, "difference")}
        self._shade(self._row_rect(-1), HEADER_BAND)
        for column in SORTABLE:
            self._draw_sort_button(column, keys[column], mouse)
        for column, text in HEADERS:
            self._blit(self.table_font, text, self._header_rect(column).x, self._row_rect(-1), HEADING_COLOR)
        self._draw_step_bar()
        if editable:
            ticked = sum(self.included.values())
            all_checked = True if ticked == len(self.included) else (False if not ticked else None)
            draw_box(self.screen, self._check_all_rect(), all_checked, True)
        else:
            self._draw_clock(mouse)
        tooltip = self._draw_backends(mouse)
        self.history_buttons.clear()
        active_row = None
        turns = {ship: turn for turn, ship in enumerate(plan.ships, 1)}
        for index, ship in enumerate(self.order):
            row = self._row_rect(index)
            self._shade(row, DRAGGED_BAND if ship == self.dragging else ROW_BANDS[index % 2])
            if editable:
                handle = self._handle_rect(index)
                self._draw_handle(handle, handle.collidepoint(mouse) or ship == self.dragging)
                if self.trained.get(ship):
                    delete = self._delete_rect(index)
                    self._draw_delete(delete, delete.collidepoint(mouse))
                    if delete.collidepoint(mouse):
                        tooltip = ("Delete Pilot", delete, 420)
            draw_box(self.screen, self._check_rect(index), bool(self.included[ship]), editable)
            ticked = ship in turns
            color = ui.WHITE if ticked else INACTIVE_COLOR
            button = self._ship_button_rect(index)
            hovered = button.collidepoint(mouse)
            self._draw_name_button(button, hovered and editable, active=editable and ticked)
            if ship in plan.pace_overrides:
                self.screen.blit(self.pace_marker, self.pace_marker.get_rect(topright=button.topright))
            if ship in plan.damage_overrides:
                self.screen.blit(self.damage_marker, self.damage_marker.get_rect(bottomright=button.bottomright))
            if hovered:
                details = plan.damage_for(ship).describe() + "\n" + plan.pace_for(ship).describe()
                tooltip = (details, button, 420)
            name_color = color
            if editable and not ticked:
                name_color = ui.WHITE if hovered else ui.LIGHT_GREY
            self._text(_ship_label(ship, turns.get(ship)), "ship", row, name_color)
            self._text(self._state_label(ship)[0], "state", row, color)
            progress = self.progress[ship]
            values, scores, pace = numbers[ship]
            for column, text in values.items():
                if text is not None:
                    self._text(text, column, row, color)
            if editable and self._can_clear_history(ship):
                self._draw_clear_history(ship, row, values["iterations"], mouse)
                history = self.history_buttons[ship]
                if history.collidepoint(mouse):
                    tooltip = ("Clear History", history, 420)
            for column in CHARTED:
                self._draw_result_button(index, ship, column, mouse)
            for column, value, text, difference in scores:
                ink = self._result_ink(ship, column, score_color(value, scales[column]), color, ticked)
                if difference is not None:
                    _, _, aligned = self.number_layout[column]
                    mean, divider, gain = aligned[text].partition(HARM_SEPARATOR)
                    neutral = self._result_ink(ship, column, None, color, ticked)
                    shade = result_color(difference, full=scales["difference"])
                    gain_ink = self._result_ink(ship, column, shade, color, ticked)
                    self._pieces(((mean, ink), (divider, neutral), (gain, gain_ink)), column, column, row)
                else:
                    self._text(text, column, row, ink)
            if progress.dealt_mean is not None and self._result_rect(index, "dealt").collidepoint(mouse):
                tooltip = (dealt_details(progress), self._result_rect(index, "dealt"), 420)
            if pace is not None:
                pilot, baseline, fleeing = pace
                self._pieces(((pilot, self._valence(fleeing, color, ticked)), (baseline, color)), "pace", "pace", row)
                if self._cell_rect(index, "pace").collidepoint(mouse):
                    details = pace_details(progress)
                    if details:
                        tooltip = (details, self._cell_rect(index, "pace"), 560)
            if self._live(MAIN, ship) is not None:
                active_row = row
            if self.locked and self._check_rect(index).inflate(8, 4).collidepoint(mouse):
                tooltip = (LOCKED_TOOLTIP, self._check_rect(index), 420)
        if self.history_buttons:
            clear_all = self._clear_all_histories_rect()
            self._draw_history_x(clear_all, mouse)
            if clear_all.collidepoint(mouse):
                tooltip = ("Clear All Histories", clear_all, 420)
        tooltip = self._draw_exploiter_row(plan, mouse, editable) or tooltip
        totals_row = self._totals_rect()
        self._shade(totals_row, HEADER_BAND)
        self._text("Total", "ship", totals_row, HEADING_COLOR)
        for column, text in totals.items():
            self._text(text, column, totals_row, HEADING_COLOR)
        self._draw_column_separators()
        if self._live(EXPLOITER) is not None:
            active_row = self._exploiter_rect()
        if active_row is not None:
            self._outline(active_row)
        self._draw_status(mouse)
        for slider in self._sliders():
            slider.draw(self.screen, self.font, mouse)
        pilot_pacing.draw_off(self.screen, self.font, self.pace_off_box, self.pace_off, editable,
                              self.pace_off_rect.collidepoint(mouse))
        for button in (self.clear_button, self.delete_all_button, self.start_button, self.back_button):
            button.draw(self.screen, self.font, mouse)
        if self.chart is None and self.dialog is None:
            self.focus.draw(self.screen, self._control_rects(), mouse)
            if editable:
                for index in range(len(self.order)):
                    handle = self._handle_rect(index)
                    if handle.collidepoint(mouse):
                        menu_keys.draw_hover(self.screen, handle)
                        break
        if tooltip is not None:
            ui.draw_tooltip(self.screen, self.small, tooltip[0], mouse, tooltip[1], max_width=tooltip[2])
        # The strip's tooltips sit above it, clear of the sliders.
        strip_tooltip = self._strip_tooltip(mouse)
        if strip_tooltip is not None:
            text, anchor, width = strip_tooltip
            anchor = anchor.union(self.taken_slider.rect)
            ui.draw_tooltip(self.screen, self.small, text, mouse, anchor, max_width=width, above=True)
        for column, text in HEADER_TOOLTIPS.items():
            if column in SORTABLE:
                anchor = self._sort_button_rect(column)
            else:
                anchor = self._header_rect(column)
            if column == "ship" and not editable:
                text = SHIP_LOCKED_TOOLTIP
            elif column == "panel":
                text = self.panel_tooltip()
            if anchor.collidepoint(mouse):
                ui.draw_tooltip(self.screen, self.small, text, mouse, anchor)
        if self.status_rect.collidepoint(mouse):
            ui.draw_tooltip(self.screen, self.small, self.status_tooltip(), mouse, self.status_rect, max_width=640)
        if self.chart is not None:
            self._chart_data()
            self.chart.draw(self.screen)
        if self.dialog is not None:
            self.dialog.draw(self.screen)
        draw_training_cue(self.screen, session=self.session)
        pygame.display.flip()

    def _draw_exploiter_row(self, plan, mouse, editable):
        """The exploiters' row, in its own colours, with its own statistics
        where the ships' checks go; returns a tooltip to show, if any."""

        row = self._exploiter_rect()
        self._shade(row, EXPLOITER_BAND)
        stats = self._exploiter_stats_rect()
        self._shade(stats, EXPLOITER_STATS_BAND)
        draw_box(self.screen, self._exploiter_check_rect(), bool(self.exploiters), editable)
        (name, color), (state, _color), iterations = self._exploiter_labels()
        ticked = bool(plan.exploiters)
        button = self._exploiter_button_rect()
        hovered = button.collidepoint(mouse)
        self._draw_name_button(button, hovered and editable, active=editable and ticked)
        self._text(_ship_label(name), "ship", row, ui.WHITE if hovered and editable else color)
        self._text(state, "state", row, color)
        if iterations is not None:
            self._text(iterations, "run", row, color)
        if self.exploiter_check is not None:
            before, result, clear, after = exploiter_found(*self.exploiter_check)
            pieces = ((before, color), (result, self._valence(clear, color, ticked)), (after, color))
            self._pieces(pieces, "dealt", "pace", row)
        spent = self.exploiter_time()
        if spent is not None:
            self._text(format_clock(spent), "time", row, color)
        if plan.exploiters and plan.ships:
            left = self.exploiter_remaining(plan)
            self._text(format_clock(left) if left > 0 else "-", "remaining", row, color)
        if self.locked and self._exploiter_check_rect().inflate(8, 4).collidepoint(mouse):
            return LOCKED_TOOLTIP, self._exploiter_check_rect(), 420
        if stats.collidepoint(mouse):
            return FOUND_TOOLTIP, stats, 560
        described = pygame.Rect(self.columns["ship"], row.y, stats.left - self.columns["ship"], row.height)
        if described.collidepoint(mouse):
            return EXPLOITER_TOOLTIP_FORMAT.format(**vars(plan.exploiter_settings)), described, 560
        return None

    def _exploiter_stats_rect(self):
        """The exploiter's check spans both ship results and Pace."""

        row = self._exploiter_rect()
        left = self.column_boundaries["iterations"]
        right = self.column_boundaries["pace"]
        return pygame.Rect(left, row.y, right - left, row.height)

    def _sliders(self):
        return (self.taken_slider, self.exponent_slider, self.pace_slider, self.cost_slider,
                self.fight_slider, self.turn_slider, self.run_slider)

    def _strip_tooltip(self, mouse):
        """Keep each setting's meaning visible even when it is locked."""

        slider = next((s for s in self._sliders() if s.rect.collidepoint(mouse)), None)
        if slider is None:
            return None
        if slider is self.run_slider and self.schedule.in_run:
            return RUN_LENGTH_TOOLTIP.format(shortest=self.schedule.shortest_run), slider.rect, 420

        if slider is self.fight_slider:
            text = FIGHT_LENGTH_TOOLTIP
        elif slider in (self.turn_slider, self.run_slider):
            text = TURN_TOOLTIP if slider is self.turn_slider else RUN_TOOLTIP
        else:
            text = pilot_pacing.setting_tooltip(self, slider)
            if slider is self.pace_slider and self._pace_past_fight():
                text += "\n" + PACE_PAST_FIGHT_WARNING
        if self.locked:
            text += "\n" + LOCKED_TOOLTIP
        return text, slider.rect, 420

    def step_fraction(self) -> float | None:
        """Active fights, minibatches or copy rounds, for either role."""

        step = self.session.step if self.running else None
        if step is None:
            return None
        done, total = step
        return done / total

    def _step_bar_rect(self):
        """The step's bar: a digit's width after the State heading,
        ``STEP_BAR_DIGITS`` wide but no further than the column's end, and
        as tall as the heading's capitals."""

        heading = self._header_rect("state")
        digit = _advance(self.table_font, "0")
        left = heading.right + digit
        width = max(0, min(STEP_BAR_DIGITS * digit, self.right_edges["state"] - left))
        height = max(2 * STEP_BAR_INSET + 2, self.table_font.metrics("H")[0][3])
        centre = self._row_rect(-1).centery
        return pygame.Rect(left, centre - height // 2, width, height)

    def _draw_step_bar(self):
        fraction = self.step_fraction()
        rect = self._step_bar_rect()
        if fraction is None or rect.width <= 2 * STEP_BAR_INSET:
            return
        # Rounded as the loading bar is: a quarter of its height.
        radius = max(1, rect.height // 4)
        inner_radius = max(1, radius - STEP_BAR_INSET)
        pygame.draw.rect(self.screen, STEP_BAR_BORDER, rect, border_radius=radius)
        inner = rect.inflate(-2 * STEP_BAR_INSET, -2 * STEP_BAR_INSET)
        pygame.draw.rect(self.screen, STEP_BAR_BACK, inner, border_radius=inner_radius)
        filled = inner.copy()
        filled.width = round(inner.width * fraction)
        if filled.width:
            pygame.draw.rect(self.screen, STEP_BAR_FILL, filled, border_radius=inner_radius)

    def _outline(self, row):
        """The border of the row training now, inside it, so the rows above
        and below keep their bands."""

        pygame.draw.rect(self.screen, ACTIVE_BORDER, row, ACTIVE_BORDER_WIDTH)

    def panel_tooltip(self):
        """Net vs. Pool's heading tooltip, with the iterations between panels at
        the turn length set (the run's, while one is under way)."""

        return HEADER_TOOLTIPS["panel"].format(every=panel_interval(int(self.turn_slider.value)))

    def _result_ink(self, ship, column, clear, color, ticked):
        """A result's colour: on its chart button, always clickable, as on a
        checked row (``clear``, else white); otherwise ``_valence``."""

        if self._history(ship, column):
            return clear or ui.WHITE
        return self._valence(clear, color, ticked)

    @staticmethod
    def _valence(clear, color, ticked):
        """A result's colour: ``clear`` (``result_color``, when the result
        is clear) on a checked row, else the row's ``color``."""

        return clear if clear is not None and ticked else color

    def _status_line(self):
        return self.log_lines[-1] if self.log_lines else STATUS_PLACEHOLDER

    def _status_text(self):
        """The log's latest line, cut to fit its box, and the left padding."""

        pad = _advance(self.status_font, "0")
        width = self.status_rect.width - 2 * pad
        return fit_text(self._status_line(), width, lambda value: _advance(self.status_font, value)), pad

    def status_tooltip(self):
        """Show the log path and any text that did not fit in the box."""

        line = self._status_line()
        path = str(log_path(schedule_path()))
        if self._status_text()[0] == line:
            return path
        return f"{line}\n\n{path}"

    def _draw_status(self, mouse):
        """The log's latest line in a box like a button, which opens the log
        when clicked. The line is cut to fit the box."""

        rect = self.status_rect
        hovered = rect.collidepoint(mouse)
        box = pygame.Surface(rect.size, pygame.SRCALPHA)
        fill = STATUS_BAND_HI if hovered else STATUS_BAND
        border = ui.WHITE if hovered else ui.GREY
        pygame.draw.rect(box, fill, box.get_rect(), border_bottom_left_radius=5, border_bottom_right_radius=5)
        pygame.draw.rect(box, border, box.get_rect(), 1, border_bottom_left_radius=5, border_bottom_right_radius=5)
        self.screen.blit(box, rect.topleft)
        text, pad = self._status_text()
        self._blit(self.status_font, text, rect.x + pad, rect, ui.WHITE)

    def run(self):
        clock = PresentationClock(const.FPS, const.VIDEO_FPS_MULTIPLIER)
        while not self.finished:
            clock.tick()
            events = pygame.event.get()
            # SDL can report one scroll as both a wheel and legacy button events.
            wheel = any(event.type == pygame.MOUSEWHEEL for event in events)
            for event in events:
                if wheel and event.type == pygame.MOUSEBUTTONDOWN and event.button in (4, 5):
                    continue
                self.handle_event(event)
            # A wheeled run length, once the wheel is still.
            self._change_run()
            self._poll()
            self._refresh_progress()
            self.draw()


def run(screen, menu_sound_manager=None, audio_service=None):
    """Run the training screen."""

    del audio_service
    menu_pointer.show_for_gameplay(screen)
    TrainingScreen(screen, menu_sound_manager).run()
