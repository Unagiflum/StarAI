"""UI-facing training session state, metrics, and persistence."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
import csv
from pathlib import Path
import random
import threading
import time
from typing import Any

import src.const as const
from src.audio import DisplayGatedAudioService, NullAudioService
from src.training import torch_backend
from src.training.contracts import (
    ACTION_FRAME_SPAN_METADATA_KEY,
    ACTION_INDEX_TABLE,
    ACTION_SCHEMA_METADATA,
    ACTION_SCHEMA_VERSION,
    COMPATIBLE_OBSERVATION_SCHEMA_VERSIONS,
    LEGACY_EPSILON_FRAME_SPAN_METADATA_KEY,
    OBSERVATION_INPUT_SIZE,
    OBSERVATION_SCHEMA_VERSION,
)
from src.training.model_registry import (
    MODEL_METADATA_VERSION,
    TrainingModelRepository,
    TrainingModelSlot,
    current_game_settings_metadata,
    metadata_from_state,
    model_architecture_metadata,
    model_paths,
    normalize_architecture_metadata,
)
from src.training.model_persistence import (
    resolve_model_save,
    rotate_previous_model_save,
)
from src.training.cpu_contracts import advance_baseline_use, initial_baseline_use
from src.training.orchestration import (
    OPPONENT_MODE_EXISTING_AI,
    OPPONENT_MODE_SIMPLE,
    TrainingBatchAborted,
    TrainingBatchResult,
    TrainingOrchestrationConfig,
    discover_existing_ai_opponents,
    run_training_batch,
)
from src.training.opponent_cache import OpponentModelKey
from src.training.replay import (
    TrainingReplayBuffer,
    load_training_checkpoint,
    save_training_checkpoint,
)
from src.training.render_view import freeze_battle_view
from src.training.value_network import (
    build_optimizer,
    build_value_network,
    value_network_config_from_architecture,
)
from src.training.windows_qos import training_high_qos


MAX_BATCH_LOG_LINES = 1000
LIVE_STATUS_FRAME_INTERVAL = 100
RECENT_BATCH_METRICS_KEY = "recent_batch_metrics"
GROUPED_METRICS_CSV_HEADER = (
    "Batch",
    "Kills",
    "Average Kills",
    "Deaths",
    "Average Deaths",
    "Score",
    "Average Score",
    "Epsilon",
    "Learning Rate",
    "Loss",
    "Average Loss",
    "Time per batch (s)",
    "Harm per life",
    "Average Harm per life",
)
EVALUATION_METRICS_CSV_HEADER = (
    "Batch",
    "Kills",
    "Deaths",
    "K/D",
    "Score",
    "Top action",
    "Top action share",
    "Second action",
    "Second action share",
    "Third action",
    "Third action share",
    "Time (s)",
    "Harm per life",
)
EVALUATION_LOG_PREFIX = "E"
_LEGACY_EVALUATION_LOG_PREFIX = "EVAL"
EVALUATION_SEED = 0x51A7E7A1
EVALUATION_TOP_ACTION_COUNT = 3
# The evaluation log line shows fewer actions than the CSV records, so the
# line stays narrow enough to read in the training screen's log box.
EVALUATION_LOG_ACTION_COUNT = 2
# One fixed-width column per control, in CONTROL_ORDER: thrust, turn left,
# turn right, weapon 1, weapon 2. Unheld controls show as underscores.
ACTION_GLYPHS = {
    "thrust": "↑",
    "turn_left": "←",
    "turn_right": "→",
    "a1": "1",
    "a2": "2",
}
_EVALUATION_ACTION_SEPARATOR = " | "
# Width of the evaluation line's action block, chosen so its duration column
# lines up with the duration column of ordinary batch summary lines.
_EVALUATION_ACTION_BLOCK_WIDTH = 30


@dataclass(frozen=True)
class CompatibilityReport:
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass(frozen=True)
class BatchMetrics:
    batch: int
    kills: int
    deaths: int
    batch_count: int
    average_match_score: float
    epsilon: float
    learning_rate: float
    average_loss: float
    batch_seconds: float = 0.0
    # Raw lasting harm the trainee dealt and the trainee lives that played:
    # harm per life is the deployment score the baseline screen uses.
    harm_dealt: float = 0.0
    trainee_lives: int = 0

    @property
    def harm_per_life(self) -> float:
        return self.harm_dealt / self.trainee_lives if self.trainee_lives else 0.0

    @property
    def average_kills(self) -> float:
        return self.kills / self.batch_count if self.batch_count else 0.0

    @property
    def average_deaths(self) -> float:
        return self.deaths / self.batch_count if self.batch_count else 0.0

    @property
    def average_batch_seconds(self) -> float:
        return self.batch_seconds / self.batch_count if self.batch_count else 0.0


@dataclass(frozen=True)
class EvaluationMetrics:
    """Greedy-policy results from one evaluation batch."""

    batch: int
    kills: int
    deaths: int
    average_match_score: float
    action_shares: tuple[tuple[int, float], ...] = ()
    batch_seconds: float = 0.0
    harm_dealt: float = 0.0
    trainee_lives: int = 0

    @property
    def kill_death_ratio(self) -> float:
        return self.kills / max(1, self.deaths)

    @property
    def harm_per_life(self) -> float:
        return self.harm_dealt / self.trainee_lives if self.trainee_lives else 0.0


def is_evaluation_batch(batch_number: int, batch_grouping: int) -> bool:
    """Return whether this batch is a greedy evaluation batch.

    The last batch of every ``batch_grouping`` group is evaluated, matching the
    batch where grouped metrics are written and the model is saved.
    """

    grouping = int(batch_grouping)
    number = int(batch_number)
    return grouping >= 2 and number > 0 and number % grouping == 0


def evaluation_batch_config(
    config: TrainingOrchestrationConfig,
) -> TrainingOrchestrationConfig:
    """Return a network-only, no-exploration config against baseline opponents."""

    return replace(
        config,
        epsilon=0.0,
        baseline_use=0.0,
        opponent_mode=OPPONENT_MODE_SIMPLE,
        ai_opponent_chance=0.0,
    )


def baseline_regimen_metadata(
    config: TrainingOrchestrationConfig,
    *,
    current_baseline_use: float,
) -> dict[str, Any]:
    """Return the persisted regimen keys for baseline control."""

    return {
        "starting_baseline_use": float(config.starting_baseline_use),
        "current_baseline_use": float(current_baseline_use),
        "baseline_floor": float(config.baseline_floor),
        "baseline_decay": float(config.baseline_decay),
        "frame_span_multiplier": int(config.frame_span_multiplier),
    }


def evaluation_rng(round_index: int = 0) -> random.Random:
    """Return the fixed RNG that repeats evaluation starting conditions."""

    return random.Random(EVALUATION_SEED + int(round_index))


def training_action_label(action_index: int) -> str:
    controls = ACTION_INDEX_TABLE[int(action_index)].held_controls
    return "+".join(controls) if controls else "none"


def training_action_glyphs(action_index: int) -> str:
    """Return a fixed-width control diagram such as ``[↑←_1_]``."""

    action = ACTION_INDEX_TABLE[int(action_index)]
    return "[" + "".join(
        glyph if getattr(action, control) else "_"
        for control, glyph in ACTION_GLYPHS.items()
    ) + "]"


def _summed_action_counts(round_results) -> list[int]:
    totals: list[int] = []
    for round_result in round_results:
        counts = tuple(getattr(round_result, "action_counts", ()) or ())
        if len(totals) < len(counts):
            totals.extend([0] * (len(counts) - len(totals)))
        for index, count in enumerate(counts):
            totals[index] += int(count)
    return totals


def evaluation_metrics_from_batch_result(
    result: TrainingBatchResult,
    *,
    batch: int,
    batch_seconds: float = 0.0,
) -> EvaluationMetrics:
    metrics = metrics_from_batch_result(
        result,
        batch=batch,
        epsilon=0.0,
        learning_rate=0.0,
        batch_seconds=batch_seconds,
    )
    counts = _summed_action_counts(result.round_results)
    decisions = sum(counts)
    ranked = sorted(
        (
            (index, count)
            for index, count in enumerate(counts)
            if count > 0
        ),
        key=lambda item: (-item[1], item[0]),
    )
    shares = tuple(
        (index, count / decisions)
        for index, count in ranked[:EVALUATION_TOP_ACTION_COUNT]
    ) if decisions else ()
    return EvaluationMetrics(
        batch=metrics.batch,
        kills=metrics.kills,
        deaths=metrics.deaths,
        average_match_score=metrics.average_match_score,
        action_shares=shares,
        batch_seconds=max(0.0, float(batch_seconds)),
        harm_dealt=metrics.harm_dealt,
        trainee_lives=metrics.trainee_lives,
    )


def format_evaluation_summary_line(metrics: EvaluationMetrics) -> str:
    """Format an evaluation line whose columns align with batch summaries."""

    actions = _EVALUATION_ACTION_SEPARATOR.join(
        f"{training_action_glyphs(index)} {share:4.0%}"
        for index, share in metrics.action_shares[:EVALUATION_LOG_ACTION_COUNT]
    ) or "none"
    return (
        f"{EVALUATION_LOG_PREFIX} {metrics.batch:8d} | "
        f"{metrics.kills:4d} K{'':12s}{metrics.deaths:4d} D "
        f"KD: {metrics.kill_death_ratio:5.2f} | "
        f"Score: {metrics.average_match_score:7.3f}{'':10s} | "
        f"Harm/life: {metrics.harm_per_life:7.3f} ||   "
        f"{actions:<{_EVALUATION_ACTION_BLOCK_WIDTH}s}|| "
        f"{format_batch_duration(metrics.batch_seconds)}"
    )


def is_evaluation_log_line(line: str) -> bool:
    text = str(line)
    return text.startswith(
        (EVALUATION_LOG_PREFIX + " ", _LEGACY_EVALUATION_LOG_PREFIX + " ")
    )


def evaluation_metrics_csv_path(training_csv_path: Path) -> Path:
    path = Path(training_csv_path)
    return path.with_name(f"{path.stem}-eval.csv")


def append_evaluation_metrics_csv(path: Path, metrics: EvaluationMetrics) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    if not write_header:
        _upgrade_metrics_csv_header(path, EVALUATION_METRICS_CSV_HEADER)
    action_cells: list[str] = []
    for slot_index in range(EVALUATION_TOP_ACTION_COUNT):
        if slot_index < len(metrics.action_shares):
            index, share = metrics.action_shares[slot_index]
            action_cells.extend((training_action_label(index), f"{share:.3f}"))
        else:
            action_cells.extend(("", ""))
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if write_header:
            writer.writerow(EVALUATION_METRICS_CSV_HEADER)
        writer.writerow(
            (
                str(metrics.batch),
                str(metrics.kills),
                str(metrics.deaths),
                f"{metrics.kill_death_ratio:.3f}",
                f"{metrics.average_match_score:.4f}",
                *action_cells,
                f"{metrics.batch_seconds:.0f}",
                f"{metrics.harm_per_life:.4f}",
            )
        )


def training_metrics_row_for_evaluation_batch(
    history,
    *,
    batch_number: int,
    batch_grouping: int,
) -> tuple[BatchMetrics, BatchMetrics] | None:
    """Return the grouped training CSV row written on an evaluation batch.

    The row keeps the evaluation batch's number so saved progress and metrics
    stay aligned, while its values describe the group's training batches.
    """

    batch_number = int(batch_number)
    grouping = max(1, int(batch_grouping))
    group = tuple(
        metrics
        for metrics in history
        if batch_number - grouping < int(metrics.batch) < batch_number
    )
    if not group:
        return None
    rolling = rolling_metrics(group, len(group))
    return (
        replace(group[-1], batch=batch_number),
        replace(rolling, batch=batch_number),
    )


def regimen_with_action_frame_span(
    regimen: Mapping[str, Any],
    action_frame_span: int,
) -> dict[str, Any]:
    updated = dict(regimen)
    updated.pop(LEGACY_EPSILON_FRAME_SPAN_METADATA_KEY, None)
    updated[ACTION_FRAME_SPAN_METADATA_KEY] = int(action_frame_span)
    return updated


def batch_metrics_to_metadata(metrics: BatchMetrics) -> dict[str, Any]:
    return {
        "batch": metrics.batch,
        "kills": metrics.kills,
        "deaths": metrics.deaths,
        "batch_count": metrics.batch_count,
        "average_match_score": metrics.average_match_score,
        "epsilon": metrics.epsilon,
        "learning_rate": metrics.learning_rate,
        "average_loss": metrics.average_loss,
        "batch_seconds": metrics.batch_seconds,
        "harm_dealt": metrics.harm_dealt,
        "trainee_lives": metrics.trainee_lives,
    }


def batch_metrics_from_metadata(value: Mapping[str, Any]) -> BatchMetrics:
    return BatchMetrics(
        batch=int(value["batch"]),
        kills=int(value["kills"]),
        deaths=int(value["deaths"]),
        batch_count=int(value["batch_count"]),
        average_match_score=float(value["average_match_score"]),
        epsilon=float(value["epsilon"]),
        learning_rate=float(value["learning_rate"]),
        average_loss=float(value["average_loss"]),
        batch_seconds=float(value.get("batch_seconds", 0.0)),
        harm_dealt=float(value.get("harm_dealt", 0.0)),
        trainee_lives=int(value.get("trainee_lives", 0)),
    )


def batch_metrics_history_from_metadata(
    metadata: Mapping[str, Any],
) -> tuple[BatchMetrics, ...]:
    progress = metadata.get("progress", {})
    if not isinstance(progress, Mapping):
        return ()
    raw_history = progress.get(RECENT_BATCH_METRICS_KEY, ())
    if not isinstance(raw_history, list | tuple):
        return ()

    history: list[BatchMetrics] = []
    for item in raw_history:
        if not isinstance(item, Mapping):
            continue
        try:
            history.append(batch_metrics_from_metadata(item))
        except (KeyError, TypeError, ValueError):
            continue
    return tuple(history)


@dataclass
class TrainingSessionStatus:
    ship: str = ""
    running: bool = False
    stopping: bool = False
    completed_batches: int = 0
    elapsed_training_seconds: float = 0.0
    current_batch_seconds: float = 0.0
    last_batch_seconds: float = 0.0
    average_batch_seconds: float = 0.0
    batches_per_hour: float = 0.0
    current_round: int = 0
    total_rounds: int = 0
    current_opponent: str = ""
    current_opponent_mode: str = ""
    current_opponent_slot: int | None = None
    previous_opponent: str = ""
    current_frame: int = 0
    current_frame_limit: int = 0
    simulation_speed_multiplier: float = 0.0
    replay_size: int = 0
    recent_loss: float | None = None
    learning_rate: float = 0.0
    current_epsilon: float = 0.0
    epsilon_decay: float = 0.0
    gamma: float = 0.0
    current_baseline_use: float = 0.0
    last_baseline_share: float = 0.0
    last_action_exploratory: bool | None = None
    weighted_total_return: float = 0.0
    component_totals: dict[str, float] = field(default_factory=dict)
    batch_component_totals: dict[str, float] = field(default_factory=dict)
    battle_view: Mapping[str, Any] | None = None
    display_message: str = ""
    error: str = ""
    evaluation_batch: bool = False


class TrainingSessionError(RuntimeError):
    """Raised for user-facing training-session startup failures."""


def validate_model_metadata(
    metadata: Mapping[str, Any],
    *,
    architecture: Mapping[str, Any] | None = None,
    game_settings: Mapping[str, Any] | None = None,
) -> CompatibilityReport:
    """Validate persisted model metadata before loading or continuing training."""

    errors: list[str] = []
    warnings: list[str] = []
    if not metadata:
        return CompatibilityReport()

    expected_action_ordering = [dict(action) for action in ACTION_SCHEMA_METADATA]
    checks = (
        ("schema_version", MODEL_METADATA_VERSION, "metadata schema"),
        ("observation_input_size", OBSERVATION_INPUT_SIZE, "observation input size"),
        ("action_schema_version", ACTION_SCHEMA_VERSION, "action schema"),
    )
    for key, expected, label in checks:
        if metadata.get(key) != expected:
            errors.append(f"{label} is incompatible")

    observation_version = metadata.get("observation_schema_version")
    if observation_version not in COMPATIBLE_OBSERVATION_SCHEMA_VERSIONS:
        errors.append("observation schema is incompatible")
    elif observation_version != OBSERVATION_SCHEMA_VERSION:
        warnings.append(
            f"observation schema {observation_version} uses compatible legacy semantics"
        )

    if metadata.get("action_ordering") != expected_action_ordering:
        errors.append("action ordering is incompatible")

    if architecture is not None:
        expected_architecture = normalize_architecture_metadata(architecture)
        actual_architecture = normalize_architecture_metadata(
            metadata.get("architecture", {})
        )
        if actual_architecture and actual_architecture != expected_architecture:
            errors.append("model architecture is incompatible")

    current_settings = dict(game_settings or current_game_settings_metadata())
    model_settings = metadata.get("game_settings", {})
    if isinstance(model_settings, Mapping):
        labels = {
            "ship_directions": "ship directions",
            "asteroid_count": "asteroid count",
            "repeat_key_delay": "repeat-key delay",
            "perception_delay_frames": "perception delay",
            "fps": "simulation FPS",
        }
        if "perception_delay_frames" in current_settings:
            # A model saved before the perception delay existed saw every
            # object at once: a delay of 0.
            model_settings = {"perception_delay_frames": 0, **model_settings}
        for key, label in labels.items():
            if key in model_settings and model_settings.get(key) != current_settings.get(key):
                warnings.append(
                    f"{label} differs: model {model_settings.get(key)}, "
                    f"current {current_settings.get(key)}"
                )

    return CompatibilityReport(tuple(errors), tuple(warnings))


def metrics_from_batch_result(
    result: TrainingBatchResult,
    *,
    batch: int,
    epsilon: float,
    learning_rate: float,
    batch_seconds: float = 0.0,
) -> BatchMetrics:
    round_count = len(result.round_results)
    outcomes = tuple(
        outcome
        for round_result in result.round_results
        for outcome in (
            tuple(getattr(round_result, "episode_results", ()))
            or (round_result,)
        )
    )
    score_total = sum(round_result.total_return for round_result in result.round_results)
    return BatchMetrics(
        batch=int(batch),
        kills=sum(int(getattr(outcome, "kills", 0)) for outcome in outcomes),
        deaths=sum(int(getattr(outcome, "deaths", 0)) for outcome in outcomes),
        batch_count=1,
        average_match_score=score_total / round_count if round_count else 0.0,
        epsilon=float(epsilon),
        learning_rate=float(learning_rate),
        average_loss=float(result.average_loss or 0.0),
        batch_seconds=max(0.0, float(batch_seconds)),
        harm_dealt=sum(
            float(getattr(round_result, "harm_dealt", 0.0))
            for round_result in result.round_results
        ),
        trainee_lives=sum(
            int(getattr(round_result, "trainee_lives", 0))
            for round_result in result.round_results
        ),
    )


def rolling_metrics(history: tuple[BatchMetrics, ...], grouping: int) -> BatchMetrics:
    if not history:
        raise ValueError("history must contain at least one batch")
    window = history[-max(1, int(grouping)) :]
    count = len(window)
    latest = window[-1]
    return BatchMetrics(
        batch=latest.batch,
        kills=sum(item.kills for item in window),
        deaths=sum(item.deaths for item in window),
        batch_count=count,
        average_match_score=sum(item.average_match_score for item in window) / count,
        epsilon=latest.epsilon,
        learning_rate=latest.learning_rate,
        average_loss=sum(item.average_loss for item in window) / count,
        batch_seconds=sum(item.batch_seconds for item in window),
        harm_dealt=sum(item.harm_dealt for item in window),
        trainee_lives=sum(item.trainee_lives for item in window),
    )


def format_batch_duration(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:3d}h:{minutes:02d}m:{seconds:02d}s"


def format_batch_summary_line(metrics: BatchMetrics, rolling: BatchMetrics) -> str:
    return (
        f"# {metrics.batch:8d} | "
        f"{metrics.kills:4d} K ({rolling.average_kills:7.2f}), "
        f"{metrics.deaths:4d} D ({rolling.average_deaths:7.2f}) | "
        f"Score: {metrics.average_match_score:7.3f} ({rolling.average_match_score:7.3f}) | "
        f"Harm/life: {metrics.harm_per_life:7.3f} ({rolling.harm_per_life:7.3f}) | "
        f"Loss: {metrics.average_loss:7.4f} ({rolling.average_loss:7.4f}) | "
        f"{format_batch_duration(metrics.batch_seconds)}"
    )


def append_grouped_metrics_csv(
    path: Path,
    metrics: BatchMetrics,
    rolling: BatchMetrics,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    if not write_header:
        _upgrade_grouped_metrics_csv_header(path)
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if write_header:
            writer.writerow(GROUPED_METRICS_CSV_HEADER)
        writer.writerow(
            (
                str(metrics.batch),
                str(metrics.kills),
                f"{rolling.average_kills:.2f}",
                str(metrics.deaths),
                f"{rolling.average_deaths:.2f}",
                f"{metrics.average_match_score:.3f}",
                f"{rolling.average_match_score:.3f}",
                f"{metrics.epsilon:.5f}",
                f"{metrics.learning_rate:.6f}",
                f"{metrics.average_loss:.4f}",
                f"{rolling.average_loss:.4f}",
                f"{rolling.average_batch_seconds:.0f}",
                f"{metrics.harm_per_life:.4f}",
                f"{rolling.harm_per_life:.4f}",
            )
        )


def reconcile_grouped_metrics_csv(
    path: Path,
    *,
    completed_batches: int,
    batch_grouping: int,
) -> bool:
    """Delete metrics output that cannot belong to the saved model progress."""

    path = Path(path)
    if not path.exists():
        return False
    completed_batches = max(0, int(completed_batches))
    batch_grouping = max(1, int(batch_grouping))
    expected_last_batch = completed_batches - (completed_batches % batch_grouping)
    actual_last_batch = None
    try:
        with path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.reader(file))
        for row in reversed(rows[1:]):
            if row:
                actual_last_batch = int(row[0])
                break
    except (OSError, UnicodeError, ValueError, csv.Error):
        actual_last_batch = None
    if expected_last_batch > 0 and actual_last_batch == expected_last_batch:
        return False
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True


def _upgrade_grouped_metrics_csv_header(path: Path) -> None:
    _upgrade_metrics_csv_header(path, GROUPED_METRICS_CSV_HEADER)


def _upgrade_metrics_csv_header(path: Path, header: tuple[str, ...]) -> None:
    """Extend a file written with an older, shorter header to ``header``.

    Columns are only ever added at the end, so an older header is a prefix of
    the current one; its rows gain empty cells for the new columns.
    """
    with path.open("r+", newline="", encoding="utf-8") as file:
        rows = list(csv.reader(file))
        if not rows:
            return
        old_header = tuple(rows[0])
        if len(old_header) >= len(header) or header[: len(old_header)] != old_header:
            return
        rows[0] = list(header)
        for row in rows[1:]:
            if len(row) == len(old_header):
                row.extend([""] * (len(header) - len(old_header)))
        file.seek(0)
        writer = csv.writer(file)
        writer.writerows(rows)
        file.truncate()


def should_update_live_frame_status(frame: int, *, display_on: bool = False) -> bool:
    if display_on:
        return True
    frame = int(frame)
    return frame > 0 and frame % LIVE_STATUS_FRAME_INTERVAL == 0


_DISPLAY_PACING_MAX_CATCH_UP_FRAMES = 5


def advance_display_frame_deadline(
    next_frame_time: float,
    *,
    now: float,
) -> tuple[float, float]:
    """Advance a real-time display deadline without accumulating small delays."""

    frame_seconds = 1.0 / const.FPS
    deadline = float(next_frame_time) + frame_seconds
    if float(now) - deadline > frame_seconds * _DISPLAY_PACING_MAX_CATCH_UP_FRAMES:
        deadline = float(now)
    return deadline, max(0.0, deadline - float(now))


@dataclass
class SimulationSpeedTracker:
    """Measure recent simulation speed at live-status frame intervals."""

    frame: int = 0
    sampled_at: float | None = None

    def reset(self, *, sampled_at: float | None = None) -> None:
        self.frame = 0
        self.sampled_at = time.perf_counter() if sampled_at is None else sampled_at

    def sample(
        self,
        frame: int,
        *,
        sampled_at: float | None = None,
    ) -> float | None:
        frame = int(frame)
        if frame <= 0 or frame % LIVE_STATUS_FRAME_INTERVAL:
            return None
        now = time.perf_counter() if sampled_at is None else sampled_at
        if self.sampled_at is None or frame <= self.frame:
            self.frame = frame
            self.sampled_at = now
            return None
        elapsed = now - self.sampled_at
        frames = frame - self.frame
        self.frame = frame
        self.sampled_at = now
        if elapsed <= 0.0:
            return None
        return frames / elapsed / const.FPS


class TrainingSession:
    """Own a trainable model and run complete batches on a worker thread."""

    def __init__(
        self,
        *,
        repository: TrainingModelRepository,
        slot: TrainingModelSlot,
        metadata: Mapping[str, Any],
        config: TrainingOrchestrationConfig,
        batch_grouping: int,
        batch_runner: Callable[..., TrainingBatchResult] = run_training_batch,
        audio_service: Any | None = None,
        rng: Any | None = None,
        initial_history: tuple[BatchMetrics, ...] = (),
        initial_log_lines: tuple[str, ...] = (),
        opponent_model_cache: Any | None = None,
        save_coordinator: Any | None = None,
        display_event: Any | None = None,
        stop_at_batch: int | None = None,
        stop_at_epsilon: float | None = None,
        opponent_batch_anchor: int | None = None,
    ):
        if slot.is_bundled:
            raise TrainingSessionError("Bundled training models are read-only")
        resolved_slot = resolve_model_save(slot)
        if resolved_slot.pth_path != slot.pth_path:
            slot = resolved_slot
            if isinstance(resolved_slot.metadata, Mapping):
                metadata = resolved_slot.metadata
        self.repository = repository
        self.slot = slot
        self.metadata = dict(metadata)
        self.config = config
        self._current_epsilon = max(
            float(config.epsilon_floor),
            min(1.0, float(config.epsilon)),
        )
        self._current_baseline_use = initial_baseline_use(config)
        self.batch_grouping = max(1, int(batch_grouping))
        self.stop_at_batch = (
            max(1, int(stop_at_batch)) if stop_at_batch is not None else None
        )
        epsilon_target = (
            float(stop_at_epsilon) if stop_at_epsilon is not None else 0.0
        )
        self.stop_at_epsilon = (
            epsilon_target if 0.0 < epsilon_target < 1.0 else None
        )
        self.batch_runner = batch_runner
        self.rng = rng or random.Random()
        self._status = TrainingSessionStatus(
            ship=str(slot.ship),
            completed_batches=int(
                self.metadata.get("progress", {}).get("completed_batches", 0)
            ),
            current_frame_limit=int(config.match_time_limit),
            learning_rate=float(config.learning_rate),
            current_epsilon=self._current_epsilon,
            epsilon_decay=float(config.epsilon_decay),
            gamma=float(config.gamma),
            current_baseline_use=self._current_baseline_use,
        )
        self._opponent_batch_origin_completed = self._status.completed_batches
        self._configured_opponent_batch_anchor = (
            max(0, int(opponent_batch_anchor))
            if opponent_batch_anchor is not None
            else None
        )
        self._history: list[BatchMetrics] = list(
            initial_history or batch_metrics_history_from_metadata(self.metadata)
        )
        self._trim_history()
        self._log_lines: list[str] = list(initial_log_lines)[-MAX_BATCH_LOG_LINES:]
        self._lock = threading.Lock()
        self._stop_requested = threading.Event()
        if display_event is None:
            display_event = threading.Event()
            if config.display_on:
                display_event.set()
        self._display_on = display_event
        self.audio_service = DisplayGatedAudioService(
            audio_service or NullAudioService(),
            self._display_on.is_set,
        )
        self._next_display_frame_time = time.perf_counter()
        self._simulation_speed_tracker = SimulationSpeedTracker()
        self._run_started_at: float | None = None
        self._run_stopped_at: float | None = None
        self._current_batch_started_at: float | None = None
        self._completed_batches_at_run_start = self._status.completed_batches
        self._last_saved_completed_batches = self._status.completed_batches
        self._last_recorded_batch_metrics: BatchMetrics | None = None
        self._last_evaluation_metrics: EvaluationMetrics | None = None
        self._cached_existing_ai_opponents = None
        self._cached_existing_ai_opponents_at: int | None = None
        self.opponent_model_cache = opponent_model_cache
        self.save_coordinator = save_coordinator
        self._opponent_model_cache_initial_loaded = False
        self._completed_batch_seconds: list[float] = []
        self._thread: threading.Thread | None = None

        for csv_path in (self._csv_path(), self._evaluation_csv_path()):
            reconcile_grouped_metrics_csv(
                csv_path,
                completed_batches=self._status.completed_batches,
                batch_grouping=self.batch_grouping,
            )

        report = validate_model_metadata(
            self.metadata,
            architecture=self.metadata.get(
                "architecture",
                model_architecture_metadata(
                    config.hidden_layer_width,
                    config.hidden_layer_count,
                ),
            ),
        )
        if report.errors:
            raise TrainingSessionError("; ".join(report.errors))

    @property
    def status(self) -> TrainingSessionStatus:
        with self._lock:
            elapsed_training_seconds = self._elapsed_training_seconds_locked()
            current_batch_seconds = self._current_batch_seconds_locked()
            average_batch_seconds = self._average_batch_seconds_locked()
            batches_per_hour = self._batches_per_hour_locked(
                elapsed_training_seconds
            )
            return TrainingSessionStatus(
                ship=self._status.ship,
                running=self._status.running,
                stopping=self._status.stopping,
                completed_batches=self._status.completed_batches,
                elapsed_training_seconds=elapsed_training_seconds,
                current_batch_seconds=current_batch_seconds,
                last_batch_seconds=self._status.last_batch_seconds,
                average_batch_seconds=average_batch_seconds,
                batches_per_hour=batches_per_hour,
                current_round=self._status.current_round,
                total_rounds=self._status.total_rounds,
                current_opponent=self._status.current_opponent,
                current_opponent_mode=self._status.current_opponent_mode,
                current_opponent_slot=self._status.current_opponent_slot,
                previous_opponent=self._status.previous_opponent,
                current_frame=self._status.current_frame,
                current_frame_limit=self._status.current_frame_limit,
                simulation_speed_multiplier=self._status.simulation_speed_multiplier,
                replay_size=self._status.replay_size,
                recent_loss=self._status.recent_loss,
                learning_rate=self._status.learning_rate,
                current_epsilon=self._status.current_epsilon,
                epsilon_decay=self._status.epsilon_decay,
                gamma=self._status.gamma,
                current_baseline_use=self._status.current_baseline_use,
                last_baseline_share=self._status.last_baseline_share,
                last_action_exploratory=self._status.last_action_exploratory,
                weighted_total_return=self._status.weighted_total_return,
                component_totals=dict(self._status.component_totals),
                batch_component_totals=dict(self._status.batch_component_totals),
                battle_view=self._status.battle_view,
                display_message=self._status.display_message,
                error=self._status.error,
                evaluation_batch=self._status.evaluation_batch,
            )

    @property
    def log_lines(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._log_lines)

    @property
    def history(self) -> tuple[BatchMetrics, ...]:
        with self._lock:
            return tuple(self._history)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        with self._lock:
            self._status.running = True
            self._status.stopping = False
            self._status.error = ""
            self._status.simulation_speed_multiplier = 0.0
        self._thread = threading.Thread(
            target=self._run_worker,
            name="StarAITrainingSession",
            daemon=True,
        )
        self._thread.start()

    def set_starting_epsilon(self, value: float) -> None:
        epsilon = max(0.0, min(1.0, float(value)))
        with self._lock:
            current_epsilon = max(float(self.config.epsilon_floor), epsilon)
            self.config = replace(
                self.config,
                starting_epsilon=epsilon,
                epsilon=current_epsilon,
            )
            self._current_epsilon = current_epsilon
            self._status.current_epsilon = current_epsilon

    def request_stop(self) -> None:
        self._stop_requested.set()
        with self._lock:
            self._status.stopping = True

    def set_display_on(self, enabled: bool) -> None:
        if enabled:
            if not self._display_on.is_set():
                self._next_display_frame_time = time.perf_counter()
                self._display_on.set()
                self.audio_service.start_battle_music()
            else:
                self._display_on.set()
        else:
            if self._display_on.is_set():
                self.audio_service.stop_music()
            self._display_on.clear()
            lock = getattr(self, "_lock", None)
            if lock is None:
                self._status.battle_view = None
            else:
                with lock:
                    self._status.battle_view = None

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def run_synchronously(self, *, max_batches: int | None = 1) -> None:
        try:
            self._run_loop(max_batches=max_batches)
        finally:
            self._mark_stopped()

    def _run_worker(self) -> None:
        with training_high_qos():
            try:
                self._run_loop()
            except Exception as exc:
                with self._lock:
                    self._status.error = str(exc)
            finally:
                self._mark_stopped()

    def _run_loop(self, *, max_batches: int | None = None) -> None:
        model, optimizer, replay_buffer = self._build_components()
        batches_run = 0
        with self._lock:
            self._status.running = True
            self._status.error = ""
            self._run_started_at = self._run_timing_started_at()
            self._run_stopped_at = None
            self._current_batch_started_at = None
            self._completed_batches_at_run_start = self._status.completed_batches
            self._completed_batch_seconds = []
            self._status.elapsed_training_seconds = 0.0
            self._status.current_batch_seconds = 0.0
            self._status.last_batch_seconds = 0.0
            self._status.average_batch_seconds = 0.0
            self._status.batches_per_hour = 0.0
            self._status.simulation_speed_multiplier = 0.0

        while (
            not self._stop_requested.is_set()
            and (
                self.stop_at_batch is None
                or self.status.completed_batches < self.stop_at_batch
            )
            and (
                self.stop_at_epsilon is None
                or self.status.current_epsilon > self.stop_at_epsilon
            )
        ):
            with self._lock:
                next_batch_number = self._status.completed_batches + 1
            evaluation = is_evaluation_batch(next_batch_number, self.batch_grouping)
            discovered_opponents = (
                None if evaluation else self._existing_ai_opponents_for_batch()
            )
            with self._lock:
                opponent_batch_anchor = (
                    self._status.completed_batches
                    if self._configured_opponent_batch_anchor is None
                    else (
                        self._configured_opponent_batch_anchor
                        + self._status.completed_batches
                        - self._opponent_batch_origin_completed
                    )
                )
                self._status.display_message = (
                    "Preparing greedy evaluation batch"
                    if evaluation
                    else "Preparing new batch"
                )
                self._status.simulation_speed_multiplier = 0.0
                self._status.evaluation_batch = evaluation
                batch_config = replace(
                    self.config,
                    epsilon=self._current_epsilon,
                    baseline_use=self._current_baseline_use,
                    display_on=False,
                )
                if evaluation:
                    batch_config = evaluation_batch_config(batch_config)
                batch_started_at = time.perf_counter()
                self._current_batch_started_at = batch_started_at
            try:
                result = self._run_batch(
                    model=model,
                    optimizer=optimizer,
                    replay_buffer=replay_buffer,
                    config=batch_config,
                    rng=evaluation_rng() if evaluation else self.rng,
                    model_repository=self.repository,
                    discovered_opponents=discovered_opponents,
                    audio_service=self.audio_service,
                    progress_callback=self._on_progress,
                    stop_requested=self._stop_requested.is_set,
                    battle_view_enabled=self._display_on.is_set,
                    opponent_batch_number=opponent_batch_anchor,
                )
            except TrainingBatchAborted:
                break
            finally:
                batch_finished_at = time.perf_counter()
                with self._lock:
                    self._current_batch_started_at = None
            completed_batches = self._record_completed_batch(
                result,
                batch_seconds=max(0.0, batch_finished_at - batch_started_at),
                evaluation=evaluation,
            )
            if completed_batches % self.batch_grouping == 0:
                self._save_state(
                    model,
                    optimizer,
                    replay_buffer,
                    include_replay=False,
                )
            batches_run += 1
            if (
                (
                    self.stop_at_batch is not None
                    and completed_batches >= self.stop_at_batch
                )
                or (
                    self.stop_at_epsilon is not None
                    and self.status.current_epsilon <= self.stop_at_epsilon
                )
            ):
                break
            if max_batches is not None and batches_run >= max_batches:
                break
        if self.status.completed_batches > self._last_saved_completed_batches:
            self._save_state(
                model,
                optimizer,
                replay_buffer,
                include_replay=True,
            )

    def _existing_ai_opponents_for_batch(self):
        if self.config.opponent_mode != OPPONENT_MODE_EXISTING_AI:
            return None
        if self.opponent_model_cache is not None:
            with self._lock:
                self._status.display_message = "Loading AI opponents"
                self._status.simulation_speed_multiplier = 0.0
            self.opponent_model_cache.load_initial(
                self.repository,
                device_choice=self.config.training_device,
            )
            with self._lock:
                self._opponent_model_cache_initial_loaded = True
            opponents = self.opponent_model_cache.snapshot(
                device_choice=self.config.training_device,
            )
            with self._lock:
                self._status.display_message = ""
            return opponents
        with self._lock:
            completed_batches = self._status.completed_batches
            cached = self._cached_existing_ai_opponents
            cached_at = self._cached_existing_ai_opponents_at
            refresh = (
                cached is None
                or cached_at is None
                or (
                    completed_batches > cached_at
                    and completed_batches % self.batch_grouping == 0
                )
            )
            if not refresh:
                return cached
            self._status.display_message = "Loading AI opponents"
            self._status.simulation_speed_multiplier = 0.0

        discovery = discover_existing_ai_opponents(
            self.repository,
            device_choice=self.config.training_device,
        )
        with self._lock:
            self._cached_existing_ai_opponents = discovery.opponents
            self._cached_existing_ai_opponents_at = completed_batches
        return discovery.opponents

    def _run_batch(self, **kwargs) -> TrainingBatchResult:
        return self.batch_runner(**kwargs)

    def _build_components(self):
        architecture = normalize_architecture_metadata(
            self.metadata.get(
                "architecture",
                model_architecture_metadata(
                    self.config.hidden_layer_width,
                    self.config.hidden_layer_count,
                ),
            )
        )
        model = build_value_network(
            value_network_config_from_architecture(architecture),
            device=torch_backend.training_device(self.config.training_device),
        )
        device = next(model.parameters()).device
        optimizer = build_optimizer(model, learning_rate=self.config.learning_rate)
        replay_buffer = TrainingReplayBuffer(self.config.replay_capacity)

        if self.slot.pth_path is not None and self.slot.pth_path.exists():
            if self.slot.pth_path.stat().st_size > 0:
                load_training_checkpoint(
                    self.slot.pth_path,
                    model,
                    optimizer=optimizer,
                    replay_buffer=replay_buffer,
                    map_location=device,
                )
                torch_backend.move_optimizer_state_to_device(optimizer, device)
        return model, optimizer, replay_buffer

    def _record_completed_batch(
        self,
        result: TrainingBatchResult,
        *,
        batch_seconds: float = 0.0,
        emit_outputs: bool = True,
        evaluation: bool = False,
    ) -> int:
        with self._lock:
            self._status.completed_batches += 1
            batch_number = self._status.completed_batches
            self._completed_batch_seconds.append(max(0.0, float(batch_seconds)))
            self._status.last_batch_seconds = self._completed_batch_seconds[-1]
            elapsed_training_seconds = self._elapsed_training_seconds_locked()
            self._status.elapsed_training_seconds = elapsed_training_seconds
            self._status.average_batch_seconds = self._average_batch_seconds_locked()
            self._status.batches_per_hour = self._batches_per_hour_locked(
                elapsed_training_seconds
            )
            if not evaluation:
                # Evaluation batches neither explore nor use the baseline, so
                # they consume neither decay.
                self._current_epsilon = max(
                    float(self.config.epsilon_floor),
                    min(1.0, self._current_epsilon * float(self.config.epsilon_decay)),
                )
                self._current_baseline_use = advance_baseline_use(
                    self.config,
                    getattr(self, "_current_baseline_use", 0.0),
                )
                self._status.last_baseline_share = float(
                    getattr(result, "baseline_share", 0.0)
                )
            self._status.current_epsilon = self._current_epsilon
            self._status.current_baseline_use = getattr(
                self,
                "_current_baseline_use",
                0.0,
            )
            self._status.evaluation_batch = False
            current_epsilon = self._current_epsilon
        evaluation_metrics = None
        metrics = None
        if evaluation:
            evaluation_metrics = evaluation_metrics_from_batch_result(
                result,
                batch=batch_number,
                batch_seconds=batch_seconds,
            )
        else:
            metrics = metrics_from_batch_result(
                result,
                batch=batch_number,
                epsilon=current_epsilon,
                learning_rate=self.config.learning_rate,
                batch_seconds=batch_seconds,
            )
        with self._lock:
            if evaluation_metrics is not None:
                self._last_evaluation_metrics = evaluation_metrics
            else:
                self._history.append(metrics)
                self._last_recorded_batch_metrics = metrics
                rolling = rolling_metrics(tuple(self._history), self.batch_grouping)
                if emit_outputs:
                    self._log_lines.append(format_batch_summary_line(metrics, rolling))

            from src.training.rewards import REWARD_COMPONENTS
            batch_components = {c: 0.0 for c in REWARD_COMPONENTS}
            for round_result in result.round_results:
                for comp, val in round_result.component_totals.items():
                    if comp in batch_components:
                        batch_components[comp] += val

            num_rounds = len(result.round_results)
            if num_rounds > 0:
                for comp in batch_components:
                    batch_components[comp] /= num_rounds

            self._status.batch_component_totals = batch_components

            if emit_outputs and len(self._log_lines) > MAX_BATCH_LOG_LINES:
                del self._log_lines[: len(self._log_lines) - MAX_BATCH_LOG_LINES]
            self._status.recent_loss = float(result.average_loss or 0.0)
            self._status.replay_size = result.replay_size

        if evaluation_metrics is not None:
            if emit_outputs:
                self._emit_evaluation_outputs(evaluation_metrics)
        elif emit_outputs and batch_number % self.batch_grouping == 0:
            append_grouped_metrics_csv(self._csv_path(), metrics, rolling)
        self._trim_history()
        return batch_number

    def _emit_evaluation_outputs(self, metrics: EvaluationMetrics) -> None:
        with self._lock:
            self._log_lines.append(format_evaluation_summary_line(metrics))
            if len(self._log_lines) > MAX_BATCH_LOG_LINES:
                del self._log_lines[: len(self._log_lines) - MAX_BATCH_LOG_LINES]
            training_row = training_metrics_row_for_evaluation_batch(
                self._history,
                batch_number=metrics.batch,
                batch_grouping=self.batch_grouping,
            )
        append_evaluation_metrics_csv(self._evaluation_csv_path(), metrics)
        if training_row is not None:
            append_grouped_metrics_csv(self._csv_path(), *training_row)

    def _finalize_completed_batch_metrics(
        self,
        *,
        batch_number: int,
        batch_seconds: float,
    ) -> None:
        batch_seconds = max(0.0, float(batch_seconds))
        with self._lock:
            if self._completed_batch_seconds:
                self._completed_batch_seconds[-1] = batch_seconds
            evaluation_metrics = getattr(self, "_last_evaluation_metrics", None)
            if (
                evaluation_metrics is not None
                and evaluation_metrics.batch == int(batch_number)
            ):
                evaluation_metrics = replace(
                    evaluation_metrics,
                    batch_seconds=batch_seconds,
                )
                self._last_evaluation_metrics = evaluation_metrics
                self._status.last_batch_seconds = batch_seconds
                self._status.average_batch_seconds = self._average_batch_seconds_locked()
            else:
                evaluation_metrics = None
        if evaluation_metrics is not None:
            self._emit_evaluation_outputs(evaluation_metrics)
            return
        with self._lock:
            metrics_index = next(
                (
                    index
                    for index in range(len(self._history) - 1, -1, -1)
                    if self._history[index].batch == int(batch_number)
                ),
                None,
            )
            if metrics_index is None:
                raise RuntimeError("completed batch metrics were not recorded")
            metrics = replace(
                self._history[metrics_index],
                batch_seconds=batch_seconds,
            )
            self._history[metrics_index] = metrics
            self._last_recorded_batch_metrics = metrics
            rolling = rolling_metrics(tuple(self._history), self.batch_grouping)
            self._status.last_batch_seconds = batch_seconds
            self._status.average_batch_seconds = self._average_batch_seconds_locked()
            self._log_lines.append(format_batch_summary_line(metrics, rolling))
            if len(self._log_lines) > MAX_BATCH_LOG_LINES:
                del self._log_lines[: len(self._log_lines) - MAX_BATCH_LOG_LINES]
        if batch_number % self.batch_grouping == 0:
            append_grouped_metrics_csv(self._csv_path(), metrics, rolling)

    def _run_timing_started_at(self) -> float:
        return time.perf_counter()

    def _save_state(
        self,
        model,
        optimizer,
        replay_buffer: TrainingReplayBuffer,
        *,
        include_replay: bool = True,
    ) -> None:
        key = OpponentModelKey(self.slot.ship, self.slot.slot)
        context = (
            self.save_coordinator.saving(key)
            if self.save_coordinator is not None
            else nullcontext()
        )
        completed_batches = self.status.completed_batches
        with context:
            pth_path, metadata_path = model_paths(
                self.repository.user_dir,
                key.ship,
                key.slot,
            )
            metadata = metadata_from_state(
                ship=key.ship,
                slot=key.slot,
                description=str(self.metadata.get("description", self.slot.description)),
                architecture=self.metadata.get(
                    "architecture",
                    model_architecture_metadata(
                        self.config.hidden_layer_width,
                        self.config.hidden_layer_count,
                    ),
                ),
                training=self._training_metadata_for_save(),
                progress={
                    "completed_batches": completed_batches,
                    RECENT_BATCH_METRICS_KEY: [
                        batch_metrics_to_metadata(metrics)
                        for metrics in self.history[-self.batch_grouping :]
                    ],
                },
            )
            rotate_previous_model_save(pth_path, metadata_path)
            save_training_checkpoint(
                pth_path,
                model,
                optimizer=optimizer,
                extra_state={"completed_batches": completed_batches},
            )
            self.metadata = metadata
            self.slot = self.repository.create_or_update_user_model(metadata)
        self._last_saved_completed_batches = completed_batches
        if self.opponent_model_cache is not None:
            self.opponent_model_cache.notify_model_saved(
                self.repository,
                key.ship,
                key.slot,
                device_choice=self.config.training_device,
            )

    def _training_metadata_for_save(self) -> dict[str, Any]:
        training = self.metadata.get("training", {})
        training = dict(training) if isinstance(training, Mapping) else {}
        regimen = training.get("regimen", {})
        regimen = dict(regimen) if isinstance(regimen, Mapping) else {}
        with self._lock:
            starting_epsilon = float(self.config.starting_epsilon)
            current_epsilon = float(self._current_epsilon)
            epsilon_floor = float(self.config.epsilon_floor)
            epsilon_decay = float(self.config.epsilon_decay)
            action_frame_span = int(self.config.action_frame_span)
            baseline_metadata = baseline_regimen_metadata(
                self.config,
                current_baseline_use=getattr(self, "_current_baseline_use", 0.0),
            )
        regimen.update(
            {
                "starting_epsilon": starting_epsilon,
                "current_epsilon": current_epsilon,
                "epsilon": current_epsilon,
                "epsilon_floor": epsilon_floor,
                "epsilon_decay": epsilon_decay,
                **baseline_metadata,
            }
        )
        training["regimen"] = regimen_with_action_frame_span(
            regimen,
            action_frame_span,
        )
        return training

    def _csv_path(self) -> Path:
        _, metadata_path = model_paths(self.repository.user_dir, self.slot.ship, self.slot.slot)
        return metadata_path.with_suffix(".csv")

    def _evaluation_csv_path(self) -> Path:
        return evaluation_metrics_csv_path(self._csv_path())

    def _trim_history(self) -> None:
        limit = max(1, int(self.batch_grouping))
        if len(self._history) > limit:
            del self._history[: len(self._history) - limit]

    def _mark_stopped(self) -> None:
        stopped_at = time.perf_counter()
        with self._lock:
            self._status.running = False
            self._status.stopping = False
            self._status.evaluation_batch = False
            self._run_stopped_at = stopped_at
            self._current_batch_started_at = None
            self._status.elapsed_training_seconds = self._elapsed_training_seconds_locked()
            self._status.current_batch_seconds = 0.0
            self._status.simulation_speed_multiplier = 0.0
            self._status.average_batch_seconds = self._average_batch_seconds_locked()
            self._status.batches_per_hour = self._batches_per_hour_locked(
                self._status.elapsed_training_seconds
            )

    def _elapsed_training_seconds_locked(self) -> float:
        started_at = getattr(self, "_run_started_at", None)
        if started_at is None:
            return float(getattr(self._status, "elapsed_training_seconds", 0.0))
        if self._status.running:
            ended_at = time.perf_counter()
        else:
            ended_at = getattr(self, "_run_stopped_at", None) or started_at
        return max(0.0, float(ended_at) - float(started_at))

    def _current_batch_seconds_locked(self) -> float:
        started_at = getattr(self, "_current_batch_started_at", None)
        if started_at is None or not self._status.running:
            return 0.0
        return max(0.0, time.perf_counter() - float(started_at))

    def _average_batch_seconds_locked(self) -> float:
        durations = getattr(self, "_completed_batch_seconds", ())
        if not durations:
            return 0.0
        return sum(durations) / len(durations)

    def _batches_per_hour_locked(self, elapsed_seconds: float) -> float:
        completed_this_run = (
            self._status.completed_batches
            - getattr(
                self,
                "_completed_batches_at_run_start",
                self._status.completed_batches,
            )
        )
        if completed_this_run <= 0 or elapsed_seconds <= 0.0:
            return 0.0
        return completed_this_run * 3600.0 / elapsed_seconds

    def _on_progress(self, payload: Mapping[str, Any]) -> None:
        event = payload.get("event")
        opponent = payload.get("opponent")
        opponent_label = getattr(opponent, "ship", "") if opponent is not None else ""
        opponent_mode = (
            getattr(opponent, "mode", "") if opponent is not None else ""
        )
        opponent_slot = (
            getattr(opponent, "slot", None) if opponent is not None else None
        )
        if opponent_slot is not None:
            opponent_slot = int(opponent_slot)
        display_on = self._display_on.is_set()
        frame = int(payload.get("frame", 0))
        update_frame_status = event != "frame" or should_update_live_frame_status(
            frame,
            display_on=display_on,
        )
        speed_multiplier = None
        speed_tracker = getattr(self, "_simulation_speed_tracker", None)
        if speed_tracker is None:
            speed_tracker = SimulationSpeedTracker()
            self._simulation_speed_tracker = speed_tracker
        if event == "round_start":
            speed_tracker.reset()
        elif event == "frame":
            speed_multiplier = speed_tracker.sample(frame)
        with self._lock:
            if event == "round_start":
                self._status.display_message = ""
                self._status.current_round = int(payload.get("round_index", 0))
                self._status.total_rounds = int(payload.get("total_rounds", 0))
                self._status.current_opponent = opponent_label
                self._status.current_opponent_mode = opponent_mode
                self._status.current_opponent_slot = opponent_slot
                self._status.current_frame = 0
                self._status.simulation_speed_multiplier = 0.0
                self._status.weighted_total_return = 0.0
            if event == "batch_optimization_start":
                self._status.display_message = "Applying gradient descent"
                self._status.simulation_speed_multiplier = 0.0
            if event == "round_end":
                self._status.simulation_speed_multiplier = 0.0
                if "result" in payload:
                    self._status.component_totals = dict(
                        payload.get("result").component_totals
                    )
                self._status.previous_opponent = opponent_label
            if "battle_view" in payload and display_on:
                self._status.battle_view = (
                    self._battle_view_for_display(payload["battle_view"])
                )
            if event == "frame" and update_frame_status:
                self._status.current_frame = frame
                if speed_multiplier is not None:
                    self._status.simulation_speed_multiplier = speed_multiplier
                self._status.current_opponent = opponent_label
                self._status.current_opponent_mode = opponent_mode
                self._status.current_opponent_slot = opponent_slot
                self._status.replay_size = int(payload.get("replay_size", 0))
                self._status.last_action_exploratory = bool(
                    payload.get("exploratory", False)
                )
                self._status.weighted_total_return = float(
                    payload.get("weighted_total_return", 0.0)
                )
        if event == "frame" and display_on:
            self._throttle_display_frame()

    def _battle_view_for_display(self, battle_view: Mapping[str, Any]):
        return freeze_battle_view(battle_view)

    def _throttle_display_frame(self) -> None:
        self._next_display_frame_time, sleep_seconds = advance_display_frame_deadline(
            self._next_display_frame_time,
            now=time.perf_counter(),
        )
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)
