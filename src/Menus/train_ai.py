"""UI shell for configuring future AI training sessions."""

from __future__ import annotations

import sys
import json
import math
import time
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

import pygame

import src.const as const
from src.Battle.battle_draw import (
    BattleDrawController,
    BattleDrawLayout,
    BattleDrawOptions,
    DisplayStarField,
    HUD_BOTTOM_PADDING,
    HudBadge,
    MARINE_REGION_HEIGHT,
    VIEWPORT_SIZE,
    draw_hud_badge,
)
from src.Menus.pick_fleet import (
    MODAL_SHADE_ALPHA,
    PICKER_TOOLTIP_FONT_SIZE,
    ShipPickerModal,
)
from src.Objects.Ships.catalog import SHIP_DEFINITIONS
from src.UI import ui, ui_button
from src.UI.ship_sprites import fit_ship_sprites, load_menu_ship_sprites
from src.frame_timing import PresentationClock
from src.training import torch_backend
from src.training.model_registry import (
    MODEL_SLOT_COUNT,
    SLOT_BUNDLED,
    SLOT_EMPTY,
    SLOT_USER,
    TrainingModelRepository,
    TrainingModelSlot,
    metadata_from_state,
    model_architecture_metadata,
    model_slot_has_checkpoint,
    normalize_architecture_metadata,
    previous_save_path,
    replay_checkpoint_path,
    trained_model_counts_for_ships,
)
from src.training.coordinated import (
    CoordinatedTrainingRecord,
    CoordinatedTrainingSession,
)
from src.training.contracts import (
    ACTION_FRAME_SPAN_METADATA_KEY,
    DEFAULT_NEW_MODEL_VALUE_HEAD,
    LEGACY_EPSILON_FRAME_SPAN_METADATA_KEY,
    REFLECTION_AUGMENTATION_METADATA_KEY,
    REFLECTION_AUGMENTATION_MODE,
)
from src.training.orchestration import (
    OPPONENT_MODE_EXISTING_AI,
    TrainingOrchestrationConfig,
)
from src.training.opponent_cache import OpponentModelCache
from src.training.decay import (
    DECAY_HALF_LIFE_OFF,
    DECAY_HALF_LIFE_VALUES,
    DEFAULT_BASELINE_DECAY_HALF_LIFE,
    DEFAULT_EPSILON_DECAY_HALF_LIFE,
    decay_factor_for_half_life,
    format_decay_half_life,
    is_decay_off,
    nearest_decay_half_life,
    normalize_decay_half_life,
)
from src.training.harm import (
    DEFAULT_HARM_REWARD_WEIGHTS,
    HARM_DAMAGE_ENEMY,
    HARM_DAMAGE_TAKEN,
    HARM_KILL_ENEMY,
    HARM_OWN_DEATH,
    HARM_REWARD_COMPONENTS,
)
from src.training.rewards import (
    CLASSIC_REWARD_COMPONENTS,
    LEGACY_REWARD_ALIASES,
    ONGOING_REWARD_COMPONENTS,
    REWARD_COMPONENTS,
    REWARD_SPAWN_A2,
    SUSTAINED_A2_REWARD_SHIPS,
    DEFAULT_DISCOUNT_HALF_LIFE_SECONDS,
    DISCOUNT_HALF_LIFE_MAX_SECONDS,
    DISCOUNT_HALF_LIFE_MIN_SECONDS,
    gamma_for_half_life,
    half_life_cutoff_frames,
    half_life_for_gamma,
    REWARD_SCALE_VERSION,
    REWARD_SCALE_VERSION_METADATA_KEY,
    REWARD_WEIGHT_STEPS,
    reward_scale_version,
    with_current_reward_scale,
)
from src.training.replay import PACKED_REPLAY_SAMPLE_BYTES
from src.training.session import (
    TrainingSession,
    TrainingSessionError,
    TrainingSessionStatus,
    is_evaluation_log_line,
    reconcile_grouped_metrics_csv,
    validate_model_metadata,
)


REWARD_VALUES = REWARD_WEIGHT_STEPS

# Every stored reward weight; each scheme's pane shows its own subset.
REWARD_LABELS = REWARD_COMPONENTS
CLASSIC_REWARD_LABELS = CLASSIC_REWARD_COMPONENTS
HARM_REWARD_LABELS = HARM_REWARD_COMPONENTS
REWARD_SCHEME_CLASSIC = "classic"
REWARD_SCHEME_HARM = "harm"
REWARD_SCHEMES = (REWARD_SCHEME_CLASSIC, REWARD_SCHEME_HARM)
REWARD_SCHEME_METADATA_KEY = "reward_scheme"
REWARD_SCHEME_TOOLTIP = (
    "Reward scheme: Classic weighs each event and state separately. Harm "
    "rewards only lasting harm to the enemy and can penalize lasting harm to "
    "the trainee; every other reward is off."
)
TRAINING_DEVICE_TOOLTIP = (
    "PyTorch device: choose which processor runs this training instance. "
    "Auto lets the training mode and available hardware choose."
)
GO_TO_BATCH_TOOLTIP = (
    "Go to batch: stop automatically after completing this absolute batch "
    "number. Enter 0 to run indefinitely."
)
GO_TO_EPSILON_TOOLTIP = (
    "Go to Epsilon: stop automatically when the current epsilon decays to "
    "this value. Enter 0 to run indefinitely; the target must be below the "
    "current epsilon."
)
REPLAY_CAPACITY_WARNING = (
    "Replay capacity is smaller than one batch, so the batch's earliest "
    "samples will be evicted before optimization begins."
)
LOW_UTD_WARNING = (
    "UTD is below 1, so optimization performs less than one sample-update per "
    "new sample and underuses the batch's data."
)
STARTING_EPSILON_BELOW_FLOOR_WARNING = (
    "Starting epsilon is below the floor and will be raised to the floor when "
    "training starts."
)
STARTING_BASELINE_BELOW_FLOOR_WARNING = (
    "Starting baseline use is below the floor and will be raised to the floor "
    "when training starts."
)
DISCOUNT_CUTOFF_WARNING = (
    "Credit reaches back further than a match lasts (cutoff {cutoff}, match "
    "{match}); returns will end at the match end."
)
GO_TO_EPSILON_BELOW_FLOOR_WARNING = (
    "This target is below the epsilon floor and cannot be reached."
)
GO_TO_EPSILON_NO_DECAY_WARNING = (
    "Epsilon decay is Off, so epsilon will not decrease to this target."
)
GO_TO_BATCH_REACHED_WARNING = "This batch target has already been reached."
OPPONENT_CONTROL_TOOLTIPS = (
    (
        "Baseline opponent: set the percentage of each opponent matchup flown "
        "by that ship's baseline strategy. The remainder uses trained AI "
        "models where they exist."
    ),
)
REWARD_CONTROL_TOOLTIPS = {
    "Kill enemy": "Reward or penalize defeating the enemy ship.",
    "Reduce enemy crew": "Reward or penalize each point of crew damage dealt.",
    "Debuff enemy": "Reward or penalize applying a debuff to the enemy.",
    "Kill enemy object": (
        "Reward or penalize destroying an object created by the enemy."
    ),
    "Gain crew": "Reward or penalize each point of crew the trainee gains.",
    "Gain battery": (
        "Reward or penalize each point of battery energy the trainee gains."
    ),
    "Be at high speed": (
        "Reward or penalize speed above the ship's normal maximum thrust speed."
    ),
    "Point A1 at enemy": (
        "Reward or penalize keeping the primary ability aimed at the enemy."
    ),
    "In A1 range": (
        "Reward or penalize keeping the enemy within primary-ability range."
    ),
    "Use A1": "Reward or penalize using the primary ability.",
    "Point A2 at enemy": (
        "Reward or penalize keeping the secondary ability aimed at the enemy."
    ),
    "In A2 range": (
        "Reward or penalize keeping the enemy within secondary-ability range."
    ),
    "Use A2": "Reward or penalize using the secondary ability.",
    "Destroy own object": (
        "Reward or penalize the destruction of an object created by the trainee."
    ),
    "Lose battery": (
        "Reward or penalize each point of battery energy the trainee loses."
    ),
    "Battery at zero": (
        "Reward or penalize time spent with no battery energy."
    ),
    "Get debuffed": "Reward or penalize the trainee receiving a debuff.",
    "Lose crew": "Reward or penalize each point of crew damage received.",
    "Die": "Reward or penalize the trainee ship being defeated.",
    HARM_DAMAGE_ENEMY: (
        "Reward crew, limpet and satellite damage the trainee causes the "
        "enemy, scaled by the enemy's cost. Crew counts only new lows, so "
        "undoing a gain earns nothing; taking all its crew is worth half."
    ),
    HARM_KILL_ENEMY: (
        "Reward each enemy death and satellite kill the trainee causes, scaled "
        "by the enemy's cost."
    ),
    HARM_DAMAGE_TAKEN: (
        "Weigh the trainee's own crew, limpet and satellite damage from any "
        "cause; crew regained counts back. Set a negative value to penalize."
    ),
    HARM_OWN_DEATH: (
        "Weigh each trainee death and lost satellite. Set a negative value to "
        "penalize."
    ),
}
REGIMEN_CONTROL_TOOLTIPS = (
    (
        "Match frame length: set the maximum simulated frames allotted to each "
        "opponent matchup."
    ),
    (
        "Rounds per batch: set how many complete opponent rotations are "
        "collected before each optimization batch."
    ),
    (
        "Batch grouping: set how many completed batches are grouped for model "
        "saves, rolling metrics, and CSV output."
    ),
    (
        "Replay size: set the maximum number of training samples retained for "
        "later optimization. The label shows the maximum samples generated by "
        "one batch; the value also shows estimated memory use."
    ),
    (
        "Starting Epsilon: set the initial chance of exploratory actions. The "
        "value in parentheses is the current epsilon."
    ),
    (
        "Epsilon floor: set the lowest exploration chance allowed as epsilon "
        "decays. A floor above the starting epsilon replaces it."
    ),
    (
        "Epsilon decay half-life: batches over which epsilon halves."
    ),
    (
        "Starting baseline use: set the initial chance that each phase of "
        "trainee control is flown by the ship's baseline strategy instead of "
        "the network. Exploration applies to both. The value in parentheses "
        "is the current baseline use."
    ),
    (
        "Baseline floor: set the lowest baseline use allowed as it decays. A "
        "floor above the starting baseline use replaces it."
    ),
    (
        "Baseline decay half-life: batches over which baseline use halves."
    ),
    (
        "Action frame span: exploration is rolled once per this many "
        "frames, and an exploratory action is held for the whole span. The "
        "network and the baseline strategy decide every frame."
    ),
    (
        "Frame span multiplier: each baseline or network phase lasts this "
        "many action frame spans. The value shows the phase length in "
        "frames."
    ),
    (
        "Discount half-life: the seconds after which a reward counts half as "
        "much toward the return of an earlier frame. The value shows how far "
        "back credit reaches before its weight falls below 1%."
    ),
    (
        "Minibatch size: set how many replay samples are used in each gradient "
        "update."
    ),
    (
        "Gradient steps: set how many model updates run after each batch. The "
        "value also shows the update-to-data ratio (UTD)."
    ),
    (
        "Learning rate: set the optimizer step size used for model updates."
    ),
    (
        "Hidden layer size: set the number of neurons in each hidden network "
        "layer."
    ),
    (
        "Hidden layer count: set the number of hidden layers in the value "
        "network."
    ),
)
SPEEDOMETER_CELLS_PER_REAL_TIME = 2
SPEEDOMETER_MAX_REAL_TIME = 60
SPEEDOMETER_WIDTH = (
    SPEEDOMETER_MAX_REAL_TIME * SPEEDOMETER_CELLS_PER_REAL_TIME
)
TRAINING_LOG_HEADING_COLOR = (255, 255, 255)
TRAINING_LOG_ODD_ROW_COLOR = (155, 255, 155)
TRAINING_LOG_EVEN_ROW_COLOR = (155, 155, 255)
TRAINING_LOG_SPEED_COLOR = (0, 255, 0)
TRAINING_LOG_EVALUATION_COLOR = (255, 215, 0)

RETIRED_OPPONENT_SETTING_KEYS = (
    "forward_activity",
    "a1_activity",
    "a2_activity",
    "face_opponent_activity",
)
# Percent of opponent frames flown by the baseline strategy. The training
# config stores the complement as ``ai_opponent_chance``.
BASELINE_OPPONENT_PERCENT_VALUES = tuple(float(value) for value in range(0, 101, 5))
AI_OPPONENT_PERCENT_VALUES = BASELINE_OPPONENT_PERCENT_VALUES
TRAINING_DEVICE_LABELS = (
    (torch_backend.DEVICE_AUTO, "Auto"),
    (torch_backend.DEVICE_CPU, "CPU"),
    (torch_backend.DEVICE_GPU, "GPU"),
)
MAX_GO_TO_BATCH = 99_999_999


def default_training_device() -> str:
    """Return the launch-context-aware default device selection."""
    return torch_backend.DEVICE_AUTO


REPLAY_BUFFER_SIZE_VALUES = tuple(range(5000, 250001, 5000))
ROUNDS_PER_BATCH_VALUES = tuple(range(1, 51, 1))
BATCH_GROUPING_VALUES = tuple(range(5, 201, 5))
MATCH_TIME_LIMIT_VALUES = tuple(range(240, 12001, 240))
MINIBATCH_SIZE_VALUES = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
REPLAY_UPDATES_PER_BATCH_VALUES = (10, 15) + tuple(range(20, 501, 10))
LEARNING_RATE_VALUES = (0.00001, 0.00003, 0.00010, 0.00030, 0.00100, 0.00300, 0.01000)
EPSILON_VALUES = tuple(round(i * 0.025, 3) for i in range(41))
# Floors reach 1.0 so a run can hold epsilon or baseline use at any level,
# such as all baseline at no exploration to train toward the baseline first.
EPSILON_FLOOR_VALUES = tuple(round(i * 0.005, 3) for i in range(201))
EPSILON_DECAY_HALF_LIFE_VALUES = DECAY_HALF_LIFE_VALUES
STARTING_BASELINE_USE_VALUES = tuple(round(i * 0.01, 3) for i in range(101))
BASELINE_FLOOR_VALUES = EPSILON_FLOOR_VALUES
BASELINE_DECAY_HALF_LIFE_VALUES = DECAY_HALF_LIFE_VALUES
# Decay settings are stored as half-lives in batches, with the per-batch
# factors they imply kept beside them for older readers.
DECAY_HALF_LIFE_KEYS = (
    ("epsilon_decay_half_life", "epsilon_decay", DEFAULT_EPSILON_DECAY_HALF_LIFE),
    ("baseline_decay_half_life", "baseline_decay", DEFAULT_BASELINE_DECAY_HALF_LIFE),
)
ACTION_FRAME_SPAN_VALUES = tuple(range(1, 49))
FRAME_SPAN_MULTIPLIER_VALUES = tuple(range(1, 121))
DISCOUNT_HALF_LIFE_VALUES = tuple(
    round(DISCOUNT_HALF_LIFE_MIN_SECONDS + i * 0.1, 1)
    for i in range(
        int(round((DISCOUNT_HALF_LIFE_MAX_SECONDS - DISCOUNT_HALF_LIFE_MIN_SECONDS) * 10)) + 1
    )
)
DISCOUNT_HALF_LIFE_METADATA_KEY = "discount_half_life"
HIDDEN_LAYER_SIZE_VALUES = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
HIDDEN_LAYER_COUNT_VALUES = tuple(range(1, 9, 1))
REGIMEN_MATCH_TIME_LIMIT_INDEX = 0
REGIMEN_ROUNDS_PER_BATCH_INDEX = 1
REGIMEN_BATCH_GROUPING_INDEX = 2
REGIMEN_REPLAY_BUFFER_INDEX = 3
REGIMEN_STARTING_EPSILON_INDEX = 4
REGIMEN_EPSILON_FLOOR_INDEX = 5
REGIMEN_EPSILON_DECAY_INDEX = 6
REGIMEN_STARTING_BASELINE_USE_INDEX = 7
REGIMEN_BASELINE_FLOOR_INDEX = 8
REGIMEN_BASELINE_DECAY_INDEX = 9
REGIMEN_ACTION_FRAME_SPAN_INDEX = 10
REGIMEN_FRAME_SPAN_MULTIPLIER_INDEX = 11
REGIMEN_DISCOUNT_HALF_LIFE_INDEX = 12
REGIMEN_MINIBATCH_SIZE_INDEX = 13
REGIMEN_REPLAY_UPDATES_INDEX = 14
REGIMEN_LEARNING_RATE_INDEX = 15
REGIMEN_HIDDEN_LAYER_SIZE_INDEX = 16
REGIMEN_HIDDEN_LAYER_COUNT_INDEX = 17
REGIMEN_SLIDER_COUNT = REGIMEN_HIDDEN_LAYER_COUNT_INDEX + 1
START_ALL_GREEN = tuple(max(0, channel - 50) for channel in ui.OK_GREEN[:3]) + (
    ui.OK_GREEN[3],
)
START_ALL_GREEN_HI = (*START_ALL_GREEN[:3], ui.OK_GREEN_HI[3])
START_ALL_DISABLED_TOOLTIP = (
    "Complete matching setups are required to start a coordinated run."
)
SLOT_DELETE_BUTTON_WIDTH = 88
REGIMEN_CONTROLLED_FIELDS = (
    "match_time_limit",
    "rounds_per_batch",
    "batch_grouping",
    "replay_buffer_size",
    "starting_epsilon",
    "epsilon_floor",
    "epsilon_decay_half_life",
    "starting_baseline_use",
    "baseline_floor",
    "baseline_decay_half_life",
    "action_frame_span",
    "frame_span_multiplier",
    "discount_half_life",
    "minibatch_size",
    "replay_updates_per_batch",
    "learning_rate",
    "hidden_layer_size",
    "hidden_layer_count",
)
# Backward-compatible helper name retained for persisted/UI callers.
BATCH_CONTROLLED_FIELDS = REGIMEN_CONTROLLED_FIELDS
COORDINATED_OPPONENT_FIELDS = ("opponent_mode", "ai_opponent_chance")
FUTURE_CHANGE_SCALAR_FIELDS = (
    "training_device",
    "synchronize_cpu_runs",
    "go_to_batch_enabled",
    "go_to_batch_number",
    "go_to_epsilon_enabled",
    "go_to_epsilon_value",
    "opponent_mode",
    "ai_opponent_chance",
    "reward_scheme",
    "replay_buffer_size",
    "starting_epsilon",
    "epsilon_floor",
    "epsilon_decay_half_life",
    "action_frame_span",
    "discount_half_life",
    "hidden_layer_size",
    "hidden_layer_count",
    *BATCH_CONTROLLED_FIELDS,
)
COORDINATED_ARCHITECTURE_KEYS = (
    "input_size",
    "output_count",
    "hidden_layer_width",
    "hidden_layer_count",
)
CURRENT_BATCH_STATE_WIDTH = len("stopped (stopping)")
CURRENT_BATCH_BATCH_WIDTH = 6
CURRENT_BATCH_ROUND_WIDTH = 4
CURRENT_BATCH_REPLAY_WIDTH = 6
CURRENT_BATCH_RETURN_WIDTH = 9
CURRENT_BATCH_LOSS_WIDTH = 10
CURRENT_BATCH_TIME_WIDTH = 8
CURRENT_BATCH_RATE_WIDTH = 8
CURRENT_BATCH_LABEL_WIDTH = 10
CURRENT_BATCH_TEXT_VALUE_WIDTH = 11
CURRENT_BATCH_REWARD_NAME_WIDTH = max((len(label) for label in REWARD_LABELS), default=0)
CURRENT_BATCH_REWARD_VALUE_WIDTH = 8
# Sizes for ui.monospace_font, chosen to keep the character widths the
# Consolas 19 and 11 these replaced had on Windows (10 and 6 pixels).
INSTANCE_FONT_SIZE = 17
TRAINING_BATCH_LOG_FONT_SIZE = 10

CONTROL_WIDTH = const.SCREEN_WIDTH - const.SCREEN_HEIGHT
TAB_MARGIN = 8
INSTANCE_TOP = 8
INSTANCE_CONTROL_HEIGHT = 30
INSTANCE_HORIZONTAL_MARGIN = 6
INSTANCE_GAP = 4
INSTANCE_DROPDOWN_MAX_VISIBLE_ROWS = 25
INSTANCE_SEPARATOR_HEIGHT = 4
TRAINING_INSTANCE_SOFT_MAX = 4
TRAINING_INSTANCE_SUPPORTED_MAX = 25
INSTANCE_SUMMARY_WIDTH = 36
INSTANCE_BORDER_WIDTH = 3
HELP_CHECKBOX_SIZE = 18
HELP_ICON_DIAMETER = INSTANCE_CONTROL_HEIGHT - 2 * INSTANCE_BORDER_WIDTH
HELP_CONTROL_PADDING = 4
HELP_CONTROL_GAP = 4
INSTANCE_TOOLTIPS_WIDTH = (
    2 * HELP_CONTROL_PADDING
    + HELP_CHECKBOX_SIZE
    + HELP_CONTROL_GAP
    + HELP_ICON_DIAMETER
)
INSTANCE_POSITION_WIDTH = INSTANCE_SUMMARY_WIDTH
INSTANCE_RUNNING_WIDTH = 0
INSTANCE_CLOSE_WIDTH = 61
INSTANCE_ADD_WIDTH = 49
INSTANCE_DROPDOWN_COLOR = (0, 70, 75, 235)
INSTANCE_DROPDOWN_HOVER_COLOR = (0, 100, 110, 255)
INSTANCE_BORDER_COLOR = (200, 200, 200)
TRAIN_AI_SESSION_VERSION = 2
TRAIN_AI_SESSION_PATH = const.USER_DATA_ROOT / "train_ai_session.json"
TRAIN_AI_TABS = ("trainee", "opponent", "rewards", "regimen")
UI_TOP_MARGIN = INSTANCE_TOP + INSTANCE_CONTROL_HEIGHT + 12
TAB_GAP = 8
TAB_HEIGHT = 28
TAB_COLOR = (155, 0, 105, 75)
TAB_COLOR_HI = (155, 0, 105, 255)
TAB_HEADER_COLOR = (100, 100, 100)
SINGLE_INSTANCE_SCOPE_COLOR = ui.MENU_BUTTON_COLOR[:3]
ALL_INSTANCES_SCOPE_COLOR = const.TAB_BUTTON_COLOR
CONTENT_TOP = UI_TOP_MARGIN + TAB_HEIGHT + TAB_GAP
FOOTER_CONTROL_HEIGHT = 30
FOOTER_ACTION_GAP = 10
FOOTER_DISPLAY_WIDTH = 140
FOOTER_SYNCED_ACTION_WIDTH = 195
FOOTER_RUN_INDICATOR_WIDTH = (
    CONTROL_WIDTH
    - 2 * TAB_MARGIN
    - 2 * FOOTER_ACTION_GAP
    - FOOTER_DISPLAY_WIDTH
    - FOOTER_SYNCED_ACTION_WIDTH
)
ACTION_TOP = 684
DISPLAY_TOP = ACTION_TOP
TRAINING_HUD_HEIGHT = MARINE_REGION_HEIGHT + VIEWPORT_SIZE + HUD_BOTTOM_PADDING
HUD_TOP = const.SCREEN_HEIGHT - TRAINING_HUD_HEIGHT
HUD_BOTTOM_MARGIN = 0
APPLY_ALL_STRIP_HEIGHT = 30
APPLY_ALL_STRIP_BOTTOM = ACTION_TOP - TAB_GAP
APPLY_ALL_STRIP_TOP = APPLY_ALL_STRIP_BOTTOM - APPLY_ALL_STRIP_HEIGHT
CONTENT_BOTTOM = APPLY_ALL_STRIP_TOP
CONTENT_VIEW_HEIGHT = CONTENT_BOTTOM - CONTENT_TOP
TAB_BOX_BORDER_WIDTH = 3
TAB_BOX_VERTICAL_BORDER_WIDTH = TAB_BOX_BORDER_WIDTH * 3
TRAINEE_ACTION_LONGEST_LABEL = "Androsynth-01 Loaded"
TRAINEE_ACTION_HORIZONTAL_PADDING = 20
TRAINEE_ACTION_VERTICAL_GAP = 6


@dataclass
class TrainingUIState:
    selected_ship: str | None = None
    selected_slot: int = 1
    slot_labels: list[str] = field(default_factory=lambda: ["", "", "", ""])
    rewards: dict[str, float] = field(
        default_factory=lambda: {
            label: {
                "Kill enemy": 1.024,
                "Reduce enemy crew": 0.128,
                "Get debuffed": -0.032,
                "Lose crew": -0.064,
                "Die": -0.512,
                **DEFAULT_HARM_REWARD_WEIGHTS,
            }.get(label, 0.0)
            for label in REWARD_LABELS
        }
    )
    reward_scheme: str = REWARD_SCHEME_CLASSIC
    opponent_mode: str = "all"
    # Trained-AI share of opponent frames; the UI shows its complement as the
    # baseline opponent percentage.
    ai_opponent_chance: float = 100.0
    rounds_per_batch: int = 1
    batch_grouping: int = 10
    match_time_limit: int = 1200
    learning_rate: float = 0.00010
    starting_epsilon: float = 0.500
    current_epsilon: float = 0.500
    epsilon_floor: float = 0.050
    epsilon_decay_half_life: int | str = DEFAULT_EPSILON_DECAY_HALF_LIFE
    starting_baseline_use: float = 0.50
    current_baseline_use: float = 0.50
    baseline_floor: float = 0.0
    baseline_decay_half_life: int | str = DEFAULT_BASELINE_DECAY_HALF_LIFE
    action_frame_span: int = 4
    frame_span_multiplier: int = 6
    discount_half_life: float = DEFAULT_DISCOUNT_HALF_LIFE_SECONDS
    minibatch_size: int = 2048
    replay_updates_per_batch: int = 15
    training_device: str = field(default_factory=default_training_device)
    synchronize_cpu_runs: bool = False
    go_to_batch_enabled: bool = False
    go_to_batch_number: int = 0
    go_to_epsilon_enabled: bool = False
    go_to_epsilon_value: float = 0.0
    hidden_layer_size: int = 256
    hidden_layer_count: int = 2
    replay_buffer_size: int = 30000
    display_on: bool = False
    running: bool = False
    loaded_ship: str | None = None
    loaded_slot: int | None = None
    loaded_architecture: dict | None = None
    loaded_training: dict | None = None

    @property
    def baseline_opponent_chance(self) -> float:
        """Percent of opponent frames flown by the baseline strategy."""

        return 100.0 - float(self.ai_opponent_chance)

    @baseline_opponent_chance.setter
    def baseline_opponent_chance(self, value) -> None:
        self.ai_opponent_chance = 100.0 - max(0.0, min(100.0, float(value)))
        self.opponent_mode = "all" if self.ai_opponent_chance > 0 else "simple"

    @property
    def epsilon(self):
        return self.starting_epsilon

    @epsilon.setter
    def epsilon(self, value):
        self.starting_epsilon = float(value)
        self.current_epsilon = float(value)

    @property
    def gamma(self) -> float:
        """Per-frame discount the half-life sets."""

        return gamma_for_half_life(self.discount_half_life)

    @property
    def epsilon_decay(self) -> float:
        """Per-batch epsilon factor the decay half-life sets."""

        return decay_factor_for_half_life(self.epsilon_decay_half_life)

    @property
    def baseline_decay(self) -> float:
        """Per-batch baseline use factor the decay half-life sets."""

        return decay_factor_for_half_life(self.baseline_decay_half_life)


@dataclass
class TrainingInstance:
    instance_id: int
    label: str
    state: TrainingUIState
    session: TrainingSession | None = None
    pending_removal: bool = False
    last_running: bool = False
    writer_key: tuple[str, int] | None = None
    starting: bool = False
    run_mode: str = ""


@dataclass
class TrainingBatchSchedulingState:
    apply_to_all_open_instances: bool = False
    coordinated_session: CoordinatedTrainingSession | None = None


@dataclass(frozen=True)
class CoordinatedBatchValidation:
    included_instances: tuple[TrainingInstance, ...] = ()
    reset_required_instances: tuple[TrainingInstance, ...] = ()
    shared_current_epsilon: float | None = None
    blocking_reason: str = ""
    blocking_code: str = ""

    @property
    def can_start_all(self):
        return not self.blocking_reason


@dataclass(frozen=True)
class IndependentCpuPacingValidation:
    included_instances: tuple[TrainingInstance, ...] = ()
    shared_current_epsilon: float | None = None
    blocking_reason: str = ""

    @property
    def can_start(self):
        return not self.blocking_reason


@dataclass
class IncrementalStartJob:
    """Advance a multi-instance startup by one bounded unit per UI frame."""

    total: int
    step: Callable[[int], None]
    finish: Callable[[], None]
    on_error: Callable[[Exception], None]
    on_cancel: Callable[[], None]
    completed: int = 0
    started_at: float = field(default_factory=time.perf_counter)

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.perf_counter() - self.started_at)

    def advance(self) -> bool:
        """Run one unit and return whether startup is now finished."""

        try:
            self.step(self.completed)
            self.completed += 1
            if self.completed < self.total:
                return False
            self.finish()
        except Exception as exc:
            self.on_error(exc)
        return True

    def cancel(self) -> None:
        self.on_cancel()


def batch_settings_from_state(state: TrainingUIState) -> dict[str, int | float]:
    return {field_name: getattr(state, field_name) for field_name in BATCH_CONTROLLED_FIELDS}


def normalize_go_to_batch_number(value) -> int:
    """Return the valid absolute batch target, or zero for indefinite runs."""

    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        return 0
    if number <= 0:
        return 0
    return min(MAX_GO_TO_BATCH, number)


def stop_at_batch_for_state(state: TrainingUIState) -> int | None:
    """Resolve and normalize one UI state's optional absolute batch target."""

    target = normalize_go_to_batch_number(state.go_to_batch_number)
    if not state.go_to_batch_enabled:
        return None
    state.go_to_batch_number = target
    if target <= 0:
        return None
    return target


def batch_target_reached(metadata, stop_at_batch: int | None) -> bool:
    """Return whether saved progress is already at an absolute batch target."""

    if stop_at_batch is None:
        return False
    progress = metadata.get("progress", {}) if isinstance(metadata, Mapping) else {}
    try:
        completed_batches = max(0, int(progress.get("completed_batches", 0)))
    except (TypeError, ValueError):
        completed_batches = 0
    return completed_batches >= int(stop_at_batch)


def normalize_go_to_epsilon_value(value) -> float:
    """Return a three-decimal epsilon target, or zero for indefinite runs."""

    text = str(value).strip()
    if text in {"0", "0.0", "0.00", "0.000"}:
        return 0.0
    whole, separator, fraction = text.partition(".")
    if (
        separator != "."
        or whole not in {"", "0"}
        or not fraction.isdigit()
        or len(fraction) > 3
    ):
        return 0.0
    target = float(f"0.{fraction}")
    if not 0.001 <= target <= 0.999:
        return 0.0
    return round(target, 3)


def stop_at_epsilon_for_state(
    state: TrainingUIState,
    current_epsilon: float,
) -> float | None:
    """Resolve one UI state's optional descending-epsilon target."""

    target = normalize_go_to_epsilon_value(state.go_to_epsilon_value)
    if not state.go_to_epsilon_enabled or target <= 0.0:
        return None
    effective_current_epsilon = max(
        float(state.epsilon_floor),
        min(1.0, float(current_epsilon)),
    )
    if target >= effective_current_epsilon:
        state.go_to_epsilon_value = 0.0
        return None
    state.go_to_epsilon_value = target
    return target


def _go_to_batch_warning(state: TrainingUIState, completed_batches):
    if not state.go_to_batch_enabled or completed_batches is None:
        return None
    target = normalize_go_to_batch_number(state.go_to_batch_number)
    if target > 0 and target <= int(completed_batches):
        return GO_TO_BATCH_REACHED_WARNING
    return None


def _go_to_epsilon_warning(state: TrainingUIState):
    if not state.go_to_epsilon_enabled:
        return None
    target = normalize_go_to_epsilon_value(state.go_to_epsilon_value)
    if 0.0 < target < float(state.epsilon_floor):
        return GO_TO_EPSILON_BELOW_FLOOR_WARNING
    if (
        0.0 < target < float(state.current_epsilon)
        and is_decay_off(state.epsilon_decay_half_life)
    ):
        return GO_TO_EPSILON_NO_DECAY_WARNING
    return None


def _phase_frames_suffix(state: TrainingUIState) -> str:
    """Label suffix showing one baseline/network phase length in frames."""

    frames = max(1, int(state.action_frame_span)) * max(
        1,
        int(state.frame_span_multiplier),
    )
    return f" ({frames} frames)"


def _format_frames_as_seconds(frames) -> str:
    seconds = int(frames) / float(const.FPS)
    if seconds >= 10.0 or abs(seconds - round(seconds)) < 0.05:
        return f"{round(seconds):d} s"
    return f"{seconds:.1f} s"


def _discount_cutoff_suffix(state: TrainingUIState) -> str:
    """Label suffix showing how far back the half-life lets credit reach."""

    cutoff = half_life_cutoff_frames(state.discount_half_life)
    return f" (cutoff {_format_frames_as_seconds(cutoff)})"


def _status_decay_half_life(status) -> str:
    """The epsilon decay half-life a status's per-batch factor implies."""

    try:
        return format_decay_half_life(
            nearest_decay_half_life(getattr(status, "epsilon_decay", 1.0))
        )
    except (TypeError, ValueError):
        return "-"


def _status_half_life(status) -> float:
    try:
        return half_life_for_gamma(float(getattr(status, "gamma", 0.0)))
    except (TypeError, ValueError):
        return 0.0


def normalize_discount_half_life(value) -> float:
    """The setting's value nearest ``value`` (the default if unreadable)."""

    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return DEFAULT_DISCOUNT_HALF_LIFE_SECONDS
    if not math.isfinite(seconds):
        return DEFAULT_DISCOUNT_HALF_LIFE_SECONDS
    return min(DISCOUNT_HALF_LIFE_VALUES, key=lambda allowed: abs(allowed - seconds))


def _decay_half_life_setting(value):
    """A stored decay half-life as a setting value, for the allowed-value
    checks: "off" or a whole number of batches."""

    if is_decay_off(value):
        return DECAY_HALF_LIFE_OFF
    if isinstance(value, bool):
        raise ValueError("decay half-life must be batches or off")
    batches = float(value)
    if batches != int(batches):
        raise ValueError("decay half-life must be whole batches")
    return int(batches)


def _with_decay_half_life_keys(values):
    """Give settings saved with only per-batch decay factors the half-lives
    they imply, snapped to the nearest setting on the log scale (1.000 is
    Off). Where a half-life is stored, the factor beside it is dropped."""

    if not isinstance(values, dict):
        return values
    updated = values
    for half_life_key, factor_key, _default in DECAY_HALF_LIFE_KEYS:
        if factor_key not in updated:
            continue
        if updated is values:
            updated = dict(values)
        factor = updated.pop(factor_key)
        if half_life_key in updated:
            continue
        try:
            updated[half_life_key] = nearest_decay_half_life(factor)
        except (TypeError, ValueError):
            pass
    return updated


def _with_half_life_keys(values):
    """Settings with the discount and both decays as half-lives."""

    return _with_decay_half_life_keys(_with_discount_half_life_key(values))


def _with_discount_half_life_key(values):
    """Give settings saved with only ``gamma`` the half-life it implies,
    rounded to 0.1 s within the setting's range. Where the half-life is
    stored, the derived ``gamma`` beside it is dropped."""

    if not isinstance(values, dict):
        return values
    if DISCOUNT_HALF_LIFE_METADATA_KEY in values:
        if "gamma" not in values:
            return values
        updated = dict(values)
        updated.pop("gamma")
        return updated
    if "gamma" not in values:
        return values
    updated = dict(values)
    try:
        derived = half_life_for_gamma(float(updated.pop("gamma")))
    except (TypeError, ValueError):
        return updated
    updated[DISCOUNT_HALF_LIFE_METADATA_KEY] = normalize_discount_half_life(derived)
    return updated


def _maximum_batch_samples(state: TrainingUIState) -> int:
    """Return the most replay samples a batch can yield: one per frame."""

    return max(
        1,
        int(state.rounds_per_batch)
        * int(state.match_time_limit)
        * len(SHIP_DEFINITIONS),
    )


def _regimen_control_warnings(state: TrainingUIState) -> dict[int, str]:
    max_batch_samples = _maximum_batch_samples(state)
    warnings = {}
    if int(state.replay_buffer_size) < max_batch_samples:
        warnings[REGIMEN_REPLAY_BUFFER_INDEX] = REPLAY_CAPACITY_WARNING
    if (
        _update_to_data_ratio(
            state.minibatch_size,
            state.replay_updates_per_batch,
            max_batch_samples,
        )
        < 1.0
    ):
        warnings[REGIMEN_REPLAY_UPDATES_INDEX] = LOW_UTD_WARNING
    if float(state.starting_epsilon) < float(state.epsilon_floor):
        warnings[
            REGIMEN_STARTING_EPSILON_INDEX
        ] = STARTING_EPSILON_BELOW_FLOOR_WARNING
    if float(state.starting_baseline_use) < float(state.baseline_floor):
        warnings[
            REGIMEN_STARTING_BASELINE_USE_INDEX
        ] = STARTING_BASELINE_BELOW_FLOOR_WARNING
    cutoff = half_life_cutoff_frames(state.discount_half_life)
    if cutoff > int(state.match_time_limit):
        warnings[REGIMEN_DISCOUNT_HALF_LIFE_INDEX] = DISCOUNT_CUTOFF_WARNING.format(
            cutoff=_format_frames_as_seconds(cutoff),
            match=_format_frames_as_seconds(state.match_time_limit),
        )
    return warnings


def independent_training_device(training_device: str | None) -> str:
    """Resolve the device used by a trainee-tab (non-coordinated) start."""

    choice = str(training_device or torch_backend.DEVICE_AUTO).lower()
    if choice == torch_backend.DEVICE_AUTO:
        return torch_backend.DEVICE_CPU
    return choice


def independent_session_class(training_device: str):
    if independent_training_device(training_device) == torch_backend.DEVICE_CPU:
        from importlib import import_module

        return import_module(
            "src.training.process_session"
        ).ProcessTrainingSession
    return TrainingSession


def apply_batch_settings(source: TrainingUIState, target: TrainingUIState) -> None:
    for field_name, value in batch_settings_from_state(source).items():
        setattr(target, field_name, value)


def batch_settings_match(first: TrainingUIState, second: TrainingUIState) -> bool:
    return batch_settings_from_state(first) == batch_settings_from_state(second)


def instances_with_different_batch_settings(
    instances,
    source_state: TrainingUIState,
) -> tuple[TrainingInstance, ...]:
    return tuple(
        instance
        for instance in instances
        if not batch_settings_match(source_state, instance.state)
    )


def instances_have_matching_batch_settings(instances) -> bool:
    states = [instance.state for instance in instances]
    return not states or all(
        batch_settings_match(states[0], other_state)
        for other_state in states[1:]
    )


def _sync_instance_current_epsilon(instance, status=None) -> float:
    """Refresh one UI state's current epsilon from its retained session."""

    if status is None and instance.session is not None:
        status = instance.session.status
    current_epsilon = float(instance.state.current_epsilon)
    if status is not None:
        current_epsilon = float(
            getattr(status, "current_epsilon", current_epsilon)
        )
        instance.state.current_epsilon = current_epsilon
    return current_epsilon


def _sync_instance_current_baseline_use(instance, status=None) -> float:
    """Refresh one UI state's current baseline use from its live session."""

    if status is None and instance.session is not None:
        status = instance.session.status
    current = float(instance.state.current_baseline_use)
    if status is not None and getattr(status, "running", False):
        current = float(getattr(status, "current_baseline_use", current))
        instance.state.current_baseline_use = current
    return current


def coordinated_architecture_signature(architecture) -> tuple[tuple[str, object], ...]:
    normalized = normalize_architecture_metadata(architecture or {})
    return tuple((key, normalized.get(key)) for key in COORDINATED_ARCHITECTURE_KEYS)


def architecture_for_state(
    state: TrainingUIState,
    slot: TrainingModelSlot | None = None,
    *,
    reset_checkpoint: bool = False,
) -> dict:
    """Return the architecture a start or save should use for ``state``.

    A user model with saved weights and matching layer sizes keeps its stored
    value head, so models trained before dueling heads keep training. New and
    reset models use the default head for new models.
    """

    head = DEFAULT_NEW_MODEL_VALUE_HEAD
    if (
        not reset_checkpoint
        and slot is not None
        and slot.is_user
        and isinstance(slot.metadata, Mapping)
        and model_slot_has_checkpoint(slot)
    ):
        existing = normalize_architecture_metadata(
            slot.metadata.get("architecture", {}) or {}
        )
        if (
            existing.get("hidden_layer_width") == int(state.hidden_layer_size)
            and existing.get("hidden_layer_count") == int(state.hidden_layer_count)
        ):
            head = str(existing.get("head", head))
    return model_architecture_metadata(
        state.hidden_layer_size,
        state.hidden_layer_count,
        head=head,
    )


def architecture_for_slot_or_state(
    slot: TrainingModelSlot,
    state: TrainingUIState,
) -> dict:
    metadata = slot.metadata if isinstance(slot.metadata, dict) else {}
    architecture = metadata.get("architecture") if metadata else None
    return (
        architecture
        if isinstance(architecture, dict)
        else architecture_for_state(state, slot)
    )


def model_checkpoint_reset_reasons(
    slot: TrainingModelSlot,
    architecture,
) -> tuple[str, ...]:
    """Return persisted-model incompatibilities recoverable by resetting it."""

    if not slot.is_user:
        return ()
    metadata = slot.metadata if isinstance(slot.metadata, dict) else None
    if not metadata:
        return ("model metadata is missing",)
    return validate_model_metadata(
        metadata,
        architecture=architecture,
    ).errors


def validate_independent_cpu_pacing_start(
    instance_slots,
) -> IndependentCpuPacingValidation:
    """Validate the opted-in CPU subset for one independent bulk start."""

    resolved = tuple(
        (instance, slot)
        for instance, slot in instance_slots
        if instance.state.synchronize_cpu_runs
        and independent_training_device(instance.state.training_device)
        == torch_backend.DEVICE_CPU
    )
    if len(resolved) < 2:
        return IndependentCpuPacingValidation(
            included_instances=tuple(instance for instance, _slot in resolved)
        )

    slot_numbers = {int(slot.slot) for _instance, slot in resolved}
    if len(slot_numbers) > 1:
        return IndependentCpuPacingValidation(
            blocking_reason="Synchronized CPU model slots differ"
        )

    opponent_signatures = {
        tuple(getattr(instance.state, field) for field in COORDINATED_OPPONENT_FIELDS)
        for instance, _slot in resolved
    }
    if len(opponent_signatures) > 1:
        return IndependentCpuPacingValidation(
            blocking_reason=(
                "Synchronized CPU opponent mode or AI frequency differs"
            )
        )

    architecture_signatures = {
        coordinated_architecture_signature(architecture_for_state(instance.state))
        for instance, _slot in resolved
    }
    if len(architecture_signatures) > 1:
        return IndependentCpuPacingValidation(
            blocking_reason="Synchronized CPU model architectures differ"
        )

    if not instances_have_matching_batch_settings(
        instance for instance, _slot in resolved
    ):
        return IndependentCpuPacingValidation(
            blocking_reason="Synchronized CPU regimen settings differ"
        )

    floor = float(resolved[0][0].state.epsilon_floor)
    shared_current_epsilon = max(
        floor,
        min(
            1.0,
            sum(
                _sync_instance_current_epsilon(instance)
                for instance, _slot in resolved
            )
            / len(resolved),
        ),
    )
    return IndependentCpuPacingValidation(
        included_instances=tuple(instance for instance, _slot in resolved),
        shared_current_epsilon=shared_current_epsilon,
    )


def validate_coordinated_batch_start(
    manager,
    slot_resolver,
    *,
    torch_module=None,
    cuda_available=None,
    training_device_key_func=None,
) -> CoordinatedBatchValidation:
    if manager.any_instance_running():
        return CoordinatedBatchValidation(
            blocking_reason="Training is already in progress",
            blocking_code="running",
        )

    if len(manager.instances) < 2:
        return CoordinatedBatchValidation(
            blocking_reason="At least two training instances are required",
            blocking_code="eligible_count",
        )

    resolved_slots: list[tuple[TrainingInstance, TrainingModelSlot]] = []
    seen_writer_keys: set[tuple[str, int]] = set()
    for instance in manager.instances:
        state = instance.state
        if state.selected_ship is None or state.selected_slot is None:
            return CoordinatedBatchValidation(
                blocking_reason="Every open instance needs a trainee ship and slot",
                blocking_code="incomplete",
            )
        slot = slot_resolver(state.selected_ship, state.selected_slot)
        if slot.source == SLOT_BUNDLED:
            return CoordinatedBatchValidation(
                blocking_reason=f"{slot.ship}-{slot.slot:02d} is read-only",
                blocking_code="read_only_slot",
            )
        if not state.slot_labels[state.selected_slot - 1].strip():
            return CoordinatedBatchValidation(
                blocking_reason="Every open instance needs a model description",
                blocking_code="description",
            )
        writer_key = (str(slot.ship), int(slot.slot))
        if writer_key in seen_writer_keys:
            return CoordinatedBatchValidation(
                blocking_reason=f"{slot.ship}-{slot.slot:02d} is selected more than once",
                blocking_code="duplicate_writer",
            )
        seen_writer_keys.add(writer_key)
        resolved_slots.append((instance, slot))

    if len(resolved_slots) < 2:
        return CoordinatedBatchValidation(
            blocking_reason="At least two startable training instances are required",
            blocking_code="eligible_count",
        )

    slot_numbers = {int(slot.slot) for _instance, slot in resolved_slots}
    if len(slot_numbers) > 1:
        return CoordinatedBatchValidation(
            blocking_reason="Model slots differ",
            blocking_code="slot",
        )

    opponent_signatures = {
        tuple(getattr(instance.state, field) for field in COORDINATED_OPPONENT_FIELDS)
        for instance, _slot in resolved_slots
    }
    if len(opponent_signatures) > 1:
        return CoordinatedBatchValidation(
            blocking_reason="Opponent mode or AI frequency differs",
            blocking_code="opponent",
        )

    signatures = []
    reset_required_instances = []
    for instance, slot in resolved_slots:
        state = instance.state
        architecture = architecture_for_state(state, slot)
        if model_checkpoint_reset_reasons(slot, architecture):
            reset_required_instances.append(instance)
        signatures.append(coordinated_architecture_signature(architecture))
    if len(set(signatures)) > 1:
        return CoordinatedBatchValidation(
            blocking_reason="Model architectures differ",
            blocking_code="architecture",
        )

    if not instances_have_matching_batch_settings(
        instance for instance, _slot in resolved_slots
    ):
        return CoordinatedBatchValidation(
            blocking_reason="Regimen settings differ",
            blocking_code="regimen",
        )

    torch_obj = torch_backend.get_torch() if torch_module is None else torch_module
    cuda_ok = torch_backend.cuda_available() if cuda_available is None else bool(cuda_available)
    if torch_obj is None or not cuda_ok:
        return CoordinatedBatchValidation(
            blocking_reason="GPU PyTorch is required for synced training",
            blocking_code="cuda",
        )

    device_key_func = training_device_key_func or torch_backend.training_device_key
    device_keys = []
    for instance, _slot in resolved_slots:
        try:
            device_keys.append(device_key_func(instance.state.training_device))
        except Exception as exc:
            return CoordinatedBatchValidation(
                blocking_reason=str(exc),
                blocking_code="device",
            )
    if len(set(device_keys)) > 1:
        return CoordinatedBatchValidation(
            blocking_reason="Training devices differ",
            blocking_code="device",
        )
    if not device_keys or device_keys[0] != torch_backend.DEVICE_GPU:
        return CoordinatedBatchValidation(
            blocking_reason="Synced training requires a CUDA/GPU device",
            blocking_code="device",
        )

    floor = float(resolved_slots[0][0].state.epsilon_floor)
    shared_current_epsilon = max(
        floor,
        min(
            1.0,
            sum(float(instance.state.current_epsilon) for instance, _slot in resolved_slots)
            / len(resolved_slots),
        ),
    )
    return CoordinatedBatchValidation(
        included_instances=tuple(instance for instance, _slot in resolved_slots),
        reset_required_instances=tuple(reset_required_instances),
        shared_current_epsilon=shared_current_epsilon,
    )


class TrainingInstanceManager:
    def __init__(
        self,
        *,
        soft_max=TRAINING_INSTANCE_SOFT_MAX,
        supported_max=TRAINING_INSTANCE_SUPPORTED_MAX,
    ):
        self.soft_max = int(soft_max)
        self.supported_max = int(supported_max)
        self._next_instance_id = 2
        self._writer_reservations: dict[tuple[str, int], int] = {}
        self._suspend_future_propagation = False
        self.active_tab = "trainee"
        self.display_on = False
        self.tooltips_enabled = True
        self.batch_scheduling = TrainingBatchSchedulingState()
        self.instances = [
            TrainingInstance(
                instance_id=1,
                label="Instance 1",
                state=TrainingUIState(),
            )
        ]
        self.active_instance_id = 1

    @property
    def active_instance(self):
        for instance in self.instances:
            if instance.instance_id == self.active_instance_id:
                return instance
        raise RuntimeError("Active training instance is missing")

    @property
    def active_index(self):
        for index, instance in enumerate(self.instances):
            if instance.instance_id == self.active_instance_id:
                return index
        raise RuntimeError("Active training instance is missing")

    @property
    def active_state(self):
        return self.active_instance.state

    @property
    def active_session(self):
        return self.active_instance.session

    def set_active_session(self, session):
        self.active_instance.session = session

    def clear_active_session_continuity(self):
        self.clear_session_continuity(self.active_instance)

    def clear_session_continuity(self, instance, *, release_writer=True):
        if release_writer:
            self.release_writer(instance)
        instance.session = None
        instance.last_running = False
        instance.starting = False

    def add_instance(self):
        if not self.can_add_instance():
            raise ValueError(
                f"Only {self.supported_max} training instances are supported"
            )
        instance_id = self._next_instance_id
        self._next_instance_id += 1
        previous = self.active_instance
        self._set_instance_display(previous, False)
        instance = TrainingInstance(
            instance_id=instance_id,
            label=f"Instance {instance_id}",
            state=TrainingUIState(),
        )
        self.instances.append(instance)
        self.active_instance_id = instance_id
        self._set_instance_display(instance, self.display_on)
        return instance

    def can_add_instance(self):
        return len(self.instances) < self.supported_max

    def add_requires_confirmation(self):
        return False

    def select_instance(self, instance_id):
        previous = self.active_instance
        for instance in self.instances:
            if instance.instance_id == instance_id:
                if instance.instance_id != self.active_instance_id:
                    if previous.state.display_on:
                        self._set_instance_display(previous, False)
                self.active_instance_id = instance_id
                self._set_instance_display(instance, self.display_on)
                return instance
        raise ValueError(f"Unknown training instance {instance_id}")

    def select_relative_instance(self, delta):
        if len(self.instances) <= 1:
            return self.active_instance
        index = (self.active_index + int(delta)) % len(self.instances)
        return self.select_instance(self.instances[index].instance_id)

    def _insert_new_instance(self):
        instance_id = self._next_instance_id
        self._next_instance_id += 1
        instance = TrainingInstance(
            instance_id=instance_id,
            label=f"Instance {instance_id}",
            state=TrainingUIState(),
        )
        self.instances.append(instance)
        return instance

    def remove_active_stopped_instance(self):
        if len(self.instances) <= 1:
            return False
        index = self.active_index
        instance = self.instances[index]
        if self.is_running_or_stopping(instance):
            return False
        self.disable_display(instance)
        self.release_writer(instance)
        self.instances.pop(index)
        next_index = min(index, len(self.instances) - 1)
        self.active_instance_id = self.instances[next_index].instance_id
        self._set_instance_display(self.active_instance, self.display_on)
        return True

    def request_close_active_instance(self):
        index = self.active_index
        instance = self.instances[index]
        if self.is_running_or_stopping(instance):
            self.disable_display(instance)
            self.request_stop(instance)
            instance.pending_removal = True
            if len(self.instances) == 1:
                replacement = self._insert_new_instance()
                self.active_instance_id = replacement.instance_id
            else:
                next_index = (index + 1) % len(self.instances)
                if self.instances[next_index] is instance:
                    next_index = 0
                self.active_instance_id = self.instances[next_index].instance_id
            self._set_instance_display(self.active_instance, self.display_on)
            return "pending"
        if self.remove_active_stopped_instance():
            return "removed"
        return "last"

    def active_position_text(self):
        width = max(2, len(str(len(self.instances))))
        return f"{self.active_index + 1:0{width}d}/{len(self.instances):0{width}d}"

    def running_count(self):
        return len(self.running_instances())

    def running_count_text(self):
        return f"{self.running_count():02d}>"

    def instance_summary_text(self):
        width = max(2, len(str(len(self.instances))))
        return f"{len(self.instances):0{width}d}"

    def status_for(self, instance):
        return instance.session.status if instance.session is not None else None

    def is_running_or_stopping(self, instance):
        status = self.status_for(instance)
        return bool(
            getattr(status, "running", False)
            or getattr(status, "stopping", False)
        )

    def running_instances(self):
        return [
            instance
            for instance in self.instances
            if self.is_running_or_stopping(instance)
        ]

    def active_run_instances(self):
        return [
            instance
            for instance in self.instances
            if instance.starting or self.is_running_or_stopping(instance)
        ]

    def run_indicator_text(self):
        active_instances = self.active_run_instances()
        if not active_instances:
            return ""
        run_modes = {
            instance.run_mode or _default_independent_run_mode(instance)
            for instance in active_instances
        }
        run_mode = next(iter(run_modes)) if len(run_modes) == 1 else "Mixed"
        width = max(2, len(str(len(self.instances))))
        return f"{len(active_instances):0{width}d} {run_mode}"

    def non_active_running_instances(self):
        return [
            instance
            for instance in self.running_instances()
            if instance.instance_id != self.active_instance_id
        ]

    def back_action(self):
        if self.active_run_instances():
            return "blocked"
        return "exit"

    def background_instances_running(self):
        return bool(self.non_active_running_instances())

    def any_instance_running(self):
        return bool(self.running_instances())

    def future_changes_effective(self):
        return bool(
            self.batch_scheduling.apply_to_all_open_instances
            and not self.any_instance_running()
        )

    def selected_ship_counts(self):
        counts: dict[str, int] = {}
        for instance in self.instances:
            ship = instance.state.selected_ship
            if ship is not None:
                counts[ship] = counts.get(ship, 0) + 1
        return counts

    def has_duplicate_selected_ships(self):
        return any(count > 1 for count in self.selected_ship_counts().values())

    def can_select_ship(self, ship, *, instance=None):
        instance = instance or self.active_instance
        return sum(
            1
            for other in self.instances
            if other is not instance and other.state.selected_ship == ship
        ) < MODEL_SLOT_COUNT

    def normalize_open_ship_slots(self):
        by_ship: dict[str, list[TrainingInstance]] = {}
        for instance in sorted(self.instances, key=lambda item: item.instance_id):
            ship = instance.state.selected_ship
            if ship is not None:
                by_ship.setdefault(ship, []).append(instance)
        for matching in by_ship.values():
            for instance in matching[MODEL_SLOT_COUNT:]:
                instance.state.selected_ship = None
                instance.state.selected_slot = 1
            used = set()
            for instance in matching[:MODEL_SLOT_COUNT]:
                desired = int(instance.state.selected_slot)
                if desired in used:
                    desired = next(
                        slot
                        for slot in range(1, MODEL_SLOT_COUNT + 1)
                        if slot not in used
                    )
                    instance.state.selected_slot = desired
                used.add(desired)

    def propagate_future_changes(
        self,
        source_instance,
        *,
        scalar_fields=(),
        reward_labels=(),
        slot_label_indices=(),
    ):
        if self._suspend_future_propagation or not self.future_changes_effective():
            return
        allow_slot_changes = not self.has_duplicate_selected_ships()
        source = source_instance.state
        scalar_fields = tuple(scalar_fields)
        reward_labels = tuple(reward_labels)
        slot_label_indices = tuple(slot_label_indices) if allow_slot_changes else ()
        for instance in self.instances:
            if instance is source_instance:
                continue
            target = instance.state
            for field_name in scalar_fields:
                setattr(target, field_name, getattr(source, field_name))
                if field_name == "starting_epsilon":
                    target.current_epsilon = source.current_epsilon
            for label in reward_labels:
                target.rewards[label] = source.rewards[label]
            if target.selected_ship is not None:
                for index in slot_label_indices:
                    target.slot_labels[index] = source.slot_labels[index]

    def propagate_selected_slot(self, source_instance):
        if not self.future_changes_effective() or self.has_duplicate_selected_ships():
            return
        selected_slot = source_instance.state.selected_slot
        for instance in self.instances:
            if instance is not source_instance and instance.state.selected_ship is not None:
                instance.state.selected_slot = selected_slot

    def coordinated_run_active(self):
        session = self.batch_scheduling.coordinated_session
        return bool(session is not None and session.active)

    def _set_instance_display(self, instance, enabled):
        enabled = bool(enabled)
        changed = instance.state.display_on != enabled
        instance.state.display_on = enabled
        if (changed or not enabled) and instance.session is not None and (
            not enabled or self.is_running_or_stopping(instance)
        ):
            instance.session.set_display_on(enabled)

    def disable_display(self, instance):
        self._set_instance_display(instance, False)

    def set_active_display(self, enabled):
        self.display_on = bool(enabled)
        active_instance = self.active_instance
        if enabled:
            for instance in self.instances:
                if instance is not active_instance and instance.state.display_on:
                    self._set_instance_display(instance, False)
            self._set_instance_display(active_instance, True)
        elif active_instance.state.display_on:
            self.disable_display(active_instance)

    def request_stop(self, instance):
        if instance.session is not None:
            instance.session.request_stop()

    def request_stop_active(self):
        self.disable_display(self.active_instance)
        self.request_stop(self.active_instance)

    def request_stop_all_running(self):
        if self.coordinated_run_active():
            self.batch_scheduling.coordinated_session.request_stop()
            return
        for instance in self.running_instances():
            self.disable_display(instance)
            self.request_stop(instance)

    def join_all_sessions(self):
        """Wait without a timeout for every distinct training owner to finish."""

        owners = []
        coordinated = self.batch_scheduling.coordinated_session
        if coordinated is not None:
            owners.append(coordinated)
        for instance in self.instances:
            session = instance.session
            if session is None:
                continue
            owners.append(getattr(session, "_scheduler", session))
        seen = set()
        for owner in owners:
            identity = id(owner)
            if identity in seen:
                continue
            seen.add(identity)
            join = getattr(owner, "join", None)
            if callable(join):
                join()

    def set_apply_future_changes_to_all(self, enabled):
        self.batch_scheduling.apply_to_all_open_instances = bool(enabled)

    def set_batch_apply_to_all(self, enabled):
        """Backward-compatible alias for the former Batch-only preference."""
        self.set_apply_future_changes_to_all(enabled)

    def apply_batch_settings_to_all(self, source_state=None):
        source = source_state or self.active_state
        for instance in self.instances:
            apply_batch_settings(source, instance.state)

    def coordinated_batch_validation(self, slot_resolver, **kwargs):
        return validate_coordinated_batch_start(
            self,
            slot_resolver,
            **kwargs,
        )

    def reserve_writer(self, instance, ship, slot):
        self.release_stopped_writers()
        key = (ship, int(slot))
        owner_id = self._writer_reservations.get(key)
        if owner_id is not None and owner_id != instance.instance_id:
            return False
        self._writer_reservations[key] = instance.instance_id
        instance.writer_key = key
        return True

    def writer_owner(self, ship, slot):
        return self._writer_reservations.get((ship, int(slot)))

    def release_writer(self, instance):
        key = instance.writer_key
        if key is not None and self._writer_reservations.get(key) == instance.instance_id:
            del self._writer_reservations[key]
        instance.writer_key = None

    def release_stopped_writers(self):
        for instance in self.instances:
            if instance.writer_key is not None and not self.is_running_or_stopping(instance):
                self.release_writer(instance)

    def reserve_writers_for_slots(self, instance_slots):
        self.release_stopped_writers()
        keys = []
        seen_keys = set()
        for instance, slot in instance_slots:
            key = (slot.ship, int(slot.slot))
            if key in seen_keys:
                return False
            seen_keys.add(key)
            owner_id = self._writer_reservations.get(key)
            if owner_id is not None and owner_id != instance.instance_id:
                return False
            keys.append((instance, key))
        for instance, key in keys:
            self._writer_reservations[key] = instance.instance_id
            instance.writer_key = key
        return True

    def start_coordinated_session(self, scheduler):
        self.batch_scheduling.coordinated_session = scheduler
        proxies = scheduler.proxies
        for instance in self.instances:
            proxy = proxies.get(instance.instance_id)
            if proxy is not None:
                instance.session = proxy
                instance.last_running = False
                instance.state.running = True
                instance.state.display_on = False
                instance.starting = False
                instance.run_mode = "GPU Sync"
        scheduler.start()
        self._set_instance_display(self.active_instance, self.display_on)

    def cleanup_coordinated_session(self):
        session = self.batch_scheduling.coordinated_session
        if session is not None and not session.active:
            self.batch_scheduling.coordinated_session = None

    def cleanup_stopped_pending_removals(self):
        removed_active = False
        kept = []
        for instance in self.instances:
            if instance.pending_removal and not self.is_running_or_stopping(instance):
                self.release_writer(instance)
                removed_active = removed_active or instance.instance_id == self.active_instance_id
                continue
            kept.append(instance)
        if not kept:
            kept.append(self._insert_new_instance())
        self.instances = kept
        if removed_active or not any(
            instance.instance_id == self.active_instance_id
            for instance in self.instances
        ):
            self.active_instance_id = self.instances[0].instance_id
            self._set_instance_display(self.active_instance, self.display_on)
        self.release_stopped_writers()


_TRAINING_UI_STATE_FIELDS = frozenset(TrainingUIState.__dataclass_fields__)


def _training_ui_state_to_json(state):
    payload = {}
    for field_name in _TRAINING_UI_STATE_FIELDS:
        value = getattr(state, field_name)
        if field_name in {"display_on", "running"}:
            payload[field_name] = False
        else:
            payload[field_name] = value
    payload[REWARD_SCALE_VERSION_METADATA_KEY] = REWARD_SCALE_VERSION
    return payload


def _training_ui_state_from_json(payload):
    state = TrainingUIState()
    if not isinstance(payload, dict):
        return state
    payload = with_current_reward_scale(
        _with_half_life_keys(_with_action_frame_span_key(payload))
    )
    for field_name, value in payload.items():
        if field_name not in _TRAINING_UI_STATE_FIELDS:
            continue
        if field_name == "selected_ship" and value not in SHIP_DEFINITIONS:
            value = None
        elif field_name == "selected_slot":
            try:
                value = max(1, min(MODEL_SLOT_COUNT, int(value)))
            except (TypeError, ValueError):
                value = 1
        elif field_name == "slot_labels":
            if not isinstance(value, list):
                value = ["", "", "", ""]
            value = [str(item) for item in value[:MODEL_SLOT_COUNT]]
            value.extend([""] * (MODEL_SLOT_COUNT - len(value)))
        elif field_name == "rewards":
            if not isinstance(value, dict):
                value = dict(state.rewards)
            else:
                rewards = dict(state.rewards)
                for label in REWARD_LABELS:
                    if label not in value:
                        continue
                    try:
                        rewards[label] = float(value[label])
                    except (TypeError, ValueError):
                        pass
                value = rewards
        elif field_name == "training_device":
            valid_devices = {device for device, _label in TRAINING_DEVICE_LABELS}
            if value not in valid_devices:
                value = default_training_device()
        elif field_name == "synchronize_cpu_runs":
            value = bool(value)
        elif field_name == "go_to_batch_enabled":
            value = bool(value)
        elif field_name == "go_to_batch_number":
            value = normalize_go_to_batch_number(value)
        elif field_name == "go_to_epsilon_enabled":
            value = bool(value)
        elif field_name == "go_to_epsilon_value":
            value = normalize_go_to_epsilon_value(value)
        elif field_name == "discount_half_life":
            value = normalize_discount_half_life(value)
        elif field_name == "reward_scheme":
            if value not in REWARD_SCHEMES:
                value = REWARD_SCHEME_CLASSIC
        elif field_name == "epsilon_decay_half_life":
            value = normalize_decay_half_life(value, DEFAULT_EPSILON_DECAY_HALF_LIFE)
        elif field_name == "baseline_decay_half_life":
            value = normalize_decay_half_life(value, DEFAULT_BASELINE_DECAY_HALF_LIFE)
        elif field_name in {"display_on", "running"}:
            value = False
        setattr(state, field_name, value)
    try:
        has_ai_opponents = float(state.ai_opponent_chance) > 0.0
    except (TypeError, ValueError):
        has_ai_opponents = False
        state.ai_opponent_chance = 0.0
    state.opponent_mode = "all" if has_ai_opponents else "simple"
    return state


def training_instance_manager_to_json(manager):
    return {
        "version": TRAIN_AI_SESSION_VERSION,
        "active_tab": manager.active_tab,
        "active_instance_id": manager.active_instance_id,
        "next_instance_id": manager._next_instance_id,
        "tooltips_enabled": manager.tooltips_enabled,
        "batch_scheduling": {
            "apply_to_all_open_instances": manager.batch_scheduling.apply_to_all_open_instances,
        },
        "instances": [
            {
                "instance_id": instance.instance_id,
                "label": instance.label,
                "state": _training_ui_state_to_json(instance.state),
            }
            for instance in manager.instances
        ],
    }


def training_instance_manager_from_json(payload):
    manager = TrainingInstanceManager()
    if not isinstance(payload, dict):
        return manager
    raw_instances = payload.get("instances")
    if not isinstance(raw_instances, list) or not raw_instances:
        return manager

    instances = []
    used_ids = set()
    legacy_tabs: dict[int, str] = {}
    for raw_instance in raw_instances[: manager.supported_max]:
        if not isinstance(raw_instance, dict):
            continue
        try:
            instance_id = int(raw_instance.get("instance_id", len(instances) + 1))
        except (TypeError, ValueError):
            instance_id = len(instances) + 1
        if instance_id <= 0 or instance_id in used_ids:
            instance_id = max(used_ids, default=0) + 1
        used_ids.add(instance_id)
        raw_state = raw_instance.get("state")
        if (
            isinstance(raw_state, dict)
            and raw_state.get("active_tab") in (*TRAIN_AI_TABS, "batch")
        ):
            legacy_tabs[instance_id] = raw_state["active_tab"]
        label = str(raw_instance.get("label") or f"Instance {instance_id}")
        instances.append(
            TrainingInstance(
                instance_id=instance_id,
                label=label,
                state=_training_ui_state_from_json(raw_state),
            )
        )
    if not instances:
        return manager

    manager.instances = instances
    manager.normalize_open_ship_slots()
    try:
        active_instance_id = int(payload.get("active_instance_id", instances[0].instance_id))
    except (TypeError, ValueError):
        active_instance_id = instances[0].instance_id
    if active_instance_id not in used_ids:
        active_instance_id = instances[0].instance_id
    manager.active_instance_id = active_instance_id
    manager.tooltips_enabled = bool(payload.get("tooltips_enabled", True))
    active_tab = payload.get("active_tab")
    if active_tab == "batch":
        active_tab = "regimen"
    if active_tab not in TRAIN_AI_TABS:
        # Version 1 stored the tab separately on every instance. Adopt the
        # active instance's tab when migrating to the UI-wide selection.
        active_tab = legacy_tabs.get(active_instance_id)
        if active_tab == "batch":
            active_tab = "regimen"
    manager.active_tab = active_tab if active_tab in TRAIN_AI_TABS else "trainee"
    try:
        next_instance_id = int(payload.get("next_instance_id", 0) or 0)
    except (TypeError, ValueError):
        next_instance_id = 0
    manager._next_instance_id = max(next_instance_id, max(used_ids) + 1)
    batch_scheduling = payload.get("batch_scheduling")
    if isinstance(batch_scheduling, dict):
        manager.batch_scheduling.apply_to_all_open_instances = bool(
            batch_scheduling.get("apply_to_all_open_instances", False)
        )
    return manager


def save_training_ui_session(manager, path=TRAIN_AI_SESSION_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(training_instance_manager_to_json(manager), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temp_path.replace(path)


def load_training_ui_session(path=TRAIN_AI_SESSION_PATH):
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return TrainingInstanceManager()
    return training_instance_manager_from_json(payload)


def _default_independent_run_mode(instance):
    device = independent_training_device(instance.state.training_device).upper()
    return f"{device} Async"


def _instance_status_text(instance):
    if instance.starting:
        return "Starting"
    status = instance.session.status if instance.session is not None else None
    if status is None:
        return "Stopped"
    if getattr(status, "error", None):
        return "Error"
    return _current_batch_status_label(status)


def _instance_model_text(instance):
    state = instance.state
    if state.selected_ship is None or state.selected_slot is None:
        return "-------------"
    return f"{state.selected_ship}-{state.selected_slot:02d}"


def _format_position_ranges(positions) -> str:
    values = sorted(set(int(position) for position in positions))
    if not values:
        return ""
    ranges = []
    start = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append((start, previous))
        start = previous = value
    ranges.append((start, previous))
    return ", ".join(
        f"{first:02d}" if first == last else f"{first:02d}-{last:02d}"
        for first, last in ranges
    )


def eligible_user_model_deletion_targets(manager, repository, slot):
    """Return unique user models and open instances eligible for a slot deletion."""

    slot = int(slot)
    targets = []
    affected_instances = []
    seen_targets = set()
    for instance in manager.instances:
        ship = instance.state.selected_ship
        if ship is None:
            continue
        candidate = repository.slot_for(ship, slot)
        if not candidate.is_user:
            continue
        affected_instances.append(instance)
        key = (str(candidate.ship), int(candidate.slot))
        if key not in seen_targets:
            seen_targets.add(key)
            targets.append(candidate)
    return tuple(targets), tuple(affected_instances)


def bulk_delete_confirmation_text(
    manager,
    affected_instances,
    *,
    target_count,
    slot,
) -> str:
    positions_by_id = {
        instance.instance_id: position
        for position, instance in enumerate(manager.instances, start=1)
    }
    positions = (
        positions_by_id[instance.instance_id]
        for instance in affected_instances
    )
    model_word = "model" if int(target_count) == 1 else "models"
    return (
        f"Delete ALL {int(target_count)} user {model_word} in list slot {int(slot):02d} "
        f"for eligible instances {_format_position_ranges(positions)}? This permanently "
        "deletes their checkpoints, metadata, and replay data. Type yes to confirm."
    )


def clear_deleted_model_references(manager, targets) -> None:
    """Clear UI and stopped-session references to deleted model files."""

    deleted_keys = {(str(target.ship), int(target.slot)) for target in targets}
    for instance in manager.instances:
        state = instance.state
        for ship, slot in deleted_keys:
            if state.selected_ship == ship and 1 <= slot <= len(state.slot_labels):
                state.slot_labels[slot - 1] = ""
        if (state.loaded_ship, state.loaded_slot) in deleted_keys:
            state.loaded_ship = None
            state.loaded_slot = None
            state.loaded_architecture = None
            state.loaded_training = None
        session_slot = getattr(instance.session, "slot", None)
        session_key = (
            (str(session_slot.ship), int(session_slot.slot))
            if session_slot is not None
            else None
        )
        if session_key in deleted_keys:
            manager.clear_session_continuity(instance)


LEGACY_REWARD_SCALE_RESUME_WARNING = (
    "{model} was trained with rewards 40 times today's scale, so its value "
    "estimates will take time to relearn. Continue?"
)


def legacy_reward_scale_resume(metadata) -> bool:
    """Whether starting resumes a trained model saved under the old reward
    scale, whose value estimates are 40 times too large."""

    if not isinstance(metadata, Mapping):
        return False
    if reward_scale_version(metadata.get("training")) >= REWARD_SCALE_VERSION:
        return False
    progress = metadata.get("progress", {})
    if not isinstance(progress, Mapping):
        return False
    try:
        return int(progress.get("completed_batches", 0)) > 0
    except (TypeError, ValueError):
        return False


def legacy_reward_scale_note(count: int) -> str:
    """Sentence added to a start prompt for ``count`` old-scale models."""

    if count <= 0:
        return ""
    if count == 1:
        subject = "1 model was"
    else:
        subject = f"{count} models were"
    return (
        f" {subject} trained with rewards 40 times today's scale and will "
        "take time to relearn value estimates."
    )


def coordinated_reset_confirmation_text(manager, affected_instances) -> str:
    affected = tuple(affected_instances)
    positions_by_id = {
        instance.instance_id: position
        for position, instance in enumerate(manager.instances, start=1)
    }
    positions = [positions_by_id[instance.instance_id] for instance in affected]
    count = len(affected)
    if count == 1:
        instance = affected[0]
        subject = (
            f"{positions_by_id[instance.instance_id]:02d} "
            f"({_instance_model_text(instance)})"
        )
        return (
            f"The saved model for {subject} is incompatible with the current "
            "observation encoding or architecture. Starting will reset its "
            "checkpoint, replay data, and progress. Continue?"
        )
    if count == len(manager.instances):
        subject = f"all {count} open instances"
    elif count <= 4:
        subject = ", ".join(
            f"{positions_by_id[instance.instance_id]:02d} ({_instance_model_text(instance)})"
            for instance in affected
        )
    else:
        return (
            f"The {count} saved models in instances {_format_position_ranges(positions)} "
            "are incompatible with the current observation encoding or architecture. "
            "Starting will reset their checkpoints, replay data, and progress. Continue?"
        )
    return (
        f"Saved models for {subject} are incompatible with the current observation "
        "encoding or architecture. Starting will reset their checkpoints, replay "
        "data, and progress. Continue?"
    )


def _instance_row_parts(position, instance):
    status = _instance_status_text(instance)
    return f"{position:02d}] {_instance_model_text(instance):>13} ", status


def _instance_status_color(status):
    if status in {"Stopped", "Error"}:
        return (255, 80, 80)
    if status in {"Starting", "Stopping"}:
        return (
            (255, 255, 0)
            if (pygame.time.get_ticks() // RunIndicator.BLINK_HALF_PERIOD_MS) % 2 == 0
            else (135, 135, 0)
        )
    if status == "Waiting":
        return (255, 255, 0)
    return ui.BRIGHT_GREEN


def _wheel_step(value):
    if value > 0:
        return -1
    if value < 0:
        return 1
    return 0


@dataclass(frozen=True)
class TrainingLayout:
    control_rect: pygame.Rect
    arena_rect: pygame.Rect
    content_rect: pygame.Rect
    tab_box_rect: pygame.Rect
    hud_rects: tuple[pygame.Rect, pygame.Rect]


def training_layout():
    hud_gap = 8
    hud_left = TAB_MARGIN
    hud_width = (CONTROL_WIDTH - 2 * TAB_MARGIN - hud_gap) // 2
    hud_height = const.SCREEN_HEIGHT - HUD_TOP - HUD_BOTTOM_MARGIN
    return TrainingLayout(
        control_rect=pygame.Rect(0, 0, CONTROL_WIDTH, const.SCREEN_HEIGHT),
        arena_rect=pygame.Rect(
            CONTROL_WIDTH, 0, const.SCREEN_HEIGHT, const.SCREEN_HEIGHT
        ),
        content_rect=pygame.Rect(
            0, CONTENT_TOP, CONTROL_WIDTH, CONTENT_VIEW_HEIGHT
        ),
        tab_box_rect=pygame.Rect(
            0,
            CONTENT_TOP,
            CONTROL_WIDTH,
            APPLY_ALL_STRIP_BOTTOM - CONTENT_TOP,
        ),
        hud_rects=(
            pygame.Rect(hud_left, HUD_TOP, hud_width, hud_height),
            pygame.Rect(
                hud_left + hud_width + hud_gap,
                HUD_TOP,
                hud_width,
                hud_height,
            ),
        ),
    )


def _draw_tab_box_border(surface, rect, color=const.TAB_BUTTON_COLOR):
    """Draw the tab enclosure with stronger vertical rails."""
    rect = pygame.Rect(rect)
    pygame.draw.rect(
        surface,
        color,
        rect,
        TAB_BOX_BORDER_WIDTH,
    )
    vertical_width = min(TAB_BOX_VERTICAL_BORDER_WIDTH, rect.width // 2)
    pygame.draw.rect(
        surface,
        color,
        (rect.left, rect.top, vertical_width, rect.height),
    )
    pygame.draw.rect(
        surface,
        color,
        (rect.right - vertical_width, rect.top, vertical_width, rect.height),
    )


def _draw_instance_control_border(surface, rect):
    """Draw the shared border used by controls in the instance strip."""
    pygame.draw.rect(
        surface,
        INSTANCE_BORDER_COLOR,
        rect,
        INSTANCE_BORDER_WIDTH,
        border_radius=5,
    )


def _trainee_action_button_width(font):
    """Return one stable width that fits every trainee action label."""
    label_width = font.size(TRAINEE_ACTION_LONGEST_LABEL)[0]
    padded_width = label_width + 2 * TRAINEE_ACTION_HORIZONTAL_PADDING
    return min(CONTROL_WIDTH - 2 * TAB_MARGIN, padded_width)


class TabButton(ui_button.Button):
    def __init__(self, x, y, width, height, text, callback):
        super().__init__(
            x, y, width, height, text, callback,
            bg_color=(*const.TAB_BUTTON_COLOR, const.TAB_BUTTON_NORMAL_ALPHA), 
            hover_color=(*const.TAB_BUTTON_COLOR, const.TAB_BUTTON_HOVER_ALPHA)
        )
        self.accent_color = const.TAB_BUTTON_COLOR
        self.active = False

    def draw(self, surface, font, mouse_pos=None):
        if not self.enabled:
            color = (*ui.DARK_GREY, 255)
        else:
            if mouse_pos is None:
                mouse_pos = pygame.mouse.get_pos()
            color = (
                (*self.accent_color, const.TAB_BUTTON_HOVER_ALPHA)
                if self.rect.collidepoint(mouse_pos) and not self.active
                else (*self.accent_color, const.TAB_BUTTON_NORMAL_ALPHA)
            )
            if self.active:
                color = (*self.accent_color, const.TAB_BUTTON_SELECTED_ALPHA)

        button_surface = pygame.Surface(
            (self.rect.width, self.rect.height), pygame.SRCALPHA
        )
        
        # Fill button with color
        pygame.draw.rect(
            button_surface, color, button_surface.get_rect(), 
            border_top_left_radius=5, border_top_right_radius=5
        )

        # Keep the tab outline opaque while the fill uses normal/hover/selected alpha.
        pygame.draw.rect(
            button_surface, self.accent_color, button_surface.get_rect(), width=2,
            border_top_left_radius=5, border_top_right_radius=5
        )

        # Remove the bottom 2 pixels of the outline so the active tab joins the box.
        # We start at x=2 and width is width-4 to preserve the left and right borders
        button_surface.fill(color, pygame.Rect(2, self.rect.height - 2, self.rect.width - 4, 2))

        text_surf = font.render(self.text, True, self.text_color)
        text_rect = text_surf.get_rect(center=button_surface.get_rect().center)
        button_surface.blit(text_surf, text_rect)

        surface.blit(button_surface, self.rect)


class TabScopeCheckbox(ui_button.Checkbox):
    """Square-edged checkbox strip styled as part of the tab box."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.accent_color = const.TAB_BUTTON_COLOR

    def draw(self, surface, font, mouse_pos=None):
        if not self.enabled:
            color = (*ui.DARK_GREY, 255)
        else:
            if mouse_pos is None:
                mouse_pos = pygame.mouse.get_pos()
            alpha = (
                const.TAB_BUTTON_SELECTED_ALPHA
                if self.rect.collidepoint(mouse_pos)
                else const.TAB_BUTTON_NORMAL_ALPHA
            )
            color = (*self.accent_color, alpha)

        button_surface = pygame.Surface(self.rect.size, pygame.SRCALPHA)
        pygame.draw.rect(button_surface, color, button_surface.get_rect())
        text_color = self.text_color if self.enabled else ui.LIGHT_GREY
        text_surf = font.render(self.text, True, text_color)
        button_surface.blit(
            text_surf,
            text_surf.get_rect(center=button_surface.get_rect().center),
        )
        surface.blit(button_surface, self.rect)

        box = pygame.Rect(self.rect.x + 11, self.rect.centery - 9, 18, 18)
        box_color = ui.WHITE if self.enabled else ui.GREY
        checked_color = ui.BRIGHT_GREEN if self.enabled else ui.GREY
        pygame.draw.rect(surface, box_color, box, 2)
        if self.is_checked:
            pygame.draw.lines(
                surface,
                checked_color,
                False,
                [
                    (box.left + 3, box.centery),
                    (box.centerx - 1, box.bottom - 4),
                    (box.right - 3, box.top + 3),
                ],
                3,
            )


class HelpCheckbox(ui_button.Checkbox):
    """Compact Help toggle with a checkbox and circled question-mark icon."""

    def __init__(self, x, y, width, height, *, initial_state=True):
        circle_center_x = (
            HELP_CONTROL_PADDING
            + HELP_CHECKBOX_SIZE
            + HELP_CONTROL_GAP
            + HELP_ICON_DIAMETER // 2
        )
        super().__init__(
            x,
            y,
            width,
            height,
            "?",
            initial_state=initial_state,
            text_offset=(circle_center_x - width // 2, 0),
            box_offset=(HELP_CONTROL_PADDING - 11, 0),
        )
        self.circle_center_x = circle_center_x

    def draw(self, surface, font, mouse_pos=None):
        super().draw(surface, font, mouse_pos)
        circle_color = ui.WHITE if self.enabled else ui.GREY
        pygame.draw.circle(
            surface,
            circle_color,
            (self.rect.x + self.circle_center_x, self.rect.centery),
            HELP_ICON_DIAMETER // 2,
            2,
        )


class RunIndicator:
    """Noninteractive footer status shown while training is active."""

    BLINK_HALF_PERIOD_MS = 400
    TRANSITION_COLOR = (255, 255, 0)
    TRANSITION_DIM_COLOR = (135, 135, 0)

    def __init__(self, rect, manager, transition_provider=None):
        self.rect = pygame.Rect(rect)
        self.manager = manager
        self.transition_provider = transition_provider

    @property
    def transition(self):
        if self.transition_provider is not None:
            transition = self.transition_provider()
            if transition is not None:
                return transition
        starting = tuple(
            instance
            for instance in self.manager.active_run_instances()
            if instance.starting
        )
        if not starting:
            return None
        return "Starting", len(starting)

    @property
    def text(self):
        transition = self.transition
        if transition is not None:
            phase, count = transition
            width = max(2, len(str(len(self.manager.instances))))
            return f"{int(count):0{width}d} {phase}"
        return self.manager.run_indicator_text()

    @property
    def visible(self):
        return bool(self.text)

    def draw(self, surface, font):
        if not self.visible:
            return
        transition = self.transition
        transition_active = transition is not None
        border_color = (
            self.TRANSITION_COLOR if transition_active else ui.BRIGHT_GREEN
        )
        indicator_surface = pygame.Surface(self.rect.size, pygame.SRCALPHA)
        indicator_surface.fill((*ui.BLACK, 255))
        pygame.draw.rect(
            indicator_surface,
            border_color,
            indicator_surface.get_rect(),
            INSTANCE_BORDER_WIDTH,
            border_radius=5,
        )

        if transition_active:
            text_color = (
                self.TRANSITION_COLOR
                if (pygame.time.get_ticks() // self.BLINK_HALF_PERIOD_MS) % 2 == 0
                else self.TRANSITION_DIM_COLOR
            )
            rendered = font.render(self.text, True, text_color)
            text_rect = rendered.get_rect(center=indicator_surface.get_rect().center)
        else:
            triangle_left = 12
            triangle_half_height = 7
            triangle_width = 11
            triangle_color = (
                ui.BRIGHT_GREEN
                if (pygame.time.get_ticks() // self.BLINK_HALF_PERIOD_MS) % 2 == 0
                else ui.BLACK
            )
            pygame.draw.polygon(
                indicator_surface,
                triangle_color,
                (
                    (triangle_left, self.rect.height // 2 - triangle_half_height),
                    (triangle_left, self.rect.height // 2 + triangle_half_height),
                    (triangle_left + triangle_width, self.rect.height // 2),
                ),
            )
            rendered = font.render(self.text, True, ui.BRIGHT_GREEN)
            text_rect = rendered.get_rect(
                midleft=(triangle_left + triangle_width + 9, self.rect.height // 2)
            )
        indicator_surface.blit(rendered, text_rect)
        surface.blit(indicator_surface, self.rect)


class InstanceDropdown:
    def __init__(self, rect, manager, callback):
        self.rect = pygame.Rect(rect)
        self.manager = manager
        self.callback = callback
        self.enabled = True
        self.expanded = False
        self.scroll_index = 0
        self.row_height = INSTANCE_CONTROL_HEIGHT
        self.max_visible_rows = INSTANCE_DROPDOWN_MAX_VISIBLE_ROWS

    def visible_row_count(self):
        available_height = max(
            0,
            const.SCREEN_HEIGHT - (self.rect.bottom + 4) - INSTANCE_TOP,
        )
        rows_that_fit = max(1, available_height // self.row_height)
        return min(
            self.max_visible_rows,
            rows_that_fit,
            max(1, len(self.manager.instances)),
        )

    def list_rect(self):
        visible_rows = self.visible_row_count()
        return pygame.Rect(
            self.rect.x,
            self.rect.bottom + 4,
            self.rect.width,
            self.row_height * visible_rows,
        )

    def _visible_instances(self):
        visible_rows = self.visible_row_count()
        max_scroll = max(0, len(self.manager.instances) - visible_rows)
        self.scroll_index = max(0, min(self.scroll_index, max_scroll))
        end = self.scroll_index + visible_rows
        return self.manager.instances[self.scroll_index:end]

    def _select_at_pos(self, pos):
        list_rect = self.list_rect()
        if not list_rect.collidepoint(pos):
            return False
        row = (pos[1] - list_rect.y) // self.row_height
        index = self.scroll_index + row
        if 0 <= index < len(self.manager.instances):
            self.callback(self.manager.instances[index].instance_id)
            self.expanded = False
            return True
        return False

    def handle_event(self, event, sound_manager=None):
        if not self.enabled:
            self.expanded = False
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.expanded = not self.expanded
                if sound_manager:
                    sound_manager.play_sound("menu")
                return True
            if self.expanded:
                selected = self._select_at_pos(event.pos)
                if selected and sound_manager:
                    sound_manager.play_sound("menu")
                if not selected:
                    self.expanded = False
                return selected
        elif (
            event.type == pygame.MOUSEBUTTONDOWN
            and event.button in (4, 5)
            and self.expanded
            and self.list_rect().collidepoint(event.pos)
        ):
            direction = -1 if event.button == 4 else 1
            max_scroll = max(0, len(self.manager.instances) - self.visible_row_count())
            self.scroll_index = max(0, min(max_scroll, self.scroll_index + direction))
            return True
        elif (
            event.type == pygame.MOUSEWHEEL
            and self.expanded
        ):
            mouse_pos = getattr(event, "pos", None)
            if mouse_pos is None:
                mouse_pos = pygame.mouse.get_pos()
            if not self.list_rect().collidepoint(mouse_pos):
                return False
            max_scroll = max(0, len(self.manager.instances) - self.visible_row_count())
            direction = _wheel_step(event.y)
            self.scroll_index = max(0, min(max_scroll, self.scroll_index + direction))
            return True
        return False

    def draw(self, surface, font, mouse_pos=None, *, draw_list=True):
        if mouse_pos is None:
            mouse_pos = pygame.mouse.get_pos()
        if self.enabled:
            bg_color = (
                INSTANCE_DROPDOWN_HOVER_COLOR
                if self.rect.collidepoint(mouse_pos)
                else INSTANCE_DROPDOWN_COLOR
            )
        else:
            bg_color = ui.DARK_GREY
        pygame.draw.rect(surface, bg_color, self.rect, border_radius=5)
        border_color = INSTANCE_BORDER_COLOR if self.enabled else ui.GREY
        pygame.draw.rect(surface, border_color, self.rect, INSTANCE_BORDER_WIDTH, border_radius=5)
        active_position = self.manager.active_index + 1
        prefix, status = _instance_row_parts(
            active_position,
            self.manager.active_instance,
        )
        self._draw_row_text(
            surface,
            font,
            self.rect.inflate(-6, -4),
            prefix,
            status,
            enabled=self.enabled,
        )
        arrow = font.render(
            "^" if self.expanded else "v",
            True,
            ui.WHITE if self.enabled else ui.GREY,
        )
        surface.blit(arrow, arrow.get_rect(midright=(self.rect.right - 8, self.rect.centery)))

        if not self.expanded or not draw_list:
            return
        self.draw_list(surface, font, mouse_pos)

    def draw_list(self, surface, font, mouse_pos=None):
        if not self.expanded:
            return
        if mouse_pos is None:
            mouse_pos = pygame.mouse.get_pos()
        list_rect = self.list_rect()
        pygame.draw.rect(surface, ui.BLACK, list_rect)
        pygame.draw.rect(surface, INSTANCE_BORDER_COLOR, list_rect, INSTANCE_BORDER_WIDTH)
        old_clip = surface.get_clip()
        inner_rect = list_rect.inflate(-6, -6)
        surface.set_clip(inner_rect.clip(old_clip))
        for offset, instance in enumerate(self._visible_instances()):
            index = self.scroll_index + offset
            row = pygame.Rect(
                inner_rect.x,
                inner_rect.y + offset * self.row_height,
                inner_rect.width,
                self.row_height,
            )
            if instance.instance_id == self.manager.active_instance_id:
                pygame.draw.rect(surface, (55, 80, 120), row.inflate(-2, -2))
            elif row.collidepoint(mouse_pos):
                pygame.draw.rect(surface, ui.DARK_GREY, row.inflate(-2, -2))
            prefix, status = _instance_row_parts(index + 1, instance)
            self._draw_row_text(surface, font, row, prefix, status)
        surface.set_clip(old_clip)

        visible_rows = self.visible_row_count()
        if len(self.manager.instances) > visible_rows:
            track = pygame.Rect(list_rect.right - 7, list_rect.y + 5, 3, list_rect.height - 10)
            pygame.draw.rect(surface, ui.DARK_GREY, track)
            ratio = visible_rows / len(self.manager.instances)
            thumb_h = max(12, int(track.height * ratio))
            max_scroll = len(self.manager.instances) - visible_rows
            thumb_y = track.y
            if max_scroll:
                thumb_y += int((track.height - thumb_h) * (self.scroll_index / max_scroll))
            pygame.draw.rect(surface, ui.LIGHT_GREY, pygame.Rect(track.x, thumb_y, track.width, thumb_h))

    def _draw_row_text(self, surface, font, rect, prefix, status, *, enabled=True):
        status_color = _instance_status_color(status) if enabled else ui.GREY
        status_surf = font.render(status, True, status_color)
        status_right = rect.right - 28
        status_rect = status_surf.get_rect(midright=(status_right, rect.centery))
        text_clip = pygame.Rect(
            rect.x + 8,
            rect.y,
            max(0, status_rect.left - rect.x - 18),
            rect.height,
        )
        old_clip = surface.get_clip()
        surface.set_clip(text_clip.clip(old_clip))
        prefix_surf = font.render(prefix, True, ui.WHITE if enabled else ui.GREY)
        x = rect.x + 8
        surface.blit(prefix_surf, prefix_surf.get_rect(midleft=(x, rect.centery)))
        surface.set_clip(old_clip)
        surface.blit(status_surf, status_rect)


def largest_fitting_font(texts, max_width, max_height=36, maximum=36, minimum=16):
    """Return the largest system font fitting every supplied label."""
    for size in range(maximum, minimum - 1, -1):
        font = pygame.font.SysFont(None, size)
        if all(
            font.size(text)[0] <= max_width and font.get_linesize() <= max_height
            for text in texts
        ):
            return font
    return pygame.font.SysFont(None, minimum)


def _format_reward(value):
    return f"{value:.3f}"


def _format_reward_scheme(value):
    return "Harm" if value == REWARD_SCHEME_HARM else "Classic"


def reward_labels_for_scheme(scheme) -> tuple[str, ...]:
    """The reward weights a scheme's pane shows and training uses."""

    return HARM_REWARD_LABELS if scheme == REWARD_SCHEME_HARM else CLASSIC_REWARD_LABELS


def effective_reward_weights(state) -> dict[str, float]:
    """The state's weights for its scheme, with the other scheme's at 0."""

    active = set(reward_labels_for_scheme(state.reward_scheme))
    return {
        label: float(state.rewards.get(label, 0.0)) if label in active else 0.0
        for label in REWARD_LABELS
    }


def _format_percent(value):
    return f"{int(value)}%"


def _format_short_count(value):
    value = int(value)
    sign = "-" if value < 0 else ""
    value = abs(value)
    for suffix, divisor in (("M", 1_000_000), ("k", 1_000)):
        if value >= divisor:
            scaled = value / divisor
            if scaled.is_integer():
                return f"{sign}{int(scaled)}{suffix}"
            return f"{sign}{scaled:.1f}{suffix}"
    return f"{sign}{value}"


def _format_replay_buffer_size(sample_count):
    megabytes = int(
        round(int(sample_count) * PACKED_REPLAY_SAMPLE_BYTES / 1_000_000)
    )
    return f"~{megabytes}MB"


def _format_update_to_data_ratio(minibatch_size, gradient_steps, samples_per_batch):
    ratio = _update_to_data_ratio(
        minibatch_size,
        gradient_steps,
        samples_per_batch,
    )
    decimal_places = 3 if 0.995 <= ratio < 1.0 else 2
    return f"{ratio:.{decimal_places}f}"


def _update_to_data_ratio(minibatch_size, gradient_steps, samples_per_batch):
    return int(minibatch_size) * int(gradient_steps) / int(samples_per_batch)


def _training_action_tooltip(text):
    """Return concise help for a dynamic training action label."""
    exact = {
        "Start": (
            "Start this instance. Select a trainee ship and name its AI slot "
            "before starting."
        ),
        "Starting": "Starting the requested training instance or instances.",
        "Stop": "Safely stop training for this instance.",
        "Stopping": "This instance is stopping and saving its latest progress.",
        "Start all eligible": (
            "Start every configured, eligible instance independently. Each AI "
            "slot must be named first."
        ),
        "Stop all": "Safely stop every independently running instance.",
        "Stopping all": "All independently running instances are stopping.",
        "Start synced": (
            "Start all open instances together in one coordinated training run."
        ),
        "Stop synced": "Safely stop the coordinated training run.",
        "Stopping synced": "The coordinated training run is stopping.",
        "Running synced": (
            "This instance belongs to a coordinated run; use Stop synced below."
        ),
        "Load": "Load the selected AI slot's saved model and training settings.",
        "Load all": "Load saved models and training settings for all eligible instances.",
        "X": "Permanently delete the selected AI slot's saved model after confirmation.",
        "X (ALL)": (
            "Permanently delete eligible saved models across all open instances "
            "after confirmation."
        ),
    }
    if text in exact:
        return exact[text]
    if str(text).endswith(" Loaded"):
        return "This AI slot's saved model and training settings are already loaded."
    return ""


def _reward_control_tooltip(reward_key, display_label=None):
    """Return reward help while respecting ship-specific presentation labels."""

    if display_label == "Maintain A2":
        return "Reward or penalize keeping the secondary ability active."
    return REWARD_CONTROL_TOOLTIPS.get(
        reward_key,
        f"Reward or penalize {str(display_label or reward_key).lower()}.",
    )


def _visible_content_control_rect(rect, content_rect, scroll_y=0):
    """Translate a tab-content rectangle to its visible screen rectangle."""
    translated = pygame.Rect(rect).move(
        pygame.Rect(content_rect).x,
        pygame.Rect(content_rect).y - int(scroll_y),
    )
    visible = translated.clip(content_rect)
    return visible if visible.width and visible.height else None


def _with_action_frame_span_key(values):
    """Map the legacy ``epsilon_frame_span`` key to ``action_frame_span``."""

    if not isinstance(values, dict):
        return values
    if LEGACY_EPSILON_FRAME_SPAN_METADATA_KEY not in values:
        return values
    updated = dict(values)
    legacy_value = updated.pop(LEGACY_EPSILON_FRAME_SPAN_METADATA_KEY)
    updated.setdefault(ACTION_FRAME_SPAN_METADATA_KEY, legacy_value)
    return updated


def _normalized_training_settings(training):
    if not isinstance(training, dict):
        return training
    training = dict(with_current_reward_scale(training))
    training.pop(REWARD_SCALE_VERSION_METADATA_KEY, None)
    scheme = training.pop(REWARD_SCHEME_METADATA_KEY, REWARD_SCHEME_CLASSIC)
    normalized = {}
    for group, settings in training.items():
        if isinstance(settings, dict):
            normalized[group] = dict(settings)
        else:
            normalized[group] = settings
    regimen = normalized.get("regimen")
    if isinstance(regimen, dict):
        regimen = _with_half_life_keys(_with_action_frame_span_key(regimen))
        normalized["regimen"] = regimen
        regimen.setdefault(
            REFLECTION_AUGMENTATION_METADATA_KEY,
            REFLECTION_AUGMENTATION_MODE,
        )
        if "starting_epsilon" not in regimen and "epsilon" in regimen:
            regimen["starting_epsilon"] = regimen["epsilon"]
        regimen.pop("current_epsilon", None)
        regimen.pop("epsilon", None)
        regimen.pop("current_baseline_use", None)
    rewards = normalized.get("rewards")
    if isinstance(rewards, dict):
        # Settings saved before the harm scheme had its default weights and
        # the classic scheme. The scheme compares with the rewards.
        for label, default in DEFAULT_HARM_REWARD_WEIGHTS.items():
            rewards.setdefault(label, default)
        rewards[REWARD_SCHEME_METADATA_KEY] = scheme
    opponent = normalized.get("opponent")
    if isinstance(opponent, dict):
        # The simple opponent's activity settings were retired with it.
        for key in RETIRED_OPPONENT_SETTING_KEYS:
            opponent.pop(key, None)
    return normalized


def _training_settings_match(first, second):
    return _normalized_training_settings(first) == _normalized_training_settings(second)


def _mark_model_loaded(state, *, ship, slot, architecture, training):
    """Record the model conditions that a successful start is now using."""
    state.loaded_ship = str(ship)
    state.loaded_slot = int(slot)
    state.loaded_architecture = deepcopy(architecture)
    state.loaded_training = deepcopy(training)


def _set_slider_value(slider, value):
    if slider.values is not None and value not in slider.values:
        return False
    slider.value = value
    if hasattr(slider, "value_to_position"):
        slider.handle_x = slider.value_to_position(value)
    return True


def apply_model_conditions_to_state(state, metadata):
    """Load supported saved conditions without triggering cross-instance propagation."""
    skipped = []
    if not isinstance(metadata, dict):
        return ("saved conditions",)

    training = with_current_reward_scale(metadata.get("training", {}))
    architecture = metadata.get("architecture", {})

    def assign_allowed(field_name, raw_value, caster, allowed, label):
        try:
            value = caster(raw_value)
        except (TypeError, ValueError):
            skipped.append(label)
            return
        if allowed is not None and value not in allowed:
            skipped.append(label)
            return
        setattr(state, field_name, value)

    if isinstance(training, dict):
        opponent = training.get("opponent", {})
        if isinstance(opponent, dict):
            if "ai_opponent_chance" in opponent:
                assign_allowed(
                    "ai_opponent_chance",
                    opponent["ai_opponent_chance"],
                    float,
                    AI_OPPONENT_PERCENT_VALUES,
                    "Baseline opponent",
                )
            elif opponent.get("mode") in {"all", "simple"}:
                state.ai_opponent_chance = 100.0 if opponent["mode"] == "all" else 0.0
            state.opponent_mode = "all" if state.ai_opponent_chance > 0 else "simple"

        rewards = training.get("rewards", {})
        if isinstance(rewards, dict):
            for label in REWARD_LABELS:
                reward_key = label
                if reward_key not in rewards:
                    reward_key = LEGACY_REWARD_ALIASES.get(label)
                if reward_key not in rewards:
                    continue
                try:
                    value = float(rewards[reward_key])
                except (TypeError, ValueError):
                    skipped.append(label)
                    continue
                if value not in REWARD_VALUES:
                    skipped.append(label)
                    continue
                state.rewards[label] = value
        # Models saved before the harm scheme use the classic one.
        assign_allowed(
            "reward_scheme",
            training.get(REWARD_SCHEME_METADATA_KEY, REWARD_SCHEME_CLASSIC)
            if isinstance(training, dict)
            else REWARD_SCHEME_CLASSIC,
            str,
            REWARD_SCHEMES,
            "reward scheme",
        )

        regimen = _with_half_life_keys(
            _with_action_frame_span_key(training.get("regimen", {}))
        )
        if isinstance(regimen, dict):
            regimen_fields = (
                ("replay_buffer_size", int, REPLAY_BUFFER_SIZE_VALUES),
                ("rounds_per_batch", int, ROUNDS_PER_BATCH_VALUES),
                ("batch_grouping", int, BATCH_GROUPING_VALUES),
                ("match_time_limit", int, MATCH_TIME_LIMIT_VALUES),
                ("minibatch_size", int, MINIBATCH_SIZE_VALUES),
                ("replay_updates_per_batch", int, REPLAY_UPDATES_PER_BATCH_VALUES),
                ("learning_rate", float, LEARNING_RATE_VALUES),
                ("epsilon_floor", float, EPSILON_FLOOR_VALUES),
                (
                    "epsilon_decay_half_life",
                    _decay_half_life_setting,
                    EPSILON_DECAY_HALF_LIFE_VALUES,
                ),
                ("starting_baseline_use", float, STARTING_BASELINE_USE_VALUES),
                ("baseline_floor", float, BASELINE_FLOOR_VALUES),
                (
                    "baseline_decay_half_life",
                    _decay_half_life_setting,
                    BASELINE_DECAY_HALF_LIFE_VALUES,
                ),
                ("action_frame_span", int, ACTION_FRAME_SPAN_VALUES),
                ("frame_span_multiplier", int, FRAME_SPAN_MULTIPLIER_VALUES),
                ("discount_half_life", float, DISCOUNT_HALF_LIFE_VALUES),
            )
            for key, caster, allowed in regimen_fields:
                if key in regimen:
                    assign_allowed(key, regimen[key], caster, allowed, key.replace("_", " "))
            if "starting_baseline_use" in regimen:
                try:
                    state.current_baseline_use = float(
                        regimen.get("current_baseline_use", state.starting_baseline_use)
                    )
                except (TypeError, ValueError):
                    state.current_baseline_use = state.starting_baseline_use
                    skipped.append("current baseline use")
            else:
                # Models trained before baseline control existed start fresh
                # at the current starting value.
                state.current_baseline_use = state.starting_baseline_use
            starting_key = "starting_epsilon" if "starting_epsilon" in regimen else "epsilon"
            if starting_key in regimen:
                assign_allowed(
                    "starting_epsilon",
                    regimen[starting_key],
                    float,
                    EPSILON_VALUES,
                    "starting epsilon",
                )
            try:
                state.current_epsilon = float(
                    regimen.get("current_epsilon", state.starting_epsilon)
                )
            except (TypeError, ValueError):
                state.current_epsilon = state.starting_epsilon
                skipped.append("current epsilon")

    if isinstance(architecture, dict):
        architecture_fields = (
            (
                "hidden_layer_size",
                architecture.get("hidden_layer_width", architecture.get("hidden_layer_size")),
                HIDDEN_LAYER_SIZE_VALUES,
                "hidden layer size",
            ),
            (
                "hidden_layer_count",
                architecture.get("hidden_layer_count"),
                HIDDEN_LAYER_COUNT_VALUES,
                "hidden layer count",
            ),
        )
        for field_name, raw_value, allowed, label in architecture_fields:
            if raw_value is not None:
                assign_allowed(field_name, raw_value, int, allowed, label)

    return tuple(skipped)


def _set_checkbox_value(checkbox, value):
    checkbox.is_checked = bool(value)


def _wrap_text(text, font, max_width):
    lines = []
    current = ""
    for word in text.split():
        candidate = word if not current else f"{current} {word}"
        if font.size(candidate)[0] <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


def _draw_notice(screen, notice, font):
    rendered = font.render(notice.text, True, ui.WHITE)
    padding = 14
    rect = rendered.get_rect()
    rect.width += padding * 2
    rect.height += padding
    rect.center = (const.SCREEN_WIDTH // 2, const.SCREEN_HEIGHT - 68)
    alpha = int(220 * min(1.0, max(0.0, notice.remaining_seconds / 0.75)))
    surface = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(surface, (0, 0, 0, alpha), surface.get_rect(), border_radius=5)
    pygame.draw.rect(surface, (*ui.LIGHT_GREY, alpha), surface.get_rect(), 1, border_radius=5)
    surface.blit(rendered, rendered.get_rect(center=surface.get_rect().center))
    screen.blit(surface, rect)


class SliderRow:
    """Training screen slider with one-line text and a fixed track region."""

    LABEL_SLIDER_VALUE = "label-slider-value"
    LABEL_VALUE_SLIDER = "label-value-slider"
    VALUE_COLOR = (255, 255, 0)
    WARNING_VALUE_COLOR = (255, 96, 96)
    TEXT_PADDING = 8
    LABEL_VALUE_GAP = 4
    VALUE_HANDLE_GAP = 4

    def __init__(
        self,
        rect,
        label,
        min_val,
        max_val,
        value,
        *,
        values=None,
        is_int=False,
        step=1,
        decimal_places=None,
        value_suffix="",
        value_formatter=None,
        value_suffix_reserve="",
        layout=LABEL_SLIDER_VALUE,
        label_width=278,
        value_width=70,
        slider_width=None,
        track_height=4,
        handle_radius=7,
        bg_color=ui.SLIDER_BG,
        hover_color=ui.SLIDER_BG_HI,
    ):
        self.rect = pygame.Rect(rect)
        self.label = label
        self.min_val = min_val
        self.max_val = max_val
        self.value = value
        self.values = tuple(values) if values is not None else None
        if self.values is not None:
            if len(self.values) < 2 or value not in self.values:
                raise ValueError("Slider values must contain the starting value")
        self.is_int = is_int
        self.step = step
        if decimal_places is not None:
            self.decimal_places = decimal_places
        else:
            self.decimal_places = (
                abs(len(str(step).split(".")[-1]))
                if "." in str(step) and "e" not in str(step)
                else 0
            )
        self.value_suffix = value_suffix
        self.value_suffix_reserve = value_suffix_reserve
        self.value_formatter = value_formatter
        self.value_color = self.VALUE_COLOR
        self.layout = layout
        self.label_width = label_width
        self.value_width = value_width
        self.slider_width = slider_width
        self.track_height = track_height
        self.handle_radius = handle_radius
        self.bg_color = (*bg_color, 255) if len(bg_color) == 3 else bg_color
        self.hover_color = (*hover_color, 255) if len(hover_color) == 3 else hover_color
        self.dragging = False
        self.enabled = True
        self.is_hovered = False
        self.line_rect = self._line_rect()
        self.handle_x = self.value_to_position(self.value)

    def _line_rect(self):
        if self.layout == self.LABEL_VALUE_SLIDER:
            slider_width = self.slider_width or max(
                1, self.rect.width - self.label_width - self.value_width - 8
            )
            x = self.rect.right - slider_width - 8
            width = slider_width
        else:
            x = self.rect.x + self.label_width
            width = self.rect.width - self.label_width - self.value_width - 8
        return pygame.Rect(
            x,
            self.rect.centery - self.track_height // 2,
            max(1, width),
            self.track_height,
        )

    def value_to_position(self, value):
        if self.values is not None:
            ratio = self.values.index(value) / (len(self.values) - 1)
        else:
            ratio = (value - self.min_val) / (self.max_val - self.min_val)
        return self.line_rect.x + round(ratio * self.line_rect.width)

    def position_to_value(self, pos_x):
        ratio = (pos_x - self.line_rect.left) / max(1, self.line_rect.width)
        if self.values is not None:
            index = round(ratio * (len(self.values) - 1))
            index = max(0, min(len(self.values) - 1, index))
            return self.values[index]
        value = self.min_val + ratio * (self.max_val - self.min_val)
        value = round(value / self.step) * self.step
        return max(self.min_val, min(self.max_val, value))

    def set_from_x(self, x):
        x = max(self.line_rect.left, min(self.line_rect.right, x))
        self.value = self.position_to_value(x)
        self.handle_x = self.value_to_position(self.value)

    def adjust_value(self, increment):
        if self.values is not None:
            index = self.values.index(self.value) + (1 if increment else -1)
            index = max(0, min(len(self.values) - 1, index))
            self.value = self.values[index]
        else:
            delta = self.step if increment else -self.step
            self.value = max(self.min_val, min(self.max_val, self.value + delta))
        self.handle_x = self.value_to_position(self.value)

    def get_handle_rect(self):
        return pygame.Rect(
            self.handle_x - self.handle_radius,
            self.line_rect.centery - self.handle_radius,
            self.handle_radius * 2,
            self.handle_radius * 2,
        )

    def handle_event(self, event, sound_manager=None):
        if not self.enabled:
            self.dragging = False
            return
        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                if self.line_rect.inflate(0, 20).collidepoint(event.pos):
                    if sound_manager:
                        sound_manager.play_sound("menu")
                    self.dragging = True
                    self.set_from_x(event.pos[0])
            elif self.is_hovered and event.button in (4, 5):
                if sound_manager:
                    sound_manager.play_sound("menu")
                self.adjust_value(event.button == 4)
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = False
        elif event.type == pygame.MOUSEMOTION:
            self.is_hovered = self.rect.collidepoint(event.pos)
            if self.dragging:
                self.set_from_x(event.pos[0])

    def format_value(self):
        if self.value_formatter is not None:
            return f"{self.value_formatter(self.value)}{self.value_suffix}"
        if self.is_int:
            return f"{int(self.value)}{self.value_suffix}"
        return f"{self.value:.{self.decimal_places}f}{self.value_suffix}"

    def _rendered_value(self, font):
        rendered = font.render(self.format_value(), True, self.value_color)
        if self.layout == self.LABEL_VALUE_SLIDER:
            suffix_reserve_width = (
                font.size(self.value_suffix_reserve)[0]
                if self.value_suffix_reserve
                else 0
            )
            suffix_width = (
                font.size(self.value_suffix)[0]
                if self.value_suffix_reserve
                else suffix_reserve_width
            )
            rect = rendered.get_rect(
                midright=(
                    self.line_rect.left
                    - self.handle_radius
                    - self.VALUE_HANDLE_GAP
                    - suffix_reserve_width
                    + suffix_width,
                    self.rect.centery,
                )
            )
        else:
            rect = rendered.get_rect(
                midright=(self.rect.right - self.TEXT_PADDING, self.rect.centery)
            )
        return rendered, rect

    def draw(self, surface, font, mouse_pos=None):
        if mouse_pos is None:
            mouse_pos = pygame.mouse.get_pos()
        hovered = self.rect.collidepoint(mouse_pos) or self.is_hovered
        row = pygame.Surface(self.rect.size, pygame.SRCALPHA)
        if not self.enabled:
            row.fill((*ui.DARK_GREY, 255))
        else:
            row.fill(self.hover_color if hovered else self.bg_color)
        surface.blit(row, self.rect)

        label_color = ui.WHITE if self.enabled else ui.GREY
        label_text = f"{self.label}: " if self.layout == self.LABEL_VALUE_SLIDER else self.label
        label = font.render(label_text, True, label_color)
        label_rect = label.get_rect(
            midleft=(self.rect.left + self.TEXT_PADDING, self.rect.centery)
        )
        value, value_rect = self._rendered_value(font)
        if self.layout == self.LABEL_VALUE_SLIDER:
            old_clip = surface.get_clip()
            text_left = self.rect.left + self.TEXT_PADDING
            text_right = self.line_rect.left - self.handle_radius - self.VALUE_HANDLE_GAP
            label_right = min(
                value_rect.left - self.LABEL_VALUE_GAP,
                text_right,
            )
            label_clip = pygame.Rect(
                text_left,
                self.rect.top,
                max(0, label_right - text_left),
                self.rect.height,
            )
            if label_clip.width:
                surface.set_clip(label_clip.clip(old_clip))
                surface.blit(label, label_rect)

            value_clip = pygame.Rect(
                text_left,
                self.rect.top,
                max(0, text_right - text_left),
                self.rect.height,
            )
            if value_clip.width:
                surface.set_clip(value_clip.clip(old_clip))
                surface.blit(value, value_rect)
            surface.set_clip(old_clip)
        else:
            surface.blit(label, label_rect)
            surface.blit(value, value_rect)

        pygame.draw.rect(surface, ui.SLIDER_LINE, self.line_rect)
        pygame.draw.circle(
            surface,
            ui.HANDLE_COLOR if self.enabled else ui.GREY,
            (self.handle_x, self.line_rect.centery),
            self.handle_radius,
        )


class RewardSlider(SliderRow):
    """Reward row with stable storage keys and aligned optional rate units."""

    def __init__(self, rect, label, value=0.0, *, ship_name=None):
        self.reward_key = label
        super().__init__(
            rect,
            label,
            REWARD_VALUES[0],
            REWARD_VALUES[-1],
            value,
            values=REWARD_VALUES,
            value_formatter=_format_reward,
            value_suffix_reserve="/s",
            layout=self.LABEL_VALUE_SLIDER,
            label_width=278,
            value_width=70,
        )
        self.set_ship(ship_name)

    def set_ship(self, ship_name):
        sustained_a2 = (
            self.reward_key == REWARD_SPAWN_A2
            and ship_name in SUSTAINED_A2_REWARD_SHIPS
        )
        self.label = "Maintain A2" if sustained_a2 else self.reward_key
        self.value_suffix = (
            "/s"
            if self.reward_key in ONGOING_REWARD_COMPONENTS or sustained_a2
            else ""
        )


class DeviceRadioSelector:
    """Compact radio group for runtime training device selection."""

    def __init__(self, rect, choices, selected):
        self.rect = pygame.Rect(rect)
        self.choices = tuple(choices)
        self.selected = selected
        self.enabled = True
        self.visible = True
        self.disabled_values = set()

    def _option_rects(self):
        width = max(1, self.rect.width // max(1, len(self.choices)))
        rects = []
        for index, _choice in enumerate(self.choices):
            x = self.rect.x + index * width
            if index == len(self.choices) - 1:
                rects.append(pygame.Rect(x, self.rect.y, self.rect.right - x, self.rect.height))
            else:
                rects.append(pygame.Rect(x, self.rect.y, width, self.rect.height))
        return tuple(rects)

    def handle_event(self, event, sound_manager=None):
        if not self.visible or not self.enabled:
            return
        if event.type != pygame.MOUSEBUTTONDOWN or event.button != 1:
            return
        for rect, (value, _label) in zip(self._option_rects(), self.choices):
            if value not in self.disabled_values and rect.collidepoint(event.pos):
                self.selected = value
                if sound_manager:
                    sound_manager.play_sound("menu")
                return

    def draw(self, surface, font, mouse_pos=None):
        if not self.visible:
            return
        if mouse_pos is None:
            mouse_pos = pygame.mouse.get_pos()
        pygame.draw.rect(surface, ui.SLIDER_BG, self.rect)
        for rect, (value, label) in zip(self._option_rects(), self.choices):
            option_enabled = self.enabled and value not in self.disabled_values
            if not option_enabled:
                pygame.draw.rect(surface, ui.DARK_GREY, rect.inflate(-3, -3))
            elif rect.collidepoint(mouse_pos):
                pygame.draw.rect(surface, ui.SLIDER_BG_HI, rect.inflate(-3, -3))
            if rect.left != self.rect.left:
                pygame.draw.line(surface, ui.BLACK, rect.topleft, rect.bottomleft, 2)
            circle_center = (rect.x + 18, rect.centery)
            circle_color = ui.WHITE if option_enabled else ui.GREY
            selected_color = ui.BRIGHT_GREEN if option_enabled else ui.GREY
            pygame.draw.circle(surface, circle_color, circle_center, 8, 2)
            if self.selected == value:
                pygame.draw.circle(surface, selected_color, circle_center, 5)
            text = font.render(label, True, circle_color)
            surface.blit(text, text.get_rect(midleft=(rect.x + 32, rect.centery)))
        pygame.draw.rect(surface, ui.BLACK, self.rect, 3)


class TextField:
    """Small single-line editor used for AI-slot descriptions."""

    def __init__(self, rect, text="", max_length=24):
        self.rect = pygame.Rect(rect)
        self.text = text
        self.max_length = max_length
        self.active = False
        self.enabled = True
        self.text_color = ui.WHITE
        self.edited = False

    def handle_event(self, event):
        if not self.enabled:
            self.active = False
            return
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.active = self.rect.collidepoint(event.pos)
        elif event.type == pygame.KEYDOWN and self.active:
            if event.key in (pygame.K_RETURN, pygame.K_ESCAPE):
                self.active = False
            elif event.key == pygame.K_BACKSPACE:
                if self.text:
                    self.text = self.text[:-1]
                    self.edited = True
            elif event.unicode and event.unicode.isprintable():
                if len(self.text) < self.max_length:
                    self.text += event.unicode
                    self.edited = True

    def draw(self, surface, font):
        pygame.draw.rect(surface, ui.BLACK, self.rect)
        pygame.draw.rect(
            surface,
            ui.BRIGHT_GREEN if self.active and self.enabled else ui.LIGHT_GREY,
            self.rect,
            2,
        )
        text = font.render(self.text, True, self.text_color)
        clip = self.rect.inflate(-12, -4)
        surface.set_clip(clip)
        text_rect = text.get_rect(midleft=(self.rect.left + 6, self.rect.centery))
        surface.blit(text, text_rect)
        if self.active and self.enabled and pygame.time.get_ticks() % 1000 < 500:
            cursor_x = text_rect.right + 2
            pygame.draw.line(surface, ui.WHITE, (cursor_x, self.rect.centery - font.get_linesize() // 2 + 2), (cursor_x, self.rect.centery + font.get_linesize() // 2 - 2), 2)
        surface.set_clip(None)


class PositiveIntegerField(TextField):
    """Single-line numeric editor with a bounded positive integer value."""

    def __init__(self, rect, value=0, *, maximum=MAX_GO_TO_BATCH):
        self.maximum = max(1, int(maximum))
        super().__init__(rect, str(normalize_go_to_batch_number(value)), max_length=8)

    def handle_event(self, event):
        previous = self.text
        super().handle_event(event)
        digits = "".join(character for character in self.text if character.isdigit())
        if digits:
            digits = str(min(self.maximum, int(digits)))
        self.text = digits
        if self.text != previous:
            self.edited = True

    @property
    def value(self) -> int:
        return normalize_go_to_batch_number(self.text)

    def set_value(self, value) -> None:
        self.text = str(normalize_go_to_batch_number(value))
        self.edited = False


class EpsilonTargetField(TextField):
    """Single-line editor for an optional three-decimal epsilon target."""

    def __init__(self, rect, value=0.0):
        super().__init__(rect, self._formatted_value(value), max_length=5)

    def handle_event(self, event):
        previous = self.text
        super().handle_event(event)
        candidate = self.text
        if candidate:
            whole, separator, fraction = candidate.partition(".")
            valid = (
                whole in {"", "0"}
                and (not separator or separator == ".")
                and (not separator or fraction.isdigit() or not fraction)
                and len(fraction) <= 3
            )
            if not valid:
                self.text = previous
        if self.text != previous:
            self.edited = True

    @property
    def value(self) -> float:
        return normalize_go_to_epsilon_value(self.text)

    def set_value(self, value) -> None:
        self.text = self._formatted_value(value)
        self.edited = False

    @staticmethod
    def _formatted_value(value) -> str:
        normalized = normalize_go_to_epsilon_value(value)
        if normalized <= 0.0:
            return "0"
        return f"{normalized:.3f}".rstrip("0").rstrip(".")


@dataclass
class TrainingNotice:
    text: str
    remaining_seconds: float = 2.5


class TrainingBatchLogBox:
    """Scrollable selectable text view for completed-batch summaries."""

    def __init__(self):
        self.lines: tuple[str, ...] = ()
        self.line_colors: tuple[tuple[int, int, int], ...] = ()
        self.scroll_line = 0
        self.visible_count = 1
        self.dragging = False
        self.scrollbar_dragging = False
        self.scrollbar_drag_offset = 0
        self.selection_anchor: int | None = None
        self.selection_focus: int | None = None

    def set_lines(self, lines, colors=None):
        lines = tuple(lines)
        if colors is None:
            colors = (ui.WHITE,) * len(lines)
        else:
            colors = tuple(colors)
            if len(colors) != len(lines):
                raise ValueError("Log line colors must match the number of log lines")
        if lines == self.lines and colors == self.line_colors:
            return
        old_max = self._max_scroll_line()
        was_at_bottom = self.scroll_line >= old_max
        self.lines = lines
        self.line_colors = colors
        if was_at_bottom:
            self.scroll_line = self._max_scroll_line()
        else:
            self._clamp_scroll_line()

    @property
    def selected_text(self):
        if self.selection_anchor is None or self.selection_focus is None:
            return ""
        first = min(self.selection_anchor, self.selection_focus)
        last = max(self.selection_anchor, self.selection_focus)
        return "\n".join(self.lines[first:last + 1])

    def handle_event(self, event, rect, font):
        if event.type == pygame.MOUSEWHEEL:
            mouse_pos = _event_mouse_position(event)
            if rect.collidepoint(mouse_pos):
                self._update_visible_count(rect, font)
                self._scroll_lines(-event.y * 3)
                return True
            return False

        if event.type == pygame.KEYDOWN and event.key in (pygame.K_UP, pygame.K_DOWN):
            if rect.collidepoint(_event_mouse_position(event)):
                self._update_visible_count(rect, font)
                self._scroll_lines(-1 if event.key == pygame.K_UP else 1)
                return True
            return False

        if event.type == pygame.MOUSEBUTTONDOWN and rect.collidepoint(event.pos):
            if event.button in (4, 5):
                direction = -1 if event.button == 4 else 1
                self._update_visible_count(rect, font)
                self._scroll_lines(direction * 3)
                return True
            elif event.button == 1:
                self._update_visible_count(rect, font)
                geometry = self._scrollbar_geometry(rect, font)
                if geometry is not None:
                    track, thumb = geometry
                    if thumb.collidepoint(event.pos):
                        self.scrollbar_dragging = True
                        self.scrollbar_drag_offset = event.pos[1] - thumb.top
                        return True
                    if track.collidepoint(event.pos):
                        direction = -1 if event.pos[1] < thumb.top else 1
                        self._scroll_lines(direction * self.visible_count)
                        return True
                line_index = self._line_at_pos(event.pos, rect, font)
                if line_index is not None:
                    self.dragging = True
                    self.selection_anchor = line_index
                    self.selection_focus = line_index
                    return True
        elif event.type == pygame.MOUSEMOTION and self.scrollbar_dragging:
            self._drag_scrollbar(event.pos, rect, font)
            return True
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            line_index = self._line_at_pos(event.pos, rect, font)
            if line_index is not None:
                self.selection_focus = line_index
            return True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            was_dragging = self.dragging or self.scrollbar_dragging
            self.dragging = False
            self.scrollbar_dragging = False
            if was_dragging:
                return True
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_c:
            modifiers = pygame.key.get_mods()
            if modifiers & (pygame.KMOD_CTRL | pygame.KMOD_META):
                self._copy_selected_text()
        return False

    def draw(self, surface, rect, font):
        pygame.draw.rect(surface, ui.BLACK, rect)
        pygame.draw.rect(surface, ui.GREY, rect, 2)
        line_height = font.get_linesize()
        self._update_visible_count(rect, font)
        start = self.scroll_line
        selected = self._selected_range()
        y = rect.top + 8
        clip = rect.inflate(-10, -8)
        surface.set_clip(clip)
        for index, line in enumerate(self.lines[start:start + self.visible_count], start=start):
            if selected is not None and selected[0] <= index <= selected[1]:
                highlight = pygame.Rect(rect.left + 6, y, rect.width - 12, line_height)
                pygame.draw.rect(surface, (55, 80, 120), highlight)
            rendered = font.render(line, True, self.line_colors[index])
            surface.blit(rendered, (rect.left + 8, y))
            y += line_height
        surface.set_clip(None)
        geometry = self._scrollbar_geometry(rect, font)
        if geometry is not None:
            track, thumb = geometry
            pygame.draw.rect(surface, ui.DARK_GREY, track)
            pygame.draw.rect(surface, ui.LIGHT_GREY, thumb)

    def _line_at_pos(self, pos, rect, font):
        if not self.lines:
            return None
        self._update_visible_count(rect, font)
        line_height = font.get_linesize()
        start = self.scroll_line
        offset = (pos[1] - rect.top - 8) // line_height
        if offset < 0:
            return None
        return max(0, min(len(self.lines) - 1, start + int(offset)))

    def _update_visible_count(self, rect, font):
        line_height = font.get_linesize()
        self.visible_count = max(1, (rect.height - 16) // line_height)
        self._clamp_scroll_line()

    def _max_scroll_line(self):
        return max(0, len(self.lines) - self.visible_count)

    def _clamp_scroll_line(self):
        self.scroll_line = max(0, min(self.scroll_line, self._max_scroll_line()))

    def _scroll_lines(self, amount):
        self.scroll_line += amount
        self._clamp_scroll_line()

    def _scrollbar_geometry(self, rect, font):
        if len(self.lines) <= self.visible_count:
            return None
        track = pygame.Rect(rect.right - 8, rect.top, 8, rect.height)
        thumb_height = max(
            36,
            track.height * self.visible_count // len(self.lines),
        )
        thumb_height = min(track.height, thumb_height)
        max_scroll_line = self._max_scroll_line()
        thumb_y = track.top + round(
            self.scroll_line
            * (track.height - thumb_height)
            / max_scroll_line
        )
        thumb = pygame.Rect(track.x, thumb_y, track.width, thumb_height)
        return track, thumb

    def _drag_scrollbar(self, pos, rect, font):
        self._update_visible_count(rect, font)
        geometry = self._scrollbar_geometry(rect, font)
        if geometry is None:
            self.scrollbar_dragging = False
            return
        track, thumb = geometry
        travel = track.height - thumb.height
        if travel <= 0:
            self.scroll_line = 0
            return
        thumb_top = max(
            track.top,
            min(
                track.bottom - thumb.height,
                pos[1] - self.scrollbar_drag_offset,
            ),
        )
        ratio = (thumb_top - track.top) / travel
        self.scroll_line = round(ratio * self._max_scroll_line())
        self._clamp_scroll_line()

    def _selected_range(self):
        if self.selection_anchor is None or self.selection_focus is None:
            return None
        return (
            min(self.selection_anchor, self.selection_focus),
            max(self.selection_anchor, self.selection_focus),
        )

    def _copy_selected_text(self):
        text = self.selected_text
        if not text:
            return
        try:
            pygame.scrap.init()
            pygame.scrap.put(pygame.SCRAP_TEXT, text.encode("utf-8"))
        except pygame.error:
            pass


class ConfirmationPrompt:
    def __init__(self, text, on_confirm):
        self.text = text
        self.on_confirm = on_confirm
        width = min(640, const.SCREEN_WIDTH - 160)
        height = 210
        self.rect = pygame.Rect(0, 0, width, height)
        self.rect.center = (const.SCREEN_WIDTH // 2, const.SCREEN_HEIGHT // 2)
        button_width = 170
        button_height = 48
        gap = 18
        top = self.rect.bottom - 68
        self.yes_button = ui_button.Button(
            self.rect.centerx - button_width - gap // 2,
            top,
            button_width,
            button_height,
            "Yes",
            self.confirm,
            ui.OK_GREEN,
            ui.OK_GREEN_HI,
        )
        self.no_button = ui_button.Button(
            self.rect.centerx + gap // 2,
            top,
            button_width,
            button_height,
            "No",
            self.cancel,
            ui.CAN_RED,
            ui.CAN_RED_HI,
        )
        self.done = False

    def confirm(self):
        self.on_confirm()
        self.done = True

    def cancel(self):
        self.done = True

    def handle_event(self, event, sound_manager=None):
        self.yes_button.handle_event(event, sound_manager)
        self.no_button.handle_event(event, sound_manager)

    def draw(self, screen, font, button_font):
        shade = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        shade.fill((0, 0, 0, MODAL_SHADE_ALPHA))
        screen.blit(shade, (0, 0))
        pygame.draw.rect(screen, ui.BLACK, self.rect)
        pygame.draw.rect(screen, ui.WHITE, self.rect, 2)
        lines = _wrap_text(self.text, font, self.rect.width - 40)
        y = self.rect.top + 34
        for line in lines:
            rendered = font.render(line, True, ui.WHITE)
            screen.blit(rendered, rendered.get_rect(center=(self.rect.centerx, y)))
            y += font.get_linesize()
        self.yes_button.draw(screen, button_font)
        self.no_button.draw(screen, button_font)


class TypedDeleteConfirmationPrompt:
    """Destructive confirmation requiring a three-character ``yes`` entry."""

    def __init__(self, text, on_confirm):
        self.text = text
        self.on_confirm = on_confirm
        width = min(680, const.SCREEN_WIDTH - 120)
        height = 290
        self.rect = pygame.Rect(0, 0, width, height)
        self.rect.center = (const.SCREEN_WIDTH // 2, const.SCREEN_HEIGHT // 2)
        button_width = 170
        button_height = 48
        gap = 18
        button_top = self.rect.bottom - 68
        field_width = 72
        self.confirmation_field = TextField(
            (
                self.rect.centerx - field_width // 2,
                button_top - 54,
                field_width,
                36,
            ),
            max_length=3,
        )
        self.confirmation_field.active = True
        self.delete_button = ui_button.Button(
            self.rect.centerx - button_width - gap // 2,
            button_top,
            button_width,
            button_height,
            "Delete",
            self.confirm,
            ui.CAN_RED,
            ui.CAN_RED_HI,
        )
        self.cancel_button = ui_button.Button(
            self.rect.centerx + gap // 2,
            button_top,
            button_width,
            button_height,
            "Cancel",
            self.cancel,
            ui.MENU_BUTTON_COLOR,
            ui.MENU_BUTTON_COLOR_HI,
        )
        self.delete_button.enabled = False
        self.done = False

    @property
    def confirmation_ready(self):
        return self.confirmation_field.text.casefold() == "yes"

    def confirm(self):
        if not self.confirmation_ready:
            return
        self.on_confirm()
        self.done = True

    def cancel(self):
        self.done = True

    def handle_event(self, event, sound_manager=None):
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            self.cancel()
            return
        if event.type == pygame.KEYDOWN and event.key == pygame.K_RETURN:
            self.confirm()
            return
        self.confirmation_field.handle_event(event)
        self.confirmation_field.active = True
        self.delete_button.enabled = self.confirmation_ready
        self.delete_button.handle_event(event, sound_manager)
        self.cancel_button.handle_event(event, sound_manager)

    def draw(self, screen, font, button_font):
        shade = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        shade.fill((0, 0, 0, MODAL_SHADE_ALPHA))
        screen.blit(shade, (0, 0))
        pygame.draw.rect(screen, ui.BLACK, self.rect)
        pygame.draw.rect(screen, ui.WHITE, self.rect, 2)
        lines = _wrap_text(self.text, font, self.rect.width - 40)
        y = self.rect.top + 28
        for line in lines:
            rendered = font.render(line, True, ui.WHITE)
            screen.blit(rendered, rendered.get_rect(center=(self.rect.centerx, y)))
            y += font.get_linesize()
        field_width = button_font.size("WWW")[0] + 16
        self.confirmation_field.rect.width = field_width
        self.confirmation_field.rect.centerx = self.rect.centerx
        self.confirmation_field.draw(screen, button_font)
        self.delete_button.draw(screen, button_font)
        self.cancel_button.draw(screen, button_font)


class InformationPrompt:
    def __init__(self, text):
        self.text = text
        width = min(640, const.SCREEN_WIDTH - 160)
        height = 190
        self.rect = pygame.Rect(0, 0, width, height)
        self.rect.center = (const.SCREEN_WIDTH // 2, const.SCREEN_HEIGHT // 2)
        self.done = False
        self.ok_button = ui_button.Button(
            self.rect.centerx - 85,
            self.rect.bottom - 68,
            170,
            48,
            "OK",
            self.dismiss,
            ui.OK_GREEN,
            ui.OK_GREEN_HI,
        )

    def dismiss(self):
        self.done = True

    def handle_event(self, event, sound_manager=None):
        if event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_ESCAPE):
            self.dismiss()
            return
        self.ok_button.handle_event(event, sound_manager)

    def draw(self, screen, font, button_font):
        shade = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        shade.fill((0, 0, 0, MODAL_SHADE_ALPHA))
        screen.blit(shade, (0, 0))
        pygame.draw.rect(screen, ui.BLACK, self.rect)
        pygame.draw.rect(screen, ui.WHITE, self.rect, 2)
        lines = _wrap_text(self.text, font, self.rect.width - 40)
        y = self.rect.top + 38
        for line in lines:
            rendered = font.render(line, True, ui.WHITE)
            screen.blit(rendered, rendered.get_rect(center=(self.rect.centerx, y)))
            y += font.get_linesize()
        self.ok_button.draw(screen, button_font)


def _translated_event(event, viewport, scroll_y):
    if not hasattr(event, "pos"):
        return event
    attributes = dict(event.dict)
    attributes["pos"] = (
        event.pos[0] - viewport.x,
        event.pos[1] - viewport.y + scroll_y,
    )
    return pygame.event.Event(event.type, attributes)


def _event_mouse_position(event):
    pos = getattr(event, "pos", None)
    return pos if pos is not None else pygame.mouse.get_pos()


def _draw_scrollbar(screen, viewport, content_height, scroll_y):
    if content_height <= viewport.height:
        return
    track = pygame.Rect(viewport.right - 8, viewport.top, 8, viewport.height)
    thumb_height = max(36, viewport.height * viewport.height // content_height)
    max_scroll = content_height - viewport.height
    thumb_y = track.top + round(
        scroll_y * (track.height - thumb_height) / max_scroll
    )
    pygame.draw.rect(screen, ui.DARK_GREY, track)
    pygame.draw.rect(
        screen, ui.LIGHT_GREY, (track.x, thumb_y, track.width, thumb_height)
    )


def _draw_arena_placeholder(screen, rect, state, font):
    pygame.draw.rect(screen, ui.BLACK, rect)
    pygame.draw.rect(screen, ui.GREY, rect, 2)
    if state.display_on:
        return
    lines = ("Training statistics", "Round and opponent details will appear here")
    y = rect.centery - font.get_linesize()
    for line in lines:
        text = font.render(line, True, ui.LIGHT_GREY)
        screen.blit(text, text.get_rect(center=(rect.centerx, y)))
        y += font.get_linesize() + 8


def _draw_training_status(
    screen,
    rect,
    status,
    font,
    small_font,
    reward_labels=CLASSIC_REWARD_LABELS,
):
    pygame.draw.rect(screen, ui.BLACK, rect)
    pygame.draw.rect(screen, ui.GREY, rect, 2)
    title = getattr(status, "display_message", "") or (
        "Training running" if status.running else "Training stopped"
    )
    lines = (
        title,
        f"Batch {status.completed_batches + 1} | Round {status.current_round}/{status.total_rounds}",
        f"Opponent: {status.current_opponent or '-'}",
        f"Replay: {status.replay_size}",
        f"Return: {status.weighted_total_return:.2f}",
        f"Loss: {status.recent_loss:.4f}" if status.recent_loss is not None else "Loss: -",
    )
    y = rect.top + 40
    for index, line in enumerate(lines):
        rendered = (font if index == 0 else small_font).render(line, True, ui.WHITE)
        screen.blit(rendered, rendered.get_rect(midtop=(rect.centerx, y)))
        y += rendered.get_height() + 14
    component_lines = [
        f"{name}: {status.component_totals.get(name, 0.0):.4f}"
        for name in reward_labels
    ]
    for line in component_lines:
        rendered = small_font.render(line, True, ui.LIGHT_GREY)
        screen.blit(rendered, rendered.get_rect(midtop=(rect.centerx, y)))
        y += rendered.get_height() + 6


def _format_training_duration(seconds):
    seconds = max(0, int(float(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:d}h:{minutes:02d}m:{seconds:02d}s"


def _completed_batches_for_model_slot(model_slot, live_status=None):
    """Return the selected model's live or persisted completed-batch count."""

    if live_status is not None:
        try:
            return max(0, int(live_status.completed_batches))
        except (AttributeError, TypeError, ValueError):
            pass
    if model_slot is None or not model_slot.exists:
        return None
    metadata = model_slot.metadata
    if not isinstance(metadata, Mapping):
        return None
    progress = metadata.get("progress", {})
    if not isinstance(progress, Mapping):
        return None
    try:
        return max(0, int(progress["completed_batches"]))
    except (KeyError, TypeError, ValueError):
        return None


def _selected_model_progress_lines(model_slot, live_status=None):
    if model_slot is None or not model_slot.exists:
        return ()
    if live_status is not None:
        try:
            completed_batches = max(0, int(live_status.completed_batches))
            current_epsilon = float(live_status.current_epsilon)
        except (AttributeError, TypeError, ValueError):
            pass
        else:
            return (
                f"Last batch done: #{completed_batches}",
                f"Current epsilon: {current_epsilon:.3f}",
            )
    metadata = model_slot.metadata
    if not isinstance(metadata, Mapping):
        return ()
    progress = metadata.get("progress", {})
    training = metadata.get("training", {})
    regimen = training.get("regimen", {}) if isinstance(training, Mapping) else {}
    if not isinstance(progress, Mapping) or not isinstance(regimen, Mapping):
        return ()
    epsilon = regimen.get(
        "current_epsilon",
        regimen.get("epsilon", regimen.get("starting_epsilon")),
    )
    try:
        completed_batches = max(0, int(progress["completed_batches"]))
        current_epsilon = float(epsilon)
    except (KeyError, TypeError, ValueError):
        return ()
    return (
        f"Last batch done: #{completed_batches}",
        f"Current epsilon: {current_epsilon:.3f}",
    )


def _current_batch_row(label, value):
    return f"{label:<{CURRENT_BATCH_LABEL_WIDTH}}|{value}"


def _current_batch_status_label(status):
    if getattr(status, "stopping", False):
        return "Stopping"
    if not getattr(status, "running", False):
        return "Stopped"

    behavior = str(getattr(status, "behavior", "") or "").strip().lower()
    message = str(getattr(status, "display_message", "") or "").strip().lower()
    if "starting" in message:
        return "Starting"
    if behavior == "optimizing" or "optimiz" in message or "gradient descent" in message:
        return "Optimizing"
    if behavior == "waiting" or any(
        marker in message
        for marker in ("waiting", "preparing", "loading", "scheduler idle")
    ):
        return "Waiting"
    if getattr(status, "evaluation_batch", False):
        return "Evaluating"
    return "Running"


def _current_batch_console_lines(status, reward_labels=CLASSIC_REWARD_LABELS):
    state_label = _current_batch_status_label(status)
    elapsed = getattr(status, "elapsed_training_seconds", 0.0)
    batches_per_hour = getattr(status, "batches_per_hour", 0.0)
    ship = getattr(status, "ship", "") or "-"
    opponent = status.current_opponent or "-"
    recent_loss = getattr(status, "recent_loss", None)
    current_frame_limit = max(0, int(getattr(status, "current_frame_limit", 0)))
    status_value = f"{state_label:>{CURRENT_BATCH_TEXT_VALUE_WIDTH}}"
    startup_total = max(0, int(getattr(status, "startup_total", 0)))
    if startup_total:
        startup_completed = min(
            startup_total,
            max(0, int(getattr(status, "startup_completed", 0))),
        )
        progress_width = max(2, len(str(startup_total)))
        status_value += (
            f" ({startup_completed:0{progress_width}d}/"
            f"{startup_total:0{progress_width}d})"
        )
    else:
        status_value = status_value.ljust(22)
    lines = [
        "Current batch",
        _current_batch_row("Ship", f"{ship:>{CURRENT_BATCH_TEXT_VALUE_WIDTH}}"),
        _current_batch_row("Status", status_value),
    ]
    lines.extend(
        [
            _current_batch_row(
                "Opponent",
                f"{opponent:>{CURRENT_BATCH_TEXT_VALUE_WIDTH}}".ljust(24),
            ),
            _current_batch_row("Time", f"{_format_training_duration(elapsed):>20}"),
            _current_batch_row("Replay", f"{str(status.replay_size) + ' frames':>18}"),
            _current_batch_row("Batch", f"{status.completed_batches + 1:>11d}"),
            _current_batch_row(
                "Round",
                f"{status.current_round:>11d} / {status.total_rounds:d}",
            ),
            _current_batch_row(
                "Frame",
                f"{status.current_frame:>11d} / {current_frame_limit:d}",
            ),
            _current_batch_row("Batches/h", f"{batches_per_hour:>14.2f}"),
            _current_batch_row("Reward", f"{status.weighted_total_return:>16.4f}"),
            _current_batch_row(
                "Loss",
                f"{recent_loss:>16.4f}" if recent_loss is not None else f"{'-':>16}",
            ),
            _current_batch_row("Half-life", f"{_status_half_life(status):>15.1f}"),
            _current_batch_row("Eps decay", f"{_status_decay_half_life(status):>15}"),
            _current_batch_row("Epsilon", f"{getattr(status, 'current_epsilon', 0.0):>17.5f}"),
            _current_batch_row(
                "Baseline",
                f"{getattr(status, 'current_baseline_use', 0.0):>17.5f}",
            ),
            _current_batch_row(
                "Base share",
                f"{getattr(status, 'last_baseline_share', 0.0):>17.1%}",
            ),
            _current_batch_row("Learning", f"{getattr(status, 'learning_rate', 0.0):>17.5f}"),
            "",
        ]
    )
    
    ship_name = status.previous_opponent or "-"
    col2_header = f" {ship_name[:10]:>10} "
    
    if status.batch_component_totals:
        col3_header = f" Batch {status.completed_batches}"
    else:
        col3_header = " Batch -"
    col3_width = max(9, len(col3_header))
    
    lines.append(f"{'Reward components':<{CURRENT_BATCH_REWARD_NAME_WIDTH}} |{col2_header}|{col3_header:>{col3_width}}")
    
    for name in reward_labels:
        col1 = f"{name:<{CURRENT_BATCH_REWARD_NAME_WIDTH}}"
        val2 = status.component_totals.get(name, 0.0)
        col2 = f"{val2:>11.4f} "
        
        if status.batch_component_totals:
            val3 = status.batch_component_totals.get(name, 0.0)
            col3 = f"{val3:>{col3_width}.4f}"
        else:
            col3 = f"{'-':>{col3_width}}"
            
        lines.append(f"{col1} |{col2}|{col3}")
        
    return tuple(lines)


def _speedometer_console_lines(status):
    speed = float(getattr(status, "simulation_speed_multiplier", 0.0))
    if not math.isfinite(speed):
        speed = 0.0
    speed = max(0.0, speed)
    filled = min(
        SPEEDOMETER_WIDTH,
        round(speed * SPEEDOMETER_CELLS_PER_REAL_TIME),
    )
    bar = "]" * filled + "-" * (SPEEDOMETER_WIDTH - filled)
    return (
        f"|{bar}| {speed:5.2f}x Real time",
        "0         5        10        15        20        25        30        35        40"
        "        45        50        55        60",
    )


def _alternating_training_log_color(row_number):
    if row_number % 2:
        return TRAINING_LOG_ODD_ROW_COLOR
    return TRAINING_LOG_EVEN_ROW_COLOR


def _display_off_console_content(
    status,
    log_lines,
    reward_labels=CLASSIC_REWARD_LABELS,
):
    lines = []
    colors = []

    def append(line, color=TRAINING_LOG_HEADING_COLOR):
        lines.append(line)
        colors.append(color)

    if log_lines:
        append("Completed batches")
        row_number = 0
        last_index = len(log_lines) - 1
        for index, line in enumerate(log_lines):
            if is_evaluation_log_line(line):
                # Set evaluation rows apart with a blank line on each side.
                if index > 0:
                    append("")
                append(line, TRAINING_LOG_EVALUATION_COLOR)
                if index < last_index:
                    append("")
                continue
            row_number += 1
            append(line, _alternating_training_log_color(row_number))
    elif status is None:
        append("Completed batch summaries will appear here.")
    elif status.running:
        append("Waiting for the first completed batch summary...")
    else:
        append("No completed batch summaries yet.")
    if status is not None:
        error = str(getattr(status, "error", "") or "").strip()
        if error:
            append("")
            append("Training error")
            for line in error.splitlines():
                append(line)

        speed_line, speed_legend = _speedometer_console_lines(status)
        append("")
        append(speed_line, TRAINING_LOG_SPEED_COLOR)
        append(speed_legend)

        current_lines = _current_batch_console_lines(status, reward_labels)
        reward_heading_index = next(
            index
            for index, line in enumerate(current_lines)
            if line.startswith("Reward components")
        )
        append("")
        append(current_lines[0])
        current_row_number = 0
        for line in current_lines[1:reward_heading_index]:
            if not line:
                append(line)
                continue
            current_row_number += 1
            append(line, _alternating_training_log_color(current_row_number))
        append(current_lines[reward_heading_index])
        for row_number, line in enumerate(
            current_lines[reward_heading_index + 1 :],
            start=1,
        ):
            append(line, _alternating_training_log_color(row_number))

    return tuple(lines), tuple(colors)


def _display_off_console_lines(status, log_lines):
    lines, _colors = _display_off_console_content(status, log_lines)
    return lines


def _training_battle_view_args(status):
    battle_view = status.battle_view if status is not None else None
    if not battle_view:
        return {
            "game_objects": (),
            "border_color": ui.GREY,
            "camera_targets": (),
            "entry_state": None,
            "frame_id": 0,
            "original_ships": (),
        }
    return battle_view


@dataclass
class TrainingDisplayPlayback:
    instance_id: int | None = None
    frame_id: int | None = None
    elapsed_seconds: float = 0.0

    def interpolation_for(self, instance_id, status, elapsed_seconds):
        battle_view = (
            getattr(status, "battle_view", None)
            if status is not None
            else None
        )
        frame_id = battle_view.get("frame_id") if battle_view else None
        if instance_id != self.instance_id or frame_id != self.frame_id:
            self.instance_id = instance_id
            self.frame_id = frame_id
            self.elapsed_seconds = 0.0
        elif frame_id is not None:
            self.elapsed_seconds += max(0.0, float(elapsed_seconds))
        return min(1.0, self.elapsed_seconds * const.FPS)


def _rendered_training_frame(battle_view, interp_t):
    frames = tuple(battle_view.get("rendered_frames", ()))
    if not frames:
        return None
    index = min(
        len(frames) - 1,
        int(max(0.0, min(1.0, interp_t)) * len(frames)),
    )
    return frames[index]


def _draw_training_phase_message(screen, rect, status, font=None):
    message = str(getattr(status, "display_message", "") or "").strip()
    if not message:
        return
    font = font or pygame.font.SysFont(None, 24)
    rendered = font.render(message, True, ui.WHITE)
    padding_x = 14
    padding_y = 8
    panel = pygame.Surface(
        (
            min(pygame.Rect(rect).width, rendered.get_width() + 2 * padding_x),
            rendered.get_height() + 2 * padding_y,
        ),
        pygame.SRCALPHA,
    )
    panel.fill((0, 0, 0, 190))
    pygame.draw.rect(panel, ui.LIGHT_GREY, panel.get_rect(), 1)
    panel.blit(rendered, rendered.get_rect(center=panel.get_rect().center))
    target = panel.get_rect(
        midtop=(pygame.Rect(rect).centerx, pygame.Rect(rect).top + 12)
    )
    screen.blit(panel, target)


def _draw_training_battle(
    screen,
    rect,
    status,
    star_field_renderer,
    battle_draw_controller=None,
    status_font=None,
    status_small_font=None,
    interp_t=0.0,
):
    if not getattr(status, "battle_view", None):
        status_font = status_font or pygame.font.SysFont(None, 36)
        status_small_font = status_small_font or pygame.font.SysFont(None, 24)
        _draw_training_status(screen, rect, status, status_font, status_small_font)
        return

    battle_view = _training_battle_view_args(status)
    rendered_frame = _rendered_training_frame(battle_view, interp_t)
    if rendered_frame is not None:
        source_rect = pygame.Rect(
            const.SCREEN_LEFT,
            0,
            const.SCREEN_HEIGHT,
            const.SCREEN_HEIGHT,
        )
        if source_rect.size == pygame.Rect(rect).size:
            screen.blit(rendered_frame, rect, source_rect)
        else:
            arena = rendered_frame.subsurface(source_rect).copy()
            screen.blit(
                pygame.transform.smoothscale(arena, pygame.Rect(rect).size),
                rect,
            )
        _draw_training_phase_message(screen, rect, status, status_small_font)
        return
    controller = battle_draw_controller or BattleDrawController()
    controller.draw(
        screen,
        battle_view["game_objects"],
        BattleDrawLayout(
            arena_rect=pygame.Rect(rect),
            player1_hud_rect=None,
            player2_hud_rect=None,
        ),
        battle_view["border_color"],
        star_field_renderer,
        camera_targets=battle_view.get("camera_targets"),
        entry_state=battle_view.get("entry_state"),
        frame_id=battle_view.get("frame_id", 0),
        original_ships=battle_view.get("original_ships"),
        options=BattleDrawOptions(draw_huds=False, interp_t=interp_t),
    )
    _draw_training_phase_message(screen, rect, status, status_small_font)


def _draw_training_huds(
    screen,
    hud_rects,
    status,
    star_field_renderer,
    battle_draw_controller=None,
    interp_t=0.0,
):
    battle_view = _training_battle_view_args(status)
    rendered_frame = _rendered_training_frame(battle_view, interp_t)
    if rendered_frame is not None:
        source_height = min(
            pygame.Rect(hud_rects[0]).height,
            rendered_frame.get_height(),
        )
        source_rects = (
            pygame.Rect(0, 0, const.SCREEN_LEFT, source_height),
            pygame.Rect(
                const.SCREEN_LEFT + const.SCREEN_HEIGHT,
                0,
                const.SCREEN_WIDTH - const.SCREEN_LEFT - const.SCREEN_HEIGHT,
                source_height,
            ),
        )
        for target, source in zip(hud_rects, source_rects):
            panel = rendered_frame.subsurface(source).copy()
            screen.blit(
                pygame.transform.smoothscale(panel, pygame.Rect(target).size),
                target,
            )
        _draw_training_hud_badges(screen, hud_rects, status)
        return
    controller = battle_draw_controller or BattleDrawController()
    controller.draw(
        screen,
        battle_view["game_objects"],
        BattleDrawLayout(
            arena_rect=pygame.Rect(0, 0, 0, 0),
            player1_hud_rect=pygame.Rect(hud_rects[0]),
            player2_hud_rect=pygame.Rect(hud_rects[1]),
        ),
        battle_view["border_color"],
        star_field_renderer,
        camera_targets=battle_view.get("camera_targets"),
        entry_state=battle_view.get("entry_state"),
        frame_id=battle_view.get("frame_id", 0),
        original_ships=battle_view.get("original_ships"),
        options=BattleDrawOptions(draw_arena=False, interp_t=interp_t),
    )
    _draw_training_hud_badges(screen, hud_rects, status)


def _training_hud_badges(status):
    if (
        status is None
        or not bool(getattr(status, "running", False))
        or int(getattr(status, "current_round", 0)) <= 0
    ):
        return {}

    frame_limit = max(0, int(getattr(status, "current_frame_limit", 0)))
    current_frame = max(0, int(getattr(status, "current_frame", 0)))
    remaining_frames = max(0, frame_limit - current_frame)
    remaining_seconds = int(
        math.ceil(remaining_frames / max(1.0, float(const.FPS)))
    )

    opponent_mode = str(getattr(status, "current_opponent_mode", ""))
    opponent_slot = getattr(status, "current_opponent_slot", None)
    opponent_badge = (
        HudBadge("ai", int(opponent_slot))
        if (
            opponent_mode == OPPONENT_MODE_EXISTING_AI
            and opponent_slot is not None
        )
        else HudBadge("baseline")
    )
    return {
        1: HudBadge("countdown", remaining_seconds),
        2: opponent_badge,
    }


def _draw_training_hud_badges(screen, hud_rects, status):
    badges = _training_hud_badges(status)
    for player_id, hud_rect in zip((1, 2), hud_rects):
        draw_hud_badge(
            screen,
            pygame.Rect(hud_rect),
            player_id,
            badges.get(player_id),
        )


def _draw_hud_placeholders(screen, hud_rects, font):
    for rect, label, color in zip(
        hud_rects,
        ("Trainee HUD", "Opponent HUD"),
        (const.P1_COLOR, const.P2_COLOR),
    ):
        pygame.draw.rect(screen, ui.BLACK, rect)
        pygame.draw.rect(screen, color, rect, 2)
        text = font.render(label, True, color)
        screen.blit(text, text.get_rect(center=rect.center))


def _draw_group_panel(surface, rect, hovered=False, enabled=True):
    panel = pygame.Surface(rect.size, pygame.SRCALPHA)
    if not enabled:
        panel.fill((*ui.DARK_GREY, 255))
    else:
        panel.fill(ui.SLIDER_BG_HI if hovered else ui.SLIDER_BG)
    surface.blit(panel, rect)
    pygame.draw.rect(surface, ui.BLACK, rect, 3)


def training_config_from_state(
    state: TrainingUIState,
    *,
    training_device: str | None = None,
) -> TrainingOrchestrationConfig:
    return TrainingOrchestrationConfig(
        trainee_ship=str(state.selected_ship),
        reward_weights=effective_reward_weights(state),
        opponent_mode=state.opponent_mode,
        ai_opponent_chance=state.ai_opponent_chance,
        rounds_per_batch=state.rounds_per_batch,
        gamma=state.gamma,
        match_time_limit=state.match_time_limit,
        replay_capacity=state.replay_buffer_size,
        learning_rate=state.learning_rate,
        starting_epsilon=state.starting_epsilon,
        epsilon=state.current_epsilon,
        epsilon_floor=state.epsilon_floor,
        epsilon_decay=state.epsilon_decay,
        starting_baseline_use=state.starting_baseline_use,
        baseline_use=max(
            float(state.baseline_floor),
            min(1.0, float(state.current_baseline_use)),
        ),
        baseline_floor=state.baseline_floor,
        baseline_decay=state.baseline_decay,
        action_frame_span=state.action_frame_span,
        frame_span_multiplier=state.frame_span_multiplier,
        hidden_layer_width=state.hidden_layer_size,
        hidden_layer_count=state.hidden_layer_count,
        minibatch_size=state.minibatch_size,
        replay_updates_per_batch=state.replay_updates_per_batch,
        training_device=(
            state.training_device if training_device is None else training_device
        ),
        display_on=state.display_on,
    )


def _progress_for_model_update(existing_metadata, progress=None, *, reset_checkpoint=False):
    if progress is not None:
        return dict(progress)
    if reset_checkpoint:
        return {"completed_batches": 0}
    if isinstance(existing_metadata, dict):
        existing_progress = existing_metadata.get("progress", {})
        if isinstance(existing_progress, dict):
            return dict(existing_progress)
    return None


def _epsilon_for_model_update(starting_epsilon, current_epsilon, *, reset_checkpoint=False):
    return float(starting_epsilon if reset_checkpoint else current_epsilon)


def _clear_reset_model_artifacts(model_slot):
    if model_slot.pth_path is not None:
        pth_path = model_slot.pth_path
        previous_pth = previous_save_path(pth_path)
        previous_metadata = previous_save_path(pth_path.with_suffix(".json"))
        for path in (previous_pth, previous_metadata):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        pth_path.write_bytes(b"")
        csv_path = pth_path.with_suffix(".csv")
        for path in (csv_path, replay_checkpoint_path(pth_path)):
            try:
                path.unlink()
            except FileNotFoundError:
                pass


def _tick_training_menu_clock(clock, *, display_on):
    """Pace the training menu at battle-view speed only while it is visible."""

    multiplier = const.VIDEO_FPS_MULTIPLIER if display_on else 1
    if clock.multiplier != multiplier:
        clock.set_multiplier(multiplier)
    return clock.tick()


def run(screen: pygame.Surface, menu_sound_manager=None, audio_service=None):
    """Show the AI-training configuration UI without starting training yet."""
    clock = PresentationClock(const.FPS, const.VIDEO_FPS_MULTIPLIER)
    layout = training_layout()
    instance_manager = load_training_ui_session()
    state = instance_manager.active_state
    model_repository = TrainingModelRepository(
        const.DEFAULT_MODELS_PATH,
        const.MODELS_PATH,
    )
    process_session_module = __import__(
        "src.training.process_session",
        fromlist=("ProcessModelSaveCoordinator",),
    )
    save_coordinator = process_session_module.ProcessModelSaveCoordinator()
    opponent_model_cache = OpponentModelCache(save_coordinator=save_coordinator)
    slot_models = [
        TrainingModelSlot("", slot, SLOT_EMPTY)
        for slot in range(1, MODEL_SLOT_COUNT + 1)
    ]
    confirmation_prompt = [None]
    pending_start_action = [None]
    pending_start_count = [0]
    startup_job = [None]
    stopping_instance_ids = [()]
    frame_in_progress = [False]
    notice = [None]
    background = ui.load_background(
        const.MENU_BG_PATH, const.SCREEN_WIDTH, const.SCREEN_HEIGHT
    )

    body_font = largest_fitting_font(
        REWARD_LABELS,
        270,
        max_height=34,
        maximum=32,
    )
    opponent_font = largest_fitting_font(
        ("Baseline opponent",),
        142,
        max_height=30,
        maximum=28,
    )
    tab_font = largest_fitting_font(
        ("Trainee", "Opponent", "Rewards", "Regimen"),
        (CONTROL_WIDTH - 5 * TAB_MARGIN) // 4 - 16,
        max_height=34,
        maximum=32,
    )
    available_height = CONTENT_VIEW_HEIGHT - 16
    # The scheme slider sits above the classic scheme's rows.
    reward_row_count = len(CLASSIC_REWARD_LABELS) + 1
    step = min(34, (available_height - 30) // max(1, reward_row_count - 1))
    rewards_font = largest_fitting_font(
        REWARD_LABELS,
        270,
        max_height=min(26, step),
        maximum=min(24, step - 4),
    )
    regimen_spacing = (
        min(38, (available_height - 30) // max(1, REGIMEN_SLIDER_COUNT - 1))
        if REGIMEN_SLIDER_COUNT > 1
        else 38
    )
    regimen_font = largest_fitting_font(
        (
            "Match frame length: 12000",
            "Rounds per batch: 50",
            "Batch grouping: 1000",
            f"Replay size, batch=15M: 250k ({_format_replay_buffer_size(250_000)})",
            "Minibatch size: 4096",
            "Gradient steps: 500 (UTD=999.99)",
            "Learning rate: 0.01000",
            "Starting Epsilon: 1.000 (1.000)",
            "Epsilon floor: 0.150",
            "Epsilon decay half-life: 100,000 batches",
            "Starting baseline use: 1.00 (1.000)",
            "Baseline floor: 0.250",
            "Baseline decay half-life: 100,000 batches",
            "Action frame span: 48",
            "Frame span multiplier: 120 (5760 frames)",
            "Discount half-life (s): 30.0 (cutoff 199 s)",
            "Hidden layer size: 4096",
            "Hidden layer count: 8",
        ),
        320,
        max_height=min(24, regimen_spacing - 4),
        maximum=min(22, regimen_spacing - 6),
    )
    apply_all_font = largest_fitting_font(
        ("Apply actions to all instances",),
        CONTROL_WIDTH - 54,
        max_height=APPLY_ALL_STRIP_HEIGHT - 6,
        maximum=22,
    )
    footer_action_font = largest_fitting_font(
        (
            "Display",
            "Start synced",
            "Stop synced",
            "Stopping synced",
            "Stop all",
            "Stopping all",
            "Starting",
            "Closing",
            "Back",
        ),
        FOOTER_SYNCED_ACTION_WIDTH - 12,
        max_height=FOOTER_CONTROL_HEIGHT - 4,
        maximum=32,
    )
    run_indicator_font = largest_fitting_font(
        (
            "25 Starting",
            "25 Stopping",
            "25 CPU Sync",
            "25 GPU Sync",
            "25 CPU Async",
            "25 GPU Async",
            "25 Mixed",
        ),
        FOOTER_RUN_INDICATOR_WIDTH - 43,
        max_height=FOOTER_CONTROL_HEIGHT - 4,
        maximum=32,
    )
    small_font = pygame.font.SysFont(None, 24)
    instance_font = ui.monospace_font(INSTANCE_FONT_SIZE)
    tooltip_toggle_font = largest_fitting_font(
        ("?",),
        HELP_ICON_DIAMETER - 6,
        max_height=HELP_ICON_DIAMETER - 4,
        maximum=23,
        minimum=14,
    )
    control_tooltip_font = pygame.font.SysFont(None, 22)
    arena_font = pygame.font.SysFont(None, 32)
    log_font = ui.monospace_font(TRAINING_BATCH_LOG_FONT_SIZE)
    picker_title_font = pygame.font.SysFont(None, int(const.SCREEN_HEIGHT * 0.042))
    picker_tooltip_font = pygame.font.SysFont(None, PICKER_TOOLTIP_FONT_SIZE)
    training_battle_renderer = DisplayStarField()
    training_battle_controller = BattleDrawController()
    training_display_playback = TrainingDisplayPlayback()

    def fallback_ship_sprite(_ship_name):
        surface = pygame.Surface((188, 188), pygame.SRCALPHA)
        surface.fill(ui.GREY)
        return surface

    source_sprites = load_menu_ship_sprites(
        SHIP_DEFINITIONS, fallback=fallback_ship_sprite
    )
    selector_sprites = fit_ship_sprites(source_sprites, 188)

    tab_width = (CONTROL_WIDTH - 2 * TAB_MARGIN - 3 * TAB_GAP) // 4
    tab_height = TAB_HEIGHT + TAB_GAP
    trainee_tab = TabButton(
        TAB_MARGIN,
        UI_TOP_MARGIN,
        tab_width,
        tab_height,
        "Trainee",
        lambda: setattr(instance_manager, "active_tab", "trainee"),
    )
    opponent_tab = TabButton(
        TAB_MARGIN + tab_width + TAB_GAP,
        UI_TOP_MARGIN,
        tab_width,
        tab_height,
        "Opponent",
        lambda: setattr(instance_manager, "active_tab", "opponent"),
    )
    rewards_tab = TabButton(
        TAB_MARGIN + 2 * (tab_width + TAB_GAP),
        UI_TOP_MARGIN,
        tab_width,
        tab_height,
        "Rewards",
        lambda: setattr(instance_manager, "active_tab", "rewards"),
    )
    regimen_tab = TabButton(
        TAB_MARGIN + 3 * (tab_width + TAB_GAP),
        UI_TOP_MARGIN,
        tab_width,
        tab_height,
        "Regimen",
        lambda: setattr(instance_manager, "active_tab", "regimen"),
    )
    ship_tile = pygame.Rect(16, 48, 200, 200)
    device_selector_rect = pygame.Rect(
        ship_tile.right + 16,
        ship_tile.y,
        CONTROL_WIDTH - ship_tile.right - 32,
        40,
    )
    device_selector = DeviceRadioSelector(
        device_selector_rect,
        TRAINING_DEVICE_LABELS,
        state.training_device,
    )
    device_selector.disabled_values = (
        set()
        if torch_backend.cuda_available()
        else {torch_backend.DEVICE_GPU}
    )

    def defer_start_action(callback, *, count=1):
        """Run startup after one disabled-button frame has been presented."""

        if not frame_in_progress[0]:
            callback()
            return True
        if pending_start_action[0] is not None:
            return False
        pending_start_action[0] = callback
        pending_start_count[0] = max(1, int(count))
        return True

    def begin_incremental_start(job):
        """Queue a startup job, draining it only when no UI frame is active."""

        if startup_job[0] is not None:
            return False
        startup_job[0] = job
        if not frame_in_progress[0]:
            while startup_job[0] is job:
                if job.advance():
                    startup_job[0] = None
        return True

    def begin_stopping_transition(instances):
        stopping_instance_ids[0] = tuple(
            instance.instance_id for instance in instances
        )

    def refresh_stopping_transition():
        target_ids = stopping_instance_ids[0]
        if target_ids:
            active_target_ids = {
                instance.instance_id
                for instance in instance_manager.instances
                if (
                    instance.instance_id in target_ids
                    and instance_manager.is_running_or_stopping(instance)
                )
            }
            if not active_target_ids:
                stopping_instance_ids[0] = ()
            return
        stopping_instance_ids[0] = tuple(
            instance.instance_id
            for instance in instance_manager.instances
            if bool(
                getattr(instance_manager.status_for(instance), "stopping", False)
            )
        )

    def footer_transition():
        if startup_job[0] is not None:
            return "Starting", startup_job[0].total
        if pending_start_action[0] is not None:
            return "Starting", pending_start_count[0]
        if stopping_instance_ids[0]:
            return "Stopping", len(stopping_instance_ids[0])
        return None
    device_selector.visible = torch_backend.training_device_selector_visible()
    cpu_sync_checkbox = ui_button.Checkbox(
        device_selector_rect.x,
        device_selector_rect.bottom + 12,
        device_selector_rect.width,
        40,
        "Sync CPU runs",
        initial_state=state.synchronize_cpu_runs,
        text_offset=(14, 0),
        box_offset=(0, -2),
    )
    cpu_sync_checkbox.enabled = (
        independent_training_device(state.training_device)
        == torch_backend.DEVICE_CPU
    )
    go_to_batch_rect = pygame.Rect(
        device_selector_rect.x,
        cpu_sync_checkbox.rect.bottom + 52,
        device_selector_rect.width,
        40,
    )
    go_to_batch_checkbox = ui_button.Checkbox(
        *go_to_batch_rect,
        "Go to batch#:",
        initial_state=state.go_to_batch_enabled,
        text_offset=(-48, 0),
        box_offset=(0, -2),
    )
    go_to_batch_field = PositiveIntegerField(
        (
            go_to_batch_rect.right - 128,
            go_to_batch_rect.y + 5,
            120,
            go_to_batch_rect.height - 10,
        ),
        state.go_to_batch_number,
    )
    go_to_epsilon_rect = pygame.Rect(
        go_to_batch_rect.x,
        go_to_batch_rect.bottom + 6,
        go_to_batch_rect.width,
        go_to_batch_rect.height,
    )
    go_to_epsilon_checkbox = ui_button.Checkbox(
        *go_to_epsilon_rect,
        "Go to Epsilon:",
        initial_state=state.go_to_epsilon_enabled,
        text_offset=(-48, 0),
        box_offset=(0, -2),
    )
    go_to_epsilon_field = EpsilonTargetField(
        (
            go_to_epsilon_rect.right - 96,
            go_to_epsilon_rect.y + 5,
            88,
            go_to_epsilon_rect.height - 10,
        ),
        state.go_to_epsilon_value,
    )
    slot_rows = tuple(
        pygame.Rect(
            16,
            go_to_epsilon_rect.bottom + 30 + index * 42,
            CONTROL_WIDTH - 32,
            40,
        )
        for index in range(4)
    )
    slot_fields = [
        TextField(
            (
                row.x + 64,
                row.y + 3,
                row.width - 64 - SLOT_DELETE_BUTTON_WIDTH - 4,
                row.height - 6,
            )
        )
        for row in slot_rows
    ]
    delete_buttons = [
        ui_button.Button(
            row.right - SLOT_DELETE_BUTTON_WIDTH,
            row.y + 3,
            SLOT_DELETE_BUTTON_WIDTH,
            row.height - 6,
            "X",
            lambda: None,
            bg_color=ui.CAN_RED, hover_color=ui.CAN_RED_HI
        )
        for row in slot_rows
    ]
    trainee_action_button_width = _trainee_action_button_width(body_font)
    load_button_rect = pygame.Rect(
        0,
        slot_rows[-1].bottom + TRAINEE_ACTION_VERTICAL_GAP,
        trainee_action_button_width,
        34,
    )
    load_button_rect.centerx = CONTROL_WIDTH // 2
    instance_start_button_rect = pygame.Rect(
        load_button_rect.x,
        load_button_rect.bottom + TRAINEE_ACTION_VERTICAL_GAP,
        load_button_rect.width,
        load_button_rect.height,
    )
    trainee_content_height = max(ship_tile.bottom, instance_start_button_rect.bottom) + 12
    trainee_scroll_y = 0

    rewards_top = 8
    reward_scheme_slider = SliderRow(
        (12, rewards_top, CONTROL_WIDTH - 24, min(30, step - 2)),
        "Reward scheme",
        REWARD_SCHEMES[0],
        REWARD_SCHEMES[-1],
        state.reward_scheme,
        values=REWARD_SCHEMES,
        value_formatter=_format_reward_scheme,
        value_suffix_reserve="/s",
        layout=SliderRow.LABEL_VALUE_SLIDER,
        label_width=278,
        value_width=70,
    )

    def reward_slider_rows(labels):
        return [
            RewardSlider(
                (
                    12,
                    rewards_top + (index + 1) * step,
                    CONTROL_WIDTH - 24,
                    min(30, step - 2),
                ),
                label,
                state.rewards.get(label, 0.0),
                ship_name=state.selected_ship,
            )
            for index, label in enumerate(labels)
        ]

    classic_reward_sliders = reward_slider_rows(CLASSIC_REWARD_LABELS)
    harm_reward_sliders = reward_slider_rows(HARM_REWARD_LABELS)
    # Both schemes' sliders keep their values; only the active scheme's show.
    reward_sliders = [*classic_reward_sliders, *harm_reward_sliders]

    def visible_reward_controls():
        return (
            reward_scheme_slider,
            *(
                harm_reward_sliders
                if reward_scheme_slider.value == REWARD_SCHEME_HARM
                else classic_reward_sliders
            ),
        )

    rewards_content_height = classic_reward_sliders[-1].rect.bottom + 8
    rewards_scroll_y = 0
    opponent_panels = (pygame.Rect(12, 12, CONTROL_WIDTH - 24, 70),)
    opponent_label_width = 170
    opponent_value_width = 58
    baseline_opponent_slider = SliderRow(
        (20, 22, CONTROL_WIDTH - 40, 44),
        "Baseline opponent",
        BASELINE_OPPONENT_PERCENT_VALUES[0],
        BASELINE_OPPONENT_PERCENT_VALUES[-1],
        state.baseline_opponent_chance,
        is_int=True,
        step=5.0,
        values=BASELINE_OPPONENT_PERCENT_VALUES,
        value_formatter=_format_percent,
        label_width=opponent_label_width,
        value_width=opponent_value_width,
    )

    grouped_controls = (baseline_opponent_slider,)
    for control in grouped_controls:
        control.bg_color = (0, 0, 0, 0)
        control.hover_color = (45, 45, 45, 160)

    regimen_left = 16
    regimen_width = CONTROL_WIDTH - 32
    regimen_top = 10
    regimen_height = regimen_spacing - 2
    regimen_slider_width = 204
    regimen_layout = SliderRow.LABEL_VALUE_SLIDER

    def regimen_slider(index, label, values, value, **kwargs):
        return SliderRow(
            (
                regimen_left,
                regimen_top + index * regimen_spacing,
                regimen_width,
                regimen_height,
            ),
            label,
            values[0],
            values[-1],
            value,
            values=values,
            layout=regimen_layout,
            slider_width=regimen_slider_width,
            **kwargs,
        )

    regimen_sliders = (
        regimen_slider(0, "Match frame length", MATCH_TIME_LIMIT_VALUES, state.match_time_limit, is_int=True),
        regimen_slider(1, "Rounds per batch", ROUNDS_PER_BATCH_VALUES, state.rounds_per_batch, is_int=True),
        regimen_slider(2, "Batch grouping", BATCH_GROUPING_VALUES, state.batch_grouping, is_int=True),
        regimen_slider(
            3,
            "Replay size, batch=30k",
            REPLAY_BUFFER_SIZE_VALUES,
            state.replay_buffer_size,
            is_int=True,
            value_formatter=_format_short_count,
        ),
        regimen_slider(
            4,
            "Starting Epsilon",
            EPSILON_VALUES,
            state.starting_epsilon,
            step=0.025,
            decimal_places=3,
            value_suffix=f" ({state.current_epsilon:.3f})",
        ),
        regimen_slider(5, "Epsilon floor", EPSILON_FLOOR_VALUES, state.epsilon_floor, step=0.005, decimal_places=3),
        regimen_slider(
            REGIMEN_EPSILON_DECAY_INDEX,
            "Epsilon decay half-life",
            EPSILON_DECAY_HALF_LIFE_VALUES,
            state.epsilon_decay_half_life,
            value_formatter=format_decay_half_life,
        ),
        regimen_slider(
            REGIMEN_STARTING_BASELINE_USE_INDEX,
            "Starting baseline use",
            STARTING_BASELINE_USE_VALUES,
            state.starting_baseline_use,
            step=0.01,
            decimal_places=2,
            value_suffix=f" ({state.current_baseline_use:.3f})",
        ),
        regimen_slider(
            REGIMEN_BASELINE_FLOOR_INDEX,
            "Baseline floor",
            BASELINE_FLOOR_VALUES,
            state.baseline_floor,
            step=0.005,
            decimal_places=3,
        ),
        regimen_slider(
            REGIMEN_BASELINE_DECAY_INDEX,
            "Baseline decay half-life",
            BASELINE_DECAY_HALF_LIFE_VALUES,
            state.baseline_decay_half_life,
            value_formatter=format_decay_half_life,
        ),
        regimen_slider(REGIMEN_ACTION_FRAME_SPAN_INDEX, "Action frame span", ACTION_FRAME_SPAN_VALUES, state.action_frame_span, is_int=True),
        regimen_slider(
            REGIMEN_FRAME_SPAN_MULTIPLIER_INDEX,
            "Frame span multiplier",
            FRAME_SPAN_MULTIPLIER_VALUES,
            state.frame_span_multiplier,
            is_int=True,
            value_suffix=_phase_frames_suffix(state),
        ),
        regimen_slider(
            REGIMEN_DISCOUNT_HALF_LIFE_INDEX,
            "Discount half-life (s)",
            DISCOUNT_HALF_LIFE_VALUES,
            state.discount_half_life,
            step=0.1,
            decimal_places=1,
            value_suffix=_discount_cutoff_suffix(state),
        ),
        regimen_slider(REGIMEN_MINIBATCH_SIZE_INDEX, "Minibatch size", MINIBATCH_SIZE_VALUES, state.minibatch_size, is_int=True),
        regimen_slider(REGIMEN_REPLAY_UPDATES_INDEX, "Gradient steps", REPLAY_UPDATES_PER_BATCH_VALUES, state.replay_updates_per_batch, is_int=True),
        regimen_slider(REGIMEN_LEARNING_RATE_INDEX, "Learning rate", LEARNING_RATE_VALUES, state.learning_rate, step=0.00001, decimal_places=5),
        regimen_slider(REGIMEN_HIDDEN_LAYER_SIZE_INDEX, "Hidden layer size", HIDDEN_LAYER_SIZE_VALUES, state.hidden_layer_size, is_int=True),
        regimen_slider(REGIMEN_HIDDEN_LAYER_COUNT_INDEX, "Hidden layer count", HIDDEN_LAYER_COUNT_VALUES, state.hidden_layer_count, is_int=True),
    )
    if len(regimen_sliders) != REGIMEN_SLIDER_COUNT:
        raise RuntimeError("regimen slider indices are out of date")
    regimen_content_height = regimen_sliders[-1].rect.bottom + 14
    regimen_scroll_y = 0
    apply_all_checkbox = TabScopeCheckbox(
        0,
        APPLY_ALL_STRIP_TOP,
        CONTROL_WIDTH,
        APPLY_ALL_STRIP_HEIGHT,
        "Apply actions to all instances",
        initial_state=instance_manager.batch_scheduling.apply_to_all_open_instances,
    )

    display_checkbox = None  # Instantiated later with other action buttons
    exited = [False]
    application_close_requested = [False]
    last_starting_epsilon_slider_value = [state.starting_epsilon]
    last_starting_baseline_slider_value = [state.starting_baseline_use]
    batch_log_box = TrainingBatchLogBox()

    def sync_state_from_ui():
        previous_scalars = {
            field_name: getattr(state, field_name)
            for field_name in FUTURE_CHANGE_SCALAR_FIELDS
        }
        previous_rewards = dict(state.rewards)
        instance_manager.set_active_display(display_checkbox.value)
        state.slot_labels[:] = [field.text for field in slot_fields]
        if device_selector.visible:
            state.training_device = device_selector.selected
        elif state.training_device == torch_backend.DEVICE_GPU:
            state.training_device = torch_backend.DEVICE_CPU
        state.synchronize_cpu_runs = cpu_sync_checkbox.value
        state.go_to_batch_enabled = go_to_batch_checkbox.value
        state.go_to_batch_number = go_to_batch_field.value
        state.go_to_epsilon_enabled = go_to_epsilon_checkbox.value
        state.go_to_epsilon_value = go_to_epsilon_field.value
        state.rewards.update(
            (slider.reward_key, slider.value) for slider in reward_sliders
        )
        state.reward_scheme = reward_scheme_slider.value
        state.baseline_opponent_chance = baseline_opponent_slider.value
        state.match_time_limit = int(regimen_sliders[REGIMEN_MATCH_TIME_LIMIT_INDEX].value)
        state.rounds_per_batch = int(regimen_sliders[REGIMEN_ROUNDS_PER_BATCH_INDEX].value)
        state.batch_grouping = int(regimen_sliders[REGIMEN_BATCH_GROUPING_INDEX].value)
        state.minibatch_size = int(regimen_sliders[REGIMEN_MINIBATCH_SIZE_INDEX].value)
        state.replay_updates_per_batch = int(regimen_sliders[REGIMEN_REPLAY_UPDATES_INDEX].value)
        state.learning_rate = regimen_sliders[REGIMEN_LEARNING_RATE_INDEX].value
        state.replay_buffer_size = int(
            regimen_sliders[REGIMEN_REPLAY_BUFFER_INDEX].value
        )
        starting_epsilon = regimen_sliders[
            REGIMEN_STARTING_EPSILON_INDEX
        ].value
        if starting_epsilon != last_starting_epsilon_slider_value[0]:
            state.starting_epsilon = starting_epsilon
            state.current_epsilon = starting_epsilon
            last_starting_epsilon_slider_value[0] = starting_epsilon
            active_session = instance_manager.active_session
            if active_session is not None:
                active_session.set_starting_epsilon(starting_epsilon)
        else:
            state.starting_epsilon = starting_epsilon
        state.epsilon_floor = regimen_sliders[REGIMEN_EPSILON_FLOOR_INDEX].value
        state.epsilon_decay_half_life = regimen_sliders[REGIMEN_EPSILON_DECAY_INDEX].value
        starting_baseline_use = regimen_sliders[
            REGIMEN_STARTING_BASELINE_USE_INDEX
        ].value
        if starting_baseline_use != last_starting_baseline_slider_value[0]:
            # A new starting value restarts the decay, like epsilon. Running
            # sessions pick it up on their next start.
            state.current_baseline_use = starting_baseline_use
            last_starting_baseline_slider_value[0] = starting_baseline_use
        state.starting_baseline_use = starting_baseline_use
        state.baseline_floor = regimen_sliders[REGIMEN_BASELINE_FLOOR_INDEX].value
        state.baseline_decay_half_life = regimen_sliders[REGIMEN_BASELINE_DECAY_INDEX].value
        state.action_frame_span = int(
            regimen_sliders[REGIMEN_ACTION_FRAME_SPAN_INDEX].value
        )
        state.frame_span_multiplier = int(
            regimen_sliders[REGIMEN_FRAME_SPAN_MULTIPLIER_INDEX].value
        )
        state.discount_half_life = regimen_sliders[REGIMEN_DISCOUNT_HALF_LIFE_INDEX].value
        state.hidden_layer_size = int(
            regimen_sliders[REGIMEN_HIDDEN_LAYER_SIZE_INDEX].value
        )
        state.hidden_layer_count = int(
            regimen_sliders[REGIMEN_HIDDEN_LAYER_COUNT_INDEX].value
        )
        changed_scalars = tuple(
            field_name
            for field_name, previous_value in previous_scalars.items()
            if getattr(state, field_name) != previous_value
        )
        changed_rewards = tuple(
            label
            for label in REWARD_LABELS
            if state.rewards.get(label) != previous_rewards.get(label)
        )
        changed_slot_indices = tuple(
            index for index, field in enumerate(slot_fields) if field.edited
        )
        for field in slot_fields:
            field.edited = False
        instance_manager.propagate_future_changes(
            instance_manager.active_instance,
            scalar_fields=changed_scalars,
            reward_labels=changed_rewards,
            slot_label_indices=changed_slot_indices,
        )

    def apply_state_to_ui():
        nonlocal trainee_scroll_y, rewards_scroll_y, regimen_scroll_y
        display_checkbox.is_checked = instance_manager.display_on
        device_selector.selected = state.training_device
        cpu_sync_checkbox.is_checked = state.synchronize_cpu_runs
        go_to_batch_checkbox.is_checked = state.go_to_batch_enabled
        go_to_batch_field.set_value(state.go_to_batch_number)
        go_to_epsilon_checkbox.is_checked = state.go_to_epsilon_enabled
        go_to_epsilon_field.set_value(state.go_to_epsilon_value)
        refresh_slot_controls(load_labels=False)
        for slider in reward_sliders:
            slider.set_ship(state.selected_ship)
            _set_slider_value(slider, state.rewards.get(slider.reward_key, 0.0))
        _set_slider_value(reward_scheme_slider, state.reward_scheme)
        _set_slider_value(baseline_opponent_slider, state.baseline_opponent_chance)
        _set_slider_value(
            regimen_sliders[REGIMEN_REPLAY_BUFFER_INDEX],
            state.replay_buffer_size,
        )
        _set_slider_value(
            regimen_sliders[REGIMEN_STARTING_EPSILON_INDEX],
            state.starting_epsilon,
        )
        _set_slider_value(
            regimen_sliders[REGIMEN_EPSILON_FLOOR_INDEX],
            state.epsilon_floor,
        )
        _set_slider_value(
            regimen_sliders[REGIMEN_EPSILON_DECAY_INDEX],
            state.epsilon_decay_half_life,
        )
        _set_slider_value(
            regimen_sliders[REGIMEN_STARTING_BASELINE_USE_INDEX],
            state.starting_baseline_use,
        )
        _set_slider_value(
            regimen_sliders[REGIMEN_BASELINE_FLOOR_INDEX],
            state.baseline_floor,
        )
        _set_slider_value(
            regimen_sliders[REGIMEN_BASELINE_DECAY_INDEX],
            state.baseline_decay_half_life,
        )
        _set_slider_value(
            regimen_sliders[REGIMEN_ACTION_FRAME_SPAN_INDEX],
            state.action_frame_span,
        )
        _set_slider_value(
            regimen_sliders[REGIMEN_FRAME_SPAN_MULTIPLIER_INDEX],
            state.frame_span_multiplier,
        )
        _set_slider_value(
            regimen_sliders[REGIMEN_DISCOUNT_HALF_LIFE_INDEX],
            state.discount_half_life,
        )
        _set_slider_value(
            regimen_sliders[REGIMEN_HIDDEN_LAYER_SIZE_INDEX],
            state.hidden_layer_size,
        )
        _set_slider_value(
            regimen_sliders[REGIMEN_HIDDEN_LAYER_COUNT_INDEX],
            state.hidden_layer_count,
        )
        _set_slider_value(regimen_sliders[REGIMEN_MATCH_TIME_LIMIT_INDEX], state.match_time_limit)
        _set_slider_value(regimen_sliders[REGIMEN_ROUNDS_PER_BATCH_INDEX], state.rounds_per_batch)
        _set_slider_value(regimen_sliders[REGIMEN_BATCH_GROUPING_INDEX], state.batch_grouping)
        _set_slider_value(regimen_sliders[REGIMEN_MINIBATCH_SIZE_INDEX], state.minibatch_size)
        _set_slider_value(regimen_sliders[REGIMEN_REPLAY_UPDATES_INDEX], state.replay_updates_per_batch)
        _set_slider_value(regimen_sliders[REGIMEN_LEARNING_RATE_INDEX], state.learning_rate)
        apply_all_checkbox.is_checked = (
            instance_manager.batch_scheduling.apply_to_all_open_instances
        )
        last_starting_epsilon_slider_value[0] = state.starting_epsilon
        last_starting_baseline_slider_value[0] = state.starting_baseline_use
        trainee_scroll_y = 0
        rewards_scroll_y = 0
        regimen_scroll_y = 0
        batch_log_box.set_lines(())

    def architecture_metadata_for(training_state, *, reset_checkpoint=False):
        if training_state is state:
            slot = selected_model_slot()
        elif training_state.selected_ship is not None:
            slot = model_repository.slot_for(
                training_state.selected_ship,
                training_state.selected_slot,
            )
        else:
            slot = None
        return architecture_for_state(
            training_state,
            slot,
            reset_checkpoint=reset_checkpoint,
        )

    def architecture_metadata(*, reset_checkpoint=False):
        return architecture_metadata_for(state, reset_checkpoint=reset_checkpoint)

    def training_metadata_for(training_state, *, reset_checkpoint=False):
        current_epsilon = _epsilon_for_model_update(
            training_state.starting_epsilon,
            training_state.current_epsilon,
            reset_checkpoint=reset_checkpoint,
        )
        current_baseline_use = (
            training_state.starting_baseline_use
            if reset_checkpoint
            else training_state.current_baseline_use
        )
        return {
            "opponent": {
                "mode": training_state.opponent_mode,
                "ai_opponent_chance": training_state.ai_opponent_chance,
            },
            "rewards": dict(training_state.rewards),
            REWARD_SCHEME_METADATA_KEY: training_state.reward_scheme,
            REWARD_SCALE_VERSION_METADATA_KEY: REWARD_SCALE_VERSION,
            "regimen": {
                REFLECTION_AUGMENTATION_METADATA_KEY: (
                    REFLECTION_AUGMENTATION_MODE
                ),
                "replay_buffer_size": training_state.replay_buffer_size,
                "rounds_per_batch": training_state.rounds_per_batch,
                "batch_grouping": training_state.batch_grouping,
                "match_time_limit": training_state.match_time_limit,
                "minibatch_size": training_state.minibatch_size,
                "replay_updates_per_batch": training_state.replay_updates_per_batch,
                "learning_rate": training_state.learning_rate,
                "starting_epsilon": training_state.starting_epsilon,
                "current_epsilon": current_epsilon,
                "epsilon": current_epsilon,
                "epsilon_floor": training_state.epsilon_floor,
                "epsilon_decay_half_life": training_state.epsilon_decay_half_life,
                # Derived from the half-life; kept for older readers.
                "epsilon_decay": training_state.epsilon_decay,
                "starting_baseline_use": training_state.starting_baseline_use,
                "current_baseline_use": current_baseline_use,
                "baseline_floor": training_state.baseline_floor,
                "baseline_decay_half_life": training_state.baseline_decay_half_life,
                # Derived from the half-life; kept for older readers.
                "baseline_decay": training_state.baseline_decay,
                ACTION_FRAME_SPAN_METADATA_KEY: training_state.action_frame_span,
                "frame_span_multiplier": training_state.frame_span_multiplier,
                DISCOUNT_HALF_LIFE_METADATA_KEY: training_state.discount_half_life,
                # Derived from the half-life; kept for older readers.
                "gamma": training_state.gamma,
            },
        }

    def training_metadata(*, reset_checkpoint=False):
        return training_metadata_for(state, reset_checkpoint=reset_checkpoint)

    def selected_model_slot():
        if state.selected_ship is None:
            return None
        return slot_models[state.selected_slot - 1]

    def catalog_model_counts():
        return trained_model_counts_for_ships(model_repository, SHIP_DEFINITIONS.keys())

    def show_notice(text):
        notice[0] = TrainingNotice(text)

    def select_training_instance(instance_id):
        nonlocal state
        if instance_id == instance_manager.active_instance_id:
            return
        sync_state_from_ui()
        instance_manager.select_instance(instance_id)
        state = instance_manager.active_state
        apply_state_to_ui()
        refresh_slot_controls(load_labels=False)

    def select_relative_training_instance(delta):
        nonlocal state
        if len(instance_manager.instances) <= 1:
            return False
        sync_state_from_ui()
        instance_manager.select_relative_instance(delta)
        state = instance_manager.active_state
        apply_state_to_ui()
        refresh_slot_controls(load_labels=False)
        return True

    def add_training_instance():
        nonlocal state
        sync_state_from_ui()
        if not instance_manager.can_add_instance():
            show_notice(
                f"Only {instance_manager.supported_max} training instances are supported"
            )
            return

        def create_instance():
            nonlocal state
            instance = instance_manager.add_instance()
            state = instance.state
            apply_state_to_ui()
            show_notice(f"Added {instance.label}")

        if instance_manager.add_requires_confirmation():
            confirmation_prompt[0] = ConfirmationPrompt(
                (
                    f"You already have {len(instance_manager.instances)} training "
                    "instances. Add another?"
                ),
                create_instance,
            )
            return

        create_instance()

    def close_active_training_instance():
        nonlocal state
        sync_state_from_ui()

        def close_instance():
            nonlocal state
            result = instance_manager.request_close_active_instance()
            if result == "last":
                show_notice("At least one training instance must remain")
                return
            if result == "pending":
                show_notice("Closing instance after training stops")
            else:
                show_notice("Closed training instance")
            state = instance_manager.active_state
            apply_state_to_ui()

        if instance_manager.is_running_or_stopping(instance_manager.active_instance):
            confirmation_prompt[0] = ConfirmationPrompt(
                "Do you want to close this running training instance?",
                close_instance,
            )
            return

        close_instance()

    def stop_active_training_instance():
        begin_stopping_transition((instance_manager.active_instance,))
        instance_manager.request_stop_active()
        display_checkbox.is_checked = False
        show_notice("Training pausing; current batch will be abandoned")

    def confirm_stop_active_training_instance():
        confirmation_prompt[0] = ConfirmationPrompt(
            "Do you want to stop this training instance?",
            stop_active_training_instance,
        )

    def refresh_slot_controls(*, load_labels=True):
        if state.selected_ship is None:
            for index, (field, delete_button) in enumerate(zip(slot_fields, delete_buttons)):
                field.text = "" if load_labels else state.slot_labels[index]
                field.enabled = False
                field.text_color = ui.GREY
                delete_button.enabled = False
            state.slot_labels[:] = [field.text for field in slot_fields]
            return

        slot_models[:] = model_repository.slots_for_ship(state.selected_ship)
        for index, (field, delete_button, model_slot) in enumerate(zip(slot_fields, delete_buttons, slot_models)):
            field.text = model_slot.description if load_labels else state.slot_labels[index]
            if model_slot.source == SLOT_BUNDLED:
                field.enabled = False
                field.text_color = (80, 160, 255)
                delete_button.enabled = False
            elif model_slot.source == SLOT_USER:
                field.enabled = not state.running
                field.text_color = ui.BRIGHT_GREEN
                delete_button.enabled = not state.running
            else:
                field.enabled = not state.running
                field.text_color = ui.WHITE
                delete_button.enabled = False
        state.slot_labels[:] = [field.text for field in slot_fields]

    def update_field_colors():
        if state.selected_ship is None:
            return
            
        current_arch = architecture_metadata()
        current_training = training_metadata()
        
        for index, (field, model_slot) in enumerate(zip(slot_fields, slot_models)):
            slot_number = index + 1
            is_selected = slot_number == state.selected_slot
            is_loaded = (
                state.loaded_ship == state.selected_ship 
                and state.loaded_slot == slot_number
            )

            if model_slot.source == SLOT_BUNDLED:
                field.text = "Default"
                field.text_color = (80, 160, 255)
            elif model_slot.source == SLOT_USER:
                if is_selected:
                    settings_match = False
                    if is_loaded and isinstance(model_slot.metadata, dict):
                        saved_arch = model_slot.metadata.get("architecture", {})
                        saved_training = model_slot.metadata.get("training", {})
                        settings_match = (
                            normalize_architecture_metadata(saved_arch or {})
                            == current_arch
                            and _training_settings_match(saved_training, current_training)
                            and field.text == model_slot.description
                        )
                    field.text_color = (
                        ui.BRIGHT_GREEN if (is_loaded and settings_match) else ui.CAN_RED
                    )
                else:
                    field.text_color = ui.WHITE
            else:
                if is_selected:
                    field.text_color = ui.CAN_RED
                else:
                    field.text_color = ui.WHITE

    def reconcile_slots_for_ship(ship):
        matching = sorted(
            (
                instance
                for instance in instance_manager.instances
                if instance.state.selected_ship == ship
            ),
            key=lambda instance: instance.instance_id,
        )
        used = set()
        for instance in matching:
            desired = int(instance.state.selected_slot)
            if desired not in used:
                used.add(desired)
                continue
            candidates = [
                ((desired - 1 + offset) % MODEL_SLOT_COUNT) + 1
                for offset in range(1, MODEL_SLOT_COUNT + 1)
            ]
            writable = [
                slot
                for slot in candidates
                if slot not in used
                and model_repository.slot_for(ship, slot).source != SLOT_BUNDLED
            ]
            fallback = [slot for slot in candidates if slot not in used]
            available = writable or fallback
            if available:
                instance.state.selected_slot = available[0]
                used.add(available[0])

    def set_selected_slot(slot):
        state.selected_slot = int(slot)
        if state.selected_ship is not None:
            reconcile_slots_for_ship(state.selected_ship)
        instance_manager.propagate_selected_slot(instance_manager.active_instance)

    def set_selected_ship(ship):
        if not instance_manager.can_select_ship(ship):
            show_notice(
                f"Only {MODEL_SLOT_COUNT} instances can use {ship}"
            )
            return False
        state.selected_ship = ship
        state.selected_slot = 1
        reconcile_slots_for_ship(ship)
        refresh_slot_controls()
        return True

    def clear_selected_ship():
        state.selected_ship = None
        state.selected_slot = 1
        slot_models[:] = [
            TrainingModelSlot("", slot, SLOT_EMPTY)
            for slot in range(1, MODEL_SLOT_COUNT + 1)
        ]
        refresh_slot_controls()

    def persist_selected_model(progress=None, *, reset_checkpoint=False):
        model_slot = selected_model_slot()
        if state.selected_ship is None or model_slot is None or model_slot.is_bundled:
            return None
        description = slot_fields[state.selected_slot - 1].text.strip()
        existing_metadata = (
            model_slot.metadata if isinstance(model_slot.metadata, dict) else {}
        )
        updated_training = training_metadata(reset_checkpoint=reset_checkpoint)
        architecture = architecture_metadata(reset_checkpoint=reset_checkpoint)
        metadata = metadata_from_state(
            ship=state.selected_ship,
            slot=state.selected_slot,
            description=description,
            architecture=architecture,
            training=updated_training,
            progress=_progress_for_model_update(
                existing_metadata,
                progress,
                reset_checkpoint=reset_checkpoint,
            ),
        )
        updated_slot = model_repository.create_or_update_user_model(metadata)
        if reset_checkpoint:
            _clear_reset_model_artifacts(updated_slot)
            state.current_epsilon = _epsilon_for_model_update(
                state.starting_epsilon,
                state.current_epsilon,
                reset_checkpoint=True,
            )
            
        state.loaded_ship = state.selected_ship
        state.loaded_slot = state.selected_slot
        state.loaded_architecture = architecture
        state.loaded_training = updated_training
        
        refresh_slot_controls()
        return updated_slot

    def changed_training_groups(old_training, new_training):
        old = _normalized_training_settings(
            old_training if isinstance(old_training, dict) else {}
        )
        new = _normalized_training_settings(
            new_training if isinstance(new_training, dict) else {}
        )
        return [
            name
            for name in ("opponent", "rewards", "regimen")
            if old.get(name) != new.get(name)
        ]

    def describe_model(model_slot):
        description = slot_fields[model_slot.slot - 1].text
        suffix = f" ({description})" if description else ""
        return f"{model_slot.ship} Model {model_slot.slot:02d}{suffix}"

    def request_delete(slot):
        if instance_manager.any_instance_running():
            show_notice("Models cannot be deleted while training is running")
            return

        apply_to_all = (
            instance_manager.batch_scheduling.apply_to_all_open_instances
        )
        if apply_to_all:
            targets, affected_instances = eligible_user_model_deletion_targets(
                instance_manager,
                model_repository,
                slot,
            )
            if not targets:
                return

            def delete_models():
                if instance_manager.any_instance_running():
                    show_notice("Models cannot be deleted while training is running")
                    return
                for target in targets:
                    model_repository.delete_user_model(target.ship, target.slot)
                clear_deleted_model_references(instance_manager, targets)
                refresh_slot_controls()
                model_word = "model" if len(targets) == 1 else "models"
                show_notice(f"Deleted {len(targets)} {model_word}")

            confirmation_prompt[0] = TypedDeleteConfirmationPrompt(
                bulk_delete_confirmation_text(
                    instance_manager,
                    affected_instances,
                    target_count=len(targets),
                    slot=slot,
                ),
                delete_models,
            )
            return

        model_slot = slot_models[slot - 1]
        if not model_slot.is_user:
            return
        description = describe_model(model_slot)

        def delete_model():
            model_repository.delete_user_model(model_slot.ship, model_slot.slot)
            clear_deleted_model_references(instance_manager, (model_slot,))
            refresh_slot_controls()
            show_notice(f"Deleted {description}")

        confirmation_prompt[0] = ConfirmationPrompt(
            f"Do you want to delete {description}?",
            delete_model,
        )

    def load_selected_model_conditions():
        if instance_manager.any_instance_running():
            show_notice("Model conditions cannot be loaded while training is running")
            return
        multi_instance_load = (
            instance_manager.batch_scheduling.apply_to_all_open_instances
        )
        if multi_instance_load:
            ineligible_found = False
            unsupported = []
            loaded_count = 0
            instance_manager._suspend_future_propagation = True
            try:
                for instance in instance_manager.instances:
                    instance_state = instance.state
                    if instance_state.selected_ship is None:
                        ineligible_found = True
                        continue
                    candidate = model_repository.slot_for(
                        instance_state.selected_ship,
                        instance_state.selected_slot,
                    )
                    metadata = candidate.metadata if isinstance(candidate.metadata, dict) else {}
                    if not candidate.is_user or not metadata:
                        ineligible_found = True
                        continue
                    unsupported.extend(
                        apply_model_conditions_to_state(instance_state, metadata)
                    )
                    instance_state.loaded_ship = instance_state.selected_ship
                    instance_state.loaded_slot = instance_state.selected_slot
                    instance_state.loaded_architecture = architecture_metadata_for(
                        instance_state
                    )
                    instance_state.loaded_training = training_metadata_for(instance_state)
                    loaded_count += 1
            finally:
                instance_manager._suspend_future_propagation = False
            apply_state_to_ui()
            if ineligible_found:
                confirmation_prompt[0] = InformationPrompt(
                    "Not all slots had eligible models to load"
                )
            elif unsupported:
                show_notice(f"Loaded AI; skipped unsupported {unsupported[0]}")
            elif loaded_count:
                show_notice(f"Loaded conditions for {loaded_count} instances")
            return

        model_slot = selected_model_slot()
        if model_slot is None or not model_slot.is_user:
            return
        metadata = model_slot.metadata if isinstance(model_slot.metadata, dict) else {}
        if not metadata:
            show_notice("Selected AI has no saved conditions")
            return
        instance_manager._suspend_future_propagation = True

        skipped = []
        architecture = metadata.get("architecture", {})
        training = with_current_reward_scale(metadata.get("training", {}))

        if isinstance(training, dict):
            opponent = training.get("opponent", {})
            if isinstance(opponent, dict):
                if "ai_opponent_chance" in opponent:
                    try:
                        value = 100.0 - float(opponent["ai_opponent_chance"])
                    except (TypeError, ValueError):
                        skipped.append(baseline_opponent_slider.label)
                    else:
                        if not _set_slider_value(baseline_opponent_slider, value):
                            skipped.append(baseline_opponent_slider.label)
                else:
                    mode = opponent.get("mode")
                    if mode in {"all", "simple"}:
                        _set_slider_value(
                            baseline_opponent_slider,
                            0.0 if mode == "all" else 100.0,
                        )

            rewards = training.get("rewards", {})
            if isinstance(rewards, dict):
                for slider in reward_sliders:
                    reward_key = slider.reward_key
                    if reward_key not in rewards:
                        legacy_key = LEGACY_REWARD_ALIASES.get(slider.reward_key)
                        if legacy_key not in rewards:
                            continue
                        reward_key = legacy_key
                    if reward_key not in rewards:
                        continue
                    try:
                        value = float(rewards[reward_key])
                    except (TypeError, ValueError):
                        skipped.append(slider.reward_key)
                        continue
                    if not _set_slider_value(slider, value):
                        skipped.append(slider.reward_key)
            # Models saved before the harm scheme use the classic one.
            scheme = (
                training.get(REWARD_SCHEME_METADATA_KEY, REWARD_SCHEME_CLASSIC)
                if isinstance(training, dict)
                else REWARD_SCHEME_CLASSIC
            )
            if not _set_slider_value(reward_scheme_slider, scheme):
                skipped.append("reward scheme")

            regimen = _with_half_life_keys(training.get("regimen", {}))
            if isinstance(regimen, dict):
                if "current_epsilon" in regimen:
                    try:
                        float(regimen["current_epsilon"])
                    except (TypeError, ValueError):
                        skipped.append("current epsilon")
                regimen_fields = (
                    (
                        "replay_buffer_size",
                        regimen_sliders[REGIMEN_REPLAY_BUFFER_INDEX],
                        int,
                    ),
                    (
                        "rounds_per_batch",
                        regimen_sliders[REGIMEN_ROUNDS_PER_BATCH_INDEX],
                        int,
                    ),
                    (
                        "batch_grouping",
                        regimen_sliders[REGIMEN_BATCH_GROUPING_INDEX],
                        int,
                    ),
                    (
                        "match_time_limit",
                        regimen_sliders[REGIMEN_MATCH_TIME_LIMIT_INDEX],
                        int,
                    ),
                    (
                        "minibatch_size",
                        regimen_sliders[REGIMEN_MINIBATCH_SIZE_INDEX],
                        int,
                    ),
                    (
                        "replay_updates_per_batch",
                        regimen_sliders[REGIMEN_REPLAY_UPDATES_INDEX],
                        int,
                    ),
                    (
                        "learning_rate",
                        regimen_sliders[REGIMEN_LEARNING_RATE_INDEX],
                        float,
                    ),
                    (
                        "epsilon_floor",
                        regimen_sliders[REGIMEN_EPSILON_FLOOR_INDEX],
                        float,
                    ),
                    (
                        "epsilon_decay_half_life",
                        regimen_sliders[REGIMEN_EPSILON_DECAY_INDEX],
                        _decay_half_life_setting,
                    ),
                    (
                        "starting_baseline_use",
                        regimen_sliders[REGIMEN_STARTING_BASELINE_USE_INDEX],
                        float,
                    ),
                    (
                        "baseline_floor",
                        regimen_sliders[REGIMEN_BASELINE_FLOOR_INDEX],
                        float,
                    ),
                    (
                        "baseline_decay_half_life",
                        regimen_sliders[REGIMEN_BASELINE_DECAY_INDEX],
                        _decay_half_life_setting,
                    ),
                    (
                        ACTION_FRAME_SPAN_METADATA_KEY,
                        regimen_sliders[REGIMEN_ACTION_FRAME_SPAN_INDEX],
                        int,
                    ),
                    (
                        "frame_span_multiplier",
                        regimen_sliders[REGIMEN_FRAME_SPAN_MULTIPLIER_INDEX],
                        int,
                    ),
                    (
                        DISCOUNT_HALF_LIFE_METADATA_KEY,
                        regimen_sliders[REGIMEN_DISCOUNT_HALF_LIFE_INDEX],
                        float,
                    ),
                )
                for key, slider, caster in regimen_fields:
                    if key not in regimen:
                        continue
                    try:
                        value = caster(regimen[key])
                    except (TypeError, ValueError):
                        skipped.append(key.replace("_", " "))
                        continue
                    if not _set_slider_value(slider, value):
                        skipped.append(key.replace("_", " "))
                starting_epsilon_key = (
                    "starting_epsilon"
                    if "starting_epsilon" in regimen
                    else "epsilon"
                )
                if starting_epsilon_key in regimen:
                    try:
                        value = float(regimen[starting_epsilon_key])
                    except (TypeError, ValueError):
                        skipped.append("starting epsilon")
                    else:
                        if not _set_slider_value(
                            regimen_sliders[REGIMEN_STARTING_EPSILON_INDEX],
                            value,
                        ):
                            skipped.append("starting epsilon")

        if isinstance(architecture, dict):
            architecture_fields = (
                (
                    architecture.get(
                        "hidden_layer_width",
                        architecture.get("hidden_layer_size"),
                    ),
                    regimen_sliders[REGIMEN_HIDDEN_LAYER_SIZE_INDEX],
                    "hidden layer size",
                ),
                (
                    architecture.get("hidden_layer_count"),
                    regimen_sliders[REGIMEN_HIDDEN_LAYER_COUNT_INDEX],
                    "hidden layer count",
                ),
            )
            for raw_value, slider, label in architecture_fields:
                if raw_value is None:
                    continue
                try:
                    value = int(raw_value)
                except (TypeError, ValueError):
                    skipped.append(label)
                    continue
                if not _set_slider_value(slider, value):
                    skipped.append(label)

        if skipped:
            show_notice(f"Loaded AI; skipped unsupported {skipped[0]}")
        else:
            show_notice(f"Loaded {describe_model(model_slot)} conditions")

        sync_state_from_ui()
        if isinstance(training, dict):
            regimen = training.get("regimen", {})
            if isinstance(regimen, dict):
                try:
                    state.current_epsilon = float(
                        regimen.get("current_epsilon", state.starting_epsilon)
                    )
                except (TypeError, ValueError):
                    state.current_epsilon = state.starting_epsilon
                try:
                    state.current_baseline_use = float(
                        regimen.get("current_baseline_use", state.starting_baseline_use)
                    )
                except (TypeError, ValueError):
                    state.current_baseline_use = state.starting_baseline_use
        last_starting_epsilon_slider_value[0] = state.starting_epsilon
        last_starting_baseline_slider_value[0] = state.starting_baseline_use
        state.loaded_ship = state.selected_ship
        state.loaded_slot = state.selected_slot
        state.loaded_architecture = architecture_metadata()
        state.loaded_training = training_metadata()
        instance_manager._suspend_future_propagation = False

    def clear_session_continuity():
        instance_manager.clear_active_session_continuity()

    def session_continuity_for(model_slot):
        active_session = instance_manager.active_session
        if (
            active_session is None
            or active_session.slot.ship != model_slot.ship
            or active_session.slot.slot != model_slot.slot
        ):
            return (), ()
        return active_session.history, active_session.log_lines

    def session_continuity_for_instance(instance, model_slot):
        session = instance.session
        if (
            session is None
            or session.slot.ship != model_slot.ship
            or session.slot.slot != model_slot.slot
        ):
            return (), ()
        return session.history, session.log_lines

    def save_current_session():
        sync_state_from_ui()
        save_training_ui_session(instance_manager)

    def request_back():
        def leave_training_screen():
            save_current_session()
            exited[0] = True

        action = instance_manager.back_action()
        if action == "exit":
            confirmation_prompt[0] = ConfirmationPrompt(
                "Do you want to leave AI training?",
                leave_training_screen,
            )

    def begin_training():
        model_slot = selected_model_slot()
        if state.selected_ship is None or model_slot is None or model_slot.is_bundled:
            return
        if model_slot.source == SLOT_EMPTY:
            model_slot = persist_selected_model()
            if model_slot is None:
                return

        metadata = model_slot.metadata if isinstance(model_slot.metadata, dict) else {}
        if not metadata:
            metadata = metadata_from_state(
                ship=state.selected_ship,
                slot=state.selected_slot,
                description=slot_fields[state.selected_slot - 1].text.strip(),
                architecture=architecture_metadata(),
                training=training_metadata(),
            )
        report = validate_model_metadata(metadata, architecture=architecture_metadata())
        if report.errors:
            show_notice(report.errors[0])
            return
        if report.warnings:
            show_notice(report.warnings[0])

        stop_at_batch = stop_at_batch_for_state(state)
        go_to_batch_field.set_value(state.go_to_batch_number)
        if batch_target_reached(metadata, stop_at_batch):
            show_notice(f"Batch target #{stop_at_batch} has already been reached")
            return

        active_instance = instance_manager.active_instance
        if not instance_manager.reserve_writer(
            active_instance,
            model_slot.ship,
            model_slot.slot,
        ):
            show_notice(
                f"{model_slot.ship}-{model_slot.slot:02d} is already training"
            )
            return

        active_instance.starting = True
        active_instance.run_mode = _default_independent_run_mode(active_instance)
        try:
            initial_history, initial_log_lines = session_continuity_for(model_slot)
            session_class = independent_session_class(state.training_device)
            session = session_class(
                repository=model_repository,
                slot=model_slot,
                metadata=metadata,
                config=training_config_from_state(
                    state,
                    training_device=independent_training_device(
                        state.training_device
                    ),
                ),
                batch_grouping=state.batch_grouping,
                audio_service=audio_service,
                initial_history=initial_history,
                initial_log_lines=initial_log_lines,
                opponent_model_cache=opponent_model_cache,
                save_coordinator=save_coordinator,
                stop_at_batch=stop_at_batch,
                stop_at_epsilon=stop_at_epsilon_for_state(
                    state,
                    state.current_epsilon,
                ),
            )
            go_to_batch_field.set_value(state.go_to_batch_number)
            go_to_epsilon_field.set_value(state.go_to_epsilon_value)
            instance_manager.set_active_session(session)
            state.running = True
            session.start()
            _mark_model_loaded(
                state,
                ship=model_slot.ship,
                slot=model_slot.slot,
                architecture=architecture_metadata(),
                training=training_metadata(),
            )
            show_notice(f"Training {describe_model(model_slot)}")
        except (TrainingSessionError, RuntimeError, ValueError) as exc:
            state.running = False
            instance_manager.release_writer(active_instance)
            show_notice(str(exc))
        finally:
            active_instance.starting = False

    def eligible_independent_start_specs():
        specs = []
        skipped_count = 0
        for instance in instance_manager.instances:
            if instance_manager.is_running_or_stopping(instance):
                skipped_count += 1
                continue
            instance_state = instance.state
            if instance_state.selected_ship is None or instance_state.selected_slot is None:
                skipped_count += 1
                continue
            model_slot = model_repository.slot_for(
                instance_state.selected_ship,
                instance_state.selected_slot,
            )
            if model_slot.is_bundled:
                skipped_count += 1
                continue
            description = instance_state.slot_labels[instance_state.selected_slot - 1].strip()
            if not description:
                skipped_count += 1
                continue
            architecture = architecture_metadata_for(instance_state)
            reset_checkpoint = bool(
                model_checkpoint_reset_reasons(model_slot, architecture)
            )
            target_metadata = (
                {"progress": {"completed_batches": 0}}
                if reset_checkpoint
                else model_slot.metadata
            )
            stop_at_batch = stop_at_batch_for_state(instance_state)
            if batch_target_reached(target_metadata, stop_at_batch):
                skipped_count += 1
                continue
            new_training = training_metadata_for(
                instance_state,
                reset_checkpoint=reset_checkpoint,
            )
            existing_metadata = (
                model_slot.metadata if isinstance(model_slot.metadata, dict) else {}
            )
            changed = bool(
                model_slot.is_user
                and (
                    changed_training_groups(
                        existing_metadata.get("training", {}),
                        new_training,
                    )
                    or existing_metadata.get("description", model_slot.description)
                    != description
                )
            )
            specs.append((instance, model_slot, reset_checkpoint, changed))
        return tuple(specs), skipped_count

    def launch_independent_start_specs(specs, skipped_count=0):
        if instance_manager.coordinated_run_active() or instance_manager.any_instance_running():
            show_notice("Training is already in progress")
            return
        instance_slots = [
            (instance, model_slot)
            for instance, model_slot, _reset_checkpoint, _changed in specs
        ]
        pacing_validation = validate_independent_cpu_pacing_start(instance_slots)
        if not pacing_validation.can_start:
            show_notice(pacing_validation.blocking_reason)
            return
        pacing_group = None
        pacing_indexes = {}
        if len(pacing_validation.included_instances) >= 2:
            from src.training.process_session import CpuBatchPacingGroup

            anchor_instance = min(
                pacing_validation.included_instances,
                key=lambda item: int(item.instance_id),
            )
            anchor_spec = next(
                spec for spec in specs if spec[0] is anchor_instance
            )
            anchor_slot = anchor_spec[1]
            anchor_reset_checkpoint = bool(anchor_spec[2])
            anchor_metadata = (
                {}
                if anchor_reset_checkpoint
                else (
                    anchor_slot.metadata
                    if isinstance(anchor_slot.metadata, dict)
                    else {}
                )
            )
            opponent_batch_anchor = max(
                0,
                int(
                    anchor_metadata.get("progress", {}).get(
                        "completed_batches",
                        0,
                    )
                ),
            )
            pacing_group = CpuBatchPacingGroup(
                len(pacing_validation.included_instances)
            )
            pacing_group.opponent_batch_anchor = opponent_batch_anchor
            pacing_indexes = {
                instance.instance_id: index
                for index, instance in enumerate(
                    pacing_validation.included_instances
                )
            }
        if not instance_manager.reserve_writers_for_slots(instance_slots):
            show_notice("One or more selected models are already training")
            return

        if pacing_group is not None:
            shared_current_epsilon = float(
                pacing_validation.shared_current_epsilon
            )
            for instance in pacing_validation.included_instances:
                instance.state.current_epsilon = shared_current_epsilon

        for instance, _model_slot, _reset_checkpoint, _changed in specs:
            instance.starting = True
            instance.run_mode = (
                "CPU Sync"
                if instance.instance_id in pacing_indexes
                else _default_independent_run_mode(instance)
            )

        started_count = [0]
        failures = []

        def launch_one(index):
            instance, model_slot, reset_checkpoint, _changed = specs[index]
            instance_state = instance.state
            previous_session = instance.session
            try:
                architecture = architecture_metadata_for(
                    instance_state,
                    reset_checkpoint=reset_checkpoint,
                )
                updated_training = training_metadata_for(
                    instance_state,
                    reset_checkpoint=reset_checkpoint,
                )
                existing_metadata = (
                    model_slot.metadata if isinstance(model_slot.metadata, dict) else {}
                )
                metadata = metadata_from_state(
                    ship=instance_state.selected_ship,
                    slot=instance_state.selected_slot,
                    description=instance_state.slot_labels[
                        instance_state.selected_slot - 1
                    ].strip(),
                    architecture=architecture,
                    training=updated_training,
                    progress=_progress_for_model_update(
                        existing_metadata,
                        reset_checkpoint=reset_checkpoint,
                    ),
                )
                pacing_index = pacing_indexes.get(instance.instance_id)
                if pacing_index is not None:
                    regimen_metadata = metadata["training"]["regimen"]
                    regimen_metadata["current_epsilon"] = shared_current_epsilon
                    regimen_metadata["epsilon"] = shared_current_epsilon
                updated_slot = model_repository.create_or_update_user_model(metadata)
                if reset_checkpoint:
                    _clear_reset_model_artifacts(updated_slot)
                    instance_state.current_epsilon = (
                        shared_current_epsilon
                        if pacing_index is not None
                        else instance_state.starting_epsilon
                    )
                    instance_manager.clear_session_continuity(
                        instance,
                        release_writer=False,
                    )
                    previous_session = None
                initial_history, initial_log_lines = session_continuity_for_instance(
                    instance,
                    updated_slot,
                )
                session_class = independent_session_class(instance_state.training_device)
                pacing_kwargs = (
                    {
                        "batch_pacing_group": pacing_group,
                        "batch_pacing_index": pacing_index,
                    }
                    if pacing_index is not None
                    else {}
                )
                session = session_class(
                    repository=model_repository,
                    slot=updated_slot,
                    metadata=metadata,
                    config=training_config_from_state(
                        instance_state,
                        training_device=independent_training_device(
                            instance_state.training_device
                        ),
                    ),
                    batch_grouping=instance_state.batch_grouping,
                    audio_service=audio_service,
                    initial_history=initial_history,
                    initial_log_lines=initial_log_lines,
                    opponent_model_cache=opponent_model_cache,
                    save_coordinator=save_coordinator,
                    stop_at_batch=stop_at_batch_for_state(instance_state),
                    stop_at_epsilon=stop_at_epsilon_for_state(
                        instance_state,
                        instance_state.current_epsilon,
                    ),
                    **pacing_kwargs,
                )
                instance.session = session
                instance_state.running = True
                session.start()
                _mark_model_loaded(
                    instance_state,
                    ship=updated_slot.ship,
                    slot=updated_slot.slot,
                    architecture=architecture,
                    training=metadata.get("training", updated_training),
                )
                started_count[0] += 1
            except (TrainingSessionError, RuntimeError, ValueError, PermissionError) as exc:
                pacing_index = pacing_indexes.get(instance.instance_id)
                if pacing_group is not None and pacing_index is not None:
                    pacing_group.deactivate(pacing_index)
                instance.session = previous_session
                instance_state.running = False
                instance_manager.release_writer(instance)
                failures.append(str(exc))
            finally:
                instance.starting = False

        def deactivate_inactive_pacing_members():
            if pacing_group is None:
                return
            for instance in pacing_validation.included_instances:
                if instance_manager.is_running_or_stopping(instance):
                    continue
                pacing_index = pacing_indexes.get(instance.instance_id)
                if pacing_index is not None:
                    pacing_group.deactivate(pacing_index)

        def finish_start():
            for instance, _slot, _reset, _changed in specs:
                instance.starting = False
            refresh_slot_controls()
            go_to_batch_field.set_value(state.go_to_batch_number)
            go_to_epsilon_field.set_value(state.go_to_epsilon_value)
            skipped_total = int(skipped_count) + len(failures)
            message = f"Started {started_count[0]} training instance"
            if started_count[0] != 1:
                message += "s"
            if skipped_total:
                message += f"; skipped {skipped_total}"
            if failures:
                message += f" ({failures[0]})"
            show_notice(message)

        def abort_start(exc=None):
            for instance, _slot, _reset, _changed in specs:
                instance.starting = False
            deactivate_inactive_pacing_members()
            instance_manager.release_stopped_writers()
            if exc is not None:
                show_notice(str(exc))

        begin_incremental_start(
            IncrementalStartJob(
                total=len(specs),
                step=launch_one,
                finish=finish_start,
                on_error=abort_start,
                on_cancel=abort_start,
            )
        )

    def start_all_eligible_models():
        sync_state_from_ui()
        specs, skipped_count = eligible_independent_start_specs()
        if not specs:
            show_notice("No eligible training instances are ready to start")
            return
        reset_count = sum(1 for _instance, _slot, reset, _changed in specs if reset)
        changed_count = sum(
            1 for _instance, _slot, _reset, changed in specs if changed
        )
        legacy_scale_note = legacy_reward_scale_note(
            sum(
                1
                for _instance, model_slot, reset, _changed in specs
                if not reset and legacy_reward_scale_resume(model_slot.metadata)
            )
        )

        def launch():
            launch_independent_start_specs(specs, skipped_count)

        if reset_count:
            confirmation_prompt[0] = ConfirmationPrompt(
                (
                    f"Start all {len(specs)} eligible instances? This will reset "
                    f"{reset_count} incompatible saved model"
                    f"{'s' if reset_count != 1 else ''}, including checkpoint, replay "
                    f"data, and progress.{legacy_scale_note}"
                ),
                lambda: defer_start_action(launch, count=len(specs)),
            )
        elif changed_count:
            confirmation_prompt[0] = ConfirmationPrompt(
                (
                    f"Start all {len(specs)} eligible instances and update saved "
                    f"settings for {changed_count} model"
                    f"{'s' if changed_count != 1 else ''}?{legacy_scale_note}"
                ),
                lambda: defer_start_action(launch, count=len(specs)),
            )
        elif legacy_scale_note:
            confirmation_prompt[0] = ConfirmationPrompt(
                f"Start all {len(specs)} eligible instances?{legacy_scale_note}",
                lambda: defer_start_action(launch, count=len(specs)),
            )
        else:
            launch()

    def confirm_stop_all_independent_training():
        def stop_all_training():
            begin_stopping_transition(tuple(instance_manager.running_instances()))
            instance_manager.request_stop_all_running()
            display_checkbox.is_checked = False
            show_notice("Stopping all running training instances")

        confirmation_prompt[0] = ConfirmationPrompt(
            "Do you want to stop all running training instances?",
            stop_all_training,
        )

    def start_selected_model():
        if instance_manager.coordinated_run_active():
            return
        if instance_manager.batch_scheduling.apply_to_all_open_instances:
            if instance_manager.any_instance_running():
                confirm_stop_all_independent_training()
            else:
                start_all_eligible_models()
            return
        if instance_manager.is_running_or_stopping(instance_manager.active_instance):
            confirm_stop_active_training_instance()
            return

        model_slot = selected_model_slot()
        if state.selected_ship is None or model_slot is None:
            return
        if model_slot.is_bundled:
            show_notice("Default models are read-only; select a user slot")
            return

        new_architecture = architecture_metadata()
        new_training = training_metadata()
        current_description = slot_fields[state.selected_slot - 1].text.strip()

        if not current_description:
            show_notice("Enter a model description before starting training")
            return

        if model_slot.source == SLOT_EMPTY:
            persist_selected_model()
            refresh_slot_controls()
            begin_training()
            return

        metadata = model_slot.metadata if isinstance(model_slot.metadata, dict) else {}
        old_training = metadata.get("training", {})
        old_description = metadata.get("description", model_slot.description)

        reset_reasons = model_checkpoint_reset_reasons(
            model_slot,
            new_architecture,
        )
        if reset_reasons:
            def reset_and_begin_training():
                persist_selected_model(reset_checkpoint=True)
                clear_session_continuity()
                begin_training()

            confirmation_prompt[0] = ConfirmationPrompt(
                (
                    f"{describe_model(model_slot)} is incompatible with the current "
                    f"observation encoding or architecture ({reset_reasons[0]}). "
                    "Starting will reset its checkpoint, replay data, and progress. "
                    "Continue?"
                ),
                lambda: defer_start_action(reset_and_begin_training),
            )
            return

        if legacy_reward_scale_resume(metadata):
            confirmation_prompt[0] = ConfirmationPrompt(
                LEGACY_REWARD_SCALE_RESUME_WARNING.format(
                    model=describe_model(model_slot)
                ),
                lambda: defer_start_action(
                    lambda: (persist_selected_model(), begin_training())
                ),
            )
            return

        changed_groups = (
            changed_training_groups(old_training, new_training)
            if old_training
            else []
        )
        if changed_groups:
            if len(changed_groups) == 1:
                changed_summary = changed_groups[0]
            else:
                changed_summary = ", ".join(changed_groups[:-1]) + f" and {changed_groups[-1]}"
            confirmation_prompt[0] = ConfirmationPrompt(
                f"Do you want to run {describe_model(model_slot)} with new {changed_summary} settings?",
                lambda: defer_start_action(
                    lambda: (persist_selected_model(), begin_training())
                ),
            )
            return

        if current_description != old_description:
            persist_selected_model()
            begin_training()
            return

        begin_training()

    def validate_start_all():
        return instance_manager.coordinated_batch_validation(
            lambda ship, slot: model_repository.slot_for(ship, slot),
        )

    def metadata_for_coordinated_instance(
        instance,
        model_slot,
        *,
        reset_checkpoint=False,
    ):
        instance_state = instance.state
        existing_metadata = (
            model_slot.metadata if isinstance(model_slot.metadata, dict) else {}
        )
        return metadata_from_state(
            ship=instance_state.selected_ship,
            slot=instance_state.selected_slot,
            description=instance_state.slot_labels[instance_state.selected_slot - 1].strip(),
            architecture=architecture_metadata_for(
                instance_state,
                reset_checkpoint=reset_checkpoint,
            ),
            training=training_metadata_for(
                instance_state,
                reset_checkpoint=reset_checkpoint,
            ),
            progress=_progress_for_model_update(
                existing_metadata,
                reset_checkpoint=reset_checkpoint,
            ),
        )

    def start_coordinated_run(validation=None):
        validation = validation or validate_start_all()
        if not validation.can_start_all:
            show_notice(validation.blocking_reason)
            return
        reset_instance_ids = {
            instance.instance_id
            for instance in validation.reset_required_instances
        }
        shared_current_epsilon = float(validation.shared_current_epsilon)
        for instance in validation.included_instances:
            instance.state.current_epsilon = shared_current_epsilon
        instance_slots = [
            (
                instance,
                model_repository.slot_for(
                    instance.state.selected_ship,
                    instance.state.selected_slot,
                ),
            )
            for instance in validation.included_instances
        ]
        for instance, model_slot in instance_slots:
            metadata = metadata_for_coordinated_instance(
                instance,
                model_slot,
                reset_checkpoint=instance.instance_id in reset_instance_ids,
            )
            stop_at_batch = stop_at_batch_for_state(instance.state)
            if batch_target_reached(metadata, stop_at_batch):
                show_notice(
                    f"{describe_model(model_slot)} has already reached batch "
                    f"target #{stop_at_batch}"
                )
                return
        if not instance_manager.reserve_writers_for_slots(instance_slots):
            show_notice("One or more selected models are already training")
            return
        for instance, _slot in instance_slots:
            instance.starting = True
            instance.run_mode = "GPU Sync"
        records = []

        def prepare_record(index):
            instance, model_slot = instance_slots[index]
            reset_checkpoint = instance.instance_id in reset_instance_ids
            metadata = metadata_for_coordinated_instance(
                instance,
                model_slot,
                reset_checkpoint=reset_checkpoint,
            )
            regimen_metadata = metadata["training"]["regimen"]
            regimen_metadata["current_epsilon"] = shared_current_epsilon
            regimen_metadata["epsilon"] = shared_current_epsilon
            updated_slot = model_repository.create_or_update_user_model(metadata)
            if reset_checkpoint:
                _clear_reset_model_artifacts(updated_slot)
                instance.state.current_epsilon = shared_current_epsilon
                instance_manager.clear_session_continuity(
                    instance,
                    release_writer=False,
                )
            initial_history, initial_log_lines = session_continuity_for_instance(
                instance,
                updated_slot,
            )
            if updated_slot.pth_path is not None:
                reconcile_grouped_metrics_csv(
                    updated_slot.pth_path.with_suffix(".csv"),
                    completed_batches=int(
                        metadata.get("progress", {}).get("completed_batches", 0)
                    ),
                    batch_grouping=instance.state.batch_grouping,
                )
            records.append(
                CoordinatedTrainingRecord(
                    instance_id=instance.instance_id,
                    repository=model_repository,
                    slot=updated_slot,
                    metadata=metadata,
                    config=training_config_from_state(instance.state),
                    batch_grouping=instance.state.batch_grouping,
                    initial_history=initial_history,
                    initial_log_lines=initial_log_lines,
                    stop_at_batch=stop_at_batch_for_state(instance.state),
                    stop_at_epsilon=stop_at_epsilon_for_state(
                        instance.state,
                        shared_current_epsilon,
                    ),
                )
            )

        def finish_start():
            scheduler = CoordinatedTrainingSession(
                tuple(records),
                audio_service=audio_service,
                opponent_model_cache=opponent_model_cache,
                save_coordinator=save_coordinator,
                coordinated_cpu_workers_enabled=True,
                reconcile_metrics_csv=False,
            )
            instance_manager.start_coordinated_session(scheduler)
            for (instance, _model_slot), record in zip(instance_slots, records):
                _mark_model_loaded(
                    instance.state,
                    ship=record.slot.ship,
                    slot=record.slot.slot,
                    architecture=record.metadata.get("architecture", {}),
                    training=record.metadata.get("training", {}),
                )
            go_to_batch_field.set_value(state.go_to_batch_number)
            go_to_epsilon_field.set_value(state.go_to_epsilon_value)
            show_notice("Synced training started")

        def abort_start(exc=None):
            for instance, _slot in instance_slots:
                instance.starting = False
                instance_manager.release_writer(instance)
            if exc is not None:
                show_notice(str(exc))

        begin_incremental_start(
            IncrementalStartJob(
                total=len(instance_slots),
                step=prepare_record,
                finish=finish_start,
                on_error=abort_start,
                on_cancel=abort_start,
            )
        )

    def start_synced_models():
        if instance_manager.coordinated_run_active():
            def stop_synced_training():
                begin_stopping_transition(
                    tuple(instance_manager.running_instances())
                )
                instance_manager.batch_scheduling.coordinated_session.request_stop()
                display_checkbox.is_checked = False
                show_notice("Stopping synced training")

            confirmation_prompt[0] = ConfirmationPrompt(
                "Do you want to stop the synced training run?",
                stop_synced_training,
            )
            return
        if instance_manager.any_instance_running():
            confirm_stop_all_independent_training()
            return
        sync_state_from_ui()
        validation = validate_start_all()
        if not validation.can_start_all:
            show_notice(validation.blocking_reason)
            return
        reset_ids = {
            instance.instance_id
            for instance in validation.reset_required_instances
        }
        legacy_scale_note = legacy_reward_scale_note(
            sum(
                1
                for instance in validation.included_instances
                if instance.instance_id not in reset_ids
                and legacy_reward_scale_resume(
                    model_repository.slot_for(
                        instance.state.selected_ship,
                        instance.state.selected_slot,
                    ).metadata
                )
            )
        )
        if validation.reset_required_instances or legacy_scale_note:
            prompt_text = (
                coordinated_reset_confirmation_text(
                    instance_manager,
                    validation.reset_required_instances,
                )
                + legacy_scale_note
                if validation.reset_required_instances
                else f"Start the synced run?{legacy_scale_note}"
            )
            confirmation_prompt[0] = ConfirmationPrompt(
                prompt_text,
                lambda: defer_start_action(
                    lambda: start_coordinated_run(validation),
                    count=len(validation.included_instances),
                ),
            )
            return
        start_coordinated_run(validation)

    def request_synced_start_stop():
        if (
            not instance_manager.coordinated_run_active()
            and not instance_manager.any_instance_running()
        ):
            defer_start_action(
                start_synced_models,
                count=len(instance_manager.instances),
            )
        else:
            start_synced_models()

    def request_selected_start_stop():
        apply_to_all = (
            instance_manager.batch_scheduling.apply_to_all_open_instances
        )
        starting = (
            not instance_manager.coordinated_run_active()
            and (
                (apply_to_all and not instance_manager.any_instance_running())
                or (
                    not apply_to_all
                    and not instance_manager.is_running_or_stopping(
                        instance_manager.active_instance
                    )
                )
            )
        )
        if starting:
            defer_start_action(
                start_selected_model,
                count=len(instance_manager.instances) if apply_to_all else 1,
            )
        else:
            start_selected_model()

    display_checkbox = ui_button.Checkbox(
        TAB_MARGIN,
        ACTION_TOP,
        FOOTER_DISPLAY_WIDTH,
        FOOTER_CONTROL_HEIGHT,
        "Display",
        text_offset=(10, 0),
        box_offset=(0, -2),
    )
    batch_start_all_button = ui_button.Button(
        display_checkbox.rect.right + FOOTER_ACTION_GAP,
        ACTION_TOP,
        FOOTER_SYNCED_ACTION_WIDTH,
        FOOTER_CONTROL_HEIGHT,
        "Start synced",
        request_synced_start_stop,
        START_ALL_GREEN,
        START_ALL_GREEN_HI,
    )
    back_button = ui_button.Button(
        batch_start_all_button.rect.right + FOOTER_ACTION_GAP,
        ACTION_TOP,
        FOOTER_RUN_INDICATOR_WIDTH,
        FOOTER_CONTROL_HEIGHT,
        "Back",
        request_back,
        ui.CAN_RED,
        ui.CAN_RED_HI,
    )
    run_indicator = RunIndicator(
        back_button.rect,
        instance_manager,
        footer_transition,
    )
    tooltips_checkbox = HelpCheckbox(
        INSTANCE_HORIZONTAL_MARGIN,
        INSTANCE_TOP,
        INSTANCE_TOOLTIPS_WIDTH,
        INSTANCE_CONTROL_HEIGHT,
        initial_state=instance_manager.tooltips_enabled,
    )
    instance_summary_rect = pygame.Rect(
        tooltips_checkbox.rect.right + INSTANCE_GAP,
        INSTANCE_TOP,
        INSTANCE_SUMMARY_WIDTH,
        INSTANCE_CONTROL_HEIGHT,
    )
    instance_dropdown_rect = pygame.Rect(
        instance_summary_rect.right + INSTANCE_GAP,
        INSTANCE_TOP,
        CONTROL_WIDTH
        - 2 * INSTANCE_HORIZONTAL_MARGIN
        - instance_summary_rect.width
        - tooltips_checkbox.rect.width
        - INSTANCE_CLOSE_WIDTH
        - INSTANCE_ADD_WIDTH
        - 4 * INSTANCE_GAP,
        INSTANCE_CONTROL_HEIGHT,
    )
    close_instance_button = ui_button.Button(
        instance_dropdown_rect.right + INSTANCE_GAP,
        INSTANCE_TOP,
        INSTANCE_CLOSE_WIDTH,
        INSTANCE_CONTROL_HEIGHT,
        "Close",
        close_active_training_instance,
        (*ui.CAN_RED[:3], const.TAB_BUTTON_HOVER_ALPHA),
        ui.CAN_RED_HI,
    )
    add_instance_button = ui_button.Button(
        close_instance_button.rect.right + INSTANCE_GAP,
        INSTANCE_TOP,
        INSTANCE_ADD_WIDTH,
        INSTANCE_CONTROL_HEIGHT,
        "Add",
        add_training_instance,
        (*ui.OK_GREEN[:3], const.TAB_BUTTON_HOVER_ALPHA),
        ui.OK_GREEN_HI,
    )
    instance_dropdown = InstanceDropdown(
        instance_dropdown_rect,
        instance_manager,
        select_training_instance,
    )
    load_button = ui_button.Button(
        load_button_rect.x,
        load_button_rect.y,
        load_button_rect.width,
        load_button_rect.height,
        "Load",
        load_selected_model_conditions,
        ui.MENU_BUTTON_COLOR,
        ui.MENU_BUTTON_COLOR_HI,
    )
    load_button.enabled = False
    start_stop_button = ui_button.Button(
        instance_start_button_rect.x,
        instance_start_button_rect.y,
        instance_start_button_rect.width,
        instance_start_button_rect.height,
        "Start",
        request_selected_start_stop,
        ui.OK_GREEN,
        ui.OK_GREEN_HI,
    )

    def control_tooltip_at(mouse_pos, batch_validation):
        """Return the topmost requested control tooltip at a screen position."""

        top_level_targets = (
            (
                instance_summary_rect,
                "Open instances: the total number of training configurations currently open.",
            ),
            (
                tooltips_checkbox.rect,
                "Help: show concise guidance when hovering over training controls.",
            ),
            (
                instance_dropdown.rect,
                "Instances: select which open training instance to configure.",
            ),
            (
                close_instance_button.rect,
                "Close: close the selected instance. A running instance stops safely first.",
            ),
            (
                add_instance_button.rect,
                "Add: create and select a new training instance.",
            ),
            (
                apply_all_checkbox.rect,
                (
                    "Apply all: future edits and supported actions affect every open instance."
                    if apply_all_checkbox.is_checked
                    else "Apply all: keep future edits and actions limited to the selected instance."
                ),
            ),
            (
                display_checkbox.rect,
                "Display: show the selected running instance's live battle view.",
            ),
            (
                batch_start_all_button.rect,
                _training_action_tooltip(batch_start_all_button.text),
            ),
        )
        for rect, label in top_level_targets:
            if label and rect.collidepoint(mouse_pos):
                if (
                    rect == batch_start_all_button.rect
                    and batch_start_all_button.text == "Start synced"
                    and not batch_start_all_button.enabled
                ):
                    reason = (
                        batch_validation.blocking_reason
                        or START_ALL_DISABLED_TOOLTIP
                    )
                    label = f"{label} Unavailable: {reason}."
                return label, rect

        if not run_indicator.visible and back_button.rect.collidepoint(mouse_pos):
            return (
                "Back: save this training-menu session and return to the previous menu.",
                back_button.rect,
            )

        active_tab = instance_manager.active_tab
        content_targets = []
        scroll_y = 0
        if active_tab == "trainee":
            selected_live_status = None
            active_session_slot = getattr(active_session, "slot", None)
            if (
                session_status is not None
                and selected_slot is not None
                and getattr(active_session_slot, "ship", None)
                == selected_slot.ship
                and getattr(active_session_slot, "slot", None)
                == selected_slot.slot
            ):
                selected_live_status = session_status
            completed_batches = _completed_batches_for_model_slot(
                selected_slot,
                selected_live_status,
            )
            go_to_batch_warning = _go_to_batch_warning(
                state,
                completed_batches,
            )
            go_to_epsilon_warning = _go_to_epsilon_warning(state)

            if device_selector.visible:
                content_targets.append(
                    (device_selector.rect, TRAINING_DEVICE_TOOLTIP)
                )
            content_targets.extend(
                (
                    (
                        cpu_sync_checkbox.rect,
                        (
                            "Sync CPU runs: keep independently started CPU "
                            "instances at a shared batch pace and use their "
                            "average epsilon."
                        ),
                    ),
                    (
                        go_to_batch_checkbox.rect,
                        GO_TO_BATCH_TOOLTIP,
                        go_to_batch_warning,
                    ),
                    (
                        go_to_epsilon_checkbox.rect,
                        GO_TO_EPSILON_TOOLTIP,
                        go_to_epsilon_warning,
                    ),
                )
            )
            content_targets.extend(
                (
                    field.rect,
                    (
                        "AI slot name: give the selected slot a name before "
                        "training can start."
                    ),
                )
                for field in slot_fields
            )
            content_targets.extend(
                (
                    button.rect,
                    _training_action_tooltip(button.text),
                )
                for button in delete_buttons
            )
            content_targets.extend(
                (
                    (load_button.rect, _training_action_tooltip(load_button.text)),
                    (
                        start_stop_button.rect,
                        _training_action_tooltip(start_stop_button.text),
                    ),
                )
            )
            scroll_y = trainee_scroll_y
        elif active_tab == "opponent":
            content_targets.extend(
                (control.rect, label)
                for control, label in zip(
                    grouped_controls,
                    OPPONENT_CONTROL_TOOLTIPS,
                )
            )
        elif active_tab == "rewards":
            content_targets.append((reward_scheme_slider.rect, REWARD_SCHEME_TOOLTIP))
            content_targets.extend(
                (
                    slider.rect,
                    _reward_control_tooltip(
                        slider.reward_key,
                        slider.label,
                    ),
                )
                for slider in visible_reward_controls()[1:]
            )
            scroll_y = rewards_scroll_y
        elif active_tab == "regimen":
            regimen_warnings = _regimen_control_warnings(state)
            for index, (slider, label) in enumerate(
                zip(regimen_sliders, REGIMEN_CONTROL_TOOLTIPS)
            ):
                content_targets.append(
                    (slider.rect, label, regimen_warnings.get(index))
                )
            scroll_y = regimen_scroll_y
        else:
            return None

        for target in content_targets:
            content_control, label, *optional_warning = target
            warning = optional_warning[0] if optional_warning else None
            visible_rect = _visible_content_control_rect(
                content_control,
                layout.content_rect,
                scroll_y,
            )
            if label and visible_rect is not None and visible_rect.collidepoint(mouse_pos):
                return label, visible_rect, warning
        return None

    ship_picker = None
    for index, delete_button in enumerate(delete_buttons):
        delete_button.callback = lambda slot=index + 1: request_delete(slot)
    refresh_slot_controls()
    apply_state_to_ui()
    # The mouse position holds its last in-window value once the pointer
    # leaves, so a control touching the window edge would keep its tooltip.
    mouse_in_window = [True]

    while not exited[0]:
        frame_in_progress[0] = True
        elapsed_seconds = _tick_training_menu_clock(
            clock,
            display_on=display_checkbox.value,
        )
        refresh_stopping_transition()
        for event in pygame.event.get():
            if event.type == pygame.WINDOWLEAVE:
                mouse_in_window[0] = False
            elif event.type in (pygame.WINDOWENTER, pygame.MOUSEMOTION):
                mouse_in_window[0] = True
            if event.type == pygame.QUIT:
                if not application_close_requested[0]:
                    application_close_requested[0] = True
                    confirmation_prompt[0] = None
                    ship_picker = None
                    instance_manager.request_stop_all_running()
                    for instance in instance_manager.instances:
                        instance_manager.disable_display(instance)
                    display_checkbox.is_checked = False
                    show_notice("Closing - finishing training and saving")
                continue

            if application_close_requested[0]:
                continue

            if confirmation_prompt[0] is not None:
                confirmation_prompt[0].handle_event(event, menu_sound_manager)
                if confirmation_prompt[0].done:
                    confirmation_prompt[0] = None
                continue

            if ship_picker is not None:
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    ship_picker = None
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if (
                        not ship_picker.rect.collidepoint(event.pos)
                        or ship_picker.cancel_rect.collidepoint(event.pos)
                    ):
                        ship_picker = None
                    else:
                        selected = ship_picker.ship_at_pos(event.pos)
                        if selected is not None:
                            if set_selected_ship(selected[0]):
                                if menu_sound_manager:
                                    menu_sound_manager.play_sound("menu")
                                ship_picker = None
                continue

            if instance_dropdown.handle_event(event, menu_sound_manager):
                continue
            if (
                event.type == pygame.MOUSEBUTTONDOWN
                and event.button == 1
                and tooltips_checkbox.rect.collidepoint(event.pos)
            ):
                tooltips_checkbox.handle_event(event, menu_sound_manager)
                instance_manager.tooltips_enabled = tooltips_checkbox.value
                continue
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_PAGEUP, pygame.K_PAGEDOWN):
                delta = -1 if event.key == pygame.K_PAGEUP else 1
                if select_relative_training_instance(delta):
                    if menu_sound_manager:
                        menu_sound_manager.play_sound("menu")
                    continue
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_UP, pygame.K_DOWN):
                if layout.arena_rect.collidepoint(_event_mouse_position(event)):
                    if not display_checkbox.value:
                        batch_log_box.handle_event(event, layout.arena_rect, log_font)
                    continue
                if not instance_dropdown.expanded:
                    delta = -1 if event.key == pygame.K_UP else 1
                    if select_relative_training_instance(delta):
                        if menu_sound_manager:
                            menu_sound_manager.play_sound("menu")
                        continue
            if event.type == pygame.MOUSEWHEEL and not instance_dropdown.expanded:
                if layout.arena_rect.collidepoint(_event_mouse_position(event)):
                    if not display_checkbox.value:
                        batch_log_box.handle_event(event, layout.arena_rect, log_font)
                    continue
                delta = _wheel_step(event.y)
                if delta and select_relative_training_instance(delta):
                    continue
            if (
                event.type == pygame.MOUSEBUTTONDOWN
                and event.button in (4, 5)
                and not instance_dropdown.expanded
            ):
                if layout.arena_rect.collidepoint(event.pos):
                    if not display_checkbox.value:
                        batch_log_box.handle_event(event, layout.arena_rect, log_font)
                    continue
                delta = -1 if event.button == 4 else 1
                if select_relative_training_instance(delta):
                    continue

            trainee_tab.handle_event(event, menu_sound_manager)
            opponent_tab.handle_event(event, menu_sound_manager)
            rewards_tab.handle_event(event, menu_sound_manager)
            regimen_tab.handle_event(event, menu_sound_manager)

            transition_input_locked = bool(
                pending_start_action[0] is not None
                or startup_job[0] is not None
                or stopping_instance_ids[0]
            )
            if transition_input_locked:
                if (
                    startup_job[0] is not None
                    or not display_checkbox.value
                ):
                    batch_log_box.handle_event(
                        event,
                        layout.arena_rect,
                        log_font,
                    )
                if (
                    event.type == pygame.MOUSEBUTTONDOWN
                    and event.button in (4, 5)
                    and layout.content_rect.collidepoint(event.pos)
                    and instance_manager.active_tab in {"rewards", "regimen"}
                ):
                    direction = -1 if event.button == 4 else 1
                    if instance_manager.active_tab == "rewards":
                        max_scroll = max(
                            0,
                            rewards_content_height - layout.content_rect.height,
                        )
                        rewards_scroll_y = max(
                            0,
                            min(
                                max_scroll,
                                rewards_scroll_y + direction * 54,
                            ),
                        )
                    else:
                        max_scroll = max(
                            0,
                            regimen_content_height - layout.content_rect.height,
                        )
                        regimen_scroll_y = max(
                            0,
                            min(
                                max_scroll,
                                regimen_scroll_y + direction * 54,
                            ),
                        )
                continue

            close_instance_button.handle_event(event, menu_sound_manager)
            add_instance_button.handle_event(event, menu_sound_manager)

            if (
                apply_all_checkbox.enabled
                and event.type == pygame.MOUSEBUTTONDOWN
                and event.button == 1
                and apply_all_checkbox.rect.collidepoint(event.pos)
            ):
                if menu_sound_manager:
                    menu_sound_manager.play_sound("menu")
                instance_manager.set_apply_future_changes_to_all(
                    not instance_manager.batch_scheduling.apply_to_all_open_instances
                )
                apply_all_checkbox.is_checked = (
                    instance_manager.batch_scheduling.apply_to_all_open_instances
                )
                continue

            display_checkbox.handle_event(event, menu_sound_manager)
            batch_start_all_button.handle_event(event, menu_sound_manager)
            if not instance_manager.active_run_instances():
                back_button.handle_event(event, menu_sound_manager)
            if not display_checkbox.value:
                batch_log_box.handle_event(event, layout.arena_rect, log_font)

            if instance_manager.active_tab == "trainee":
                translated = _translated_event(
                    event, layout.content_rect, trainee_scroll_y
                )
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if layout.content_rect.collidepoint(event.pos):
                        if ship_tile.collidepoint(translated.pos) and not state.running:
                            if state.selected_ship is None:
                                ship_picker = ShipPickerModal(
                                    1,
                                    None,
                                    SHIP_DEFINITIONS,
                                    source_sprites,
                                    title_label="Select Trainee Ship",
                                    model_counts=catalog_model_counts(),
                                )
                            else:
                                clear_selected_ship()
                            if menu_sound_manager:
                                menu_sound_manager.play_sound("menu")
                        for index, row in enumerate(slot_rows):
                            if state.selected_ship is not None and row.collidepoint(translated.pos) and not state.running:
                                set_selected_slot(index + 1)
                                break
                for field in slot_fields:
                    field.handle_event(translated)
                device_selector.handle_event(translated, menu_sound_manager)
                cpu_sync_checkbox.handle_event(translated, menu_sound_manager)
                if not (
                    translated.type == pygame.MOUSEBUTTONDOWN
                    and go_to_batch_field.rect.collidepoint(translated.pos)
                ):
                    go_to_batch_checkbox.handle_event(
                        translated,
                        menu_sound_manager,
                    )
                go_to_batch_field.handle_event(translated)
                if not (
                    translated.type == pygame.MOUSEBUTTONDOWN
                    and go_to_epsilon_field.rect.collidepoint(translated.pos)
                ):
                    go_to_epsilon_checkbox.handle_event(
                        translated,
                        menu_sound_manager,
                    )
                go_to_epsilon_field.handle_event(translated)
                for delete_btn in delete_buttons:
                    delete_btn.handle_event(translated, menu_sound_manager)
                load_button.handle_event(translated, menu_sound_manager)
                start_stop_button.handle_event(translated, menu_sound_manager)
            elif instance_manager.active_tab == "rewards":
                if (
                    event.type == pygame.MOUSEBUTTONDOWN
                    and event.button in (4, 5)
                    and layout.content_rect.collidepoint(event.pos)
                ):
                    direction = -1 if event.button == 4 else 1
                    max_scroll = max(
                        0, rewards_content_height - layout.content_rect.height
                    )
                    rewards_scroll_y = max(
                        0,
                        min(max_scroll, rewards_scroll_y + direction * 54),
                    )
                    continue

                translated = _translated_event(
                    event, layout.content_rect, rewards_scroll_y
                )
                for slider in visible_reward_controls():
                    slider.handle_event(translated, menu_sound_manager)
            elif instance_manager.active_tab == "opponent":
                translated = _translated_event(event, layout.content_rect, 0)
                baseline_opponent_slider.enabled = not state.running
                baseline_opponent_slider.handle_event(translated, menu_sound_manager)
            elif instance_manager.active_tab == "regimen":
                if (
                    event.type == pygame.MOUSEBUTTONDOWN
                    and event.button in (4, 5)
                    and layout.content_rect.collidepoint(event.pos)
                ):
                    direction = -1 if event.button == 4 else 1
                    max_scroll = max(
                        0, regimen_content_height - layout.content_rect.height
                    )
                    regimen_scroll_y = max(
                        0,
                        min(max_scroll, regimen_scroll_y + direction * 54),
                    )
                    continue
                translated = _translated_event(
                    event,
                    layout.content_rect,
                    regimen_scroll_y,
                )
                for slider in regimen_sliders:
                    slider.handle_event(translated, menu_sound_manager)

        if application_close_requested[0]:
            pending_start_action[0] = None
            if startup_job[0] is not None:
                startup_job[0].cancel()
                startup_job[0] = None

        sync_state_from_ui()
        baseline_opponent_slider.enabled = not state.running

        for slider in reward_sliders:
            slider.set_ship(state.selected_ship)
            slider.enabled = not state.running
        reward_scheme_slider.enabled = not state.running
        for slider in regimen_sliders:
            slider.enabled = not state.running
            slider.value_color = SliderRow.VALUE_COLOR

        max_batch_frames = _maximum_batch_samples(state)
        regimen_warnings = _regimen_control_warnings(state)
        regimen_sliders[
            REGIMEN_REPLAY_BUFFER_INDEX
        ].label = f"Replay size, batch={_format_short_count(max_batch_frames)}"
        replay_size_hint = _format_replay_buffer_size(state.replay_buffer_size)
        regimen_sliders[REGIMEN_REPLAY_BUFFER_INDEX].value_suffix = (
            f" ({replay_size_hint})"
        )
        utd_ratio = _format_update_to_data_ratio(
            state.minibatch_size,
            state.replay_updates_per_batch,
            max_batch_frames,
        )
        regimen_sliders[REGIMEN_REPLAY_UPDATES_INDEX].value_suffix = (
            f" (UTD={utd_ratio})"
        )
        regimen_sliders[REGIMEN_FRAME_SPAN_MULTIPLIER_INDEX].value_suffix = (
            _phase_frames_suffix(state)
        )
        regimen_sliders[REGIMEN_DISCOUNT_HALF_LIFE_INDEX].value_suffix = (
            _discount_cutoff_suffix(state)
        )
        for index in regimen_warnings:
            regimen_sliders[index].value_color = SliderRow.WARNING_VALUE_COLOR

        previous_active_id = instance_manager.active_instance_id
        for instance in list(instance_manager.instances):
            session = instance.session
            status = session.status if session is not None else None
            if session is None or status is None:
                instance.state.running = False
                instance.last_running = False
                continue

            instance.state.running = status.running
            _sync_instance_current_epsilon(instance, status)
            _sync_instance_current_baseline_use(instance, status)
            if instance.instance_id == instance_manager.active_instance_id:
                console_lines, console_colors = _display_off_console_content(
                    status,
                    session.log_lines,
                    reward_labels_for_scheme(instance.state.reward_scheme),
                )
                batch_log_box.set_lines(console_lines, console_colors)
                if not instance.last_running and status.running:
                    refresh_slot_controls()
                if instance.last_running and not status.running:
                    display_checkbox.is_checked = False
                    instance_manager.disable_display(instance)
                    if status.error:
                        show_notice(status.error)
                    else:
                        show_notice("Training stopped")
                    refresh_slot_controls()

            if instance.last_running and not status.running:
                instance_manager.disable_display(instance)
                instance_manager.release_writer(instance)
            instance.last_running = status.running

        coordinated_session = instance_manager.batch_scheduling.coordinated_session
        consume_notice = getattr(coordinated_session, "consume_notice", None)
        if callable(consume_notice):
            scheduler_notice = consume_notice()
            if scheduler_notice:
                show_notice(scheduler_notice)

        instance_manager.cleanup_coordinated_session()
        instance_manager.cleanup_stopped_pending_removals()
        refresh_stopping_transition()
        if instance_manager.active_instance_id != previous_active_id:
            state = instance_manager.active_state
            apply_state_to_ui()
        regimen_sliders[REGIMEN_STARTING_EPSILON_INDEX].value_suffix = (
            f" ({state.current_epsilon:.3f})"
        )
        regimen_sliders[REGIMEN_STARTING_BASELINE_USE_INDEX].value_suffix = (
            f" ({state.current_baseline_use:.3f})"
        )

        active_instance = instance_manager.active_instance
        active_session = active_instance.session
        session_status = active_session.status if active_session is not None else None
        active_running = instance_manager.is_running_or_stopping(active_instance)
        any_running = instance_manager.any_instance_running()
        coordinated_active = instance_manager.coordinated_run_active()
        coordinated_stopping = coordinated_active and any(
            bool(getattr(instance_manager.status_for(instance), "stopping", False))
            for instance in instance_manager.instances
        )
        independent_running_instances = (
            () if coordinated_active else tuple(instance_manager.running_instances())
        )
        independent_stop_capable = any(
            bool(getattr(instance_manager.status_for(instance), "running", False))
            and not bool(getattr(instance_manager.status_for(instance), "stopping", False))
            for instance in independent_running_instances
        )
        active_stopping = bool(getattr(session_status, "stopping", False))
        starting_in_progress = (
            pending_start_action[0] is not None or startup_job[0] is not None
        )
        stopping_in_progress = bool(stopping_instance_ids[0])
        transition_in_progress = starting_in_progress or stopping_in_progress
        batch_validation = validate_start_all()
        apply_to_all = (
            instance_manager.batch_scheduling.apply_to_all_open_instances
        )
        apply_all_checkbox.is_checked = apply_to_all
        apply_all_checkbox.enabled = (
            not coordinated_active and not transition_in_progress
        )
        if coordinated_stopping:
            batch_start_all_button.text = "Stopping synced"
            batch_start_all_button.enabled = False
        elif coordinated_active:
            batch_start_all_button.text = "Stop synced"
            batch_start_all_button.enabled = True
        elif independent_running_instances:
            if independent_stop_capable:
                batch_start_all_button.text = "Stop all"
                batch_start_all_button.enabled = True
            else:
                batch_start_all_button.text = "Stopping all"
                batch_start_all_button.enabled = False
        else:
            batch_start_all_button.text = "Start synced"
            batch_start_all_button.enabled = (
                batch_validation.can_start_all
            )
        if coordinated_active or independent_running_instances:
            batch_start_all_button.bg_color = (*ui.CAN_RED[:3], const.TAB_BUTTON_HOVER_ALPHA)
            batch_start_all_button.hover_color = ui.CAN_RED_HI
        else:
            batch_start_all_button.bg_color = START_ALL_GREEN
            batch_start_all_button.hover_color = START_ALL_GREEN_HI
        for slider in regimen_sliders:
            slider.enabled = (
                not active_running
                and not coordinated_active
                and not transition_in_progress
            )
        device_selector.visible = torch_backend.training_device_selector_visible()
        device_selector.disabled_values = (
            set()
            if torch_backend.cuda_available()
            else {torch_backend.DEVICE_GPU}
        )
        device_selector.selected = state.training_device
        device_selector.enabled = (
            not active_running
            and not coordinated_active
            and not transition_in_progress
        )
        cpu_sync_checkbox.enabled = bool(
            not active_running
            and not coordinated_active
            and not transition_in_progress
            and independent_training_device(state.training_device)
            == torch_backend.DEVICE_CPU
        )
        cpu_sync_checkbox.is_checked = state.synchronize_cpu_runs
        go_to_batch_checkbox.enabled = (
            not active_running
            and not coordinated_active
            and not transition_in_progress
        )
        go_to_batch_checkbox.is_checked = state.go_to_batch_enabled
        go_to_batch_field.enabled = go_to_batch_checkbox.enabled
        go_to_epsilon_checkbox.enabled = (
            not active_running
            and not coordinated_active
            and not transition_in_progress
        )
        go_to_epsilon_checkbox.is_checked = state.go_to_epsilon_enabled
        go_to_epsilon_field.enabled = go_to_epsilon_checkbox.enabled

        update_field_colors()
        selected_slot = selected_model_slot()
        for field, model_slot in zip(slot_fields, slot_models):
            field.enabled = bool(
                state.selected_ship is not None
                and not model_slot.is_bundled
                and not active_running
                and not coordinated_active
                and not transition_in_progress
            )
        for slot_number, (delete_button, model_slot) in enumerate(
            zip(delete_buttons, slot_models),
            start=1,
        ):
            delete_button.text = "X (ALL)" if apply_to_all else "X"
            if any_running or coordinated_active:
                delete_button.enabled = False
            elif apply_to_all:
                targets, _affected = eligible_user_model_deletion_targets(
                    instance_manager,
                    model_repository,
                    slot_number,
                )
                delete_button.enabled = bool(targets)
            else:
                delete_button.enabled = model_slot.is_user
        back_button.text = "Back"
        back_button.enabled = not instance_manager.active_run_instances()
        back_button.bg_color = ui.CAN_RED
        back_button.hover_color = ui.CAN_RED_HI
        close_instance_button.enabled = (
            not coordinated_active
            and not active_running
            and not transition_in_progress
            and len(instance_manager.instances) > 1
        )
        add_instance_button.enabled = (
            not coordinated_active
            and not transition_in_progress
            and instance_manager.can_add_instance()
        )
        is_currently_loaded = (
            state.loaded_ship == state.selected_ship
            and state.loaded_slot == state.selected_slot
            and state.loaded_architecture == architecture_metadata()
            and _training_settings_match(state.loaded_training, training_metadata())
        )

        multi_instance_load = apply_to_all
        if (
            is_currently_loaded
            and state.selected_ship is not None
            and not multi_instance_load
        ):
            load_button.text = f"{state.selected_ship}-{state.selected_slot:02d} Loaded"
            load_button.enabled = False
        else:
            if multi_instance_load:
                load_button.text = "Load all"
                load_button.enabled = not any_running and any(
                    instance.state.selected_ship is not None
                    and (
                        candidate := model_repository.slot_for(
                            instance.state.selected_ship,
                            instance.state.selected_slot,
                        )
                    ).is_user
                    and bool(getattr(candidate, "metadata", None))
                    for instance in instance_manager.instances
                )
            else:
                load_button.text = "Load"
                load_button.enabled = (
                    selected_slot is not None
                    and selected_slot.is_user
                    and not state.running
                    and not coordinated_active
                )

        display_checkbox.enabled = not transition_in_progress

        if coordinated_active:
            start_stop_button.text = (
                "Stopping synced" if coordinated_stopping else "Running synced"
            )
            start_stop_button.enabled = False
            start_stop_button.bg_color = (*ui.CAN_RED[:3], const.TAB_BUTTON_HOVER_ALPHA)
            start_stop_button.hover_color = ui.CAN_RED_HI

            display_checkbox.bg_color = ui.MENU_BUTTON_COLOR
            display_checkbox.hover_color = ui.MENU_BUTTON_COLOR_HI
        elif apply_to_all and independent_running_instances:
            if independent_stop_capable:
                start_stop_button.text = "Stop all"
                start_stop_button.enabled = True
            else:
                start_stop_button.text = "Stopping all"
                start_stop_button.enabled = False
            start_stop_button.bg_color = (*ui.CAN_RED[:3], const.TAB_BUTTON_HOVER_ALPHA)
            start_stop_button.hover_color = ui.CAN_RED_HI

            display_checkbox.bg_color = (*ui.MENU_BUTTON_COLOR[:3], const.TAB_BUTTON_HOVER_ALPHA)
            display_checkbox.hover_color = ui.MENU_BUTTON_COLOR_HI
        elif apply_to_all:
            eligible_specs, _skipped_count = eligible_independent_start_specs()
            start_stop_button.text = "Start all eligible"
            start_stop_button.enabled = bool(eligible_specs)
            start_stop_button.bg_color = ui.OK_GREEN
            start_stop_button.hover_color = ui.OK_GREEN_HI

            display_checkbox.bg_color = ui.MENU_BUTTON_COLOR
            display_checkbox.hover_color = ui.MENU_BUTTON_COLOR_HI
        elif active_stopping:
            start_stop_button.text = "Stopping"
            start_stop_button.enabled = False
            start_stop_button.bg_color = (*ui.CAN_RED[:3], const.TAB_BUTTON_HOVER_ALPHA)
            start_stop_button.hover_color = ui.CAN_RED_HI

            display_checkbox.bg_color = (*ui.MENU_BUTTON_COLOR[:3], const.TAB_BUTTON_HOVER_ALPHA)
            display_checkbox.hover_color = ui.MENU_BUTTON_COLOR_HI
        elif session_status is not None and session_status.running:
            start_stop_button.text = "Stop"
            start_stop_button.enabled = True
            start_stop_button.bg_color = (*ui.CAN_RED[:3], const.TAB_BUTTON_HOVER_ALPHA)
            start_stop_button.hover_color = ui.CAN_RED_HI
            
            display_checkbox.bg_color = (*ui.MENU_BUTTON_COLOR[:3], const.TAB_BUTTON_HOVER_ALPHA)
            display_checkbox.hover_color = ui.MENU_BUTTON_COLOR_HI
        else:
            start_stop_button.text = "Start"
            start_stop_button.enabled = (
                state.selected_ship is not None
                and selected_slot is not None
                and not selected_slot.is_bundled
                and bool(state.slot_labels[state.selected_slot - 1].strip())
            )
            start_stop_button.bg_color = ui.OK_GREEN
            start_stop_button.hover_color = ui.OK_GREEN_HI
            
            display_checkbox.bg_color = ui.MENU_BUTTON_COLOR
            display_checkbox.hover_color = ui.MENU_BUTTON_COLOR_HI

        if (
            instance_manager.active_tab == "trainee"
            and start_stop_button.text == "Stop all"
            and start_stop_button.enabled
        ):
            batch_start_all_button.enabled = False

        if starting_in_progress:
            start_stop_button.text = "Starting"
            start_stop_button.enabled = False
            batch_start_all_button.text = "Starting"
            batch_start_all_button.enabled = False

        if transition_in_progress:
            apply_all_checkbox.enabled = False
            device_selector.enabled = False
            cpu_sync_checkbox.enabled = False
            go_to_batch_checkbox.enabled = False
            go_to_batch_field.enabled = False
            go_to_epsilon_checkbox.enabled = False
            go_to_epsilon_field.enabled = False
            display_checkbox.enabled = False
            back_button.enabled = False
            close_instance_button.enabled = False
            add_instance_button.enabled = False
            load_button.enabled = False
            for field in slot_fields:
                field.enabled = False
            for delete_button in delete_buttons:
                delete_button.enabled = False
            for slider in (
                reward_scheme_slider,
                *reward_sliders,
                *grouped_controls,
                *regimen_sliders,
            ):
                slider.enabled = False

        if startup_job[0] is not None:
            job = startup_job[0]
            startup_status = TrainingSessionStatus(
                ship=state.selected_ship or "",
                running=True,
                elapsed_training_seconds=job.elapsed_seconds,
                current_epsilon=state.current_epsilon,
                epsilon_decay=state.epsilon_decay,
                gamma=state.gamma,
                learning_rate=state.learning_rate,
                display_message="Starting training instances",
            )
            startup_status.startup_completed = job.completed
            startup_status.startup_total = job.total
            console_lines, console_colors = _display_off_console_content(
                startup_status,
                (),
                reward_labels_for_scheme(state.reward_scheme),
            )
            batch_log_box.set_lines(console_lines, console_colors)

        if application_close_requested[0]:
            trainee_tab.enabled = False
            opponent_tab.enabled = False
            rewards_tab.enabled = False
            regimen_tab.enabled = False
            instance_dropdown.enabled = False
            apply_all_checkbox.enabled = False
            device_selector.enabled = False
            cpu_sync_checkbox.enabled = False
            go_to_batch_checkbox.enabled = False
            go_to_batch_field.enabled = False
            go_to_epsilon_checkbox.enabled = False
            go_to_epsilon_field.enabled = False
            display_checkbox.enabled = False
            start_stop_button.enabled = False
            batch_start_all_button.text = "Closing"
            batch_start_all_button.enabled = False
            back_button.text = "Closing"
            back_button.enabled = False
            close_instance_button.enabled = False
            add_instance_button.enabled = False
            load_button.enabled = False
            for field in slot_fields:
                field.enabled = False
            for delete_button in delete_buttons:
                delete_button.enabled = False
            for slider in (
                reward_scheme_slider,
                *reward_sliders,
                *grouped_controls,
                *regimen_sliders,
            ):
                slider.enabled = False
        else:
            trainee_tab.enabled = True
            opponent_tab.enabled = True
            rewards_tab.enabled = True
            regimen_tab.enabled = True
            instance_dropdown.enabled = True

        if notice[0] is not None:
            notice[0].remaining_seconds -= elapsed_seconds
            if notice[0].remaining_seconds <= 0:
                notice[0] = None
        if application_close_requested[0]:
            show_notice("Closing - finishing training and saving")

        if background:
            screen.blit(background, (0, 0))
        else:
            screen.fill(ui.BG_COLOR)
        if startup_job[0] is not None:
            batch_log_box.draw(screen, layout.arena_rect, log_font)
        elif session_status is not None:
            display_interp_t = training_display_playback.interpolation_for(
                active_instance.instance_id,
                session_status,
                elapsed_seconds,
            )
            if state.display_on:
                _draw_training_battle(
                    screen,
                    layout.arena_rect,
                    session_status,
                    training_battle_renderer,
                    training_battle_controller,
                    arena_font,
                    small_font,
                    display_interp_t,
                )
            else:
                batch_log_box.draw(screen, layout.arena_rect, log_font)
        else:
            _draw_arena_placeholder(screen, layout.arena_rect, state, arena_font)

        trainee_tab.active = instance_manager.active_tab == "trainee"
        opponent_tab.active = instance_manager.active_tab == "opponent"
        rewards_tab.active = instance_manager.active_tab == "rewards"
        regimen_tab.active = instance_manager.active_tab == "regimen"
        scope_color = (
            ALL_INSTANCES_SCOPE_COLOR
            if instance_manager.batch_scheduling.apply_to_all_open_instances
            else SINGLE_INSTANCE_SCOPE_COLOR
        )
        apply_all_checkbox.accent_color = scope_color
        for tab in (trainee_tab, opponent_tab, rewards_tab, regimen_tab):
            tab.accent_color = scope_color

        if instance_manager.active_tab == "trainee":
            content = pygame.Surface(
                (CONTROL_WIDTH, max(trainee_content_height, layout.content_rect.height)), pygame.SRCALPHA
            )
            content.fill((0, 0, 0, 155))
            heading = body_font.render("Trainee Ship", True, ui.WHITE)
            content.blit(heading, heading.get_rect(center=(ship_tile.centerx, 25)))
            pygame.draw.rect(content, const.SHIP_PANEL_BACKGROUND_COLOR, ship_tile)
            trainee_selection_enabled = bool(
                not active_running
                and not coordinated_active
                and not transition_in_progress
            )
            pygame.draw.rect(
                content,
                const.P1_COLOR if trainee_selection_enabled else ui.DARK_GREY,
                ship_tile,
                3,
            )
            if state.selected_ship is None:
                prompt = body_font.render("Select Ship", True, ui.LIGHT_GREY)
                content.blit(prompt, prompt.get_rect(center=ship_tile.center))
            else:
                sprite = selector_sprites[state.selected_ship]
                content.blit(sprite, sprite.get_rect(center=ship_tile.center))

            mouse_pos = pygame.mouse.get_pos()
            content_mouse_pos = (
                mouse_pos[0] - layout.content_rect.x,
                mouse_pos[1] - layout.content_rect.y + trainee_scroll_y,
            )

            if device_selector.visible:
                device_heading = body_font.render("PyTorch Device", True, ui.WHITE)
                content.blit(
                    device_heading,
                    device_heading.get_rect(center=(device_selector.rect.centerx, 25)),
                )
                device_selector.draw(content, body_font, content_mouse_pos)
            cpu_sync_checkbox.draw(content, body_font, content_mouse_pos)
            progress_y = cpu_sync_checkbox.rect.bottom + 4
            selected_progress_status = None
            active_session_slot = getattr(active_session, "slot", None)
            if (
                session_status is not None
                and selected_slot is not None
                and getattr(active_session_slot, "ship", None) == selected_slot.ship
                and getattr(active_session_slot, "slot", None) == selected_slot.slot
            ):
                selected_progress_status = session_status
            for line in _selected_model_progress_lines(
                selected_slot,
                selected_progress_status,
            ):
                rendered = small_font.render(line, True, ui.LIGHT_GREY)
                content.blit(rendered, (cpu_sync_checkbox.rect.x, progress_y))
                progress_y += rendered.get_height() + 2
            go_to_batch_checkbox.draw(content, body_font, content_mouse_pos)
            go_to_batch_field.draw(content, body_font)
            go_to_epsilon_checkbox.draw(content, body_font, content_mouse_pos)
            go_to_epsilon_field.draw(content, body_font)

            slot_heading = body_font.render("AI Slot", True, ui.WHITE)
            content.blit(slot_heading, (slot_rows[0].x, slot_rows[0].y - 30))
            
            for index, (row, field) in enumerate(zip(slot_rows, slot_fields)):
                enabled = bool(
                    state.selected_ship is not None
                    and trainee_selection_enabled
                )
                pygame.draw.rect(content, ui.SLIDER_BG if enabled else ui.DARK_GREY, row)
                circle_center = (row.x + 18, row.centery)
                circle_color = ui.WHITE if enabled else ui.GREY
                pygame.draw.circle(content, circle_color, circle_center, 9, 2)
                if enabled and state.selected_slot == index + 1:
                    pygame.draw.circle(content, ui.BRIGHT_GREEN, circle_center, 5)
                number = body_font.render(str(index + 1), True, circle_color)
                content.blit(
                    number,
                    number.get_rect(midleft=(row.x + 36, row.centery)),
                )
                field.draw(content, body_font)
                delete_buttons[index].draw(content, body_font, content_mouse_pos)

            load_button.draw(content, body_font, content_mouse_pos)
            start_stop_button.draw(content, body_font, content_mouse_pos)

            source = pygame.Rect(
                0,
                trainee_scroll_y,
                layout.content_rect.width,
                layout.content_rect.height,
            )
            screen.blit(content, layout.content_rect, source)
        elif instance_manager.active_tab == "rewards":
            content = pygame.Surface(
                (CONTROL_WIDTH, max(rewards_content_height, layout.content_rect.height)), pygame.SRCALPHA
            )
            content.fill((0, 0, 0, 155))
            mouse_pos = pygame.mouse.get_pos()
            content_mouse_pos = (
                mouse_pos[0] - layout.content_rect.x,
                mouse_pos[1] - layout.content_rect.y + rewards_scroll_y,
            )

            for slider in visible_reward_controls():
                slider.draw(content, rewards_font, content_mouse_pos)

            source = pygame.Rect(
                0,
                rewards_scroll_y,
                layout.content_rect.width,
                layout.content_rect.height,
            )
            screen.blit(content, layout.content_rect, source)
            _draw_scrollbar(
                screen,
                layout.content_rect,
                rewards_content_height,
                rewards_scroll_y,
            )
        elif instance_manager.active_tab == "opponent":
            content = pygame.Surface(layout.content_rect.size, pygame.SRCALPHA)
            content.fill((0, 0, 0, 155))
            mouse_pos = pygame.mouse.get_pos()
            content_mouse_pos = (
                mouse_pos[0] - layout.content_rect.x,
                mouse_pos[1] - layout.content_rect.y,
            )
            for i, panel in enumerate(opponent_panels):
                hovered = panel.collidepoint(content_mouse_pos)
                enabled = bool(
                    not active_running
                    and not coordinated_active
                    and not transition_in_progress
                )
                _draw_group_panel(content, panel, hovered, enabled)
            baseline_opponent_slider.draw(content, opponent_font)
            screen.blit(content, layout.content_rect)
        elif instance_manager.active_tab == "regimen":
            content = pygame.Surface(
                (
                    CONTROL_WIDTH,
                    max(regimen_content_height, layout.content_rect.height),
                ),
                pygame.SRCALPHA,
            )
            content.fill((0, 0, 0, 155))
            mouse_pos = pygame.mouse.get_pos()
            content_mouse_pos = (
                mouse_pos[0] - layout.content_rect.x,
                mouse_pos[1] - layout.content_rect.y + regimen_scroll_y,
            )
            for slider in regimen_sliders:
                slider.draw(content, regimen_font, content_mouse_pos)
            source = pygame.Rect(
                0,
                regimen_scroll_y,
                layout.content_rect.width,
                layout.content_rect.height,
            )
            screen.blit(content, layout.content_rect, source)
            _draw_scrollbar(
                screen,
                layout.content_rect,
                regimen_content_height,
                regimen_scroll_y,
            )

        # Draw inactive tabs behind the content window border
        if not trainee_tab.active: trainee_tab.draw(screen, tab_font)
        if not opponent_tab.active: opponent_tab.draw(screen, tab_font)
        if not rewards_tab.active: rewards_tab.draw(screen, tab_font)
        if not regimen_tab.active: regimen_tab.draw(screen, tab_font)

        apply_all_checkbox.draw(screen, apply_all_font)
        _draw_tab_box_border(screen, layout.tab_box_rect, scope_color)

        # Draw active tab in front to merge seamlessly
        if trainee_tab.active: trainee_tab.draw(screen, tab_font)
        if opponent_tab.active: opponent_tab.draw(screen, tab_font)
        if rewards_tab.active: rewards_tab.draw(screen, tab_font)
        if regimen_tab.active: regimen_tab.draw(screen, tab_font)

        tooltips_checkbox.is_checked = instance_manager.tooltips_enabled
        tooltips_checkbox.draw(screen, tooltip_toggle_font)
        _draw_instance_control_border(screen, tooltips_checkbox.rect)
        pygame.draw.rect(screen, ui.BLACK, instance_summary_rect, border_radius=5)
        _draw_instance_control_border(screen, instance_summary_rect)
        summary_text = instance_font.render(
            instance_manager.instance_summary_text(),
            True,
            ui.WHITE,
        )
        screen.blit(
            summary_text,
            summary_text.get_rect(center=instance_summary_rect.center),
        )
        instance_dropdown.draw(screen, instance_font, draw_list=False)
        close_instance_button.draw(screen, instance_font)
        _draw_instance_control_border(screen, close_instance_button.rect)
        add_instance_button.draw(screen, instance_font)
        _draw_instance_control_border(screen, add_instance_button.rect)
        separator_y = INSTANCE_TOP + INSTANCE_CONTROL_HEIGHT + 5
        pygame.draw.line(
            screen,
            INSTANCE_BORDER_COLOR,
            (TAB_MARGIN, separator_y),
            (CONTROL_WIDTH - TAB_MARGIN, separator_y),
            INSTANCE_SEPARATOR_HEIGHT,
        )

        display_checkbox.draw(screen, footer_action_font)
        batch_start_all_button.draw(screen, footer_action_font)
        if application_close_requested[0] or not run_indicator.visible:
            back_button.draw(screen, footer_action_font)
        else:
            run_indicator.draw(screen, run_indicator_font)
        if state.display_on and session_status is not None:
            _draw_training_huds(
                screen,
                layout.hud_rects,
                session_status,
                training_battle_renderer,
                training_battle_controller,
                display_interp_t,
            )
        else:
            _draw_hud_placeholders(screen, layout.hud_rects, small_font)

        if (
            instance_manager.active_tab == "trainee"
            and state.selected_ship is not None
            and ship_picker is None
        ):
            visible_tile = ship_tile.move(
                layout.content_rect.x,
                layout.content_rect.y - trainee_scroll_y,
            )
            if (
                layout.content_rect.contains(visible_tile)
                and visible_tile.collidepoint(pygame.mouse.get_pos())
            ):
                definition = SHIP_DEFINITIONS[state.selected_ship]
                label = ui.format_ship_tooltip(
                    state.selected_ship,
                    definition.ship_type,
                    include_cost=False,
                )
                ui.draw_ship_tooltip(
                    screen,
                    picker_tooltip_font,
                    label,
                    pygame.mouse.get_pos(),
                    visible_tile,
                )

        instance_dropdown.draw_list(screen, instance_font)

        if ship_picker is not None:
            shade = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
            shade.fill((0, 0, 0, MODAL_SHADE_ALPHA))
            screen.blit(shade, (0, 0))
            ship_picker.draw(screen, picker_title_font, picker_tooltip_font)

        if notice[0] is not None:
            _draw_notice(screen, notice[0], small_font)

        if confirmation_prompt[0] is not None:
            confirmation_prompt[0].draw(screen, arena_font, body_font)

        if (
            instance_manager.tooltips_enabled
            and mouse_in_window[0]
            and confirmation_prompt[0] is None
            and ship_picker is None
            and not instance_dropdown.expanded
        ):
            mouse_pos = pygame.mouse.get_pos()
            tooltip = control_tooltip_at(mouse_pos, batch_validation)
            if tooltip is not None:
                label, anchor_rect, *optional_warning = tooltip
                warning = optional_warning[0] if optional_warning else None
                if warning:
                    ui.draw_tooltip(
                        screen,
                        control_tooltip_font,
                        label,
                        mouse_pos,
                        anchor_rect,
                        warning=warning,
                    )
                else:
                    ui.draw_tooltip(
                        screen,
                        control_tooltip_font,
                        label,
                        mouse_pos,
                        anchor_rect,
                    )

        try:
            pygame.display.flip()
        finally:
            try:
                if pending_start_action[0] is not None:
                    start_action = pending_start_action[0]
                    pending_start_action[0] = None
                    start_action()
                elif startup_job[0] is not None:
                    job = startup_job[0]
                    if job.advance() and startup_job[0] is job:
                        startup_job[0] = None
            finally:
                frame_in_progress[0] = False

        if (
            application_close_requested[0]
            and not instance_manager.any_instance_running()
        ):
            instance_manager.join_all_sessions()
            instance_manager.release_stopped_writers()
            instance_manager.cleanup_coordinated_session()
            save_current_session()
            pygame.quit()
            sys.exit()
