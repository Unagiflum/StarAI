"""Versioned training contracts shared by encoders, models, and metadata."""

from __future__ import annotations

from dataclasses import dataclass

from src.Objects.Ships.catalog import SHIP_DEFINITIONS


# Schema 8 appended the viewer's perception delay, schema 9 its quiet clock,
# schema 10 its planet inputs. Schema 11 put the ships in alphabetical order
# (Melnorme before Mmrnmrhm), which moved two of the enemy ship type inputs,
# so no pilot saved before it can play. Schema 12 appended each ship's
# confusion and rebirth chance. Schema 13 appended the viewer's crew lost
# through its shield, when each enemy unit can next attack it, and which
# units on either side are heading home (spec D15). Schema 14 adds readiness,
# protection and visible threats outside the nearest slots (D16). Schema 15
# appends visible progress history (D19). A legacy model (one
# lacking only inputs appended since) can still play, reading only its
# schema's first OBSERVATION_INPUT_SIZES inputs, and its training state gains
# the newer inputs with zero weights.
OBSERVATION_SCHEMA_VERSION = 15
COMPATIBLE_OBSERVATION_SCHEMA_VERSIONS = (OBSERVATION_SCHEMA_VERSION,)
LEGACY_OBSERVATION_SCHEMA_VERSIONS = (11, 12, 13, 14)
PLAYABLE_OBSERVATION_SCHEMA_VERSIONS = (
    *LEGACY_OBSERVATION_SCHEMA_VERSIONS,
    OBSERVATION_SCHEMA_VERSION,
)
OBSERVATION_INPUT_SIZE = 682
OBSERVATION_INPUT_SIZES = {
    11: 627,
    12: 633,
    13: 655,
    14: 680,
    OBSERVATION_SCHEMA_VERSION: OBSERVATION_INPUT_SIZE,
}
PLAYABLE_OBSERVATION_INPUT_SIZES = tuple(sorted(set(OBSERVATION_INPUT_SIZES.values())))

ACTION_SCHEMA_VERSION = 1
ACTION_OUTPUT_SIZE = 24


CONTROL_ORDER = ("thrust", "turn_left", "turn_right", "a1", "a2")
SHIP_TYPE_CATALOG_ORDER = tuple(SHIP_DEFINITIONS.keys())
SHIP_TYPE_COUNT = 25
SHIP_BLOCK_SIZE = 51
OBJECT_SLOT_SIZE = 13
OBJECT_SLOT_COUNT = 38
ENEMY_SHIP_TYPE_OFFSET = 0
SELF_SHIP_BLOCK_OFFSET = SHIP_TYPE_COUNT
ENEMY_SHIP_BLOCK_OFFSET = SELF_SHIP_BLOCK_OFFSET + SHIP_BLOCK_SIZE
OBJECT_SLOT_OFFSET = ENEMY_SHIP_BLOCK_OFFSET + SHIP_BLOCK_SIZE
CONTEXT_OFFSET = OBJECT_SLOT_OFFSET + OBJECT_SLOT_COUNT * OBJECT_SLOT_SIZE

SHIP_BLOCK_FIELDS = (
    "maximum_crew",
    "maximum_battery",
    "current_crew",
    "current_battery",
    "thrust_wait",
    "thrust_timer",
    "turn_wait",
    "turn_timer",
    "maximum_thrust",
    "thrust_increment",
    "a1_wait",
    "a1_timer",
    "a2_wait",
    "a2_timer",
    "a3_wait",
    "a3_timer",
    "energy_wait_timer",
    "absolute_heading_sine",
    "absolute_heading_cosine",
    "absolute_speed",
    "absolute_x_velocity",
    "absolute_y_velocity",
    "local_forward_velocity",
    "local_right_velocity",
    "opponent_bearing_sine",
    "opponent_bearing_cosine",
    "thrust_repeat_countdown",
    "left_repeat_countdown",
    "right_repeat_countdown",
    "a1_repeat_countdown",
    "a2_repeat_countdown",
    "trackable",
    "thrust_held",
    "left_held",
    "right_held",
    "a1_held",
    "a2_held",
    "androsynth_blazer_form",
    "mmrnmrhm_alternate_form",
    "limpet_count",
    "damage_shield_active",
    "ilwrath_cloak_transition",
    "cloak_transition_direction",
    "orz_turret_relative_sine",
    "orz_turret_relative_cosine",
    "orz_marines_floating",
    "orz_marines_boarded_on_enemy",
    "ur_quan_fighters",
    "chmmr_satellites",
    "chenjesu_dogis",
    "kohr_ah_saws",
)

OBJECT_SLOT_FIELDS = (
    "present",
    "expires",
    "remaining_timer",
    "relative_bearing_sine",
    "relative_bearing_cosine",
    "inverse_distance",
    "relative_forward_velocity",
    "relative_right_velocity",
    "relative_closing_speed",
    "relative_lateral_velocity",
    "expected_crew_effect",
    "expected_battery_effect",
    "current_hit_points",
)

# Facts about the viewer rather than the battle: its controller's perception
# delay, as a share of const.PERCEPTION_DELAY_MAX_FRAMES, and its quiet clock,
# the time since it last pressed its opponent (spec D11), in units of
# QUIET_CLOCK_UNIT_FRAMES up to QUIET_CLOCK_CAP. Then the planet as the
# viewer stands to it (``observation.planet_inputs``): how soon its coasting
# path hits the planet, how close that path passes, how deep in the gravity
# well it is, and the crew a hit would cost it now. Then what the battle
# shows of each ship, the viewer's and the enemy's, that its ship block lacks
# (``observation.status_inputs``; spec D14). They belong in the ship blocks,
# but inputs can only be added at the end without unsettling every pilot:
# Melnorme confusion's share of its time left and the way it turns the ship,
# and the Pkunk's chance of rebirth. Then, for the same reason, what object
# slots lack (spec D15): the crew the viewer has lost through its shield,
# when each enemy unit slot can next attack it, and whether each enemy and
# own unit slot is heading home to be recovered.
READINESS_FIELDS = (
    "turn_steps_next_frame",
    "turn_wait_remaining",
    "turn_credits",
    "turn_credit_progress",
    "turn_spend_progress",
    "held_charge",
    "pending_shield_energy",
    "entry_time_left",
    "teleport_time_left",
    "active_units",
    "returning_units",
)
CONTEXT_FIELDS = (
    "perception_delay",
    "quiet_clock",
    "planet_impact_urgency",
    "planet_pass_closeness",
    "planet_well_depth",
    "planet_hit_crew_effect",
    "self_confusion_time_left",
    "self_confusion_turn",
    "self_rebirth_chance",
    "enemy_confusion_time_left",
    "enemy_confusion_turn",
    "enemy_rebirth_chance",
    "self_shield_bypassing_crew_loss",
    *(f"enemy_non_a1_{i}_unit_attack_delay" for i in range(8)),
    *(f"enemy_non_a1_{i}_heading_home" for i in range(8)),
    *(f"friendly_non_a1_{i}_heading_home" for i in range(5)),
    *(f"{side}_{field}" for side in ("self", "enemy") for field in READINESS_FIELDS),
    "omitted_attack_delay",
    "omitted_attack_bearing_sine",
    "omitted_attack_bearing_cosine",
    "visible_progress_gap",
    "recent_visible_progress",
)
PERCEPTION_DELAY_INDEX = CONTEXT_OFFSET
QUIET_CLOCK_INDEX = CONTEXT_OFFSET + 1
PLANET_INPUTS_INDEX = CONTEXT_OFFSET + 2
PLANET_INPUT_COUNT = 4
STATUS_INPUTS_INDEX = PLANET_INPUTS_INDEX + PLANET_INPUT_COUNT
STATUS_INPUTS_PER_SHIP = 3
SHIELD_BYPASS_LOSS_INDEX = STATUS_INPUTS_INDEX + 2 * STATUS_INPUTS_PER_SHIP
UNIT_ATTACK_DELAY_INDEX = SHIELD_BYPASS_LOSS_INDEX + 1
# One per object slot of each group, in slot order.
HEADING_HOME_INDEX = {
    "enemy_non_a1": UNIT_ATTACK_DELAY_INDEX + 8,
    "friendly_non_a1": UNIT_ATTACK_DELAY_INDEX + 16,
}

READINESS_INDEX = HEADING_HOME_INDEX["friendly_non_a1"] + 5
OMITTED_ATTACK_INDEX = READINESS_INDEX + 2 * len(READINESS_FIELDS)
VISIBLE_PROGRESS_INDEX = OMITTED_ATTACK_INDEX + 3
RECENT_PROGRESS_INDEX = VISIBLE_PROGRESS_INDEX + 1

OBJECT_SLOT_GROUPS = (
    ("enemy_ship", 1),
    ("planet", 1),
    ("enemy_a1", 8),
    ("enemy_non_a1", 8),
    ("friendly_a1", 5),
    ("friendly_non_a1", 5),
    ("asteroid", 5),
    ("syreen_crew", 5),
)


def _observation_field_names() -> tuple[str, ...]:
    names: list[str] = [
        f"enemy_ship_type.{ship_name}" for ship_name in SHIP_TYPE_CATALOG_ORDER
    ]
    names.extend(f"self.{field_name}" for field_name in SHIP_BLOCK_FIELDS)
    names.extend(f"enemy.{field_name}" for field_name in SHIP_BLOCK_FIELDS)
    for group_name, count in OBJECT_SLOT_GROUPS:
        for slot_index in range(count):
            names.extend(
                f"object.{group_name}.{slot_index}.{field_name}"
                for field_name in OBJECT_SLOT_FIELDS
            )
    names.extend(f"context.{field_name}" for field_name in CONTEXT_FIELDS)
    return tuple(names)


OBSERVATION_FIELD_NAMES = _observation_field_names()

if len(SHIP_BLOCK_FIELDS) != SHIP_BLOCK_SIZE:
    raise RuntimeError(
        f"SHIP_BLOCK_FIELDS must define exactly {SHIP_BLOCK_SIZE} fields"
    )
if len(OBJECT_SLOT_FIELDS) != OBJECT_SLOT_SIZE:
    raise RuntimeError(
        f"OBJECT_SLOT_FIELDS must define exactly {OBJECT_SLOT_SIZE} fields"
    )
if sum(count for _, count in OBJECT_SLOT_GROUPS) != OBJECT_SLOT_COUNT:
    raise RuntimeError("OBJECT_SLOT_GROUPS must define exactly 38 slots")
if dict(OBJECT_SLOT_GROUPS)["enemy_non_a1"] != 8 or dict(OBJECT_SLOT_GROUPS)["friendly_non_a1"] != 5:
    raise RuntimeError("The unit inputs in CONTEXT_FIELDS must match the unit slot counts")
if len(OBSERVATION_FIELD_NAMES) != OBSERVATION_INPUT_SIZE:
    raise RuntimeError(
        f"OBSERVATION_FIELD_NAMES must define exactly {OBSERVATION_INPUT_SIZE} fields"
    )


@dataclass(frozen=True)
class TrainingAction:
    """One frame of held training controls."""

    mask: int
    thrust: bool
    turn_left: bool
    turn_right: bool
    a1: bool
    a2: bool

    @classmethod
    def from_mask(cls, mask: int) -> "TrainingAction":
        return cls(
            mask=mask,
            thrust=bool(mask & 1),
            turn_left=bool(mask & 2),
            turn_right=bool(mask & 4),
            a1=bool(mask & 8),
            a2=bool(mask & 16),
        )

    @property
    def held_controls(self) -> tuple[str, ...]:
        return tuple(control for control in CONTROL_ORDER if getattr(self, control))

    def to_metadata(self, index: int) -> dict[str, object]:
        return {
            "index": index,
            "mask": self.mask,
            "held_controls": list(self.held_controls),
            "thrust": self.thrust,
            "turn_left": self.turn_left,
            "turn_right": self.turn_right,
            "a1": self.a1,
            "a2": self.a2,
        }


# Stable action-index table. Masks are ordinary five-control bit masks using
# CONTROL_ORDER bit positions, with simultaneous left+right masks excluded.
_VALID_ACTION_MASKS = (
    0,
    1,
    2,
    3,
    4,
    5,
    8,
    9,
    10,
    11,
    12,
    13,
    16,
    17,
    18,
    19,
    20,
    21,
    24,
    25,
    26,
    27,
    28,
    29,
)

ACTION_INDEX_TABLE = tuple(
    TrainingAction.from_mask(mask) for mask in _VALID_ACTION_MASKS
)
ACTION_SCHEMA_METADATA = tuple(
    action.to_metadata(index) for index, action in enumerate(ACTION_INDEX_TABLE)
)


def action_for_index(index: int) -> TrainingAction:
    return ACTION_INDEX_TABLE[index]
